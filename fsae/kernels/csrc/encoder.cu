// encode_tiles computes the encoder pre-activations and keeps, for each token and each tile of 128
// latents, the `keep` largest of them. The tokens x latents matrix never reaches memory.
//
//   preactivation[t, i] = (inputs[t] . weights[:, i] + bias[i]) * scales[i]
//
// inputs    (tokens, width)         float32  sae_lens's input, so width = d_in
// weights   (width, latents)        float32  sae_lens's W_enc
// bias      (latents)               float32  sae_lens's b_enc
// scales    (latents)               float32  the decoder row norms if sae_lens rescales by them, else 1
// values    (tokens, tiles * keep)  float32  output, largest first within each tile
// indices   (tokens, tiles * keep)  int32    output, the latent of each value
//
// The k largest candidates of a token are its k largest pre-activations unless a tile held more than
// `keep` of them. Then the last kept value of that tile is at least the k-th largest candidate, and
// the caller computes the token again densely. With a mask of dead latents, the kernel also keeps the
// `auxiliary_keep` largest pre-activations of dead latents in each tile, for the AuxK loss.
//
// The product is the CUTLASS FP32 SIMT GEMM with 128 x 128 blocks. After the main loop, the block
// stores its accumulators in shared memory, and each warp selects from one row at a time with
// shuffles. If two values are equal, the warp selects the smaller latent.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cutlass/cutlass.h>
#include <cutlass/gemm/threadblock/default_mma.h>

#include <algorithm>

namespace {

// `dead` is null if the caller gave no mask.
struct TileParams {
  const float* bias;
  const float* scales;
  float* values;
  int* indices;
  int keep;
  const bool* dead;
  float* auxiliary_values;
  int* auxiliary_indices;
  int auxiliary_keep;
};

constexpr int kTileColumns = 128;
constexpr int kColumnsPerLane = kTileColumns / 32;
constexpr unsigned kFullMask = 0xffffffff;

// Writes the `keep` largest of the 128 values that the lanes of a warp hold, 4 per lane, largest
// first. It sets each written value to -inf in `row`.
__device__ __forceinline__ void write_largest(float (&row)[kColumnsPerLane], const int (&latents)[kColumnsPerLane],
                                              int keep, int last_latent, float* values, int* indices) {
  const int lane = threadIdx.x % 32;
  for (int slot = 0; slot < keep; ++slot) {
    float value = row[0];
    int latent = latents[0];
#pragma unroll
    for (int i = 1; i < kColumnsPerLane; ++i) {
      if (row[i] > value) {
        value = row[i];
        latent = latents[i];
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      const float other_value = __shfl_xor_sync(kFullMask, value, offset);
      const int other_latent = __shfl_xor_sync(kFullMask, latent, offset);
      if (other_value > value || (other_value == value && other_latent < latent)) {
        value = other_value;
        latent = other_latent;
      }
    }
    if (lane == 0) {
      values[slot] = value;
      // A column past the last latent holds -inf and is never selected while finite values remain.
      indices[slot] = min(latent, last_latent);
    }
#pragma unroll
    for (int i = 0; i < kColumnsPerLane; ++i) {
      if (latents[i] == latent)
        row[i] = -INFINITY;
    }
  }
}

// The configuration of encode_tiles_kernel. Arch is the oldest architecture that the main loop is
// tuned for, and Stages the number of tiles in flight. The 128 x 128 pre-activations of a block go
// through shared memory in Passes passes of 128 / Passes rows. They use the shared memory of the main
// loop. One pass needs 64 KiB, which is more than a Pascal block can have, so Pascal GPUs use two.
template <typename Arch, int Stages, int Passes>
struct Tiles {
  using BlockShape = cutlass::gemm::GemmShape<128, 128, 8>;
  using WarpShape = cutlass::gemm::GemmShape<32, 64, 8>;
  using InstructionShape = cutlass::gemm::GemmShape<1, 1, 1>;
  using RowMajor = cutlass::layout::RowMajor;

  // Alignment 1 lets the product take any width and any number of latents.
  using Mma = typename cutlass::gemm::threadblock::DefaultMma<
      float, RowMajor, 1, float, RowMajor, 1, float, RowMajor, cutlass::arch::OpClassSimt, Arch, BlockShape,
      WarpShape, InstructionShape, Stages, cutlass::arch::OpMultiplyAdd>::ThreadblockMma;

  static_assert(BlockShape::kN == kTileColumns, "a tile must be as wide as the block");
  static_assert(Mma::WarpCount::kM % Passes == 0, "each pass must hold whole warp rows");
  static constexpr int kThreads = 32 * Mma::WarpCount::kCount;
  static constexpr int kPasses = Passes;
  static constexpr int kTileRows = BlockShape::kM / Passes;
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    float tile[kTileRows * BlockShape::kN];
  };
};

template <typename Configuration>
__global__ void __launch_bounds__(Configuration::kThreads)
    encode_tiles_kernel(typename Configuration::Mma::IteratorA::Params inputs_params, const float* inputs,
                        typename Configuration::Mma::IteratorB::Params weights_params, const float* weights,
                        TileParams params, int tokens, int width, int latents) {
  using Mma = typename Configuration::Mma;
  using BlockShape = typename Configuration::BlockShape;
  extern __shared__ __align__(16) unsigned char shared_memory[];
  auto& shared = *reinterpret_cast<typename Configuration::SharedStorage*>(shared_memory);

  const int thread = threadIdx.x;
  const int warp = cutlass::canonical_warp_idx_sync();
  const int lane = thread % 32;
  const int row = blockIdx.x * BlockShape::kM;
  const int column = blockIdx.y * BlockShape::kN;

  typename Mma::IteratorA inputs_iterator(inputs_params, const_cast<float*>(inputs), {tokens, width}, thread,
                                          {row, 0});
  typename Mma::IteratorB weights_iterator(weights_params, const_cast<float*>(weights), {width, latents},
                                           thread, {0, column});
  Mma mma(shared.main_loop, thread, warp, lane);
  typename Mma::FragmentC accumulators;
  accumulators.clear();
  const int steps = (width + BlockShape::kK - 1) / BlockShape::kK;
  mma(steps, accumulators, inputs_iterator, weights_iterator, accumulators);

  // Each lane holds the same 4 columns of every row, so it loads their bias, scale and mask once.
  int column_latents[kColumnsPerLane];
  float bias[kColumnsPerLane];
  float scale[kColumnsPerLane];
  bool dead[kColumnsPerLane];
#pragma unroll
  for (int i = 0; i < kColumnsPerLane; ++i) {
    const int latent = column + lane + 32 * i;
    const bool valid = latent < latents;
    column_latents[i] = latent;
    bias[i] = valid ? params.bias[latent] : 0.0f;
    scale[i] = valid ? params.scales[latent] : 0.0f;
    dead[i] = valid && params.dead != nullptr && params.dead[latent];
  }
  const int64_t stride = int64_t(gridDim.y) * params.keep;
  const int64_t auxiliary_stride = int64_t(gridDim.y) * params.auxiliary_keep;
  constexpr int kWarps = Configuration::kThreads / 32;
  constexpr int kTileRows = Configuration::kTileRows;
  // CUTLASS's threadblock MMA places warp w at row w % WarpCount::kM and column w / WarpCount::kM of
  // the warp grid. In pass p, the warps of warp rows [p * kWarpRows, (p + 1) * kWarpRows) store
  // their accumulators.
  using WarpCount = typename Mma::WarpCount;
  constexpr int kWarpRows = WarpCount::kM / Configuration::kPasses;
  const int warp_row = warp % WarpCount::kM;

  for (int pass = 0; pass < Configuration::kPasses; ++pass) {
    // Before the first pass, every warp must leave the main loop, which uses the same memory. Before a
    // later pass, every warp must read the tile of the previous pass.
    __syncthreads();
    if (warp_row / kWarpRows == pass) {
      typename Mma::Operator::IteratorC tile_iterator(
          typename Mma::Operator::IteratorC::TensorRef(shared.tile, cutlass::layout::RowMajor(BlockShape::kN)),
          lane);
      tile_iterator.add_tile_offset({warp_row % kWarpRows, warp / WarpCount::kM});
      tile_iterator.store(accumulators);
    }
    __syncthreads();

    for (int tile_row = warp; tile_row < kTileRows; tile_row += kWarps) {
      const int token = row + pass * kTileRows + tile_row;
      if (token >= tokens)
        break;
      float values[kColumnsPerLane];
      float auxiliary[kColumnsPerLane];
#pragma unroll
      for (int i = 0; i < kColumnsPerLane; ++i) {
        const float sum = shared.tile[tile_row * BlockShape::kN + lane + 32 * i];
        values[i] = column_latents[i] < latents ? (sum + bias[i]) * scale[i] : -INFINITY;
        auxiliary[i] = dead[i] ? values[i] : -INFINITY;
      }
      write_largest(values, column_latents, params.keep, latents - 1,
                    params.values + token * stride + int64_t(blockIdx.y) * params.keep,
                    params.indices + token * stride + int64_t(blockIdx.y) * params.keep);
      if (params.dead != nullptr) {
        write_largest(auxiliary, column_latents, params.auxiliary_keep, latents - 1,
                      params.auxiliary_values + token * auxiliary_stride + int64_t(blockIdx.y) * params.auxiliary_keep,
                      params.auxiliary_indices + token * auxiliary_stride + int64_t(blockIdx.y) * params.auxiliary_keep);
      }
    }
  }
}

template <typename Configuration>
void launch_tiles(const float* inputs, const float* weights, TileParams params, int tokens, int width,
                  int latents, cudaStream_t stream) {
  auto kernel = encode_tiles_kernel<Configuration>;
  const int bytes = sizeof(typename Configuration::SharedStorage);
  if (bytes > 48 * 1024)
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  const dim3 grid((tokens + Configuration::BlockShape::kM - 1) / Configuration::BlockShape::kM,
                  (latents + Configuration::BlockShape::kN - 1) / Configuration::BlockShape::kN);
  kernel<<<grid, Configuration::kThreads, bytes, stream>>>(
      typename Configuration::Mma::IteratorA::Params(cutlass::layout::RowMajor(width)), inputs,
      typename Configuration::Mma::IteratorB::Params(cutlass::layout::RowMajor(latents)), weights, params,
      tokens, width, latents);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<torch::Tensor> encode_tiles(torch::Tensor inputs, torch::Tensor weights, torch::Tensor bias,
                                        torch::Tensor scales, int64_t keep, torch::Tensor dead,
                                        int64_t auxiliary_keep) {
  TORCH_CHECK(inputs.is_cuda() && weights.is_cuda() && bias.is_cuda() && scales.is_cuda(),
              "encode_tiles: all inputs must be CUDA tensors");
  TORCH_CHECK(inputs.device() == weights.device() && inputs.device() == bias.device() &&
                  inputs.device() == scales.device(),
              "encode_tiles: inputs are on different devices");
  TORCH_CHECK(inputs.dim() == 2 && weights.dim() == 2 && bias.dim() == 1 && scales.dim() == 1,
              "encode_tiles: inputs and weights must be 2-D, and bias and scales 1-D");
  TORCH_CHECK(inputs.size(1) == weights.size(0) && bias.size(0) == weights.size(1) &&
                  scales.size(0) == weights.size(1),
              "encode_tiles: the shapes of inputs, weights, bias and scales do not match");
  TORCH_CHECK(inputs.scalar_type() == torch::kFloat32 && weights.scalar_type() == torch::kFloat32 &&
                  bias.scalar_type() == torch::kFloat32 && scales.scalar_type() == torch::kFloat32,
              "encode_tiles: inputs, weights, bias and scales must be float32");
  TORCH_CHECK(inputs.is_contiguous() && weights.is_contiguous() && bias.is_contiguous() &&
                  scales.is_contiguous(),
              "encode_tiles: inputs must be contiguous");
  TORCH_CHECK(keep > 0 && keep <= kTileColumns, "encode_tiles: keep must lie between 1 and ", kTileColumns);
  const int64_t tokens = inputs.size(0);
  const int64_t latents = weights.size(1);
  const int64_t tiles = (latents + kTileColumns - 1) / kTileColumns;
  const bool auxiliary = dead.numel() > 0;
  if (auxiliary) {
    TORCH_CHECK(dead.is_cuda() && dead.device() == inputs.device() && dead.dim() == 1 &&
                    dead.size(0) == latents && dead.scalar_type() == torch::kBool && dead.is_contiguous(),
                "encode_tiles: dead must be a contiguous bool tensor with one entry per latent");
    TORCH_CHECK(auxiliary_keep > 0 && auxiliary_keep <= kTileColumns,
                "encode_tiles: auxiliary_keep must lie between 1 and ", kTileColumns);
  }
  const int64_t auxiliary_slots = auxiliary ? auxiliary_keep : 0;
  TORCH_CHECK(tokens * tiles * std::max(keep, auxiliary_slots) < (int64_t{1} << 31),
              "encode_tiles: too many tokens or latents");
  auto values = torch::empty({tokens, tiles * keep}, inputs.options());
  auto indices = torch::empty({tokens, tiles * keep}, inputs.options().dtype(torch::kInt32));
  auto auxiliary_values = torch::empty({tokens, tiles * auxiliary_slots}, inputs.options());
  auto auxiliary_indices = torch::empty({tokens, tiles * auxiliary_slots}, inputs.options().dtype(torch::kInt32));
  if (tokens == 0 || latents == 0)
    return {values, indices, auxiliary_values, auxiliary_indices};

  const c10::cuda::CUDAGuard guard(inputs.device());
  const TileParams params{bias.data_ptr<float>(),
                          scales.data_ptr<float>(),
                          values.data_ptr<float>(),
                          indices.data_ptr<int>(),
                          static_cast<int>(keep),
                          auxiliary ? dead.data_ptr<bool>() : nullptr,
                          auxiliary ? auxiliary_values.data_ptr<float>() : nullptr,
                          auxiliary ? auxiliary_indices.data_ptr<int>() : nullptr,
                          static_cast<int>(auxiliary_slots)};
  const auto stream = at::cuda::getCurrentCUDAStream();
  const int major = at::cuda::getCurrentDeviceProperties()->major;
  // One pass needs the whole 64 KiB tile in one block's shared memory.
  const bool one_pass = at::cuda::getCurrentDeviceProperties()->sharedMemPerBlockOptin >=
                        sizeof(Tiles<cutlass::arch::Sm50, 2, 1>::SharedStorage);
  const auto launcher = major >= 8  ? launch_tiles<Tiles<cutlass::arch::Sm80, 3, 1>>
                        : one_pass ? launch_tiles<Tiles<cutlass::arch::Sm50, 2, 1>>
                                   : launch_tiles<Tiles<cutlass::arch::Sm50, 2, 2>>;
  launcher(inputs.data_ptr<float>(), weights.data_ptr<float>(), params, static_cast<int>(tokens),
           static_cast<int>(inputs.size(1)), static_cast<int>(latents), stream);
  return {values, indices, auxiliary_values, auxiliary_indices};
}
