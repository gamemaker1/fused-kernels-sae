// sparse_decode computes output[t, c] = sum over j of values[t, j] * weights[indices[t, j], c].
//
// indices  (tokens, selected)  int32 or int64
// values   (tokens, selected)  float32
// weights  (latents, width)    float32
// output   (tokens, width)     float32
//
// The tokens select their rows almost at random, and the weight matrix is larger than the L2 cache.
// So the grid covers one slice of SLICE columns at a time, and only latents x SLICE weights are in use
// at once. SLICE is the widest of 32, 64 and 128 for which that part fits in half of the L2 cache.
// The threads of one token read neighbouring columns of one weight row, so the loads are coalesced.
// Each element adds its terms in the order of j, so the result is deterministic.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

constexpr int THREADS = 128;
constexpr int MIN_SLICE = 32;

template <typename index_t, int VEC, int SLICE>
__global__ void sparse_decode_kernel(const index_t *__restrict__ indices,
                                     const float *__restrict__ values,
                                     const float *__restrict__ weights,
                                     float *__restrict__ output, int64_t tokens,
                                     int selected, int width) {
  constexpr int LANES = SLICE / VEC;
  constexpr int TOKENS = THREADS / LANES;
  const int64_t token = static_cast<int64_t>(blockIdx.x) * TOKENS + threadIdx.x / LANES;
  const int column = blockIdx.y * SLICE + (threadIdx.x % LANES) * VEC;
  // The width is a multiple of VEC, so the VEC elements of a thread are all inside or all outside.
  if (token >= tokens || column >= width)
    return;

  const index_t *token_indices = indices + token * selected;
  const float *token_values = values + token * selected;
  float sum[VEC] = {};
  // With the unroll, the independent loads of several selections are in flight together.
#pragma unroll 4
  for (int j = 0; j < selected; ++j) {
    const int64_t row = token_indices[j];
    const float value = token_values[j];
    const float *weight = weights + row * width + column;
    if constexpr (VEC == 4) {
      const float4 w = *reinterpret_cast<const float4 *>(weight);
      sum[0] += value * w.x;
      sum[1] += value * w.y;
      sum[2] += value * w.z;
      sum[3] += value * w.w;
    } else {
      sum[0] += value * weight[0];
    }
  }

  float *out = output + token * width + column;
  if constexpr (VEC == 4)
    *reinterpret_cast<float4 *>(out) = make_float4(sum[0], sum[1], sum[2], sum[3]);
  else
    out[0] = sum[0];
}

static int slice_width(int64_t latents, int device) {
  const int64_t budget = at::cuda::getDeviceProperties(device)->l2CacheSize / 2;
  for (int slice : {128, 64})
    if (latents * slice * static_cast<int64_t>(sizeof(float)) <= budget)
      return slice;
  return MIN_SLICE;
}

static bool aligned(const void *pointer) {
  return reinterpret_cast<uintptr_t>(pointer) % sizeof(float4) == 0;
}

template <typename index_t, int VEC, int SLICE>
static void launch(const torch::Tensor &indices, const torch::Tensor &values,
                   const torch::Tensor &weights, torch::Tensor &output,
                   cudaStream_t stream) {
  constexpr int TOKENS = THREADS / (SLICE / VEC);
  const int64_t tokens = indices.size(0);
  const int64_t width = weights.size(1);
  // The blocks of one slice have neighbouring numbers, so they run together.
  const dim3 grid((tokens + TOKENS - 1) / TOKENS, (width + SLICE - 1) / SLICE);
  sparse_decode_kernel<index_t, VEC, SLICE><<<grid, THREADS, 0, stream>>>(
      indices.data_ptr<index_t>(), values.data_ptr<float>(),
      weights.data_ptr<float>(), output.data_ptr<float>(), tokens,
      static_cast<int>(indices.size(1)), static_cast<int>(width));
}

template <typename index_t, int VEC>
static void launch(int slice, const torch::Tensor &indices,
                   const torch::Tensor &values, const torch::Tensor &weights,
                   torch::Tensor &output, cudaStream_t stream) {
  if (slice == 128)
    launch<index_t, VEC, 128>(indices, values, weights, output, stream);
  else if (slice == 64)
    launch<index_t, VEC, 64>(indices, values, weights, output, stream);
  else
    launch<index_t, VEC, 32>(indices, values, weights, output, stream);
}

torch::Tensor sparse_decode(torch::Tensor indices, torch::Tensor values,
                            torch::Tensor weights) {
  TORCH_CHECK(indices.is_cuda() && values.is_cuda() && weights.is_cuda(),
              "sparse_decode: all inputs must be CUDA tensors");
  TORCH_CHECK(indices.device() == values.device() &&
                  indices.device() == weights.device(),
              "sparse_decode: inputs are on different devices");
  TORCH_CHECK(indices.dim() == 2 && values.dim() == 2 && weights.dim() == 2,
              "sparse_decode: indices, values and weights must be 2-D");
  TORCH_CHECK(indices.sizes() == values.sizes(),
              "sparse_decode: indices and values must have the same shape, got ",
              indices.sizes(), " and ", values.sizes());
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 ||
                  indices.scalar_type() == torch::kInt64,
              "sparse_decode: indices must be int32 or int64, got ",
              indices.scalar_type());
  TORCH_CHECK(values.scalar_type() == torch::kFloat32 &&
                  weights.scalar_type() == torch::kFloat32,
              "sparse_decode: values and weights must be float32");
  TORCH_CHECK(indices.is_contiguous() && values.is_contiguous() &&
                  weights.is_contiguous(),
              "sparse_decode: inputs must be contiguous");

  const int64_t tokens = indices.size(0);
  const int64_t selected = indices.size(1);
  const int64_t width = weights.size(1);
  TORCH_CHECK(selected <= INT_MAX && width <= int64_t{65535} * MIN_SLICE,
              "sparse_decode: too many selected latents or too wide");

  auto output = torch::empty({tokens, width}, values.options());
  if (tokens == 0 || width == 0)
    return output;

  const c10::cuda::CUDAGuard guard(weights.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int slice = slice_width(weights.size(0), weights.get_device());
  // float4 loads need every row, and so the width, to start at a multiple of 16 bytes.
  const bool vectorized = width % 4 == 0 && aligned(weights.data_ptr()) &&
                          aligned(output.data_ptr());

  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "sparse_decode", [&] {
    if (vectorized)
      launch<index_t, 4>(slice, indices, values, weights, output, stream);
    else
      launch<index_t, 1>(slice, indices, values, weights, output, stream);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}
