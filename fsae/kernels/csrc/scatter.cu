// sort_by_latent orders the selections by latent, and encode_backward computes the encoder gradients
// from that order.
//
//   weights_gradient[r, c] = sum over every (t, j) with indices[t, j] = r of gradient[t, j] * inputs[t, c]
//   bias_gradient[r]       = sum over every (t, j) with indices[t, j] = r of gradient[t, j]
//
// indices, gradient  (tokens, selected)  int32 or int64, float32
// inputs             (tokens, width)     float32
//
// sort_by_latent radix-sorts the flat positions t * selected + j by latent and finds where the run of
// each latent starts. The decoder and the encoder backward share this order. In encode_backward, one
// block row computes each output row with no atomics, so the result is deterministic.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/device/device_radix_sort.cuh>
#include <torch/extension.h>

// A block has one thread per column. It copies TILE selections into shared memory per pass.
constexpr int THREADS = 128;
constexpr int TILE = 128;

static_assert(TILE <= THREADS,
              "each thread copies at most one selection, so TILE must not exceed THREADS");

// Row numbers are non-negative, so their bits read as unsigned are the same number.
template <typename index_t>
__global__ void selection_keys_kernel(const index_t *__restrict__ indices,
                                      uint32_t *__restrict__ keys,
                                      int *__restrict__ positions, int pairs) {
  const int position = blockIdx.x * blockDim.x + threadIdx.x;
  if (position >= pairs)
    return;
  keys[position] = static_cast<uint32_t>(indices[position]);
  positions[position] = position;
}

// Sets starts[r] to the number of selections with a latent below r, for r from 0 to rows.
__global__ void row_starts_kernel(const uint32_t *__restrict__ sorted_keys,
                                  int *__restrict__ starts, int pairs, int rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row > rows)
    return;
  int low = 0, high = pairs;
  while (low < high) {
    const int middle = low + (high - low) / 2;
    if (sorted_keys[middle] < static_cast<uint32_t>(row))
      low = middle + 1;
    else
      high = middle;
  }
  starts[row] = low;
}

// The first block of each row also writes the sum of the values of the row to sums[row].
__global__ void scatter_add_kernel(const int *__restrict__ sorted_positions,
                                   const int *__restrict__ starts,
                                   const float *__restrict__ values,
                                   const float *__restrict__ inputs,
                                   float *__restrict__ output,
                                   float *__restrict__ sums, int selected,
                                   int width) {
  const int64_t row = blockIdx.x;
  // A thread past the width must not return early, because it takes part in __syncthreads().
  const int column = blockIdx.y * blockDim.x + threadIdx.x;
  const int begin = starts[row];
  const int end = starts[row + 1];

  __shared__ int tile_tokens[TILE];
  __shared__ float tile_values[TILE];

  float sum = 0.0f;
  float value_sum = 0.0f;
  for (int start = begin; start < end; start += TILE) {
    if (start + threadIdx.x < end && threadIdx.x < TILE) {
      const int position = sorted_positions[start + threadIdx.x];
      tile_tokens[threadIdx.x] = position / selected;
      tile_values[threadIdx.x] = values[position];
    }
    __syncthreads();
    const int count = min(TILE, end - start);
    if (column < width) {
      // With the unroll, the independent loads of several selections are in flight together.
#pragma unroll 8
      for (int j = 0; j < count; ++j) {
        const int64_t token = tile_tokens[j];
        sum += tile_values[j] * inputs[token * width + column];
      }
    }
    if (blockIdx.y == 0 && threadIdx.x == 0) {
      for (int j = 0; j < count; ++j)
        value_sum += tile_values[j];
    }
    __syncthreads();
  }
  if (column < width)
    output[row * width + column] = sum;
  if (blockIdx.y == 0 && threadIdx.x == 0)
    sums[row] = value_sum;
}

static void check_selections(const char *name, const torch::Tensor &indices, const torch::Tensor &values,
                       const torch::Tensor &inputs, int64_t rows) {
  TORCH_CHECK(indices.is_cuda() && values.is_cuda() && inputs.is_cuda(),
              name, ": all inputs must be CUDA tensors");
  TORCH_CHECK(indices.device() == values.device() && indices.device() == inputs.device(),
              name, ": inputs are on different devices");
  TORCH_CHECK(indices.dim() == 2 && values.dim() == 2 && inputs.dim() == 2,
              name, ": indices, values and inputs must be 2-D");
  TORCH_CHECK(indices.sizes() == values.sizes(),
              name, ": indices and values must have the same shape, got ", indices.sizes(),
              " and ", values.sizes());
  TORCH_CHECK(inputs.size(0) == indices.size(0),
              name, ": inputs must have one row per token, got ", inputs.size(0), " rows for ",
              indices.size(0), " tokens");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 || indices.scalar_type() == torch::kInt64,
              name, ": indices must be int32 or int64, got ", indices.scalar_type());
  TORCH_CHECK(values.scalar_type() == torch::kFloat32 && inputs.scalar_type() == torch::kFloat32,
              name, ": values and inputs must be float32");
  TORCH_CHECK(indices.is_contiguous() && values.is_contiguous() && inputs.is_contiguous(),
              name, ": inputs must be contiguous");
  TORCH_CHECK(rows >= 0, name, ": rows must not be negative, got ", rows);
  // Positions, row starts and row numbers are 32-bit.
  TORCH_CHECK(indices.numel() < INT_MAX && rows < INT_MAX && inputs.size(1) <= 65535 * THREADS,
              name, ": too many selections, rows or columns");
}

std::vector<torch::Tensor> sort_by_latent(torch::Tensor indices, int64_t rows) {
  TORCH_CHECK(indices.is_cuda() && indices.dim() == 2 && indices.is_contiguous(),
              "sort_by_latent: indices must be a contiguous 2-D CUDA tensor");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 || indices.scalar_type() == torch::kInt64,
              "sort_by_latent: indices must be int32 or int64, got ", indices.scalar_type());
  TORCH_CHECK(indices.numel() < INT_MAX && rows >= 0 && rows < INT_MAX,
              "sort_by_latent: too many selections or rows");
  const int64_t pairs = indices.numel();
  const auto int_options = indices.options().dtype(torch::kInt32);
  if (pairs == 0)
    return {torch::empty({0}, int_options), torch::zeros({rows + 1}, int_options)};

  const c10::cuda::CUDAGuard guard(indices.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const int pair_blocks = static_cast<int>((pairs + THREADS - 1) / THREADS);

  auto keys = torch::empty({pairs}, int_options);
  auto positions = torch::empty({pairs}, int_options);
  AT_DISPATCH_INDEX_TYPES(indices.scalar_type(), "sort_by_latent", [&] {
    selection_keys_kernel<index_t><<<pair_blocks, THREADS, 0, stream>>>(
        indices.data_ptr<index_t>(), reinterpret_cast<uint32_t *>(keys.data_ptr<int>()),
        positions.data_ptr<int>(), static_cast<int>(pairs));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  // Row numbers below `rows` fit in end_bit bits, so the sort looks at no other bits.
  int end_bit = 1;
  while (end_bit < 32 && (int64_t{1} << end_bit) < rows)
    ++end_bit;
  auto sorted_keys = torch::empty_like(keys);
  auto sorted_positions = torch::empty_like(positions);
  const auto *keys_in = reinterpret_cast<const uint32_t *>(keys.data_ptr<int>());
  auto *keys_out = reinterpret_cast<uint32_t *>(sorted_keys.data_ptr<int>());
  // The first call only returns the size of the scratch memory.
  size_t scratch_bytes = 0;
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      nullptr, scratch_bytes, keys_in, keys_out, positions.data_ptr<int>(),
      sorted_positions.data_ptr<int>(), static_cast<int>(pairs), 0, end_bit, stream));
  auto scratch = torch::empty({static_cast<int64_t>(scratch_bytes)},
                              indices.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      scratch.data_ptr(), scratch_bytes, keys_in, keys_out, positions.data_ptr<int>(),
      sorted_positions.data_ptr<int>(), static_cast<int>(pairs), 0, end_bit, stream));

  auto starts = torch::empty({rows + 1}, int_options);
  row_starts_kernel<<<(rows + 1 + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
      keys_out, starts.data_ptr<int>(), static_cast<int>(pairs), static_cast<int>(rows));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {sorted_positions, starts};
}

std::vector<torch::Tensor> encode_backward(torch::Tensor indices, torch::Tensor gradient,
                                           torch::Tensor inputs, int64_t rows,
                                           torch::Tensor positions, torch::Tensor starts) {
  check_selections("encode_backward", indices, gradient, inputs, rows);
  const int64_t width = inputs.size(1);
  auto bias_gradient = torch::zeros({rows}, inputs.options());
  if (indices.numel() == 0 || rows == 0 || width == 0)
    return {torch::zeros({rows, width}, inputs.options()), bias_gradient};
  const c10::cuda::CUDAGuard guard(inputs.device());
  TORCH_CHECK(positions.numel() == indices.numel() && starts.numel() == rows + 1,
              "encode_backward: positions and starts must come from sort_by_latent");
  auto weights_gradient = torch::empty({rows, width}, inputs.options());
  const dim3 grid(rows, (width + THREADS - 1) / THREADS);
  scatter_add_kernel<<<grid, THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
      positions.data_ptr<int>(), starts.data_ptr<int>(), gradient.data_ptr<float>(),
      inputs.data_ptr<float>(), weights_gradient.data_ptr<float>(), bias_gradient.data_ptr<float>(),
      static_cast<int>(gradient.size(1)), static_cast<int>(width));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {weights_gradient, bias_gradient};
}
