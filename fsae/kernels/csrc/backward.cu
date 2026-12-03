// decode_backward computes both gradients of sparse_decode in one launch.
//
//   values_gradient[t, j] = gradient[t] . weights[indices[t, j]]
//   weights_gradient[r]   = sum over every (t, j) with indices[t, j] = r of values[t, j] * gradient[t]
//
// indices, values   (tokens, selected)  int32 or int64, float32
// gradient          (tokens, width)     float32, the gradient of the decoder output
// weights           (rows, width)       float32, sae_lens's W_dec
//
// Block r walks the selections of latent r, in the order of sort_by_latent. Its threads hold weight row
// r in registers, so the kernel reads each weight row once. The kernel writes each weight gradient
// row and each value gradient once, with no atomics, so the result is deterministic.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
// The threads sum the dot products of TILE selections across warps at once.
constexpr int TILE = 32;
constexpr unsigned FULL_MASK = 0xffffffff;

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    value += __shfl_down_sync(FULL_MASK, value, offset);
  return value;
}

template <int COLUMNS>
__global__ void __launch_bounds__(THREADS)
    decode_backward_sorted_kernel(const int *__restrict__ positions, const int *__restrict__ starts,
                                  const float *__restrict__ values, const float *__restrict__ gradient,
                                  const float *__restrict__ weights,
                                  float *__restrict__ values_gradient,
                                  float *__restrict__ weights_gradient, int selected, int width) {
  const int64_t row = blockIdx.x;
  const int begin = starts[row];
  const int end = starts[row + 1];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;

  float weight[COLUMNS];
  float sum[COLUMNS];
#pragma unroll
  for (int i = 0; i < COLUMNS; ++i) {
    const int column = threadIdx.x + i * THREADS;
    weight[i] = column < width ? weights[row * width + column] : 0.0f;
    sum[i] = 0.0f;
  }

  __shared__ int tile_positions[TILE];
  __shared__ int tile_tokens[TILE];
  __shared__ float tile_values[TILE];
  __shared__ float partials[TILE][WARPS];

  for (int start = begin; start < end; start += TILE) {
    if (threadIdx.x < TILE && start + threadIdx.x < end) {
      const int position = positions[start + threadIdx.x];
      tile_positions[threadIdx.x] = position;
      tile_tokens[threadIdx.x] = position / selected;
      tile_values[threadIdx.x] = values[position];
    }
    __syncthreads();
    const int count = min(TILE, end - start);
    for (int j = 0; j < count; ++j) {
      const int64_t token = tile_tokens[j];
      const float value = tile_values[j];
      float dot = 0.0f;
#pragma unroll
      for (int i = 0; i < COLUMNS; ++i) {
        const int column = threadIdx.x + i * THREADS;
        if (column < width) {
          const float entry = gradient[token * width + column];
          sum[i] += value * entry;
          dot += entry * weight[i];
        }
      }
      dot = warp_sum(dot);
      if (lane == 0)
        partials[j][warp] = dot;
    }
    __syncthreads();
    if (threadIdx.x < count) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w)
        total += partials[threadIdx.x][w];
      values_gradient[tile_positions[threadIdx.x]] = total;
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < COLUMNS; ++i) {
    const int column = threadIdx.x + i * THREADS;
    if (column < width)
      weights_gradient[row * width + column] = sum[i];
  }
}

// Calls launch with the number of columns per thread as a compile-time constant.
template <typename Launch>
void dispatch_columns(int columns, Launch launch) {
  switch (columns) {
  case 1: launch(std::integral_constant<int, 1>()); break;
  case 2: launch(std::integral_constant<int, 2>()); break;
  case 3: launch(std::integral_constant<int, 3>()); break;
  case 4: launch(std::integral_constant<int, 4>()); break;
  case 5: case 6: launch(std::integral_constant<int, 6>()); break;
  case 7: case 8: launch(std::integral_constant<int, 8>()); break;
  default: launch(std::integral_constant<int, 16>()); break;
  }
}

}  // namespace

std::vector<torch::Tensor> decode_backward(torch::Tensor indices, torch::Tensor values,
                                           torch::Tensor gradient, torch::Tensor weights,
                                           torch::Tensor positions, torch::Tensor starts) {
  TORCH_CHECK(indices.is_cuda() && values.is_cuda() && gradient.is_cuda() && weights.is_cuda(),
              "decode_backward: all inputs must be CUDA tensors");
  TORCH_CHECK(indices.device() == values.device() && indices.device() == gradient.device() &&
                  indices.device() == weights.device(),
              "decode_backward: inputs are on different devices");
  TORCH_CHECK(indices.dim() == 2 && values.dim() == 2 && gradient.dim() == 2 && weights.dim() == 2,
              "decode_backward: indices, values, gradient and weights must be 2-D");
  TORCH_CHECK(indices.sizes() == values.sizes(),
              "decode_backward: indices and values must have the same shape");
  TORCH_CHECK(gradient.size(0) == indices.size(0) && gradient.size(1) == weights.size(1),
              "decode_backward: gradient must have one row per token and one column per weight column");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32 || indices.scalar_type() == torch::kInt64,
              "decode_backward: indices must be int32 or int64, got ", indices.scalar_type());
  TORCH_CHECK(values.scalar_type() == torch::kFloat32 && gradient.scalar_type() == torch::kFloat32 &&
                  weights.scalar_type() == torch::kFloat32,
              "decode_backward: values, gradient and weights must be float32");
  TORCH_CHECK(indices.is_contiguous() && values.is_contiguous() && gradient.is_contiguous() &&
                  weights.is_contiguous(),
              "decode_backward: inputs must be contiguous");
  const int64_t rows = weights.size(0);
  const int64_t width = weights.size(1);
  TORCH_CHECK(width <= 16 * THREADS, "decode_backward: at most ", 16 * THREADS, " columns");
  TORCH_CHECK(indices.numel() < INT_MAX && rows < INT_MAX && indices.size(0) < INT_MAX,
              "decode_backward: too many selections or rows");

  const int selected = static_cast<int>(indices.size(1));
  if (indices.numel() == 0 || rows == 0 || width == 0)
    return {torch::zeros_like(values), torch::zeros_like(weights)};

  const c10::cuda::CUDAGuard guard(indices.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto values_gradient = torch::empty_like(values);
  const int columns = static_cast<int>((width + THREADS - 1) / THREADS);

  TORCH_CHECK(positions.numel() == indices.numel() && starts.numel() == rows + 1,
              "decode_backward: positions and starts must come from sort_by_latent");
  auto weights_gradient = torch::empty_like(weights);
  dispatch_columns(columns, [&](auto constant) {
    decode_backward_sorted_kernel<decltype(constant)::value><<<rows, THREADS, 0, stream>>>(
        positions.data_ptr<int>(), starts.data_ptr<int>(), values.data_ptr<float>(),
        gradient.data_ptr<float>(), weights.data_ptr<float>(), values_gradient.data_ptr<float>(),
        weights_gradient.data_ptr<float>(), selected, static_cast<int>(width));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {values_gradient, weights_gradient};
}
