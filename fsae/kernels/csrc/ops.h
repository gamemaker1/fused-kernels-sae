// The operators and their schemas.

#pragma once

#include <torch/library.h>
#include <torch/torch.h>

#include <vector>

torch::Tensor sparse_decode(torch::Tensor indices, torch::Tensor values, torch::Tensor weights);
std::vector<torch::Tensor> encode_tiles(torch::Tensor inputs, torch::Tensor weights, torch::Tensor bias,
                                        torch::Tensor scales, int64_t keep, torch::Tensor dead,
                                        int64_t auxiliary_keep);
std::vector<torch::Tensor> sort_by_latent(torch::Tensor indices, int64_t rows);
std::vector<torch::Tensor> decode_backward(torch::Tensor indices, torch::Tensor values,
                                           torch::Tensor gradient, torch::Tensor weights,
                                           torch::Tensor positions, torch::Tensor starts);
std::vector<torch::Tensor> encode_backward(torch::Tensor indices, torch::Tensor gradient,
                                           torch::Tensor inputs, int64_t rows,
                                           torch::Tensor positions, torch::Tensor starts);

#define FUSED_SAE_OPERATORS(ops)                                                                     \
  ops.def("sparse_decode(Tensor indices, Tensor values, Tensor weights) -> Tensor");                \
  ops.impl("sparse_decode", torch::kCUDA, &sparse_decode);                                          \
  ops.def("encode_tiles(Tensor inputs, Tensor weights, Tensor bias, Tensor scales, int keep, "      \
          "Tensor dead, int auxiliary_keep) -> Tensor[]");                                          \
  ops.impl("encode_tiles", torch::kCUDA, &encode_tiles);                                            \
  ops.def("sort_by_latent(Tensor indices, int rows) -> Tensor[]");                                  \
  ops.impl("sort_by_latent", torch::kCUDA, &sort_by_latent);                                        \
  ops.def("decode_backward(Tensor indices, Tensor values, Tensor gradient, Tensor weights, "        \
          "Tensor positions, Tensor starts) -> Tensor[]");                                          \
  ops.impl("decode_backward", torch::kCUDA, &decode_backward);                                      \
  ops.def("encode_backward(Tensor indices, Tensor gradient, Tensor inputs, int rows, "              \
          "Tensor positions, Tensor starts) -> Tensor[]");                                          \
  ops.impl("encode_backward", torch::kCUDA, &encode_backward);
