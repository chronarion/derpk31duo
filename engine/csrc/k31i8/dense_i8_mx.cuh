#pragma once

#include <ATen/Tensor.h>

// derpk31duo (round 7): dense_i8_rows for 1..8 rows that also writes MegaMoE's MXFP8 input rows (vLLM prep's x half),
// see dense_i8_mx.cu
void dense_i8_rows_mx(const at::Tensor& x, const at::Tensor& w8, const at::Tensor& scale, at::Tensor& y, at::Tensor& xq,
                      at::Tensor& xsf, int64_t spw);
// tests only: the epilogue's quantization alone on BF16 rows
void dense_i8_mx_quant(const at::Tensor& y, at::Tensor& xq, at::Tensor& xsf);
