#pragma once

#include <ATen/ATen.h>

void launch_quantize_w8a8(
    const at::Tensor& input, bool dynamic, at::Tensor& codes, const at::Tensor& scales);

void launch_fused_w8a8(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& weight_scale,
    const at::Tensor& activation_scale, const at::Tensor& bias, float eps,
    int splits, const at::Tensor& partial, const at::Tensor& counters,
    at::Tensor& output, at::Tensor& projection, at::Tensor& squares,
    const at::Tensor& weight_offsets, const at::Tensor& residual, at::Tensor& residual_out,
    const at::Tensor& weight_sums = {}, at::Tensor* sums = nullptr);

constexpr int kW8OutputTile = 112;
constexpr int kW8KTile = 64;
constexpr int kW8Mma = 16;
