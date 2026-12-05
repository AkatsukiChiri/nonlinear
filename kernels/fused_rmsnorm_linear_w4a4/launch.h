#pragma once

#include <ATen/ATen.h>

constexpr int kW4A4OutputTile = 112;
constexpr int kW4A4InputTile = 64;

void launch_w4a4(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& scale,
    const at::Tensor& residual, float eps, int splits, const at::Tensor& partial,
    const at::Tensor& counters, at::Tensor& out, at::Tensor& summed,
    at::Tensor& dots, at::Tensor& squares, const at::Tensor& weight_sums = {},
    const at::Tensor& bias = {}, at::Tensor* sums = nullptr);
