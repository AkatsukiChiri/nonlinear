#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <limits>
#include "launch.h"

namespace {

void check_tensor(const at::Tensor& tensor, const at::Tensor& x, const char* name) {
  TORCH_CHECK(tensor.device() == x.device() && tensor.is_contiguous(),
              name, " must be contiguous on the input device");
}

std::vector<at::Tensor> forward(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& scale,
    const c10::optional<at::Tensor>& residual, double epsilon, int64_t splits,
    const c10::optional<at::Tensor>& supplied_partial,
    const c10::optional<at::Tensor>& supplied_counters, bool debug,
    const c10::optional<at::Tensor>& weight_sums,
    const c10::optional<at::Tensor>& bias) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() &&
              (x.dim() == 2 || (x.dim() == 3 && x.size(1) == 1)),
              "x must be contiguous CUDA [Batch, HiddenDim] or [Batch, 1, HiddenDim]");
  TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
              "x must be FP16 or BF16");
  const int64_t batch = x.size(0);
  const int64_t hidden = x.size(-1);
  TORCH_CHECK(batch > 0 && batch <= 8 && hidden > 0 &&
              hidden <= std::numeric_limits<int>::max() / 64,
              "unsupported batch or hidden dimension");
  const int64_t tiles = (hidden + kW4A4InputTile - 1) / kW4A4InputTile;
  check_tensor(weight, x, "weight");
  TORCH_CHECK(weight.scalar_type() == at::kInt && weight.dim() == 4 &&
              weight.size(0) == tiles && weight.size(1) > 0 &&
              weight.size(2) == 4 && weight.size(3) == 2 &&
              weight.numel() <= std::numeric_limits<int>::max() / 4 &&
              reinterpret_cast<uintptr_t>(weight.const_data_ptr()) % 16 == 0,
              "weight must be aligned packed INT4 from pack_weight");
  const int64_t width = weight.size(1);
  check_tensor(scale, x, "weight scale");
  TORCH_CHECK(scale.scalar_type() == at::kFloat &&
              (scale.numel() == 1 || scale.numel() == width),
              "expected a scalar or one FP32 weight scale per output");
  if (weight_sums) {
    check_tensor(*weight_sums, x, "LayerNorm weight sums");
    TORCH_CHECK(weight_sums->scalar_type() == at::kInt && weight_sums->numel() == width,
                "expected one INT32 sum of weight codes per output");
  }
  if (bias) {
    check_tensor(*bias, x, "LayerNorm bias");
    TORCH_CHECK(weight_sums && bias->scalar_type() == at::kFloat && bias->numel() == width,
                "expected one FP32 affine offset per output for LayerNorm");
  }
  if (residual) {
    check_tensor(*residual, x, "residual");
    TORCH_CHECK(residual->sizes() == x.sizes() && residual->scalar_type() == x.scalar_type(),
                "residual must match x shape and dtype");
  }
  const float eps = static_cast<float>(epsilon);
  TORCH_CHECK(std::isfinite(eps) && eps > 0, "epsilon must be positive and finite in FP32");
  TORCH_CHECK(splits >= 1 && splits <= std::min<int64_t>(tiles, 32), "invalid split-K");
  TORCH_CHECK(supplied_partial.has_value() == (splits > 1) &&
              supplied_counters.has_value() == (splits > 1),
              "split-K > 1 requires a preallocated workspace and split-K=1 uses none");

  const c10::cuda::CUDAGuard guard(x.device());
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "requires SM80 or later");
  const auto options = x.options().dtype(at::kInt);
  const int64_t stripes = (width + kW4A4OutputTile - 1) / kW4A4OutputTile;
  const int64_t partial_width = kW4A4OutputTile + (weight_sums ? 2 : 1);
  const std::vector<int64_t> scratch_shape{stripes, splits, batch, partial_width};
  TORCH_CHECK(stripes * splits * batch * partial_width <= std::numeric_limits<int>::max(),
              "workspace exceeds kernel indexing range");
  at::Tensor partial, counters;
  if (supplied_partial) {
    partial = *supplied_partial;
    counters = *supplied_counters;
    check_tensor(partial, x, "workspace partials");
    check_tensor(counters, x, "workspace counters");
    TORCH_CHECK(partial.scalar_type() == at::kInt && partial.sizes().vec() == scratch_shape &&
                counters.scalar_type() == at::kInt && counters.dim() == 1 &&
                counters.size(0) == stripes && !partial.is_alias_of(counters),
                "workspace layout mismatch");
  }

  auto shape = x.sizes().vec();
  shape.back() = width;
  auto out = at::empty(shape, x.options());
  auto summed = residual ? at::empty_like(x) : at::Tensor();
  auto dots = debug ? at::empty({batch, width}, options) : at::Tensor();
  auto squares = debug ? at::empty({batch}, options) : at::Tensor();
  auto sums = debug && weight_sums ? at::empty({batch}, options) : at::Tensor();
  launch_w4a4(x, weight, scale, residual.value_or(at::Tensor()), eps, splits,
              partial, counters, out, summed, dots, squares,
              weight_sums.value_or(at::Tensor()), bias.value_or(at::Tensor()), &sums);
  std::vector<at::Tensor> result{out};
  if (residual) result.push_back(summed);
  if (debug) {
    result.push_back(dots);
    result.push_back(squares);
    if (weight_sums) result.push_back(sums);
  }
  return result;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  namespace py = pybind11;
  m.def("forward", &forward, py::arg("x"), py::arg("weight"), py::arg("scale"),
        py::arg("residual"), py::arg("epsilon"), py::arg("splits"), py::arg("partial"),
        py::arg("counters"), py::arg("debug"), py::arg("weight_sums") = py::none(),
        py::arg("bias") = py::none());
  m.attr("output_tile") = kW4A4OutputTile;
}
