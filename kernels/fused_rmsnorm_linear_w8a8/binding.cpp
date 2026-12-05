#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cmath>
#include <limits>

#include "launch.h"

namespace {

void check_tensor(const at::Tensor& value, const at::Tensor& input, const char* name) {
  TORCH_CHECK(value.device() == input.device() && value.is_contiguous(),
              name, " must be contiguous on the input device");
}

void check_decode_shape(const at::Tensor& input) {
  TORCH_CHECK(input.is_cuda() && input.is_contiguous(), "input must be contiguous CUDA");
  TORCH_CHECK(input.dim() == 2 || (input.dim() == 3 && input.size(1) == 1),
              "input must have shape [Batch, HiddenDim] or [Batch, 1, HiddenDim]");
  TORCH_CHECK(input.size(0) >= 1 && input.size(0) <= 8, "batch must be in [1, 8]");
  const int64_t k = input.size(-1);
  TORCH_CHECK(k > 0 && k <= std::numeric_limits<int32_t>::max() / (128 * 128),
              "hidden dimension exceeds the safe INT32 accumulation range");
}

void check_activation_scale(const at::Tensor& scale, const at::Tensor& input) {
  check_tensor(scale, input, "activation_scale");
  TORCH_CHECK(scale.scalar_type() == at::kFloat &&
              (scale.numel() == 1 || scale.numel() == input.size(0)),
              "activation_scale must be FP32 with one value or Batch values");
}

bool is_float_activation(at::ScalarType dtype) {
  return dtype == at::kHalf || dtype == at::kBFloat16;
}

std::tuple<at::Tensor, at::Tensor> quantize_w8a8(
    const at::Tensor& input, const c10::optional<at::Tensor>& activation_scale) {
  check_decode_shape(input);
  TORCH_CHECK(is_float_activation(input.scalar_type()), "input must be FP16 or BF16");
  if (activation_scale) check_activation_scale(*activation_scale, input);
  const c10::cuda::CUDAGuard guard(input.device());
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "requires SM80 or newer");
  auto codes = at::empty(input.sizes(), input.options().dtype(at::kChar));
  auto scales = activation_scale ? *activation_scale
      : at::empty({input.size(0)}, input.options().dtype(at::kFloat));
  launch_quantize_w8a8(input, !activation_scale, codes, scales);
  return {codes, scales};
}

std::vector<at::Tensor> fused_w8a8(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& weight_scale,
    const c10::optional<at::Tensor>& activation_scale, double eps,
    const c10::optional<at::Tensor>& bias, int64_t splits,
    const c10::optional<at::Tensor>& supplied_partial,
    const c10::optional<at::Tensor>& supplied_counters, bool return_integer,
    c10::optional<at::ScalarType> output_dtype,
    const c10::optional<at::Tensor>& weight_offsets, int64_t compact_width,
    const c10::optional<at::Tensor>& residual,
    const c10::optional<at::Tensor>& weight_sums) {
  check_decode_shape(input);
  const bool prequantized = input.scalar_type() == at::kChar;
  const auto dtype = output_dtype.value_or(input.scalar_type());
  TORCH_CHECK(is_float_activation(dtype), "output must be FP16 or BF16");
  if (prequantized) {
    TORCH_CHECK(activation_scale.has_value(), "INT8 input requires its activation_scale");
  } else {
    TORCH_CHECK(is_float_activation(input.scalar_type()) && dtype == input.scalar_type(),
                "floating input must be FP16 or BF16 with matching output dtype");
  }
  if (residual) {
    TORCH_CHECK(!prequantized, "residual addition requires floating-point input");
    check_tensor(*residual, input, "residual");
    TORCH_CHECK(residual->sizes() == input.sizes() &&
                residual->scalar_type() == input.scalar_type(),
                "residual must match input shape and dtype");
  }
  const int64_t k = input.size(-1);
  TORCH_CHECK(std::isfinite(static_cast<float>(eps)) && static_cast<float>(eps) > 0,
              "eps must be finite, positive and representable in FP32");
  check_tensor(weight, input, "weight");
  const bool packed = weight.dim() == 4;
  const int64_t tiles = (k + kW8KTile - 1) / kW8KTile;
  const int64_t m = input.size(0);
  if (weight_offsets) {
    TORCH_CHECK(!prequantized && compact_width > 0 &&
                compact_width <= (std::numeric_limits<int>::max() - kW8OutputTile) / m,
                "compact weights require floating input and a valid output width");
    check_tensor(*weight_offsets, input, "weight_offsets");
    const std::vector<int64_t> panel_shape{
        tiles, kW8KTile / kW8Mma, (compact_width + kW8Mma - 1) / kW8Mma};
    TORCH_CHECK(weight.scalar_type() == at::kChar && weight.dim() == 1 &&
                weight.numel() % 128 == 0 &&
                weight.numel() >= weight_offsets->numel() * 128 &&
                weight.numel() <= std::numeric_limits<int>::max() &&
                weight_offsets->scalar_type() == at::kInt &&
                weight_offsets->sizes().vec() == panel_shape,
                "invalid compact weight layout");
  } else {
    TORCH_CHECK(weight.scalar_type() == at::kChar &&
                (packed ? weight.size(0) == tiles && weight.size(1) == kW8KTile / kW8Mma &&
                          weight.size(2) > 0 && weight.size(3) == kW8Mma
                        : weight.dim() == 2 && weight.size(1) == k && weight.size(0) > 0) &&
                weight.numel() <= std::numeric_limits<int>::max(),
                "weight must be INT8 [OutDim, HiddenDim] or packed [KTiles, 4, OutDim, 16]");
  }
  if (packed || weight_offsets) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(weight.const_data_ptr()) % 16 == 0,
                "packed weight must be 16-byte aligned");
  }
  const int64_t n = weight_offsets ? compact_width : weight.size(packed ? 2 : 0);
  TORCH_CHECK(n <= (std::numeric_limits<int>::max() - kW8OutputTile) / m,
              "output dimensions exceed the supported indexing range");
  if (weight_sums) {
    TORCH_CHECK(packed && !prequantized && !weight_offsets && !activation_scale,
                "LayerNorm W8A8 requires packed weights and online activation quantization");
    TORCH_CHECK(splits == 1 || (supplied_partial && supplied_counters),
                "LayerNorm split-K requires preallocated workspace");
    check_tensor(*weight_sums, input, "LayerNorm weight sums");
    TORCH_CHECK(weight_sums->scalar_type() == at::kInt && weight_sums->numel() == n,
                "expected one INT32 sum of weight codes per output");
  }
  check_tensor(weight_scale, input, "weight_scale");
  TORCH_CHECK(weight_scale.scalar_type() == at::kFloat &&
              (weight_scale.numel() == 1 || weight_scale.numel() == n),
              "weight_scale must be FP32 with one value or OutDim values");
  if (activation_scale) check_activation_scale(*activation_scale, input);
  if (bias) {
    check_tensor(*bias, input, "bias");
    TORCH_CHECK(bias->scalar_type() == at::kFloat && bias->numel() == n,
                "bias must have OutDim FP32 values");
  }
  TORCH_CHECK(splits >= 1 && splits <= 32 && splits <= (k + kW8KTile - 1) / kW8KTile,
              "split_k must be in [1, min(32, ceil(HiddenDim / 64))]");
  TORCH_CHECK(supplied_partial.has_value() == supplied_counters.has_value() &&
              (!supplied_partial || splits > 1),
              "supply both workspace tensors for split_k > 1");
  const c10::cuda::CUDAGuard guard(input.device());
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->major >= 8, "requires SM80 or newer");
  const auto options = input.options().dtype(at::kInt);
  at::Tensor partial, counters;
  if (splits > 1) {
    const int64_t stripes = (n + kW8OutputTile - 1) / kW8OutputTile;
    const int64_t partial_width = kW8OutputTile + (weight_sums ? 2 : 1);
    TORCH_CHECK(stripes * splits * m * partial_width <= std::numeric_limits<int>::max(),
                "workspace exceeds kernel indexing range");
    const std::vector<int64_t> shape{stripes, splits, m, partial_width};
    if (supplied_partial) {
      partial = *supplied_partial;
      counters = *supplied_counters;
      check_tensor(partial, input, "workspace partial");
      check_tensor(counters, input, "workspace counters");
      TORCH_CHECK(partial.scalar_type() == at::kInt && partial.sizes().vec() == shape &&
                  counters.scalar_type() == at::kInt && counters.dim() == 1 &&
                  counters.numel() == stripes && !partial.is_alias_of(counters),
                  "workspace buffer layout mismatch");
    } else {
      partial = at::empty(shape, options);
      counters = at::zeros({stripes}, options);
    }
  }
  auto output_shape = input.sizes().vec();
  output_shape.back() = n;
  auto output = at::empty(output_shape, input.options().dtype(dtype));
  auto projection = return_integer ? at::empty({m, n}, options) : at::Tensor();
  auto squares = return_integer ? at::empty({m}, options) : at::Tensor();
  auto sums = return_integer && weight_sums ? at::empty({m}, options) : at::Tensor();
  auto residual_out = residual ? at::empty_like(input) : at::Tensor();
  launch_fused_w8a8(input, weight, weight_scale, activation_scale.value_or(at::Tensor()),
                   bias.value_or(at::Tensor()), eps, splits, partial, counters,
                   output, projection, squares, weight_offsets.value_or(at::Tensor()),
                   residual.value_or(at::Tensor()), residual_out,
                   weight_sums.value_or(at::Tensor()), &sums);
  std::vector<at::Tensor> result{output};
  if (residual) result.push_back(residual_out);
  if (return_integer) {
    result.push_back(projection);
    result.push_back(squares);
    if (weight_sums) result.push_back(sums);
  }
  return result;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  namespace py = pybind11;
  module.def("fused_w8a8", &fused_w8a8, py::arg("input"), py::arg("weight"),
             py::arg("weight_scale"), py::arg("activation_scale"), py::arg("eps"),
             py::arg("bias"), py::arg("splits"), py::arg("partial"),
             py::arg("counters"), py::arg("return_integer"), py::arg("output_dtype"),
             py::arg("weight_offsets"), py::arg("compact_width"), py::arg("residual"),
             py::arg("weight_sums") = py::none());
  module.def("quantize_w8a8", &quantize_w8a8);
  module.attr("output_tile") = kW8OutputTile;
}
