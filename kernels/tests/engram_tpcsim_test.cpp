// SPDX-License-Identifier: Apache-2.0
// Simulator check for the engram gate/update kernel against a scalar FP64 model.
#include <tpc_kernel_lib_interface.h>
#include <tpc_test_core_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <initializer_list>
#include <limits>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tpc_lib_api;

namespace {

uint16_t bf16_rne(double v) {
  if (v == 0.0) return std::signbit(v) ? 0x8000U : 0U;
  const float f = static_cast<float>(v);
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
double widen(uint16_t bits) { return double(std::bit_cast<float>(uint32_t(bits) << 16)); }

Tensor make_tensor(TensorDataType dtype, std::initializer_list<uint64_t> sizes) {
  Tensor t{};
  t.geometry.dataType = dtype;
  t.geometry.dims = sizes.size();
  unsigned d = 0;
  for (uint64_t s : sizes) t.geometry.minSizes[d] = t.geometry.maxSizes[d] = s, ++d;
  for (unsigned i = d; i < MAX_TENSOR_DIM; ++i) t.geometry.minSizes[i] = t.geometry.maxSizes[i] = 1;
  return t;
}

tpc_tests::TensorDesc2 make_desc(void* data, TensorDataType dtype,
                                 std::initializer_list<uint64_t> sizes) {
  tpc_tests::TensorDesc2 desc{};
  desc.baseAddrUnion.baseAddr = reinterpret_cast<uint64_t>(data);
  desc.paddingValue = 0;
  desc.pref_stride = 0x00ba0000U;
  const uint32_t elem_size_type =
      dtype == DATA_F8_143 ? 0 : ((dtype == DATA_BF16 || dtype == DATA_F16) ? 1 : 2);
  std::array<uint64_t, DEF_NUM_DIMS_IN_IRF> full{1, 1, 1, 1, 1};
  unsigned idx = 0;
  for (uint64_t s : sizes) full.at(idx++) = s;
  uint32_t last_dim = 0;
  for (unsigned d = 0; d < idx; ++d)
    if (full[d] > 1) last_dim = d;
  uint64_t stride = 1;
  for (unsigned d = 0; d < DEF_NUM_DIMS_IN_IRF; ++d) {
    desc.dimDescriptors[d].size = static_cast<uint32_t>(full[d]);
    desc.dimDescriptors[d].stride = static_cast<uint32_t>(stride);
    desc.size_stride_high[d] = static_cast<uint32_t>(((full[d] >> 32) & 0xfffULL) << 16) |
                               static_cast<uint32_t>((stride >> 32) & 0xfffULL);
    stride *= full[d];
  }
  desc.configuration = (last_dim << 16) | 0x1f00U | elem_size_type;
  return desc;
}

struct Provider {
  void* handle = nullptr;
  pfnInstantiateTpcKernel instantiate = nullptr;
  explicit Provider(const char* path) {
    handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) throw std::runtime_error(dlerror());
    instantiate = reinterpret_cast<pfnInstantiateTpcKernel>(dlsym(handle, "InstantiateTpcKernel"));
    if (!instantiate) throw std::runtime_error("missing InstantiateTpcKernel");
  }
  ~Provider() { if (handle) dlclose(handle); }
  void run(const char* guid, std::vector<Tensor> inputs, std::vector<Tensor> outputs,
           std::vector<tpc_tests::TensorDesc2>& descs, const void* node_params,
           uint32_t node_params_size) const {
    HabanaKernelParams params{};
    params.deviceId = DEVICE_ID_GAUDI2;
    params.apiVersion = 1;
    std::strcpy(params.guid.name, guid);
    params.inputTensorNr = inputs.size();
    params.outputTensorNr = outputs.size();
    params.inputTensors = inputs.data();
    params.outputTensors = outputs.data();
    params.nodeParams.nodeParams = const_cast<void*>(node_params);
    params.nodeParams.nodeParamsSize = node_params_size;
    std::vector<TensorAccessPattern> in_ap(inputs.size()), out_ap(outputs.size());
    HabanaKernelInstantiation inst{};
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    if (instantiate(&params, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER || !inst.kernel.elfSize)
      throw std::runtime_error(std::string("ELF size query failed for ") + guid);
    std::vector<uint8_t> elf(inst.kernel.elfSize);
    inst.kernel.kernelElf = elf.data();
    if (instantiate(&params, &inst) != GLUE_SUCCESS)
      throw std::runtime_error(std::string("instantiation failed for ") + guid);
    VPEStats stats{};
    const unsigned cycles =
        tpc_tests::RunSimulation(params, inst, descs, stats, tpc_tests::e_accessPatternDefaultMode);
    if (cycles == 0 || stats.instructionsExecuted == 0)
      throw std::runtime_error(std::string("simulation failed for ") + guid);
  }
};

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("expected bundle");
    Provider provider(argv[1]);
    constexpr uint64_t streams = 4;
    constexpr uint64_t tokens = 5;
    const float epsilon = 1e-20f, clamp_value = 1e-6f;
    for (const uint64_t width : {256ULL, 5120ULL}) {
    const float inv_sqrt_dim = float(std::pow(double(width), -0.5));

    std::vector<uint16_t> stream_data(tokens * streams * width), key_data(tokens * streams * width),
        value_data(tokens * width), out(tokens * streams * width, 0x7fc1U);
    std::vector<float> product(streams * width), gate(64 * streams * tokens, NAN),
        reference_gate(tokens * streams, NAN);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (size_t i = 0; i < product.size(); ++i) product[i] = dist(rng);
    for (uint64_t t = 0; t < tokens; ++t)
      for (uint64_t s = 0; s < streams; ++s)
        for (uint64_t k = 0; k < width; ++k) {
          double h, key, value;
          switch (t) {
            case 0: h = dist(rng); key = dist(rng); value = dist(rng); break;
            case 1: h = 0.0; key = (k & 1) ? -0.5 : 0.25; value = dist(rng); break;
            case 2: h = 0.0; key = 0.0; value = dist(rng); break;
            case 3: h = 1e3 * dist(rng); key = 1e3 * dist(rng); value = dist(rng); break;
            default: h = 1e-30 * dist(rng); key = 1e-30 * dist(rng); value = dist(rng); break;
          }
          stream_data[(t * streams + s) * width + k] = bf16_rne(h);
          key_data[(t * streams + s) * width + k] = bf16_rne(key);
          if (s == 0) value_data[t * width + k] = bf16_rne(value);
          else value_data[t * width + k] = value_data[t * width + k];
        }
    // kv is token-major [T, 5*width]: four key rows then the shared value row.
    std::vector<uint16_t> kv(tokens * 5 * width);
    for (uint64_t t = 0; t < tokens; ++t) {
      for (uint64_t s = 0; s < streams; ++s)
        std::copy_n(stream_data.begin() + (t * streams + s) * width, width,
                    kv.begin() + t * 5 * width + s * width);
      std::copy_n(value_data.begin() + t * width, width, kv.begin() + (t * 5 + 4) * width);
    }

    auto descriptors = std::vector<tpc_tests::TensorDesc2>{
        make_desc(stream_data.data(), DATA_BF16, {width, streams, tokens}),
        make_desc(kv.data(), DATA_BF16, {5 * width, tokens}),
        make_desc(product.data(), DATA_F32, {width, streams}),
        make_desc(gate.data(), DATA_F32, {64, streams, tokens}),
        make_desc(out.data(), DATA_BF16, {width, streams, tokens})};
    struct GateParams { float epsilon, clamp_value, inv_sqrt_dim; } params{epsilon, clamp_value, inv_sqrt_dim};
    provider.run("gk_engram_gate_bf16_v1",
                 {make_tensor(DATA_BF16, {width, streams, tokens}),
                  make_tensor(DATA_BF16, {5 * width, tokens}),
                  make_tensor(DATA_F32, {width, streams})},
                 {make_tensor(DATA_F32, {64, streams, tokens}),
                  make_tensor(DATA_BF16, {width, streams, tokens})},
                 descriptors, &params, sizeof(params));

    double worst_gate = 0, worst_out = 0;
    int differing = 0, step_errors = 0;
    for (uint64_t t = 0; t < tokens; ++t)
      for (uint64_t s = 0; s < streams; ++s) {
        double square_h = 0, square_k = 0, dot = 0;
        for (uint64_t k = 0; k < width; ++k) {
          const double h = widen(stream_data[(t * streams + s) * width + k]);
          const double key = widen(kv[t * 5 * width + s * width + k]);
          square_h += h * h;
          square_k += key * key;
          dot += h * double(product[s * width + k]) * key;
        }
        const double rstd = 1.0 / std::sqrt(square_h / width + epsilon) *
                            1.0 / std::sqrt(square_k / width + epsilon);
        dot = dot * rstd * double(inv_sqrt_dim);
        const double magnitude = std::sqrt(std::max(std::abs(dot), double(clamp_value)));
        const double gated = 1.0 / (1.0 + std::exp(-std::copysign(magnitude, dot)));
        const double actual_gate = double(gate[(t * streams + s) * 64]);
        reference_gate[t * streams + s] = gated;
        if (!std::isfinite(actual_gate)) throw std::runtime_error("gate sentinel");
        // A dot whose FP32 value is subnormal or zero has no defined sign on the
        // card (FP32 subnormals flush, P-NUM), so both clamped limits are valid.
        const double limit = std::abs(dot) >= double(std::numeric_limits<float>::min())
                                 ? std::abs(actual_gate - gated)
                                 : std::min(std::abs(actual_gate - gated),
                                            std::abs(actual_gate - (1.0 - gated)));
        worst_gate = std::max(worst_gate, limit);
        for (uint64_t k = 0; k < width; ++k) {
          const double h = widen(stream_data[(t * streams + s) * width + k]);
          const double value = widen(kv[(t * 5 + 4) * width + k]);
          const uint16_t expected = bf16_rne(h + gated * value);
          const uint16_t actual = out[(t * streams + s) * width + k];
          differing += actual != expected;
          const int steps = std::abs(int(actual & 0x7fffU) - int(expected & 0x7fffU));
          step_errors += steps > 1;
          worst_out = std::max(worst_out, std::abs(widen(actual) - widen(expected)));
          if (!std::isfinite(widen(actual))) throw std::runtime_error("sentinel left in output");
        }
      }
    // Every gate lane must repeat the value: the padded row exists to keep one
    // writer per 256 B line.
    for (uint64_t i = 0; i < tokens * streams; ++i)
      for (int lane = 1; lane < 64; ++lane)
        if (gate[i * 64 + lane] != gate[i * 64])
          throw std::runtime_error("gate lanes differ inside one work item");
    std::cout << "engram simulator width=" << width << " tokens=" << tokens
              << " gate_max_abs=" << worst_gate << " out_differing=" << differing
              << " out_bf16_steps_gt1=" << step_errors << " out_max_abs=" << worst_out << '\n';
    if (worst_gate > 2e-6 || step_errors != 0) throw std::runtime_error("engram mismatch");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
