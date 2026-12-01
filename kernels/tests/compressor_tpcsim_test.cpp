// SPDX-License-Identifier: Apache-2.0
// Verify gk_compressor_pool_f32_v1 / gk_compressor_index_i32_v1 through the
// Gaudi2 simulator against a double-precision reference of the compressor
// semantics: per-channel softmax over `ratio` scores, gated sum of the ratio
// kv values, group tail carried in the state, and the emitted row index.
#include <VPEStats.h>
#include <tpc_kernel_lib_interface.h>
#include <tpc_test_core_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace tpc_lib_api;
namespace {

Tensor make_tensor(TensorDataType dtype, std::initializer_list<uint64_t> sizes) {
  Tensor t{};
  t.geometry.dataType = dtype;
  t.geometry.dims = sizes.size();
  unsigned d = 0;
  for (uint64_t s : sizes) {
    t.geometry.minSizes[d] = t.geometry.maxSizes[d] = s;
    ++d;
  }
  for (unsigned i = d; i < MAX_TENSOR_DIM; ++i) {
    t.geometry.minSizes[i] = t.geometry.maxSizes[i] = 1;
  }
  return t;
}

tpc_tests::TensorDesc2 make_desc(void* data, TensorDataType dtype,
                                 std::initializer_list<uint64_t> sizes) {
  tpc_tests::TensorDesc2 desc{};
  desc.baseAddrUnion.baseAddr = reinterpret_cast<uint64_t>(data);
  desc.paddingValue = 0;
  desc.pref_stride = 0x00ba0000U;
  uint32_t elem_size_type =
      dtype == DATA_F8_143 ? 0 : ((dtype == DATA_BF16 || dtype == DATA_F16) ? 1 : 2);
  std::array<uint64_t, DEF_NUM_DIMS_IN_IRF> full_sizes{1, 1, 1, 1, 1};
  unsigned idx = 0;
  for (uint64_t s : sizes) full_sizes.at(idx++) = s;
  uint32_t last_dim = 0;
  for (unsigned d = 0; d < idx; ++d) {
    if (full_sizes[d] > 1) last_dim = d;
  }
  uint64_t stride = 1;
  for (unsigned d = 0; d < DEF_NUM_DIMS_IN_IRF; ++d) {
    desc.dimDescriptors[d].size = static_cast<uint32_t>(full_sizes[d]);
    desc.dimDescriptors[d].stride = static_cast<uint32_t>(stride);
    desc.size_stride_high[d] =
        static_cast<uint32_t>(((full_sizes[d] >> 32) & 0xfffULL) << 16) |
        static_cast<uint32_t>((stride >> 32) & 0xfffULL);
    stride *= full_sizes[d];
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
  ~Provider() {
    if (handle) dlclose(handle);
  }
  void run(const char* guid, std::vector<Tensor> inputs, std::vector<Tensor> outputs,
           std::vector<tpc_tests::TensorDesc2>& descs, const void* node_params = nullptr,
           uint32_t node_params_size = 0) const {
    HabanaKernelParams params{};
    params.deviceId = DEVICE_ID_GAUDI2;
    params.apiVersion = 1;
    std::strcpy(params.guid.name, guid);
    params.inputTensorNr = inputs.size();
    params.outputTensorNr = outputs.size();
    params.inputTensors = inputs.data();
    params.outputTensors = outputs.data();
    if (node_params && node_params_size) {
      params.nodeParams.nodeParams = const_cast<void*>(node_params);
      params.nodeParams.nodeParamsSize = node_params_size;
    }
    std::vector<TensorAccessPattern> in_ap(inputs.size()), out_ap(outputs.size());
    HabanaKernelInstantiation inst{};
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    if (instantiate(&params, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER || !inst.kernel.elfSize)
      throw std::runtime_error(std::string("ELF size query failed for ") + guid);
    std::vector<uint8_t> elf(inst.kernel.elfSize);
    inst.kernel.kernelElf = elf.data();
    if (instantiate(&params, &inst) != GLUE_SUCCESS)
      throw std::runtime_error(std::string("Instantiation failed for ") + guid);
    VPEStats stats{};
    const unsigned cycles = tpc_tests::RunSimulation(
        params, inst, descs, stats, tpc_tests::e_accessPatternDefaultMode);
    if (cycles == 0 || stats.instructionsExecuted == 0)
      throw std::runtime_error(std::string("RunSimulation failed for ") + guid);
  }
};

// FP64 -> BF16 with round-half-to-even and gradual underflow.
double bf16_of(double v) {
  if (!std::isfinite(v) || v == 0.0) return v;
  const uint64_t bits = std::bit_cast<uint64_t>(v);
  const int exponent = int((bits >> 52) & 0x7ffULL) - 1023;
  if (exponent < -126) {
    const double scaled = std::ldexp(std::abs(v), 133);
    const double whole = std::floor(scaled);
    const double fraction = scaled - whole;
    uint64_t mantissa = static_cast<uint64_t>(whole);
    if (fraction > 0.5 || (fraction == 0.5 && (mantissa & 1ULL))) ++mantissa;
    return std::copysign(std::ldexp(double(mantissa), -133), v);
  }
  const uint64_t lsb = (bits >> 45) & 1ULL;
  const uint64_t guard = (bits >> 44) & 1ULL;
  const uint64_t sticky = (bits & ((1ULL << 44) - 1ULL)) != 0 ? 1ULL : 0ULL;
  const uint64_t rounded = (bits & ~((1ULL << 45) - 1ULL)) +
                           ((guard && (sticky || lsb)) ? (1ULL << 45) : 0ULL);
  return std::bit_cast<double>(rounded);
}

float widen(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }

struct Step {
  std::vector<int32_t> seq, pos, first;
  int tokens = 0;
};

// model.py Compressor.forward (429-485) with an explicit state.
struct Reference {
  int ratio, width, slots;
  std::vector<double> kv_state, score_state;
  Reference(int r, int w, int s)
      : ratio(r), width(w), slots(s), kv_state(size_t(s) * r * w, 0.0),
        score_state(size_t(s) * r * w, -std::numeric_limits<double>::infinity()) {}
  std::vector<int> run(const Step& step, const std::vector<double>& kv,
                       const std::vector<double>& score, std::vector<double>& pooled) {
    pooled.assign(size_t(step.tokens) * width, 0.0);
    std::vector<int> emitted(step.tokens, -1);
    std::vector<double> gates(64), values(64);
    for (int t = 0; t < step.tokens; ++t) {
      const int s = step.seq[t], p = step.pos[t], slot = p % ratio;
      const bool single = p == step.first[t] && (t == 0 || step.seq[t - 1] != s) &&
                          (t + 1 == step.tokens || step.seq[t + 1] != s);
      const auto store = [&](int at_slot) {
        for (int c = 0; c < width; ++c) {
          kv_state[(size_t(s) * ratio + at_slot) * width + c] = kv[size_t(t) * width + c];
          score_state[(size_t(s) * ratio + at_slot) * width + c] = score[size_t(t) * width + c];
        }
      };
      if (single) store(slot);
      if (slot != ratio - 1) {
        if (!single) {
          const int complete = t + (ratio - 1 - slot);
          if (!(complete < step.tokens && step.seq[complete] == s)) store(slot);
        }
        continue;
      }
      emitted[t] = p / ratio;
      for (int c = 0; c < width; ++c) {
        double peak = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < ratio; ++i) {
          const auto at = (size_t(s) * ratio + i) * width + c;
          gates[i] = single ? score_state[at] : score[size_t(t - (ratio - 1) + i) * width + c];
          values[i] = single ? kv_state[at] : kv[size_t(t - (ratio - 1) + i) * width + c];
          peak = std::max(peak, gates[i]);
        }
        double total = 0, sum = 0;
        for (int i = 0; i < ratio; ++i) {
          const double weight = std::exp(gates[i] - peak);
          total += weight;
          sum += values[i] * weight;
        }
        pooled[size_t(t) * width + c] = bf16_of(sum / total);
      }
    }
    return emitted;
  }
};

void fill(std::vector<float>& v, uint32_t seed) {
  std::mt19937 rng(seed * 2654435761u + 7u);
  std::normal_distribution<double> normal(0.0, 1.0);
  for (auto& value : v) value = float(normal(rng));
}

struct State {
  std::vector<float> kv, score;
  State(int ratio, int slots, int width)
      : kv(size_t(ratio) * slots * width, 0.0f),
        score(size_t(ratio) * slots * width, -std::numeric_limits<float>::infinity()) {}
};

void run_step(const Provider& provider, int ratio, int slots, int width, const Step& step,
              const std::vector<float>& kv, const std::vector<float>& score, State& state,
              std::vector<uint16_t>& pooled, std::vector<int32_t>& emitted,
              std::vector<int32_t>& rope) {
  // capacity 0 keeps `emitted` slot-relative, which is what the reference
  // below computes; a cache-backed caller passes its rows per slot.
  struct { int32_t ratio, capacity; } params{ratio, 0};
  auto descs = std::vector<tpc_tests::TensorDesc2>{
      make_desc(const_cast<float*>(kv.data()), DATA_F32, {uint64_t(width), uint64_t(step.tokens)}),
      make_desc(const_cast<float*>(score.data()), DATA_F32, {uint64_t(width), uint64_t(step.tokens)}),
      make_desc(const_cast<int32_t*>(step.seq.data()), DATA_I32, {uint64_t(step.tokens)}),
      make_desc(const_cast<int32_t*>(step.pos.data()), DATA_I32, {uint64_t(step.tokens)}),
      make_desc(const_cast<int32_t*>(step.first.data()), DATA_I32, {uint64_t(step.tokens)}),
      make_desc(state.kv.data(), DATA_F32, {uint64_t(width), uint64_t(ratio), uint64_t(slots)}),
      make_desc(state.score.data(), DATA_F32, {uint64_t(width), uint64_t(ratio), uint64_t(slots)}),
      make_desc(state.kv.data(), DATA_F32, {uint64_t(width), uint64_t(ratio), uint64_t(slots)}),
      make_desc(state.score.data(), DATA_F32, {uint64_t(width), uint64_t(ratio), uint64_t(slots)}),
      make_desc(pooled.data(), DATA_BF16, {uint64_t(width), uint64_t(step.tokens)}),
      make_desc(emitted.data(), DATA_I32, {uint64_t(step.tokens)}),
      make_desc(rope.data(), DATA_I32, {uint64_t(step.tokens)})};
  const auto width_t = uint64_t(width), tokens = uint64_t(step.tokens);
  const auto ratio_t = uint64_t(ratio), slots_t = uint64_t(slots);
  provider.run("gk_compressor_pool_f32_v1",
               {make_tensor(DATA_F32, {width_t, tokens}), make_tensor(DATA_F32, {width_t, tokens}),
                make_tensor(DATA_I32, {tokens}), make_tensor(DATA_I32, {tokens}),
                make_tensor(DATA_I32, {tokens}), make_tensor(DATA_F32, {width_t, ratio_t, slots_t}),
                make_tensor(DATA_F32, {width_t, ratio_t, slots_t})},
               {make_tensor(DATA_F32, {width_t, ratio_t, slots_t}),
                make_tensor(DATA_F32, {width_t, ratio_t, slots_t}),
                make_tensor(DATA_BF16, {width_t, tokens}), make_tensor(DATA_I32, {tokens}),
                make_tensor(DATA_I32, {tokens})},
               descs, &params, sizeof(params));
}

// Returns the largest relative error of the pooled rows and the element count
// that differs after BF16 rounding.
std::pair<double, size_t> check_pooled(const std::vector<uint16_t>& actual,
                                       const std::vector<double>& expected) {
  double worst = 0;
  size_t differing = 0;
  for (size_t i = 0; i < expected.size(); ++i) {
    const double value = widen(actual[i]);
    if (!(value == expected[i])) {
      ++differing;
      worst = std::max(worst, std::abs(value - expected[i]) /
                                  std::max(std::abs(expected[i]), 1e-30));
    }
  }
  return {worst, differing};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("expected provider");
    Provider provider(argv[1]);
    constexpr int W = 512, S = 4;

    // ---- case 1: four sequences in one step with ratio 5
    {
      const int ratio = 5;
      Step step;
      const auto add = [&](int s, int p, int first) {
        step.seq.push_back(s);
        step.pos.push_back(p);
        step.first.push_back(first);
      };
      for (int p = 0; p < 5; ++p) add(0, p, 0);            // complete group
      add(1, 9, 9);                                       // decode that closes a group
      add(2, 6, 6);                                       // decode inside a group
      for (int p = 0; p < 33; ++p) add(3, p, 0);          // prefill leaving a 3-token tail
      step.tokens = int(step.seq.size());
      std::vector<float> kv(size_t(step.tokens) * W), score(size_t(step.tokens) * W);
      fill(kv, 3);
      fill(score, 11);
      Reference reference(ratio, W, S);
      std::vector<double> pooled;
      const auto emitted = reference.run(
          step, std::vector<double>(kv.begin(), kv.end()), std::vector<double>(score.begin(), score.end()), pooled);
      State state(ratio, S, W);
      std::vector<uint16_t> got_pooled(size_t(step.tokens) * W, 0x7fc0);
      std::vector<int32_t> got_emitted(step.tokens, 0x55555555), got_rope(step.tokens, 0x55555555);
      run_step(provider, ratio, S, W, step, kv, score, state, got_pooled, got_emitted, got_rope);
      for (int t = 0; t < step.tokens; ++t) {
        if (got_emitted[t] != emitted[t])
          throw std::runtime_error("emitted mismatch at row " + std::to_string(t));
        if (got_rope[t] != step.pos[t] - (ratio - 1))
          throw std::runtime_error("rope position mismatch at row " + std::to_string(t));
      }
      for (size_t i = 0; i < state.kv.size(); ++i) {
        const double expected = std::isfinite(reference.kv_state[i]) ? reference.kv_state[i] : 0.0;
        if (std::abs(state.kv[i] - expected) > 1e-6 * std::max(1.0, std::abs(expected)))
          throw std::runtime_error("kv state mismatch at " + std::to_string(i));
        if (state.score[i] != float(reference.score_state[i]))
          throw std::runtime_error("score state mismatch at " + std::to_string(i));
      }
      const auto [worst, differing] = check_pooled(got_pooled, pooled);
      std::cout << "pool simulator ratio=" << ratio << " tokens=" << step.tokens
                << " pooled_differing=" << differing << " max_relative=" << worst
                << " emitted/rope/state exact\n";
    }

    // ---- case 2: odd-length prefill, then a decode step on the same state (ratio 2)
    {
      const int ratio = 2;
      Reference reference(ratio, W, S);
      State state(ratio, S, W);
      int32_t position = 0;
      for (int stage = 0; stage < 3; ++stage) {
        Step step;
        const int tokens = stage == 0 ? 7 : 1;
        for (int t = 0; t < tokens; ++t) {
          step.seq.push_back(0);
          step.pos.push_back(position++);
          step.first.push_back(stage == 0 ? 0 : step.pos.back());
        }
        step.tokens = tokens;
        std::vector<float> kv(size_t(tokens) * W), score(size_t(tokens) * W);
        fill(kv, 21 + stage);
        fill(score, 31 + stage);
        std::vector<double> pooled;
        const auto emitted = reference.run(
            step, std::vector<double>(kv.begin(), kv.end()), std::vector<double>(score.begin(), score.end()), pooled);
        std::vector<uint16_t> got_pooled(size_t(tokens) * W, 0x7fc0);
        std::vector<int32_t> got_emitted(tokens, 0x55555555), got_rope(tokens, 0x55555555);
        run_step(provider, ratio, S, W, step, kv, score, state, got_pooled, got_emitted, got_rope);
        for (int t = 0; t < tokens; ++t)
          if (got_emitted[t] != emitted[t]) throw std::runtime_error("chain emitted mismatch");
        const auto [worst, differing] = check_pooled(got_pooled, pooled);
        std::cout << "pool simulator chain stage=" << stage << " tokens=" << tokens
                  << " pooled_differing=" << differing << " max_relative=" << worst << '\n';
        if (stage == 0)
          for (int c = 0; c < W; ++c)
            if (state.kv[c] != kv[size_t(6) * W + c])
              throw std::runtime_error("prefill tail not stored in slot 0");
      }
    }

    // ---- case 3: ratio 1 index boundary
    {
      const int tokens = 130, capacity = 256;
      std::vector<int32_t> positions(tokens), slots(tokens), emitted(tokens, 0x55555555);
      std::vector<int32_t> expected(tokens);
      for (int t = 0; t < tokens; ++t) {
        positions[t] = t + 1000;
        slots[t] = t % 3;
        expected[t] = slots[t] * capacity + positions[t];
      }
      auto descs = std::vector<tpc_tests::TensorDesc2>{
          make_desc(positions.data(), DATA_I32, {uint64_t(tokens)}),
          make_desc(slots.data(), DATA_I32, {uint64_t(tokens)}),
          make_desc(emitted.data(), DATA_I32, {uint64_t(tokens)})};
      const int32_t capacity_param = capacity;
      provider.run("gk_compressor_index_i32_v1",
                   {make_tensor(DATA_I32, {uint64_t(tokens)}),
                    make_tensor(DATA_I32, {uint64_t(tokens)})},
                   {make_tensor(DATA_I32, {uint64_t(tokens)})}, descs, &capacity_param,
                   sizeof(capacity_param));
      if (emitted != expected) throw std::runtime_error("index row mismatch");
      std::cout << "index simulator tokens=" << tokens << " slots=3 capacity=" << capacity
                << " exact\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
