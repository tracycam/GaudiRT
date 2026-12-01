// SPDX-License-Identifier: Apache-2.0
// Compressor part on device: the frozen stages chained on one state, the
// pooling stage alone from the frozen pre-pool products, synthetic multi-
// sequence steps against an FP64 reference, and single-launch latency.
#include "part_harness.hpp"
#include "../src/bridge/parts/compressor.hpp"
#include "gaudirt/runtime/recipe_cache.hpp"
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
using namespace gaudirt::runtime;
using namespace gaudirt::generic;

namespace {
constexpr size_t kWidth = 512, kInputWidth = 5120;
constexpr size_t kSequences = 1;

float widen_bits(uint16_t b) { return part_test::widen(b); }

// FP64 reference of the compressor arithmetic: products from the BF16 input and
// the BF16 weights, per-channel gated pooling with the group tail in the state,
// BF16 rounding and RMSNorm. `latent` is the unrotated normalised key, which is
// the part's boundary; the tail rotation and the 4-bit quantisation are checked
// against the frozen tensors instead.
struct Reference {
  size_t ratio, width, input_width;
  const std::vector<uint16_t>* wkv;
  const std::vector<uint16_t>* wgate;
  const std::vector<uint16_t>& norm;
  const std::vector<float>& table;
  std::vector<double> kv_state, score_state;

  Reference(size_t r, size_t w, size_t iw, const std::vector<uint16_t>* key_weight,
            const std::vector<uint16_t>* gate_weight, const std::vector<uint16_t>& n,
            const std::vector<float>& t, size_t sequences)
      : ratio(r), width(w), input_width(iw), wkv(key_weight), wgate(gate_weight), norm(n), table(t),
        kv_state(sequences * r * w, 0.0),
        score_state(sequences * r * w, -std::numeric_limits<double>::infinity()) {}

  static double round_bf16(double v) {
    if (!std::isfinite(v) || v == 0.0) return v;
    const auto bits = std::bit_cast<uint64_t>(v);
    const int exponent = int((bits >> 52) & 0x7ffULL) - 1023;
    if (exponent < -126) {
      const double scaled = std::ldexp(std::abs(v), 133), whole = std::floor(scaled);
      const double fraction = scaled - whole;
      uint64_t mantissa = static_cast<uint64_t>(whole);
      if (fraction > 0.5 || (fraction == 0.5 && (mantissa & 1ULL))) ++mantissa;
      return std::copysign(std::ldexp(double(mantissa), -133), v);
    }
    const uint64_t lsb = (bits >> 45) & 1ULL, guard = (bits >> 44) & 1ULL;
    const uint64_t sticky = (bits & ((1ULL << 44) - 1ULL)) ? 1ULL : 0ULL;
    const uint64_t rounded = (bits & ~((1ULL << 45) - 1ULL)) +
                             ((guard && (sticky || lsb)) ? (1ULL << 45) : 0ULL);
    return std::bit_cast<double>(rounded);
  }

  std::vector<double> products(const std::vector<uint16_t>& x, const std::vector<uint16_t>& weight,
                               size_t tokens) const {
    std::vector<double> out(tokens * width, 0.0);
    for (size_t t = 0; t < tokens; ++t)
      for (size_t n = 0; n < width; ++n) {
        double sum = 0;
        for (size_t k = 0; k < input_width; ++k)
          sum += double(widen_bits(x[t * input_width + k])) *
                 double(widen_bits(weight[n * input_width + k]));
        out[t * width + n] = sum;
      }
    return out;
  }

  // Returns the emitted row index of every token; `latent` holds the rotated
  // BF16 rows of the emitting tokens.
  std::vector<int> run(const std::vector<int32_t>& seq, const std::vector<int32_t>& pos,
                       const std::vector<int32_t>& first, const std::vector<uint16_t>& x,
                       std::vector<double>& latent) {
    const size_t tokens = seq.size();
    std::vector<double> kv, score;
    if (ratio > 1) {
      kv = products(x, *wkv, tokens);
      score = products(x, *wgate, tokens);
    }
    latent.assign(tokens * width, std::numeric_limits<double>::quiet_NaN());
    std::vector<int> emitted(tokens, -1);
    std::vector<double> pooled(tokens * width, 0.0);
    std::vector<double> gates(64), values(64);
    for (size_t t = 0; t < tokens; ++t) {
      const int s = seq[t], p = pos[t], slot = p % int(ratio);
      const bool single = p == first[t] && (t == 0 || seq[t - 1] != s) &&
                          (t + 1 == tokens || seq[t + 1] != s);
      const auto store = [&](int at) {
        for (size_t c = 0; c < width; ++c) {
          kv_state[(size_t(s) * ratio + size_t(at)) * width + c] = kv[t * width + c];
          score_state[(size_t(s) * ratio + size_t(at)) * width + c] = score[t * width + c];
        }
      };
      if (ratio == 1) {
        for (size_t c = 0; c < width; ++c) pooled[t * width + c] = kv[t * width + c];
        emitted[t] = p;
      } else {
        if (single) store(slot);
        if (slot != int(ratio) - 1) {
          if (!single) {
            const int complete = int(t) + (int(ratio) - 1 - slot);
            if (!(complete < int(tokens) && seq[size_t(complete)] == s)) store(slot);
          }
          continue;
        }
        emitted[t] = p / int(ratio);
        for (size_t c = 0; c < width; ++c) {
          double peak = -std::numeric_limits<double>::infinity();
          for (size_t i = 0; i < ratio; ++i) {
            const auto at = (size_t(s) * ratio + i) * width + c;
            gates[i] = single ? score_state[at] : score[(t - (ratio - 1) + i) * width + c];
            values[i] = single ? kv_state[at] : kv[(t - (ratio - 1) + i) * width + c];
            peak = std::max(peak, gates[i]);
          }
          double total = 0, sum = 0;
          for (size_t i = 0; i < ratio; ++i) {
            const double weight = std::exp(gates[i] - peak);
            total += weight;
            sum += values[i] * weight;
          }
          pooled[t * width + c] = round_bf16(sum / total);
        }
      }
      // RMSNorm of the pooled row, in BF16: the part's unrotated `latent`.
      const size_t row = t * width;
      double squares = 0;
      for (size_t c = 0; c < width; ++c) squares += pooled[row + c] * pooled[row + c];
      const double inverse = 1.0 / std::sqrt(squares / double(width) + 1e-20);
      for (size_t c = 0; c < width; ++c)
        latent[row + c] = round_bf16(pooled[row + c] * inverse * double(widen_bits(norm[c])));
    }
    return emitted;
  }
};

struct Stage {
  std::string name;
  size_t tokens, first, rows, base;
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 6) throw std::invalid_argument("cache fixture layer ratio bench");
    const std::string cache_dir = argv[1], fixture = argv[2];
    const int layer = std::stoi(argv[3]), ratio = std::stoi(argv[4]);
    const bool bench = std::stoi(argv[5]) != 0;
    auto read = [&]<typename V>(const std::string& name, size_t count) {
      return part_test::read_raw<V>(fixture + "/" + name + ".bin", count);
    };
    auto wkv = read.template operator()<uint16_t>("wkv", kWidth * kInputWidth);
    std::vector<uint16_t> wgate;
    if (ratio > 1) wgate = read.template operator()<uint16_t>("wgate", kWidth * kInputWidth);
    auto norm = read.template operator()<uint16_t>("norm", kWidth);
    const size_t table_positions = std::filesystem::file_size(fixture + "/rope_table.bin") / (128 * 4);
    auto table = read.template operator()<float>("rope_table", table_positions * 128);
    std::vector<Stage> stages;
    {
      std::ifstream manifest(fixture + "/stages.tsv");
      if (!manifest) throw std::runtime_error("missing stage manifest");
      std::string line;
      while (std::getline(manifest, line)) {
        std::istringstream fields(line);
        Stage stage;
        std::string tokens, first, rows, base;
        if (!std::getline(fields, stage.name, '\t') || !std::getline(fields, tokens, '\t') ||
            !std::getline(fields, first, '\t') || !std::getline(fields, rows, '\t') ||
            !std::getline(fields, base))
          throw std::runtime_error("invalid stage manifest");
        stage.tokens = std::stoul(tokens);
        stage.first = std::stoul(first);
        stage.rows = std::stoul(rows);
        stage.base = std::stoul(base);
        stages.push_back(stage);
      }
    }
    DeviceRuntime runtime(DeviceRuntime::Config::from_environment());
    RecipeCache cache(cache_dir);
    gaudirt::testing::TestDeviceSlab arena(runtime.device_id(), 1024ULL * 1024 * 1024);
    auto stagev = [&](const auto& v) {
      return part_test::stage(arena, runtime, v.data(), v.size() * sizeof(v[0]));
    };
    const auto wkv_addr = stagev(wkv);
    const uint64_t wgate_addr = ratio > 1 ? stagev(wgate) : 0;
    const auto norm_addr = stagev(norm);
    const auto table_addr = stagev(table);

    auto report_bf16 = [](const std::string& name, const std::vector<uint16_t>& got,
                          const std::vector<double>& ref, size_t width) {
      auto d = part_test::compare_bf16(got, ref, width);
      size_t differing = 0;
      double largest = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        const double a = part_test::widen(got[i]);
        if (a != ref[i]) {
          ++differing;
          largest = std::max(largest, std::abs(a - ref[i]));
        }
      }
      std::cout << name << " differing=" << differing << " fraction=" << d.different_fraction
                << " gt1=" << d.significant_gt1_fraction << " near_max=" << d.near_zero_max_abs
                << " row_l2=" << d.max_row_relative_l2 << " max_abs=" << largest << '\n';
      return d;
    };
    auto report_f32 = [](const std::string& name, const std::vector<float>& got,
                         const std::vector<float>& ref) {
      double largest = 0, relative = 0;
      size_t differing = 0;
      for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] == ref[i]) continue;
        if (!std::isfinite(got[i]) && !std::isfinite(ref[i])) continue;
        const double delta = std::abs(double(got[i]) - double(ref[i]));
        ++differing;
        largest = std::max(largest, delta);
        if (std::isfinite(ref[i]) && std::abs(ref[i]) > 1e-3)
          relative = std::max(relative, delta / std::abs(double(ref[i])));
      }
      std::cout << name << " differing=" << differing << "/" << got.size() << " max_abs=" << largest
                << " max_relative=" << relative << '\n';
      return relative;
    };

    // One compressor launch. mode 0 = the whole part, 1 = the whole part with the
    // pre-pool products exposed, 2 = pooling and tail only, from given products.
    struct Sample {
      std::vector<uint16_t> latent, key;
      std::vector<float> kv, score, kv_state, score_state;
      std::vector<int32_t> emitted;
      uint64_t latent_addr = 0, key_addr = 0, emitted_addr = 0, kv_addr = 0, score_addr = 0,
               state_kv_addr = 0, state_score_addr = 0;
      uint64_t latency_us = 0, host_us = 0, workspace = 0, measured_us = 0;
    };
    struct Request {
      size_t tokens = 0, sequences = 1;
      std::vector<int32_t> slot, positions, first;
      std::vector<uint16_t> x;
      std::vector<float> kv, score;         // mode 2 inputs
      std::vector<float> state_kv, state_score;
    };
    auto run = [&](const std::string& name, const Request& request, int mode) {
      Sample sample;
      const size_t tokens = request.tokens, sequences = request.sequences;
      const bool has_state = ratio > 1;
      sample.latent.assign(tokens * kWidth, 0x7fc0);
      sample.key.assign(tokens * kWidth, 0x7fc0);
      sample.emitted.assign(tokens, 0x55555555);
      const uint64_t x_addr = mode == 2 ? 0 : stagev(request.x);
      const auto slot_addr = stagev(request.slot);
      const auto positions_addr = stagev(request.positions);
      const auto first_addr = stagev(request.first);
      sample.latent_addr = stagev(sample.latent);
      sample.key_addr = stagev(sample.key);
      sample.emitted_addr = stagev(sample.emitted);
      uint64_t kv_addr = 0, score_addr = 0;
      if (mode == 2) {
        kv_addr = stagev(request.kv);
        score_addr = stagev(request.score);
      } else if (mode == 1 && ratio > 1) {
        // Buffers for the exposed FP32 pre-pool products.
        sample.kv.assign(tokens * kWidth, 0.0f);
        sample.score.assign(tokens * kWidth, 0.0f);
        kv_addr = stagev(sample.kv);
        score_addr = stagev(sample.score);
      }
      uint64_t state_kv_addr = 0, state_score_addr = 0;
      if (has_state) {
        sample.kv_state = request.state_kv;
        sample.score_state = request.state_score;
        state_kv_addr = stagev(sample.kv_state);
        state_score_addr = stagev(sample.score_state);
      }
      part_test::Graph g("compressor_" + name + "_" + std::to_string(tokens));
      CompressorShape shape{};
      shape.tokens = tokens;
      shape.sequences = sequences;
      shape.ratio = size_t(ratio);
      shape.key_width = kWidth;
      shape.rms_eps = 1e-20f;
      synTensor x = nullptr;
      if (mode != 2) x = g.get(g.tensor({kInputWidth, tokens}, syn_type_bf16, x_addr));
      auto positions = g.get(g.tensor({tokens}, syn_type_int32, positions_addr));
      // The slot names the cache rows and state slice of each token at both
      // ratios; ratio 1 has no groups, so first_pos is unused there.
      auto slot = g.get(g.tensor({tokens}, syn_type_int32, slot_addr));
      synTensor first = nullptr;
      if (ratio > 1) first = g.get(g.tensor({tokens}, syn_type_int32, first_addr));
      auto latent = g.get(g.tensor({kWidth, tokens}, syn_type_bf16, sample.latent_addr));
      auto key = g.get(g.tensor({kWidth, tokens}, syn_type_bf16, sample.key_addr));
      auto emitted = g.get(g.tensor({tokens}, syn_type_int32, sample.emitted_addr));
      if (mode == 1 && ratio > 1) {
        shape.kv_slot = int(g.addresses.size());
        g.addresses.push_back(kv_addr);
        shape.score_slot = int(g.addresses.size());
        g.addresses.push_back(score_addr);
      }
      CompressorWeights weights{};
      if (mode != 2) {
        weights.wkv = g.get(g.tensor({kInputWidth, kWidth}, syn_type_bf16, wkv_addr));
        if (ratio > 1)
          weights.wgate = g.get(g.tensor({kInputWidth, kWidth}, syn_type_bf16, wgate_addr));
      }
      weights.norm = g.get(g.tensor({kWidth}, syn_type_bf16, norm_addr));
      weights.rope_table = g.get(g.tensor({128, table_positions}, syn_type_float, table_addr));
      CompressorState state{};
      if (has_state) {
        const std::vector<uint64_t> dims{kWidth, uint64_t(ratio), sequences};
        state.kv = g.get(g.tensor(dims, syn_type_float, state_kv_addr));
        state.kv_slot = g.slots.back();
        state.score = g.get(g.tensor(dims, syn_type_float, state_score_addr));
        state.score_slot = g.slots.back();
        state.kv_out_slot = int(g.addresses.size());
        g.addresses.push_back(state_kv_addr);
        state.score_out_slot = int(g.addresses.size());
        g.addresses.push_back(state_score_addr);
      }
      if (mode == 2) {
        auto pooled = g.get(g.tensor({kWidth, tokens}, syn_type_bf16));
        auto rope_pos = g.get(g.tensor({tokens}, syn_type_int32));
        emit_compressor_pool(g.builder, shape, g.get(g.tensor({kWidth, tokens}, syn_type_float, kv_addr)),
                             g.get(g.tensor({kWidth, tokens}, syn_type_float, score_addr)), slot,
                             positions, first, state, pooled, emitted, rope_pos);
        emit_compressor_tail(g.builder, shape, pooled, rope_pos, weights, latent, key);
      } else {
        emit_compressor(g.builder, shape, x, slot, positions, first, state, weights, latent, key,
                        emitted);
      }
      g.compile(cache);
      auto workspace = arena.ensure_workspace(g.recipe.workspace);
      double host_ms = 0, device_ms = 0;
      if (bench) {
        for (int i = 0; i < 3; ++i) g.launch(runtime, workspace);
        std::vector<double> host, device;
        for (int i = 0; i < 20; ++i) {
          const auto t0 = std::chrono::steady_clock::now();
          part_test::check(synLaunch(runtime.compute_stream(), g.recipe.tensors.data(),
                                     g.recipe.tensors.size(), workspace, g.recipe.recipe, 0),
                           "bench launch");
          const auto t1 = std::chrono::steady_clock::now();
          runtime.synchronize_compute();
          const auto t2 = std::chrono::steady_clock::now();
          host.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
          device.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
        std::sort(host.begin(), host.end());
        std::sort(device.begin(), device.end());
        host_ms = host[host.size() / 2];
        device_ms = device[device.size() / 2];
      }
      auto timing = part_test::measure([&] { g.launch(runtime, workspace); }, 3, bench ? 20 : 3);
      sample.measured_us = uint64_t(timing.median_ms * 1e3);
      sample.latency_us = uint64_t(device_ms * 1e3);
      sample.host_us = uint64_t(host_ms * 1e3);
      sample.workspace = g.recipe.workspace;
      part_test::retrieve(arena, runtime, sample.latent_addr, sample.latent);
      part_test::retrieve(arena, runtime, sample.key_addr, sample.key);
      part_test::retrieve(arena, runtime, sample.emitted_addr, sample.emitted);
      if (mode == 1 && ratio > 1) {
        sample.kv_addr = kv_addr;
        sample.score_addr = score_addr;
        sample.kv.resize(tokens * kWidth);
        sample.score.resize(tokens * kWidth);
        part_test::retrieve(arena, runtime, kv_addr, sample.kv);
        part_test::retrieve(arena, runtime, score_addr, sample.score);
      }
      if (has_state) {
        sample.state_kv_addr = state_kv_addr;
        sample.state_score_addr = state_score_addr;
        part_test::retrieve(arena, runtime, state_kv_addr, sample.kv_state);
        part_test::retrieve(arena, runtime, state_score_addr, sample.score_state);
      }
      return sample;
    };

    if (bench) {
      const size_t sizes[6] = {1, 8, 32, 64, 256, 2048};
      for (size_t index = 0; index < 6; ++index) {
        const size_t tokens = sizes[index];
        for (int emitting = ratio > 1 ? 0 : 1; emitting < 2; ++emitting) {
          if (tokens != 1 && emitting) continue;
          Request request;
          request.tokens = tokens;
          request.x.assign(tokens * kInputWidth, part_test::narrow(0.01f));
          const size_t start = emitting ? 1 : 0;
          for (size_t t = 0; t < tokens; ++t) {
            request.slot.push_back(0);
            request.positions.push_back(int32_t(start + t));
            request.first.push_back(int32_t(start));
          }
          if (ratio > 1) {
            request.state_kv.assign(kSequences * ratio * kWidth, 0.1f);
            request.state_score.assign(kSequences * ratio * kWidth, 0.5f);
          }
          auto sample = run("bench", request, 0);
          auto floor = part_test::floor(runtime, cache, tokens);
          const double floor_us = floor.median_ms * 1e3;
          std::cout << "latency tokens=" << tokens << " emitting=" << emitting
                    << " median_us=" << sample.latency_us << " floor_us=" << floor_us
                    << " net_us=" << (double(sample.latency_us) - floor_us)
                    << " host_launch_us=" << sample.host_us
                    << " measured_us=" << sample.measured_us << '\n';
        }
      }
      return 0;
    }

    // ---- frozen stages, chained on one state -------------------------------
    std::vector<float> live_kv(kSequences * ratio * kWidth, 0.0f);
    std::vector<float> live_score(kSequences * ratio * kWidth,
                                  -std::numeric_limits<float>::infinity());
    for (const auto& stage : stages) {
      Request request;
      request.tokens = stage.tokens;
      request.x = read.template operator()<uint16_t>(stage.name + "/input", stage.tokens * kInputWidth);
      for (size_t t = 0; t < stage.tokens; ++t) {
        request.slot.push_back(0);
        request.positions.push_back(int32_t(stage.first + t));
        request.first.push_back(int32_t(stage.first));
      }
      std::vector<float> frozen_kv, frozen_score, frozen_state_kv, frozen_state_score;
      if (ratio > 1) {
        frozen_kv = read.template operator()<float>(stage.name + "/kv_before_pool", stage.tokens * kWidth);
        frozen_score = read.template operator()<float>(stage.name + "/score_before_pool", stage.tokens * kWidth);
        frozen_state_kv = read.template operator()<float>(stage.name + "/kv_state", kSequences * ratio * kWidth);
        frozen_state_score = read.template operator()<float>(stage.name + "/score_state", kSequences * ratio * kWidth);
        request.state_kv = live_kv;
        request.state_score = live_score;
      }
      std::vector<uint16_t> latent_ref, key_ref;
      if (stage.rows) {
        latent_ref = read.template operator()<uint16_t>(stage.name + "/latent", stage.rows * kWidth);
        key_ref = read.template operator()<uint16_t>(stage.name + "/latent_quantized", stage.rows * kWidth);
      }
      std::vector<int32_t> expected(stage.tokens, -1);
      for (size_t t = 0; t < stage.tokens; ++t)
        if (int((stage.first + t) % ratio) == ratio - 1)
          expected[t] = int32_t((stage.first + t) / ratio);
      auto collect = [&](const std::vector<uint16_t>& latent, const std::vector<uint16_t>& key,
                         std::vector<uint16_t>& got_latent, std::vector<uint16_t>& got_key,
                         std::vector<double>& ref_latent, std::vector<double>& ref_key) {
        size_t rows = 0;
        for (size_t t = 0; t < stage.tokens; ++t)
          if (expected[t] >= 0)
            rows = std::max(rows, size_t(expected[t]) + 1 - stage.base);
        if (rows != stage.rows) throw std::runtime_error("emitted row count differs");
        for (size_t t = 0; t < stage.tokens; ++t) {
          if (expected[t] < 0) continue;
          const size_t row = size_t(expected[t]) - stage.base;
          for (size_t c = 0; c < kWidth; ++c) {
            got_latent.push_back(latent[t * kWidth + c]);
            got_key.push_back(key[t * kWidth + c]);
            ref_latent.push_back(part_test::widen(latent_ref[row * kWidth + c]));
            ref_key.push_back(part_test::widen(key_ref[row * kWidth + c]));
          }
        }
      };
      std::cout << "stage=" << stage.name << " layer=" << layer << " ratio=" << ratio
                << " tokens=" << stage.tokens << " rows=" << stage.rows << '\n';
      auto chained = run(stage.name, request, 1);
      part_test::require_exact(chained.emitted, expected);
      std::vector<uint16_t> got_latent, got_key;
      std::vector<double> ref_latent, ref_key;
      if (stage.rows) {
        collect(chained.latent, chained.key, got_latent, got_key, ref_latent, ref_key);
        report_bf16("  chained.latent", got_latent, ref_latent, kWidth);
        report_bf16("  chained.key", got_key, ref_key, kWidth);
      }
      if (ratio > 1) {
        report_f32("  chained.kv_before_pool", chained.kv, frozen_kv);
        report_f32("  chained.score_before_pool", chained.score, frozen_score);
        report_f32("  chained.kv_state", chained.kv_state, frozen_state_kv);
        report_f32("  chained.score_state", chained.score_state, frozen_state_score);
        // The isolated pooling stage: frozen products in, pre-stage state in.
        Request isolated = request;
        isolated.kv = frozen_kv;
        isolated.score = frozen_score;
        isolated.state_kv = live_kv;
        isolated.state_score = live_score;
        auto alone = run(stage.name + "_pool", isolated, 2);
        part_test::require_exact(alone.emitted, expected);
        if (stage.rows) {
          got_latent.clear();
          got_key.clear();
          ref_latent.clear();
          ref_key.clear();
          collect(alone.latent, alone.key, got_latent, got_key, ref_latent, ref_key);
          report_bf16("  isolated.latent", got_latent, ref_latent, kWidth);
          report_bf16("  isolated.key", got_key, ref_key, kWidth);
        }
        live_kv = chained.kv_state;
        live_score = chained.score_state;
      }
    }

    // ---- synthetic steps against the FP64 reference -------------------------
    if (ratio > 1) {
      std::mt19937 rng(19u * uint32_t(ratio) + uint32_t(layer));
      std::normal_distribution<double> normal(0.0, 1.0);
      auto random_input = [&](size_t tokens) {
        std::vector<uint16_t> x(tokens * kInputWidth);
        for (auto& value : x) value = part_test::narrow(float(normal(rng)));
        return x;
      };
      Reference reference(size_t(ratio), kWidth, kInputWidth, &wkv, &wgate, norm, table, 4);
      // Three sequences: a 5-token prefill, a decode on an odd position and a
      // decode on an even position.
      Request request;
      request.tokens = 7;
      request.sequences = 3;
      for (int p = 0; p < 5; ++p) {
        request.slot.push_back(0);
        request.positions.push_back(p);
        request.first.push_back(0);
      }
      request.slot.push_back(1);
      request.positions.push_back(int32_t(2 * ratio + 1));
      request.first.push_back(int32_t(2 * ratio + 1));
      request.slot.push_back(2);
      request.positions.push_back(int32_t(2 * ratio));
      request.first.push_back(int32_t(2 * ratio));
      request.x = random_input(request.tokens);
      request.state_kv.assign(4 * ratio * kWidth, 0.0f);
      request.state_score.assign(4 * ratio * kWidth, -std::numeric_limits<float>::infinity());
      std::vector<double> ref_latent;
      auto expected = reference.run(request.slot, request.positions, request.first, request.x, ref_latent);
      auto sample = run("synthetic_mixed", request, 1);
      part_test::require_exact(sample.emitted, expected);
      std::vector<uint16_t> got_latent;
      std::vector<double> wanted;
      for (size_t t = 0; t < request.tokens; ++t) {
        if (expected[t] < 0) continue;
        for (size_t c = 0; c < kWidth; ++c) {
          got_latent.push_back(sample.latent[t * kWidth + c]);
          wanted.push_back(ref_latent[t * kWidth + c]);
        }
      }
      std::cout << "synthetic.mixed sequences=3 emitted exact\n";
      report_bf16("  synthetic.mixed.latent", got_latent, wanted, kWidth);
      for (size_t t = 0; t < request.tokens; ++t) {
        if (expected[t] < 0) continue;
        std::vector<uint16_t> one_latent;
        std::vector<double> one_ref;
        for (size_t c = 0; c < kWidth; ++c) {
          one_latent.push_back(sample.latent[t * kWidth + c]);
          one_ref.push_back(ref_latent[t * kWidth + c]);
        }
        report_bf16("  synthetic.mixed.row" + std::to_string(t) + ".j" +
                        std::to_string(expected[t]), one_latent, one_ref, kWidth);
      }
      // Odd-length prefill, then one decode step on the state it leaves behind.
      Reference chain(size_t(ratio), kWidth, kInputWidth, &wkv, &wgate, norm, table, 1);
      std::vector<float> state_kv(ratio * kWidth, 0.0f), state_score(ratio * kWidth,
          -std::numeric_limits<float>::infinity());
      for (int step = 0; step < 2; ++step) {
        Request odd;
        odd.tokens = step == 0 ? 7 : 1;
        for (size_t t = 0; t < odd.tokens; ++t) {
          const int position = int(t) + (step == 0 ? 0 : 7);
          odd.slot.push_back(0);
          odd.positions.push_back(position);
          odd.first.push_back(step == 0 ? 0 : position);
        }
        odd.x = random_input(odd.tokens);
        odd.state_kv = state_kv;
        odd.state_score = state_score;
        std::vector<double> wanted_rows;
        auto want = chain.run(odd.slot, odd.positions, odd.first, odd.x, wanted_rows);
        auto got = run("synthetic_odd_" + std::to_string(step), odd, 1);
        part_test::require_exact(got.emitted, want);
        std::vector<uint16_t> actual;
        std::vector<double> expected_rows;
        for (size_t t = 0; t < odd.tokens; ++t) {
          if (want[t] < 0) continue;
          for (size_t c = 0; c < kWidth; ++c) {
            actual.push_back(got.latent[t * kWidth + c]);
            expected_rows.push_back(wanted_rows[t * kWidth + c]);
          }
        }
        std::cout << "synthetic.odd step=" << step << " tokens=" << odd.tokens << " emitted exact\n";
        report_bf16("  synthetic.odd.latent", actual, expected_rows, kWidth);
        if (ratio > 1 && !got.kv_state.empty()) {
          state_kv = got.kv_state;
          state_score = got.score_state;
        }
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
