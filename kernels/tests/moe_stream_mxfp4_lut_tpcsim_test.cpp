// SPDX-License-Identifier: Apache-2.0
// TPC simulator verification for hardware LUT_256 MXFP4 MoE stream kernels,
// FP32/BF16 group accumulator, and 3D LUT_256 MXFP4 dequantizer.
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

constexpr float kE2M1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

uint16_t bf16_rne(float v) {
  if (v == 0.0f) return std::signbit(v) ? 0x8000U : 0x0000U;
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

float bf16_to_f32(uint16_t h) {
  return std::bit_cast<float>(static_cast<uint32_t>(h) << 16);
}

double e8m0_to_f64(uint8_t u) {
  return std::ldexp(1.0, static_cast<int>(u) - 127);
}

std::vector<uint16_t> make_mxfp4_lut() {
  std::vector<uint16_t> lut(512);
  for (int b = 0; b < 256; ++b) {
    lut[2 * b] = bf16_rne(kE2M1[b & 15]);
    lut[2 * b + 1] = bf16_rne(kE2M1[b >> 4]);
  }
  return lut;
}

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
      (dtype == DATA_U8 || dtype == DATA_I8 || dtype == DATA_F8_143)
          ? 0
          : ((dtype == DATA_BF16 || dtype == DATA_F16 || dtype == DATA_U16) ? 1 : 2);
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
  GlueCodeReturn query(const char* guid, std::vector<Tensor> inputs, std::vector<Tensor> outputs,
                       const void* node_params = nullptr, uint32_t node_params_size = 0) const {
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
    return instantiate(&params, &inst);
  }
  unsigned run(const char* guid, std::vector<Tensor> inputs, std::vector<Tensor> outputs,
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
      throw std::runtime_error(std::string("simulation executed 0 cycles for ") + guid);
    return cycles;
  }
};

double ref_gated_act(double g, double u, int act_mode, float clamp_limit, double rw, int pre_weight) {
  if (act_mode == 3) {
    if (clamp_limit > 0.0f) {
      g = std::min(g, static_cast<double>(clamp_limit));
      u = std::clamp(u, -static_cast<double>(clamp_limit), static_cast<double>(clamp_limit));
    }
    double y = (g / (1.0 + std::exp(-g))) * u;
    if (pre_weight) {
      if (rw == 0.0) return 0.0;
      y *= rw;
    }
    return y;
  }
  double act = 0.0;
  if (act_mode == 0) {
    act = g / (1.0 + std::exp(-g));
  } else if (act_mode == 1) {
    act = g / (1.0 + std::exp(-g * 1.702));
  } else {
    double inner = (g + 0.044715 * g * g * g) * 0.7978845608028654;
    act = 0.5 * g * (1.0 + std::tanh(inner));
  }
  double y = act * u;
  return pre_weight ? (y * rw) : y;
}

void test_stream_chain(const Provider& provider, uint32_t H, uint32_t I, uint32_t E_local,
                       int32_t local_begin, uint32_t top_k, uint32_t T,
                       int32_t act_mode, float clamp_limit, int32_t pre_weight, bool f32_out,
                       int32_t compact_max_cnt, bool skewed_hot, const char* label) {
  std::mt19937 rng(12345 + H + I + act_mode * 17 + pre_weight * 31 + compact_max_cnt * 7);
  std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_int_distribution<int> sdist(121, 130);

  std::vector<uint16_t> x(T * H);
  for (auto& v : x) v = bf16_rne(xdist(rng));

  const uint32_t two_I = 2 * I;
  std::vector<uint8_t> w13(E_local * (H / 2) * two_I);
  std::vector<uint8_t> w13_s(E_local * (H / 32) * two_I);
  for (auto& v : w13) v = static_cast<uint8_t>(bdist(rng));
  for (auto& v : w13_s) v = static_cast<uint8_t>(sdist(rng));
  // Exercise E8M0 == 0 edge case on column 0 of expert 0, group 0.
  w13_s[0] = 0;

  std::vector<uint8_t> w2(E_local * (I / 2) * H);
  std::vector<uint8_t> w2_s(E_local * (I / 32) * H);
  for (auto& v : w2) v = static_cast<uint8_t>(bdist(rng));
  for (auto& v : w2_s) v = static_cast<uint8_t>(sdist(rng));
  w2_s[0] = 0;

  std::vector<uint16_t> lut = make_mxfp4_lut();

  std::vector<int32_t> topk_ids(T * top_k, -1);
  std::vector<float> topk_w(T * top_k, 0.0f);
  if (skewed_hot) {
    // Construct skewed routing hitting cnt=16+5 (21 on expert 0), cnt=7 (expert 1),
    // cnt=4, cnt=3, cnt=2, cnt=1, remote experts, -1 padding row, and 0.0f weight row.
    for (uint32_t t = 0; t < T; ++t) {
      if (t == T - 1) continue;  // Pure padding row (-1) -> exact +0.0f.
      for (uint32_t k = 0; k < top_k; ++k) {
        int32_t eid = -1;
        if (k == 0 && t < 21) {
          eid = local_begin + 0;  // 21 tokens -> groups of 16 + 5
        } else if (k == 1 && t < 7) {
          eid = local_begin + static_cast<int32_t>(std::min<uint32_t>(1, E_local - 1));  // cnt=7
        } else if (k == 1 && t >= 7 && t < 11) {
          eid = local_begin + static_cast<int32_t>(std::min<uint32_t>(2, E_local - 1));  // cnt=4
        } else if (k == 1 && t >= 11 && t < 14) {
          eid = local_begin + static_cast<int32_t>(std::min<uint32_t>(3, E_local - 1));  // cnt=3
        } else if (k == 1 && t >= 14 && t < 16) {
          eid = local_begin + static_cast<int32_t>(std::min<uint32_t>(4, E_local - 1));  // cnt=2
        } else if (k == 1 && t == 16) {
          eid = local_begin + static_cast<int32_t>(E_local - 1);  // cnt=1
        } else if (k == 0) {
          eid = local_begin + static_cast<int32_t>(E_local) + 2;  // remote expert
        }
        topk_ids[t * top_k + k] = eid;
        topk_w[t * top_k + k] =
            (t == T - 2) ? 0.0f : (0.15f + 0.07f * static_cast<float>((t + k) % 7));
      }
    }
  } else {
    // Construct routing hitting cnt=1, 2, 3, 4, non-local experts, -1 padding, and 0 weight.
    for (uint32_t t = 0; t < T; ++t) {
      if (t == T - 1) continue;  // Pure padding row (-1) -> must be exact +0.0f.
      for (uint32_t k = 0; k < top_k; ++k) {
        int32_t eid = -1;
        if (t < 4 && k == 0) {
          eid = local_begin + 0;  // cnt=4 group on local expert 0
        } else if (t < 7 && t >= 4 && k == 0) {
          eid = local_begin + 1;  // cnt=3 group on local expert 1
        } else if ((t == 0 || t == 1) && k == 1) {
          eid = local_begin + static_cast<int32_t>(std::min<uint32_t>(2, E_local - 1));  // cnt=2
        } else if (t == 2 && k == 1) {
          eid = local_begin + static_cast<int32_t>(E_local - 1);  // cnt=1
        } else if (k == 0) {
          eid = local_begin + static_cast<int32_t>(E_local) + 3;  // remote expert
        } else {
          eid = -1;
        }
        topk_ids[t * top_k + k] = eid;
        // Row T-2 has valid expert id but 0.0f routing weight -> exact +0.0f contribution.
        topk_w[t * top_k + k] =
            (t == T - 2) ? 0.0f : (0.15f + 0.1f * static_cast<float>((t + k) % 5));
      }
    }
  }

  const bool compact = compact_max_cnt > 0;
  const uint32_t max_pairs = T * top_k;
  const uint32_t max_groups =
      compact ? std::min<uint32_t>(max_pairs, E_local + max_pairs / static_cast<uint32_t>(compact_max_cnt))
              : max_pairs;
  const uint32_t scratch_len = E_local + 3 * max_pairs;
  const uint32_t i_pad = ((I + 63) / 64) * 64;
  const uint32_t h_pad = ((H + 63) / 64) * 64;
  const uint32_t pair_rows = compact ? max_pairs : (max_groups * 4);

  std::vector<int32_t> scratch(scratch_len, 0);
  std::vector<int32_t> group_meta(max_groups * 64, 0x5a5a5a5a);
  std::vector<int32_t> pair_map(T * top_k, -1);
  std::vector<uint16_t> inter_act(pair_rows * i_pad, 0);
  std::vector<float> pair_out(pair_rows * h_pad, 0.0f);
  std::vector<float> out_f32(T * H, -123.0f);
  std::vector<uint16_t> out_bf16(T * H, 0x1234);

  // 1) gk_moe_group_pairs_i32_v1 (8B legacy or 12B compact)
  struct GroupParams {
    int32_t local_begin;
    int32_t local_experts;
    int32_t max_cnt;
  } gp{local_begin, static_cast<int32_t>(E_local), compact ? compact_max_cnt : 4};
  {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(topk_ids.data(), DATA_I32, {top_k, T}),
        make_desc(scratch.data(), DATA_I32, {scratch_len}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(pair_map.data(), DATA_I32, {top_k, T}),
    };
    provider.run("gk_moe_group_pairs_i32_v1",
                 {make_tensor(DATA_I32, {top_k, T})},
                 {make_tensor(DATA_I32, {scratch_len}),
                  make_tensor(DATA_I32, {64, max_groups}),
                  make_tensor(DATA_I32, {top_k, T})},
                 d, &gp, compact ? 12u : 8u);
  }
  if (compact) {
    if (group_meta[62] != 1) throw std::runtime_error("compact marker missing");
    const int32_t ag = group_meta[63];
    if (ag <= 0 || static_cast<uint32_t>(ag) > max_groups)
      throw std::runtime_error("invalid compact active_groups");
    if (skewed_hot && (group_meta[1] != 16 || group_meta[64 + 1] != 5))
      throw std::runtime_error("skewed 21-token expert did not split into 16 + 5");
  } else {
    if (group_meta[62] != 0) throw std::runtime_error("legacy marker mismatch");
  }

  // 2) gk_moe_stream_up_act_mxfp4_lut_v1
  struct UpParams {
    int32_t act_mode;
    float clamp_limit;
    int32_t pre_weight;
  } up{act_mode, clamp_limit, pre_weight};
  {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(x.data(), DATA_BF16, {H, T}),
        make_desc(w13.data(), DATA_U8, {two_I, H / 2, E_local}),
        make_desc(w13_s.data(), DATA_U8, {two_I, H / 32, E_local}),
        make_desc(lut.data(), DATA_BF16, {512}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(topk_w.data(), DATA_F32, {top_k, T}),
        make_desc(inter_act.data(), DATA_BF16, {i_pad, pair_rows}),
    };
    provider.run("gk_moe_stream_up_act_mxfp4_lut_v1",
                 {make_tensor(DATA_BF16, {H, T}),
                  make_tensor(DATA_U8, {two_I, H / 2, E_local}),
                  make_tensor(DATA_U8, {two_I, H / 32, E_local}),
                  make_tensor(DATA_BF16, {512}),
                  make_tensor(DATA_I32, {64, max_groups}),
                  make_tensor(DATA_F32, {top_k, T})},
                 {make_tensor(DATA_BF16, {i_pad, pair_rows})},
                 d, &up, sizeof(up));
  }

  // 3) gk_moe_stream_down_acc_mxfp4_lut_v1
  struct DownParams {
    int32_t valid_inter;
    int32_t pre_weight;
  } dp{static_cast<int32_t>(I), pre_weight};
  {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(inter_act.data(), DATA_BF16, {i_pad, pair_rows}),
        make_desc(w2.data(), DATA_U8, {H, I / 2, E_local}),
        make_desc(w2_s.data(), DATA_U8, {H, I / 32, E_local}),
        make_desc(lut.data(), DATA_BF16, {512}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(topk_w.data(), DATA_F32, {top_k, T}),
        make_desc(pair_out.data(), DATA_F32, {h_pad, pair_rows}),
    };
    provider.run("gk_moe_stream_down_acc_mxfp4_lut_v1",
                 {make_tensor(DATA_BF16, {i_pad, pair_rows}),
                  make_tensor(DATA_U8, {H, I / 2, E_local}),
                  make_tensor(DATA_U8, {H, I / 32, E_local}),
                  make_tensor(DATA_BF16, {512}),
                  make_tensor(DATA_I32, {64, max_groups}),
                  make_tensor(DATA_F32, {top_k, T})},
                 {make_tensor(DATA_F32, {h_pad, pair_rows})},
                 d, &dp, sizeof(dp));
  }

  // 4) gk_moe_group_acc_{f32,bf16}_v1
  if (f32_out) {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(pair_out.data(), DATA_F32, {h_pad, pair_rows}),
        make_desc(pair_map.data(), DATA_I32, {top_k, T}),
        make_desc(out_f32.data(), DATA_F32, {H, T}),
    };
    provider.run("gk_moe_group_acc_f32_v1",
                 {make_tensor(DATA_F32, {h_pad, pair_rows}),
                  make_tensor(DATA_I32, {top_k, T})},
                 {make_tensor(DATA_F32, {H, T})}, d);
  } else {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(pair_out.data(), DATA_F32, {h_pad, pair_rows}),
        make_desc(pair_map.data(), DATA_I32, {top_k, T}),
        make_desc(out_bf16.data(), DATA_BF16, {H, T}),
    };
    provider.run("gk_moe_group_acc_bf16_v1",
                 {make_tensor(DATA_F32, {h_pad, pair_rows}),
                  make_tensor(DATA_I32, {top_k, T})},
                 {make_tensor(DATA_BF16, {H, T})}, d);
  }

  // Exact FP64 reference (with BF16 intermediate rounding matching kernel contract).
  double max_rel_l2 = 0.0;
  for (uint32_t t = 0; t < T; ++t) {
    std::vector<double> ref(H, 0.0);
    for (uint32_t k = 0; k < top_k; ++k) {
      int32_t eid = topk_ids[t * top_k + k];
      int32_t le = eid - local_begin;
      if (eid < 0 || le < 0 || le >= static_cast<int32_t>(E_local)) continue;
      double rw = topk_w[t * top_k + k];
      std::vector<float> act_bf(I, 0.0f);
      for (uint32_t i = 0; i < I; ++i) {
        double gsum = 0.0, usum = 0.0;
        for (uint32_t kg = 0; kg < H / 32; ++kg) {
          double sg = e8m0_to_f64(w13_s[(le * (H / 32) + kg) * two_I + i]);
          double su = e8m0_to_f64(w13_s[(le * (H / 32) + kg) * two_I + (I + i)]);
          double gp = 0.0, up_p = 0.0;
          for (uint32_t j = 0; j < 16; ++j) {
            uint32_t kp = kg * 16 + j;
            uint8_t bg = w13[(le * (H / 2) + kp) * two_I + i];
            uint8_t bu = w13[(le * (H / 2) + kp) * two_I + (I + i)];
            double xe = bf16_to_f32(x[t * H + 2 * kp]);
            double xo = bf16_to_f32(x[t * H + 2 * kp + 1]);
            gp += kE2M1[bg & 15] * xe + kE2M1[bg >> 4] * xo;
            up_p += kE2M1[bu & 15] * xe + kE2M1[bu >> 4] * xo;
          }
          gsum += gp * sg;
          usum += up_p * su;
        }
        double a = ref_gated_act(gsum, usum, act_mode, clamp_limit, rw, pre_weight);
        act_bf[i] = bf16_to_f32(bf16_rne(static_cast<float>(a)));
      }
      for (uint32_t h = 0; h < H; ++h) {
        double dsum = 0.0;
        for (uint32_t kg = 0; kg < I / 32; ++kg) {
          double sd = e8m0_to_f64(w2_s[(le * (I / 32) + kg) * H + h]);
          double dp_acc = 0.0;
          for (uint32_t j = 0; j < 16; ++j) {
            uint32_t kp = kg * 16 + j;
            uint8_t bd = w2[(le * (I / 2) + kp) * H + h];
            dp_acc += kE2M1[bd & 15] * act_bf[2 * kp] + kE2M1[bd >> 4] * act_bf[2 * kp + 1];
          }
          dsum += dp_acc * sd;
        }
        ref[h] += pre_weight ? dsum : (dsum * rw);
      }
    }

    double err2 = 0.0, ref2 = 0.0;
    for (uint32_t h = 0; h < H; ++h) {
      double got = f32_out ? static_cast<double>(out_f32[t * H + h])
                           : static_cast<double>(bf16_to_f32(out_bf16[t * H + h]));
      if (t == T - 1 || t == T - 2) {
        if (got != 0.0) {
          throw std::runtime_error(std::string(label) + ": zero/pad row non-zero at t=" +
                                   std::to_string(t) + " h=" + std::to_string(h) +
                                   " got=" + std::to_string(got));
        }
        if (f32_out && std::bit_cast<uint32_t>(out_f32[t * H + h]) != 0U) {
          throw std::runtime_error(std::string(label) + ": zero/pad row not exact +0.0f");
        }
      }
      double diff = got - ref[h];
      err2 += diff * diff;
      ref2 += ref[h] * ref[h];
    }
    if (ref2 > 0.0) {
      max_rel_l2 = std::max(max_rel_l2, std::sqrt(err2 / ref2));
    }
  }
  const double limit = f32_out ? 1e-6 : 3e-3;
  std::cout << label << " max_row_rel_l2=" << max_rel_l2 << " (limit=" << limit << ")\n";
  if (!(max_rel_l2 <= limit)) {
    throw std::runtime_error(std::string(label) + ": max_row_rel_l2 exceeded limit");
  }
}

void test_compact_empty(const Provider& provider) {
  constexpr uint32_t H = 256, I = 256, E_local = 4, top_k = 3, T = 2;
  constexpr uint32_t max_pairs = T * top_k;  // 6 (non-multiple of 4!)
  constexpr uint32_t max_groups = 4;
  constexpr uint32_t scratch_len = E_local + 3 * max_pairs;
  std::vector<uint16_t> x(T * H, 0x3f80);
  std::vector<uint8_t> w13(E_local * (H / 2) * (2 * I), 0), w13_s(E_local * (H / 32) * (2 * I), 127);
  std::vector<uint8_t> w2(E_local * (I / 2) * H, 0), w2_s(E_local * (I / 32) * H, 127);
  std::vector<uint16_t> lut = make_mxfp4_lut();
  std::vector<int32_t> topk_ids(max_pairs, -1);  // zero local hits
  std::vector<float> topk_w(max_pairs, 1.0f);
  std::vector<int32_t> scratch(scratch_len, 0);
  std::vector<int32_t> group_meta(max_groups * 64, 0x5a5a5a5a);
  std::vector<int32_t> pair_map(max_pairs, 99);
  std::vector<uint16_t> inter_act(max_pairs * I, 0);
  std::vector<float> pair_out(max_pairs * H, 0.0f);
  std::vector<float> out_f32(T * H, -1.0f);

  struct { int32_t local_begin, local_experts, max_cnt; } gp{10, static_cast<int32_t>(E_local), 16};
  {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(topk_ids.data(), DATA_I32, {top_k, T}),
        make_desc(scratch.data(), DATA_I32, {scratch_len}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(pair_map.data(), DATA_I32, {top_k, T}),
    };
    provider.run("gk_moe_group_pairs_i32_v1",
                 {make_tensor(DATA_I32, {top_k, T})},
                 {make_tensor(DATA_I32, {scratch_len}), make_tensor(DATA_I32, {64, max_groups}),
                  make_tensor(DATA_I32, {top_k, T})},
                 d, &gp, sizeof(gp));
  }
  if (group_meta[62] != 1 || group_meta[63] != 0)
    throw std::runtime_error("compact empty active_groups != 0");
  struct { int32_t act_mode; float clamp_limit; int32_t pre_weight; } up{3, 10.0f, 1};
  {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(x.data(), DATA_BF16, {H, T}),
        make_desc(w13.data(), DATA_U8, {2 * I, H / 2, E_local}),
        make_desc(w13_s.data(), DATA_U8, {2 * I, H / 32, E_local}),
        make_desc(lut.data(), DATA_BF16, {512}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(topk_w.data(), DATA_F32, {top_k, T}),
        make_desc(inter_act.data(), DATA_BF16, {I, max_pairs}),
    };
    provider.run("gk_moe_stream_up_act_mxfp4_lut_v1",
                 {make_tensor(DATA_BF16, {H, T}), make_tensor(DATA_U8, {2 * I, H / 2, E_local}),
                  make_tensor(DATA_U8, {2 * I, H / 32, E_local}), make_tensor(DATA_BF16, {512}),
                  make_tensor(DATA_I32, {64, max_groups}), make_tensor(DATA_F32, {top_k, T})},
                 {make_tensor(DATA_BF16, {I, max_pairs})}, d, &up, sizeof(up));
  }
  struct { int32_t valid_inter, pre_weight; } dp{static_cast<int32_t>(I), 1};
  {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(inter_act.data(), DATA_BF16, {I, max_pairs}),
        make_desc(w2.data(), DATA_U8, {H, I / 2, E_local}),
        make_desc(w2_s.data(), DATA_U8, {H, I / 32, E_local}),
        make_desc(lut.data(), DATA_BF16, {512}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(topk_w.data(), DATA_F32, {top_k, T}),
        make_desc(pair_out.data(), DATA_F32, {H, max_pairs}),
    };
    provider.run("gk_moe_stream_down_acc_mxfp4_lut_v1",
                 {make_tensor(DATA_BF16, {I, max_pairs}), make_tensor(DATA_U8, {H, I / 2, E_local}),
                  make_tensor(DATA_U8, {H, I / 32, E_local}), make_tensor(DATA_BF16, {512}),
                  make_tensor(DATA_I32, {64, max_groups}), make_tensor(DATA_F32, {top_k, T})},
                 {make_tensor(DATA_F32, {H, max_pairs})}, d, &dp, sizeof(dp));
  }
  {
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(pair_out.data(), DATA_F32, {H, max_pairs}),
        make_desc(pair_map.data(), DATA_I32, {top_k, T}),
        make_desc(out_f32.data(), DATA_F32, {H, T}),
    };
    provider.run("gk_moe_group_acc_f32_v1",
                 {make_tensor(DATA_F32, {H, max_pairs}), make_tensor(DATA_I32, {top_k, T})},
                 {make_tensor(DATA_F32, {H, T})}, d);
  }
  for (float v : out_f32) {
    if (std::bit_cast<uint32_t>(v) != 0U)
      throw std::runtime_error("compact empty output not exact +0.0f");
  }
  std::cout << "compact_empty_zero_active: PASS\n";
}

void test_dequant_3d_lut(const Provider& provider, uint32_t N, uint32_t K, const char* label) {
  const uint32_t E_local = 3;
  const uint32_t eb = 4;
  const uint32_t cap_pad = 64;
  std::mt19937 rng(999 + N);
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_int_distribution<int> sdist(110, 145);

  std::vector<uint8_t> packed(E_local * (K / 2) * N);
  std::vector<uint8_t> scales(E_local * (K / 32) * N);
  for (auto& v : packed) v = static_cast<uint8_t>(bdist(rng));
  for (auto& v : scales) v = static_cast<uint8_t>(sdist(rng));
  std::vector<uint16_t> lut = make_mxfp4_lut();
  std::vector<int32_t> tile_experts(cap_pad, -1);
  tile_experts[1] = 2;
  tile_experts[2] = -1;
  tile_experts[3] = 0;
  tile_experts[4] = 1;
  std::vector<uint16_t> dst(eb * K * N, 0x5555);

  struct Params {
    int32_t tile_offset;
    int32_t tile_tag;
  } p{1, 7};
  std::vector<tpc_tests::TensorDesc2> d{
      make_desc(packed.data(), DATA_U8, {N, K / 2, E_local}),
      make_desc(scales.data(), DATA_U8, {N, K / 32, E_local}),
      make_desc(lut.data(), DATA_BF16, {512}),
      make_desc(tile_experts.data(), DATA_I32, {cap_pad}),
      make_desc(dst.data(), DATA_BF16, {N, K, eb}),
  };
  provider.run("gk_mxfp4_dequant_3d_lut_bf16_v1",
               {make_tensor(DATA_U8, {N, K / 2, E_local}),
                make_tensor(DATA_U8, {N, K / 32, E_local}),
                make_tensor(DATA_BF16, {512}),
                make_tensor(DATA_I32, {cap_pad})},
               {make_tensor(DATA_BF16, {N, K, eb})}, d, &p, sizeof(p));

  uint64_t mismatches = 0;
  for (uint32_t b = 0; b < eb; ++b) {
    int32_t le = tile_experts[1 + b];
    for (uint32_t k = 0; k < K; ++k) {
      for (uint32_t n = 0; n < N; ++n) {
        uint16_t got = dst[(b * K + k) * N + n];
        uint16_t ref = 0;
        if (le >= 0) {
          uint8_t byte = packed[(le * (K / 2) + (k / 2)) * N + n];
          float nib = kE2M1[(k & 1) ? (byte >> 4) : (byte & 15)];
          double sc = e8m0_to_f64(scales[(le * (K / 32) + (k / 32)) * N + n]);
          ref = bf16_rne(static_cast<float>(nib * sc));
        }
        // Treat +0 and -0 as equal for zero nibbles.
        if (got != ref && !(bf16_to_f32(got) == 0.0f && bf16_to_f32(ref) == 0.0f)) {
          ++mismatches;
        }
      }
    }
  }
  std::cout << label << " mismatches=" << mismatches << "\n";
  if (mismatches != 0) throw std::runtime_error(std::string(label) + ": dequant mismatch");
}

uint8_t ref_f8_143_rne(float x) {
  const uint32_t sign = std::signbit(x) ? 0x80u : 0u;
  float ax = std::fabs(x);
  if (ax > 240.0f) ax = 240.0f;
  if (ax < 0.015625f) {
    int m = static_cast<int>(std::nearbyint(ax * 512.0f));
    if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | static_cast<uint32_t>(m));
  }
  int e = 0;
  float frac = std::frexp(ax, &e);
  int exp_u = (e - 1) + 7;
  int m = static_cast<int>(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
  if (m == 8) {
    m = 0;
    ++exp_u;
  }
  if (exp_u > 14) {
    exp_u = 14;
    m = 7;
  }
  return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_u) << 3) |
                              static_cast<uint32_t>(m));
}

void test_dequant_3d_lut_fp8(const Provider& provider, uint32_t N, uint32_t K, const char* label) {
  const uint32_t E_local = 3;
  const uint32_t eb = 5;
  const uint32_t cap_pad = 64;
  std::mt19937 rng(1999 + N);
  std::uniform_int_distribution<int> bdist(0, 255);
  std::uniform_int_distribution<int> rdist(-9, 5);

  std::vector<uint8_t> packed(E_local * (K / 2) * N);
  std::vector<uint8_t> scales(E_local * (K / 32) * N);
  std::vector<uint8_t> col_exp(E_local * N);
  // Distinct per-column values + full rel_exp range [-9..+5] + extreme saturation (+20) & underflow (-200).
  for (uint32_t le = 0; le < E_local; ++le) {
    for (uint32_t n = 0; n < N; ++n) {
      const uint8_t ce = static_cast<uint8_t>(115 + ((n * 3 + le * 7) % 25));
      col_exp[le * N + n] = ce;
      for (uint32_t kg = 0; kg < K / 32; ++kg) {
        int rel = rdist(rng);
        if (le == 0 && kg == 0 && n == 0) rel = 20;      // extreme overflow -> saturate <= 240, 0 -> 0
        if (le == 0 && kg == 0 && n == 1) rel = -200;    // extreme underflow -> flush to 0
        int sv = std::clamp(static_cast<int>(ce) + rel, 0, 254);
        scales[(le * (K / 32) + kg) * N + n] = static_cast<uint8_t>(sv);
      }
      for (uint32_t kp = 0; kp < K / 2; ++kp) {
        uint8_t v = static_cast<uint8_t>(bdist(rng));
        // Force distinct column-dependent bytes on kp==0 to catch any lane permutation bugs (P-RT-225).
        if (kp == 0) v = static_cast<uint8_t>((n * 13 + le * 29 + 1) & 0xffu);
        if (le == 0 && kp == 0 && n == 0) v = 0x70;  // low=0.0 (must stay 0, not NaN!), high=6.0 (must clip to 240)
        packed[(le * (K / 2) + kp) * N + n] = v;
      }
    }
  }
  std::vector<uint16_t> lut = make_mxfp4_lut();
  std::vector<int32_t> tile_experts(cap_pad, -1);
  tile_experts[1] = 2;
  tile_experts[2] = -1;       // negative empty tile
  tile_experts[3] = 0;
  tile_experts[4] = 1;
  tile_experts[5] = E_local;  // >= E_local empty tile
  std::vector<uint8_t> dst(eb * K * N, 0x55);

  struct Params {
    int32_t tile_offset;
    int32_t tile_tag;
  } p{1, 11};
  std::vector<tpc_tests::TensorDesc2> d{
      make_desc(packed.data(), DATA_U8, {N, K / 2, E_local}),
      make_desc(scales.data(), DATA_U8, {N, K / 32, E_local}),
      make_desc(lut.data(), DATA_BF16, {512}),
      make_desc(tile_experts.data(), DATA_I32, {cap_pad}),
      make_desc(col_exp.data(), DATA_U8, {N, E_local}),
      make_desc(dst.data(), DATA_F8_143, {N, K, eb}),
  };
  provider.run("gk_mxfp4_dequant_3d_lut_fp8_v1",
               {make_tensor(DATA_U8, {N, K / 2, E_local}),
                make_tensor(DATA_U8, {N, K / 32, E_local}),
                make_tensor(DATA_BF16, {512}),
                make_tensor(DATA_I32, {cap_pad}),
                make_tensor(DATA_U8, {N, E_local})},
               {make_tensor(DATA_F8_143, {N, K, eb})}, d, &p, sizeof(p));

  uint64_t mismatches = 0;
  for (uint32_t b = 0; b < eb; ++b) {
    const int32_t le = tile_experts[1 + b];
    const bool active = (le >= 0 && le < static_cast<int32_t>(E_local));
    for (uint32_t k = 0; k < K; ++k) {
      for (uint32_t n = 0; n < N; ++n) {
        const uint8_t got = dst[(b * K + k) * N + n];
        uint8_t ref = 0;
        if (active) {
          const uint8_t byte = packed[(le * (K / 2) + (k / 2)) * N + n];
          const float nib = kE2M1[(k & 1) ? (byte >> 4) : (byte & 15)];
          const int rel = static_cast<int>(scales[(le * (K / 32) + (k / 32)) * N + n]) -
                          static_cast<int>(col_exp[le * N + n]);
          const int clamped = std::clamp(rel + 127, 0, 138);
          const float sc = (clamped == 0) ? 0.0f : std::ldexp(1.0f, clamped - 127);
          const float prod = bf16_to_f32(bf16_rne(nib * sc));
          ref = ref_f8_143_rne(prod);
        }
        // Treat +0 (0x00) and -0 (0x80) as equal for zero nibbles.
        if (got != ref && !(((got & 0x7fu) == 0) && ((ref & 0x7fu) == 0))) {
          if (mismatches < 8) {
            std::cerr << label << " mismatch b=" << b << " k=" << k << " n=" << n
                      << " got=0x" << std::hex << static_cast<int>(got)
                      << " ref=0x" << static_cast<int>(ref) << std::dec << "\n";
          }
          ++mismatches;
        }
      }
    }
  }
  std::cout << label << " mismatches=" << mismatches << "\n";
  if (mismatches != 0) throw std::runtime_error(std::string(label) + ": fp8 dequant mismatch");
}

void test_glue_rejects(const Provider& provider) {
  struct UpParams { int32_t act_mode; float clamp_limit; int32_t pre_weight; };
  // Bad act_mode=4 rejected
  UpParams bad_act{4, 10.0f, 1};
  if (provider.query("gk_moe_stream_up_act_mxfp4_lut_v1",
                     {make_tensor(DATA_BF16, {256, 4}), make_tensor(DATA_U8, {512, 128, 2}),
                      make_tensor(DATA_U8, {512, 8, 2}), make_tensor(DATA_BF16, {512}),
                      make_tensor(DATA_I32, {64, 8}), make_tensor(DATA_F32, {2, 4})},
                     {make_tensor(DATA_BF16, {256, 32})}, &bad_act, sizeof(bad_act)) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("glue failed to reject bad act_mode");
  // Non-32-aligned hidden rejected
  UpParams ok_act{3, 10.0f, 1};
  if (provider.query("gk_moe_stream_up_act_mxfp4_lut_v1",
                     {make_tensor(DATA_BF16, {144, 4}), make_tensor(DATA_U8, {512, 72, 2}),
                      make_tensor(DATA_U8, {512, 4, 2}), make_tensor(DATA_BF16, {512}),
                      make_tensor(DATA_I32, {64, 8}), make_tensor(DATA_F32, {2, 4})},
                     {make_tensor(DATA_BF16, {256, 32})}, &ok_act, sizeof(ok_act)) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("glue failed to reject non-32-aligned hidden");
  // Wrong LUT size rejected
  if (provider.query("gk_moe_stream_up_act_mxfp4_lut_v1",
                     {make_tensor(DATA_BF16, {256, 4}), make_tensor(DATA_U8, {512, 128, 2}),
                      make_tensor(DATA_U8, {512, 8, 2}), make_tensor(DATA_BF16, {256}),
                      make_tensor(DATA_I32, {64, 8}), make_tensor(DATA_F32, {2, 4})},
                     {make_tensor(DATA_BF16, {256, 32})}, &ok_act, sizeof(ok_act)) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("glue failed to reject bad LUT size");
  // Compact 12B moe_group_pairs max_cnt bounds (accept 1 & 16; reject 0 & 17)
  struct { int32_t b, e, m; } gp_ok{0, 4, 16}, gp_lo{0, 4, 0}, gp_hi{0, 4, 17};
  if (provider.query("gk_moe_group_pairs_i32_v1", {make_tensor(DATA_I32, {2, 4})},
                     {make_tensor(DATA_I32, {28}), make_tensor(DATA_I32, {64, 4}),
                      make_tensor(DATA_I32, {2, 4})}, &gp_ok, sizeof(gp_ok)) !=
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("group_pairs rejected valid compact 12B max_cnt=16");
  if (provider.query("gk_moe_group_pairs_i32_v1", {make_tensor(DATA_I32, {2, 4})},
                     {make_tensor(DATA_I32, {28}), make_tensor(DATA_I32, {64, 4}),
                      make_tensor(DATA_I32, {2, 4})}, &gp_lo, sizeof(gp_lo)) !=
      GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
    throw std::runtime_error("group_pairs accepted max_cnt=0");
  if (provider.query("gk_moe_group_pairs_i32_v1", {make_tensor(DATA_I32, {2, 4})},
                     {make_tensor(DATA_I32, {28}), make_tensor(DATA_I32, {64, 4}),
                      make_tensor(DATA_I32, {2, 4})}, &gp_hi, sizeof(gp_hi)) !=
      GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
    throw std::runtime_error("group_pairs accepted max_cnt=17");
  // dequant_3d_lut_fp8 rejects wrong col_exp shape, wrong dst dtype, and OOB tile_offset
  struct { int32_t off, tag; } dq_ok{0, 0}, dq_oob{13, 0};
  if (provider.query("gk_mxfp4_dequant_3d_lut_fp8_v1",
                     {make_tensor(DATA_U8, {512, 128, 4}), make_tensor(DATA_U8, {512, 8, 4}),
                      make_tensor(DATA_BF16, {512}), make_tensor(DATA_I32, {16}),
                      make_tensor(DATA_U8, {256, 4})},
                     {make_tensor(DATA_F8_143, {512, 256, 4})}, &dq_ok, sizeof(dq_ok)) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("dequant_3d_lut_fp8 accepted wrong col_exp N");
  if (provider.query("gk_mxfp4_dequant_3d_lut_fp8_v1",
                     {make_tensor(DATA_U8, {512, 128, 4}), make_tensor(DATA_U8, {512, 8, 4}),
                      make_tensor(DATA_BF16, {512}), make_tensor(DATA_I32, {16}),
                      make_tensor(DATA_U8, {512, 4})},
                     {make_tensor(DATA_BF16, {512, 256, 4})}, &dq_ok, sizeof(dq_ok)) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("dequant_3d_lut_fp8 accepted BF16 output");
  if (provider.query("gk_mxfp4_dequant_3d_lut_fp8_v1",
                     {make_tensor(DATA_U8, {512, 128, 4}), make_tensor(DATA_U8, {512, 8, 4}),
                      make_tensor(DATA_BF16, {512}), make_tensor(DATA_I32, {16}),
                      make_tensor(DATA_U8, {512, 4})},
                     {make_tensor(DATA_F8_143, {512, 256, 4})}, &dq_oob, sizeof(dq_oob)) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("dequant_3d_lut_fp8 accepted OOB tile_offset");

  // col_exp_u8 rejects wrong output shape and non-zero params
  if (provider.query("gk_mxfp4_col_exp_u8_v1", {make_tensor(DATA_U8, {512, 8, 4})},
                     {make_tensor(DATA_U8, {256, 4})}) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("col_exp_u8 accepted mismatched N");
  int32_t dummy_p = 0;
  if (provider.query("gk_mxfp4_col_exp_u8_v1", {make_tensor(DATA_U8, {512, 8, 4})},
                     {make_tensor(DATA_U8, {512, 4})}, &dummy_p, sizeof(dummy_p)) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("col_exp_u8 accepted non-zero params");

  // moe_scale_act_quant_fp8 rejects bad act_mode, non-pow2 p_cap, non-64-aligned I, bad chunk_mme, OOB tile_offset, small stripe_counts/etb
  struct SaqP { int32_t act_mode; float clamp_limit; int32_t p_cap; int32_t tile_offset; };
  SaqP saq_bad_mode{4, 10.0f, 4, 0}, saq_np2{3, 10.0f, 3, 0}, saq_ok{3, 10.0f, 4, 0}, saq_oob{3, 10.0f, 4, 5};
  if (provider.query("gk_moe_scale_act_quant_fp8_v1",
                     {make_tensor(DATA_BF16, {512, 16}), make_tensor(DATA_F32, {64, 8}),
                      make_tensor(DATA_I32, {32}), make_tensor(DATA_U8, {512, 4}),
                      make_tensor(DATA_I32, {8}), make_tensor(DATA_I32, {64, 2}),
                      make_tensor(DATA_I32, {64})},
                     {make_tensor(DATA_F8_143, {256, 16}), make_tensor(DATA_F32, {64, 16})},
                     &saq_bad_mode, sizeof(saq_bad_mode)) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("moe_scale_act_quant_fp8 accepted act_mode=4");
  if (provider.query("gk_moe_scale_act_quant_fp8_v1",
                     {make_tensor(DATA_BF16, {512, 12}), make_tensor(DATA_F32, {64, 8}),
                      make_tensor(DATA_I32, {24}), make_tensor(DATA_U8, {512, 4}),
                      make_tensor(DATA_I32, {8}), make_tensor(DATA_I32, {64, 2}),
                      make_tensor(DATA_I32, {64})},
                     {make_tensor(DATA_F8_143, {256, 12}), make_tensor(DATA_F32, {64, 12})},
                     &saq_np2, sizeof(saq_np2)) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("moe_scale_act_quant_fp8 accepted non-power-of-2 p_cap=3");
  if (provider.query("gk_moe_scale_act_quant_fp8_v1",
                     {make_tensor(DATA_BF16, {192, 16}), make_tensor(DATA_F32, {64, 8}),
                      make_tensor(DATA_I32, {32}), make_tensor(DATA_U8, {192, 4}),
                      make_tensor(DATA_I32, {8}), make_tensor(DATA_I32, {64, 2}),
                      make_tensor(DATA_I32, {64})},
                     {make_tensor(DATA_F8_143, {96, 16}), make_tensor(DATA_F32, {64, 16})},
                     &saq_ok, sizeof(saq_ok)) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("moe_scale_act_quant_fp8 accepted non-64-aligned I=96");
  if (provider.query("gk_moe_scale_act_quant_fp8_v1",
                     {make_tensor(DATA_BF16, {512, 14}), make_tensor(DATA_F32, {64, 8}),
                      make_tensor(DATA_I32, {32}), make_tensor(DATA_U8, {512, 4}),
                      make_tensor(DATA_I32, {8}), make_tensor(DATA_I32, {64, 2}),
                      make_tensor(DATA_I32, {64})},
                     {make_tensor(DATA_F8_143, {256, 14}), make_tensor(DATA_F32, {64, 14})},
                     &saq_ok, sizeof(saq_ok)) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("moe_scale_act_quant_fp8 accepted chunk_mme % p_cap != 0");
  if (provider.query("gk_moe_scale_act_quant_fp8_v1",
                     {make_tensor(DATA_BF16, {512, 16}), make_tensor(DATA_F32, {64, 8}),
                      make_tensor(DATA_I32, {32}), make_tensor(DATA_U8, {512, 4}),
                      make_tensor(DATA_I32, {8}), make_tensor(DATA_I32, {64, 2}),
                      make_tensor(DATA_I32, {64})},
                     {make_tensor(DATA_F8_143, {256, 16}), make_tensor(DATA_F32, {64, 16})},
                     &saq_oob, sizeof(saq_oob)) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("moe_scale_act_quant_fp8 accepted OOB tile_offset");
  if (provider.query("gk_moe_scale_act_quant_fp8_v1",
                     {make_tensor(DATA_BF16, {512, 16}), make_tensor(DATA_F32, {64, 8}),
                      make_tensor(DATA_I32, {32}), make_tensor(DATA_U8, {512, 4}),
                      make_tensor(DATA_I32, {8}), make_tensor(DATA_I32, {2, 2}),
                      make_tensor(DATA_I32, {64})},
                     {make_tensor(DATA_F8_143, {256, 16}), make_tensor(DATA_F32, {64, 16})},
                     &saq_ok, sizeof(saq_ok)) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("moe_scale_act_quant_fp8 accepted too-small stripe_counts");
  if (provider.query("gk_moe_scale_act_quant_fp8_v1",
                     {make_tensor(DATA_BF16, {512, 16}), make_tensor(DATA_F32, {64, 8}),
                      make_tensor(DATA_I32, {32}), make_tensor(DATA_U8, {512, 4}),
                      make_tensor(DATA_I32, {8}), make_tensor(DATA_I32, {64, 2}),
                      make_tensor(DATA_I32, {4})},
                     {make_tensor(DATA_F8_143, {256, 16}), make_tensor(DATA_F32, {64, 16})},
                     &saq_ok, sizeof(saq_ok)) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("moe_scale_act_quant_fp8 accepted too-small expert_tile_base");

  // moe_final_acc_scaled_{f32,bf16} reject non-pow2 p_cap, OOB total_mme, small tile_experts
  struct FacP { int32_t total_mme; int32_t p_cap; };
  FacP fac_np2{32, 3}, fac_oob{36, 4}, fac_ok{32, 4};
  for (const char* guid : {"gk_moe_final_acc_scaled_f32_v1", "gk_moe_final_acc_scaled_bf16_v1"}) {
    const auto out_dt = (std::strcmp(guid, "gk_moe_final_acc_scaled_f32_v1") == 0) ? DATA_F32 : DATA_BF16;
    if (provider.query(guid,
                       {make_tensor(DATA_BF16, {512, 32}), make_tensor(DATA_F32, {64, 32}),
                        make_tensor(DATA_U8, {512, 4}), make_tensor(DATA_I32, {8}),
                        make_tensor(DATA_I32, {6, 8}), make_tensor(DATA_F32, {6, 8})},
                       {make_tensor(out_dt, {512, 8})}, &fac_np2, sizeof(fac_np2)) ==
        GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error(std::string(guid) + " accepted non-power-of-2 p_cap");
    if (provider.query(guid,
                       {make_tensor(DATA_BF16, {512, 32}), make_tensor(DATA_F32, {64, 32}),
                        make_tensor(DATA_U8, {512, 4}), make_tensor(DATA_I32, {12}),
                        make_tensor(DATA_I32, {6, 8}), make_tensor(DATA_F32, {6, 8})},
                       {make_tensor(out_dt, {512, 8})}, &fac_oob, sizeof(fac_oob)) ==
        GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error(std::string(guid) + " accepted total_mme > mo_rows");
    if (provider.query(guid,
                       {make_tensor(DATA_BF16, {512, 32}), make_tensor(DATA_F32, {64, 32}),
                        make_tensor(DATA_U8, {512, 4}), make_tensor(DATA_I32, {4}),
                        make_tensor(DATA_I32, {6, 8}), make_tensor(DATA_F32, {6, 8})},
                       {make_tensor(out_dt, {512, 8})}, &fac_ok, sizeof(fac_ok)) ==
        GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error(std::string(guid) + " accepted too-small tile_experts");
  }

  // fp8_row_quant_bf16 rejects non-128-aligned K, K > 32768, bad max_val / param size, wrong output dtype
  if (provider.query("gk_fp8_row_quant_bf16_v1", {make_tensor(DATA_BF16, {192, 4})},
                     {make_tensor(DATA_F8_143, {192, 4}), make_tensor(DATA_F32, {64, 4})}) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("fp8_row_quant_bf16 accepted K=192");
  if (provider.query("gk_fp8_row_quant_bf16_v1", {make_tensor(DATA_BF16, {32896, 4})},
                     {make_tensor(DATA_F8_143, {32896, 4}), make_tensor(DATA_F32, {64, 4})}) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("fp8_row_quant_bf16 accepted K=32896 > 32768");
  for (float bad_mv : {0.0f, -1.0f, 241.0f, std::numeric_limits<float>::quiet_NaN()}) {
    if (provider.query("gk_fp8_row_quant_bf16_v1", {make_tensor(DATA_BF16, {512, 4})},
                       {make_tensor(DATA_F8_143, {512, 4}), make_tensor(DATA_F32, {64, 4})},
                       &bad_mv, sizeof(bad_mv)) == GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error("fp8_row_quant_bf16 accepted invalid max_val");
  }
  uint64_t bad_sz = 0;
  if (provider.query("gk_fp8_row_quant_bf16_v1", {make_tensor(DATA_BF16, {512, 4})},
                     {make_tensor(DATA_F8_143, {512, 4}), make_tensor(DATA_F32, {64, 4})},
                     &bad_sz, sizeof(bad_sz)) == GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("fp8_row_quant_bf16 accepted 8B params");
  float ok_mv = 224.0f;
  if (provider.query("gk_fp8_row_quant_bf16_v1", {make_tensor(DATA_BF16, {512, 4})},
                     {make_tensor(DATA_F8_143, {512, 4}), make_tensor(DATA_F32, {64, 4})},
                     &ok_mv, sizeof(ok_mv)) != GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("fp8_row_quant_bf16 rejected valid max_val=224.0f");
  if (provider.query("gk_fp8_row_quant_bf16_v1", {make_tensor(DATA_BF16, {512, 4})},
                     {make_tensor(DATA_BF16, {512, 4}), make_tensor(DATA_F32, {64, 4})}) ==
      GLUE_INSUFFICIENT_ELF_BUFFER)
    throw std::runtime_error("fp8_row_quant_bf16 accepted BF16 output");

  // fp8_row_col_scale_{bf16,bias_bf16} accept M > 8192 and reject non-128 N, bad shapes, non-zero params
  for (bool has_bias : {false, true}) {
    const char* guid = has_bias ? "gk_fp8_row_col_scale_bias_bf16_v1" : "gk_fp8_row_col_scale_bf16_v1";
    auto make_ins = [&](uint64_t n, uint64_t m, uint64_t rs0 = 64, uint64_t w_n = 0) {
      if (!w_n) w_n = n;
      std::vector<Tensor> v{make_tensor(DATA_BF16, {n, m}), make_tensor(DATA_F32, {rs0, m}),
                            make_tensor(DATA_F32, {w_n})};
      if (has_bias) v.push_back(make_tensor(DATA_F32, {w_n}));
      return v;
    };
    if (provider.query(guid, make_ins(512, 16384), {make_tensor(DATA_BF16, {512, 16384})}) !=
        GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error(std::string(guid) + " rejected M=16384 > 8192");
    if (provider.query(guid, make_ins(192, 8), {make_tensor(DATA_BF16, {192, 8})}) ==
        GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error(std::string(guid) + " accepted N=192");
    if (provider.query(guid, make_ins(256, 8, 1), {make_tensor(DATA_BF16, {256, 8})}) ==
        GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error(std::string(guid) + " accepted x_row_scale width=1");
    if (provider.query(guid, make_ins(256, 8, 64, 128), {make_tensor(DATA_BF16, {256, 8})}) ==
        GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error(std::string(guid) + " accepted mismatched w_col_scale");
    if (provider.query(guid, make_ins(256, 8), {make_tensor(DATA_BF16, {256, 8})},
                       &dummy_p, sizeof(dummy_p)) == GLUE_INSUFFICIENT_ELF_BUFFER)
      throw std::runtime_error(std::string(guid) + " accepted non-zero params");
  }
}

float f8_143_to_f32(uint8_t b) {
  const float sign = (b & 0x80u) ? -1.0f : 1.0f;
  const int exp = (b >> 3) & 0xf;
  const int man = b & 0x7;
  if (exp == 0) return sign * std::ldexp(static_cast<float>(man), -9);
  return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
}

void test_fp8_3d_mme_pipeline(const Provider& provider, uint32_t H, uint32_t I, uint32_t E_local,
                              uint32_t p_cap, uint32_t n_tiles, uint32_t chunk_tiles,
                              uint32_t top_k, uint32_t T, int32_t act_mode, float clamp_limit,
                              bool f32_out, const char* label) {
  std::mt19937 rng(4242 + H * 3 + I * 5 + act_mode * 19 + (f32_out ? 1 : 0));
  std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
  std::uniform_int_distribution<int> bdist(0, 255);
  // Realistic neural-network MXFP4 scale range (2^-10 .. 2^-1, per-column span <= 5)
  // so gate/up pre-activations sit in O(1..8) rather than +/-40,000 step-function saturation.
  std::uniform_int_distribution<int> base_sdist(117, 121);
  std::uniform_int_distribution<int> delta_sdist(0, 5);

  const uint32_t two_I = 2 * I;
  const uint32_t total_mme = n_tiles * p_cap;
  std::vector<uint16_t> x_bf16(T * H);
  for (auto& v : x_bf16) v = bf16_rne(xdist(rng));

  // Build MXFP4 weights with realistic per-column scale range (<= 5), plus zero scale edge.
  std::vector<uint8_t> w13(E_local * (H / 2) * two_I);
  std::vector<uint8_t> w13_s(E_local * (H / 32) * two_I);
  for (uint32_t le = 0; le < E_local; ++le) {
    for (uint32_t n = 0; n < two_I; ++n) {
      const int base_s = base_sdist(rng);
      for (uint32_t kg = 0; kg < H / 32; ++kg) {
        int s = (le == 0 && n == 0) ? 0 : (base_s + delta_sdist(rng));
        w13_s[(le * (H / 32) + kg) * two_I + n] = static_cast<uint8_t>(s);
      }
      for (uint32_t kp = 0; kp < H / 2; ++kp) {
        w13[(le * (H / 2) + kp) * two_I + n] = static_cast<uint8_t>(bdist(rng));
      }
    }
  }
  std::vector<uint8_t> w2(E_local * (I / 2) * H);
  std::vector<uint8_t> w2_s(E_local * (I / 32) * H);
  for (uint32_t le = 0; le < E_local; ++le) {
    for (uint32_t n = 0; n < H; ++n) {
      const int base_s = base_sdist(rng);
      for (uint32_t kg = 0; kg < I / 32; ++kg) {
        int s = (le == 0 && n == 0) ? 0 : (base_s + delta_sdist(rng));
        w2_s[(le * (I / 32) + kg) * H + n] = static_cast<uint8_t>(s);
      }
      for (uint32_t kp = 0; kp < I / 2; ++kp) {
        w2[(le * (I / 2) + kp) * H + n] = static_cast<uint8_t>(bdist(rng));
      }
    }
  }

  // Step 1: gk_mxfp4_col_exp_u8_v1 on w13_s and w2_s (bit-exact verification).
  std::vector<uint8_t> w13_col_exp(E_local * two_I, 0xaa);
  std::vector<uint8_t> w2_col_exp(E_local * H, 0xaa);
  {
    std::vector<tpc_tests::TensorDesc2> d13{
        make_desc(w13_s.data(), DATA_U8, {two_I, H / 32, E_local}),
        make_desc(w13_col_exp.data(), DATA_U8, {two_I, E_local}),
    };
    provider.run("gk_mxfp4_col_exp_u8_v1",
                 {make_tensor(DATA_U8, {two_I, H / 32, E_local})},
                 {make_tensor(DATA_U8, {two_I, E_local})}, d13);
    std::vector<tpc_tests::TensorDesc2> d2{
        make_desc(w2_s.data(), DATA_U8, {H, I / 32, E_local}),
        make_desc(w2_col_exp.data(), DATA_U8, {H, E_local}),
    };
    provider.run("gk_mxfp4_col_exp_u8_v1",
                 {make_tensor(DATA_U8, {H, I / 32, E_local})},
                 {make_tensor(DATA_U8, {H, E_local})}, d2);

    for (uint32_t le = 0; le < E_local; ++le) {
      for (uint32_t n = 0; n < two_I; ++n) {
        uint8_t mx = 0;
        for (uint32_t kg = 0; kg < H / 32; ++kg)
          mx = std::max(mx, w13_s[(le * (H / 32) + kg) * two_I + n]);
        uint8_t ref = static_cast<uint8_t>(std::clamp(static_cast<int>(mx) - 5, 0, 254));
        if (w13_col_exp[le * two_I + n] != ref)
          throw std::runtime_error(std::string(label) + ": w13 col_exp mismatch");
      }
      for (uint32_t n = 0; n < H; ++n) {
        uint8_t mx = 0;
        for (uint32_t kg = 0; kg < I / 32; ++kg)
          mx = std::max(mx, w2_s[(le * (I / 32) + kg) * H + n]);
        uint8_t ref = static_cast<uint8_t>(std::clamp(static_cast<int>(mx) - 5, 0, 254));
        if (w2_col_exp[le * H + n] != ref)
          throw std::runtime_error(std::string(label) + ": w2 col_exp mismatch");
      }
    }
  }

  // Construct canonical moe_tile_plan / moe_build_tables layout:
  // - Expert 0 spans 2 contiguous tiles (vt=0,1) with 5 valid rows (3 padded rows with pack_idx=0!).
  // - Expert 1 has 1 tile (vt=2) with 2 valid rows (2 padded rows with pack_idx=0!).
  // - Expert 2 has 1 tile (vt=3) with 3 valid rows (1 padded row with pack_idx=0!).
  // - Remaining tiles (vt=4..n_tiles-1) are empty (-1 and E_local) with pack_idx=0.
  const uint32_t num_stripes = 2;
  const uint32_t e_pad64 = 64;
  std::vector<int32_t> expert_tile_base(e_pad64, 4);
  expert_tile_base[0] = 0;
  expert_tile_base[1] = 2;
  expert_tile_base[2] = 3;
  expert_tile_base[3] = 4;
  std::vector<int32_t> tile_experts(n_tiles, -1);
  tile_experts[0] = 0;
  tile_experts[1] = 0;
  tile_experts[2] = 1;
  tile_experts[3] = 2;
  if (n_tiles > 4) tile_experts[4] = -1;                              // empty negative tile
  if (n_tiles > 5) tile_experts[5] = static_cast<int32_t>(E_local);   // empty OOB tile

  // Match moe_build_tables_i32.c: padded slots hold pack_idx == 0 (NOT -1)!
  std::vector<int32_t> pack_idx(total_mme, 0);
  std::vector<int32_t> src_rows(T * top_k, -1);
  std::vector<float> topk_w(T * top_k, 0.0f);
  std::vector<int32_t> expert_counts(E_local, 0);
  const std::array<int32_t, 3> expert_caps{5, 2, 3};  // total 10 slots; leaves padded slots in every expert!
  for (uint32_t t = 0; t + 1 < T; ++t) {
    for (uint32_t k = 0; k < top_k; ++k) {
      for (uint32_t step = 0; step < E_local; ++step) {
        const uint32_t le = (t + k + step) % E_local;
        if (expert_counts[le] >= expert_caps[le]) continue;
        const uint32_t mme_r = static_cast<uint32_t>(expert_tile_base[le]) * p_cap +
                               static_cast<uint32_t>(expert_counts[le]++);
        pack_idx[mme_r] = static_cast<int32_t>(t);
        src_rows[t * top_k + k] = static_cast<int32_t>(mme_r);
        topk_w[t * top_k + k] = (t == T - 2) ? 0.0f : (0.25f + 0.13f * static_cast<float>((t + k) % 5));
        break;
      }
    }
  }
  std::vector<int32_t> stripe_counts(num_stripes * e_pad64, 0);
  for (uint32_t le = 0; le < E_local; ++le) {
    stripe_counts[0 * e_pad64 + le] = expert_counts[le] / 2;
    stripe_counts[1 * e_pad64 + le] = expert_counts[le] - stripe_counts[0 * e_pad64 + le];
  }
  auto is_valid_mme_row = [&](uint32_t mme_r) -> bool {
    const uint32_t ti = mme_r / p_cap;
    const int32_t le = tile_experts[ti];
    if (le < 0 || le >= static_cast<int32_t>(E_local)) return false;
    const uint32_t valid_end = static_cast<uint32_t>(expert_tile_base[le]) * p_cap +
                               static_cast<uint32_t>(expert_counts[le]);
    return mme_r < valid_end;
  };

  // CPU FP8 dynamic quantization of x_bf16 -> x_fp8 + x_row_scale[T, 64].
  std::vector<uint8_t> x_fp8(T * H, 0);
  std::vector<float> x_row_scale(T * 64, 0.0f);
  for (uint32_t t = 0; t < T; ++t) {
    float amax = 0.0f;
    for (uint32_t h = 0; h < H; ++h) amax = std::max(amax, std::fabs(bf16_to_f32(x_bf16[t * H + h])));
    const float sc = (amax > 1e-12f) ? (amax / 240.0f) : 0.0f;
    const float inv = (amax > 1e-12f) ? (240.0f / amax) : 0.0f;
    for (uint32_t l = 0; l < 64; ++l) x_row_scale[t * 64 + l] = sc;
    for (uint32_t h = 0; h < H; ++h) x_fp8[t * H + h] = ref_f8_143_rne(bf16_to_f32(x_bf16[t * H + h]) * inv);
  }

  std::vector<uint16_t> lut = make_mxfp4_lut();
  std::vector<uint16_t> mo_bf16(total_mme * H, bf16_rne(99.0f));
  std::vector<float> all_act_row_scale(total_mme * 64, -7.0f);

  // Process tiles in chunks (exercises both tile_offset == 0 and tile_offset > 0).
  for (uint32_t tile_off = 0; tile_off < n_tiles; tile_off += chunk_tiles) {
    const uint32_t eb = std::min(chunk_tiles, n_tiles - tile_off);
    const uint32_t chunk_mme = eb * p_cap;

    // Step 2: Dequant w13 -> FP8.
    std::vector<uint8_t> w13_fp8(eb * H * two_I, 0x55);
    struct DqP { int32_t off; int32_t tag; } dq_p{static_cast<int32_t>(tile_off), 0};
    {
      std::vector<tpc_tests::TensorDesc2> d{
          make_desc(w13.data(), DATA_U8, {two_I, H / 2, E_local}),
          make_desc(w13_s.data(), DATA_U8, {two_I, H / 32, E_local}),
          make_desc(lut.data(), DATA_BF16, {512}),
          make_desc(tile_experts.data(), DATA_I32, {n_tiles}),
          make_desc(w13_col_exp.data(), DATA_U8, {two_I, E_local}),
          make_desc(w13_fp8.data(), DATA_F8_143, {two_I, H, eb}),
      };
      provider.run("gk_mxfp4_dequant_3d_lut_fp8_v1",
                   {make_tensor(DATA_U8, {two_I, H / 2, E_local}),
                    make_tensor(DATA_U8, {two_I, H / 32, E_local}),
                    make_tensor(DATA_BF16, {512}),
                    make_tensor(DATA_I32, {n_tiles}),
                    make_tensor(DATA_U8, {two_I, E_local})},
                   {make_tensor(DATA_F8_143, {two_I, H, eb})}, d, &dq_p, sizeof(dq_p));
    }

    // Step 3: CPU FP8xFP8 -> BF16 matmul simulating w13 3D batch_gemm.
    // Fill padded/empty rows with poison (123.0f) even though pack_idx==0 to prove
    // gk_moe_scale_act_quant_fp8_v1 skips padded rows via cached_valid_end and writes exact 0.
    std::vector<uint16_t> h13_bf16(chunk_mme * two_I, bf16_rne(123.0f));
    for (uint32_t b = 0; b < eb; ++b) {
      for (uint32_t m = 0; m < p_cap; ++m) {
        const uint32_t mme_r = (tile_off + b) * p_cap + m;
        if (!is_valid_mme_row(mme_r)) continue;
        const int32_t tok = pack_idx[mme_r];
        for (uint32_t n = 0; n < two_I; ++n) {
          float acc = 0.0f;
          for (uint32_t k = 0; k < H; ++k) {
            acc += f8_143_to_f32(x_fp8[tok * H + k]) *
                   f8_143_to_f32(w13_fp8[(b * H + k) * two_I + n]);
          }
          h13_bf16[(b * p_cap + m) * two_I + n] = bf16_rne(acc);
        }
      }
    }

    // Step 4: gk_moe_scale_act_quant_fp8_v1.
    std::vector<uint8_t> act_fp8(chunk_mme * I, 0x77);
    std::vector<float> act_row_scale(chunk_mme * 64, -5.0f);
    struct SaqP { int32_t act_mode; float clamp_limit; int32_t p_cap; int32_t tile_offset; }
        saq_p{act_mode, clamp_limit, static_cast<int32_t>(p_cap), static_cast<int32_t>(tile_off)};
    {
      std::vector<tpc_tests::TensorDesc2> d{
          make_desc(h13_bf16.data(), DATA_BF16, {two_I, chunk_mme}),
          make_desc(x_row_scale.data(), DATA_F32, {64, T}),
          make_desc(pack_idx.data(), DATA_I32, {total_mme}),
          make_desc(w13_col_exp.data(), DATA_U8, {two_I, E_local}),
          make_desc(tile_experts.data(), DATA_I32, {n_tiles}),
          make_desc(stripe_counts.data(), DATA_I32, {e_pad64, num_stripes}),
          make_desc(expert_tile_base.data(), DATA_I32, {e_pad64}),
          make_desc(act_fp8.data(), DATA_F8_143, {I, chunk_mme}),
          make_desc(act_row_scale.data(), DATA_F32, {64, chunk_mme}),
      };
      provider.run("gk_moe_scale_act_quant_fp8_v1",
                   {make_tensor(DATA_BF16, {two_I, chunk_mme}),
                    make_tensor(DATA_F32, {64, T}),
                    make_tensor(DATA_I32, {total_mme}),
                    make_tensor(DATA_U8, {two_I, E_local}),
                    make_tensor(DATA_I32, {n_tiles}),
                    make_tensor(DATA_I32, {e_pad64, num_stripes}),
                    make_tensor(DATA_I32, {e_pad64})},
                   {make_tensor(DATA_F8_143, {I, chunk_mme}),
                    make_tensor(DATA_F32, {64, chunk_mme})}, d, &saq_p, sizeof(saq_p));
    }

    // Verify scale_act_quant_fp8 outputs row-by-row (exact zeros on padded/empty, tight match on active).
    for (uint32_t b = 0; b < eb; ++b) {
      const int32_t le = tile_experts[tile_off + b];
      for (uint32_t m = 0; m < p_cap; ++m) {
        const uint32_t r = b * p_cap + m;
        const uint32_t mme_r = (tile_off + b) * p_cap + m;
        const int32_t tok = pack_idx[mme_r];
        std::memcpy(&all_act_row_scale[mme_r * 64], &act_row_scale[r * 64], 64 * sizeof(float));
        if (!is_valid_mme_row(mme_r)) {
          for (uint32_t l = 0; l < 64; ++l) {
            if (act_row_scale[r * 64 + l] != 0.0f)
              throw std::runtime_error(std::string(label) + ": non-zero act_row_scale on padded/empty row");
          }
          for (uint32_t i = 0; i < I; ++i) {
            if ((act_fp8[r * I + i] & 0x7fu) != 0)
              throw std::runtime_error(std::string(label) + ": non-zero act_fp8 on padded/empty row");
          }
          continue;
        }
        // All 64 lanes of act_row_scale must be identical.
        const float got_sc = act_row_scale[r * 64];
        for (uint32_t l = 1; l < 64; ++l) {
          if (act_row_scale[r * 64 + l] != got_sc)
            throw std::runtime_error(std::string(label) + ": act_row_scale not broadcast across 64 lanes");
        }
        // Check active row against exact FP64 activation of h13_bf16.
        std::vector<double> ref_y(I);
        double ref_amax = 0.0;
        const double xsc = x_row_scale[tok * 64];
        for (uint32_t i = 0; i < I; ++i) {
          const double g = bf16_to_f32(h13_bf16[r * two_I + i]) * xsc *
                           e8m0_to_f64(w13_col_exp[le * two_I + i]);
          const double u = bf16_to_f32(h13_bf16[r * two_I + I + i]) * xsc *
                           e8m0_to_f64(w13_col_exp[le * two_I + I + i]);
          ref_y[i] = ref_gated_act(g, u, act_mode, clamp_limit, 1.0, 0);
          ref_amax = std::max(ref_amax, std::fabs(ref_y[i]));
        }
        const double ref_sc = (ref_amax > 1e-12) ? (ref_amax / 240.0) : 0.0;
        if (std::fabs(got_sc - ref_sc) > 1e-3 * std::max(1.0, ref_sc) + 1e-6) {
          throw std::runtime_error(std::string(label) + ": act_row_scale mismatch");
        }
        double err2 = 0.0, ref2 = 0.0;
        for (uint32_t i = 0; i < I; ++i) {
          const double got_v = static_cast<double>(f8_143_to_f32(act_fp8[r * I + i])) * got_sc;
          const double d = got_v - ref_y[i];
          err2 += d * d;
          ref2 += ref_y[i] * ref_y[i];
        }
        const double rel_act = std::sqrt(err2 / std::max(ref2, 1e-12));
        if (rel_act > 0.05) {
          throw std::runtime_error(std::string(label) + ": act_fp8 dequant rel_l2 too high: " +
                                   std::to_string(rel_act));
        }
      }
    }

    // Step 5: Dequant w2 -> FP8.
    std::vector<uint8_t> w2_fp8(eb * I * H, 0x55);
    {
      std::vector<tpc_tests::TensorDesc2> d{
          make_desc(w2.data(), DATA_U8, {H, I / 2, E_local}),
          make_desc(w2_s.data(), DATA_U8, {H, I / 32, E_local}),
          make_desc(lut.data(), DATA_BF16, {512}),
          make_desc(tile_experts.data(), DATA_I32, {n_tiles}),
          make_desc(w2_col_exp.data(), DATA_U8, {H, E_local}),
          make_desc(w2_fp8.data(), DATA_F8_143, {H, I, eb}),
      };
      provider.run("gk_mxfp4_dequant_3d_lut_fp8_v1",
                   {make_tensor(DATA_U8, {H, I / 2, E_local}),
                    make_tensor(DATA_U8, {H, I / 32, E_local}),
                    make_tensor(DATA_BF16, {512}),
                    make_tensor(DATA_I32, {n_tiles}),
                    make_tensor(DATA_U8, {H, E_local})},
                   {make_tensor(DATA_F8_143, {H, I, eb})}, d, &dq_p, sizeof(dq_p));
    }

    // Step 6: CPU FP8xFP8 -> BF16 matmul simulating w2 3D batch_gemm.
    for (uint32_t b = 0; b < eb; ++b) {
      for (uint32_t m = 0; m < p_cap; ++m) {
        const uint32_t r = b * p_cap + m;
        const uint32_t mme_r = (tile_off + b) * p_cap + m;
        if (!is_valid_mme_row(mme_r)) continue;
        for (uint32_t h = 0; h < H; ++h) {
          float acc = 0.0f;
          for (uint32_t i = 0; i < I; ++i) {
            acc += f8_143_to_f32(act_fp8[r * I + i]) *
                   f8_143_to_f32(w2_fp8[(b * I + i) * H + h]);
          }
          mo_bf16[mme_r * H + h] = bf16_rne(acc);
        }
      }
    }
  }

  // Step 7: gk_moe_final_acc_scaled_{f32,bf16}_v1.
  struct FacP { int32_t total_mme; int32_t p_cap; }
      fac_p{static_cast<int32_t>(total_mme), static_cast<int32_t>(p_cap)};
  std::vector<float> out_f32(f32_out ? T * H : 0, -1.0f);
  std::vector<uint16_t> out_bf16(f32_out ? 0 : T * H, 0xffff);
  {
    const char* guid = f32_out ? "gk_moe_final_acc_scaled_f32_v1" : "gk_moe_final_acc_scaled_bf16_v1";
    const TensorDataType out_dt = f32_out ? DATA_F32 : DATA_BF16;
    void* out_ptr = f32_out ? static_cast<void*>(out_f32.data()) : static_cast<void*>(out_bf16.data());
    std::vector<tpc_tests::TensorDesc2> d{
        make_desc(mo_bf16.data(), DATA_BF16, {H, total_mme}),
        make_desc(all_act_row_scale.data(), DATA_F32, {64, total_mme}),
        make_desc(w2_col_exp.data(), DATA_U8, {H, E_local}),
        make_desc(tile_experts.data(), DATA_I32, {n_tiles}),
        make_desc(src_rows.data(), DATA_I32, {top_k, T}),
        make_desc(topk_w.data(), DATA_F32, {top_k, T}),
        make_desc(out_ptr, out_dt, {H, T}),
    };
    provider.run(guid,
                 {make_tensor(DATA_BF16, {H, total_mme}),
                  make_tensor(DATA_F32, {64, total_mme}),
                  make_tensor(DATA_U8, {H, E_local}),
                  make_tensor(DATA_I32, {n_tiles}),
                  make_tensor(DATA_I32, {top_k, T}),
                  make_tensor(DATA_F32, {top_k, T})},
                 {make_tensor(out_dt, {H, T})}, d, &fac_p, sizeof(fac_p));
  }

  // Reference 1: Exact epilogue check for final_acc_scaled itself.
  double acc_err2 = 0.0, acc_ref2 = 0.0;
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t h = 0; h < H; ++h) {
      double ref = 0.0;
      for (uint32_t k = 0; k < top_k; ++k) {
        const int32_t sr = src_rows[t * top_k + k];
        if (sr < 0 || sr >= static_cast<int32_t>(total_mme)) continue;
        const int32_t le = tile_experts[sr / p_cap];
        if (le < 0 || le >= static_cast<int32_t>(E_local)) continue;
        ref += static_cast<double>(bf16_to_f32(mo_bf16[sr * H + h])) *
               static_cast<double>(all_act_row_scale[sr * 64]) *
               e8m0_to_f64(w2_col_exp[le * H + h]) *
               static_cast<double>(topk_w[t * top_k + k]);
      }
      const double got = f32_out ? static_cast<double>(out_f32[t * H + h])
                                 : static_cast<double>(bf16_to_f32(out_bf16[t * H + h]));
      if (t == T - 1 && got != 0.0)
        throw std::runtime_error(std::string(label) + ": unrouted token T-1 not exact 0");
      const double d = got - ref;
      acc_err2 += d * d;
      acc_ref2 += ref * ref;
    }
  }
  const double rel_acc = std::sqrt(acc_err2 / std::max(acc_ref2, 1e-12));
  const double acc_tol = f32_out ? 1e-5 : 5e-3;
  if (rel_acc > acc_tol) {
    throw std::runtime_error(std::string(label) + ": final_acc_scaled rel_l2=" +
                             std::to_string(rel_acc));
  }

  // Reference 2: End-to-end exact FP64 MXFP4 reference (no FP8 quantization).
  double e2e_err2 = 0.0, e2e_ref2 = 0.0;
  for (uint32_t t = 0; t < T; ++t) {
    std::vector<double> y_ref(H, 0.0);
    for (uint32_t k = 0; k < top_k; ++k) {
      const int32_t sr = src_rows[t * top_k + k];
      if (sr < 0) continue;
      const int32_t le = tile_experts[sr / p_cap];
      if (le < 0 || le >= static_cast<int32_t>(E_local)) continue;
      const double rw = topk_w[t * top_k + k];
      std::vector<double> act(I, 0.0);
      for (uint32_t i = 0; i < I; ++i) {
        double g = 0.0, u = 0.0;
        for (uint32_t c = 0; c < H; ++c) {
          const double xv = bf16_to_f32(x_bf16[t * H + c]);
          const uint8_t bg = w13[(le * (H / 2) + (c / 2)) * two_I + i];
          const uint8_t bu = w13[(le * (H / 2) + (c / 2)) * two_I + I + i];
          const double ng = kE2M1[(c & 1) ? (bg >> 4) : (bg & 15)];
          const double nu = kE2M1[(c & 1) ? (bu >> 4) : (bu & 15)];
          g += xv * ng * e8m0_to_f64(w13_s[(le * (H / 32) + (c / 32)) * two_I + i]);
          u += xv * nu * e8m0_to_f64(w13_s[(le * (H / 32) + (c / 32)) * two_I + I + i]);
        }
        act[i] = ref_gated_act(g, u, act_mode, clamp_limit, 1.0, 0);
      }
      for (uint32_t h = 0; h < H; ++h) {
        double s = 0.0;
        for (uint32_t i = 0; i < I; ++i) {
          const uint8_t bw = w2[(le * (I / 2) + (i / 2)) * H + h];
          const double nw = kE2M1[(i & 1) ? (bw >> 4) : (bw & 15)];
          s += act[i] * nw * e8m0_to_f64(w2_s[(le * (I / 32) + (i / 32)) * H + h]);
        }
        y_ref[h] += s * rw;
      }
    }
    for (uint32_t h = 0; h < H; ++h) {
      const double got = f32_out ? static_cast<double>(out_f32[t * H + h])
                                 : static_cast<double>(bf16_to_f32(out_bf16[t * H + h]));
      const double d = got - y_ref[h];
      e2e_err2 += d * d;
      e2e_ref2 += y_ref[h] * y_ref[h];
    }
  }
  const double rel_e2e = std::sqrt(e2e_err2 / std::max(e2e_ref2, 1e-12));
  std::cout << label << " rel_acc=" << rel_acc << " rel_e2e=" << rel_e2e << "\n";
  if (rel_e2e > 0.06) {
    throw std::runtime_error(std::string(label) + ": e2e FP8 MoE rel_l2 too high: " +
                             std::to_string(rel_e2e));
  }
}

void test_col_exp_edges(const Provider& provider) {
  // Verify exact clamp(max_kg - 5, 0, 254) on boundary values {0, 4, 5, 6, 127, 254, 255} and tail N=320.
  const uint32_t N = 320, KG = 5, E = 2;
  std::vector<uint8_t> scales(E * KG * N, 0);
  const uint8_t edges[8] = {0, 4, 5, 6, 127, 253, 254, 255};
  for (uint32_t e = 0; e < E; ++e) {
    for (uint32_t n = 0; n < N; ++n) {
      const uint8_t mx = edges[(n + e * 3) & 7u];
      for (uint32_t kg = 0; kg < KG; ++kg) {
        scales[(e * KG + kg) * N + n] = (kg == (n % KG)) ? mx : static_cast<uint8_t>(mx / 2);
      }
    }
  }
  std::vector<uint8_t> out(E * N, 0xaa);
  std::vector<tpc_tests::TensorDesc2> d{
      make_desc(scales.data(), DATA_U8, {N, KG, E}),
      make_desc(out.data(), DATA_U8, {N, E}),
  };
  provider.run("gk_mxfp4_col_exp_u8_v1",
               {make_tensor(DATA_U8, {N, KG, E})},
               {make_tensor(DATA_U8, {N, E})}, d);
  for (uint32_t e = 0; e < E; ++e) {
    for (uint32_t n = 0; n < N; ++n) {
      const uint8_t mx = edges[(n + e * 3) & 7u];
      const uint8_t ref = static_cast<uint8_t>(std::clamp(static_cast<int>(mx) - 5, 0, 254));
      if (out[e * N + n] != ref)
        throw std::runtime_error("col_exp_edges mismatch");
    }
  }
  std::cout << "col_exp_edges_320 mismatches=0\n";
}

void test_scale_act_quant_two_pass(const Provider& provider) {
  // Exercise I > 8192 two-pass fallback in gk_moe_scale_act_quant_fp8_v1.
  const uint32_t I = 8320;
  const uint32_t two_I = 2 * I;
  const uint32_t p_cap = 2;
  const uint32_t chunk_mme = 2;
  std::mt19937 rng(9876);
  std::uniform_real_distribution<float> hdist(-3.0f, 3.0f);
  std::vector<uint16_t> h13(chunk_mme * two_I);
  for (auto& v : h13) v = bf16_rne(hdist(rng));
  std::vector<float> x_sc(64, 0.05f);
  // Row 1 is padded with pack_idx == 0 (matching moe_build_tables_i32); skipped via valid_end == 1!
  std::vector<int32_t> pack_idx{0, 0};
  std::vector<uint8_t> w13_ce(two_I, 127);
  std::vector<int32_t> tile_exp{0};
  std::vector<int32_t> sc{1};
  std::vector<int32_t> etb{0, 1};
  std::vector<uint8_t> act_fp8(chunk_mme * I, 0x55);
  std::vector<float> act_sc(chunk_mme * 64, -1.0f);
  struct SaqP { int32_t act_mode; float clamp_limit; int32_t p_cap; int32_t tile_offset; }
      p{3, 10.0f, static_cast<int32_t>(p_cap), 0};
  std::vector<tpc_tests::TensorDesc2> d{
      make_desc(h13.data(), DATA_BF16, {two_I, chunk_mme}),
      make_desc(x_sc.data(), DATA_F32, {64, 1}),
      make_desc(pack_idx.data(), DATA_I32, {chunk_mme}),
      make_desc(w13_ce.data(), DATA_U8, {two_I, 1}),
      make_desc(tile_exp.data(), DATA_I32, {1}),
      make_desc(sc.data(), DATA_I32, {1, 1}),
      make_desc(etb.data(), DATA_I32, {2}),
      make_desc(act_fp8.data(), DATA_F8_143, {I, chunk_mme}),
      make_desc(act_sc.data(), DATA_F32, {64, chunk_mme}),
  };
  provider.run("gk_moe_scale_act_quant_fp8_v1",
               {make_tensor(DATA_BF16, {two_I, chunk_mme}),
                make_tensor(DATA_F32, {64, 1}),
                make_tensor(DATA_I32, {chunk_mme}),
                make_tensor(DATA_U8, {two_I, 1}),
                make_tensor(DATA_I32, {1}),
                make_tensor(DATA_I32, {1, 1}),
                make_tensor(DATA_I32, {2})},
               {make_tensor(DATA_F8_143, {I, chunk_mme}),
                make_tensor(DATA_F32, {64, chunk_mme})}, d, &p, sizeof(p));
  // Row 1 (pack_idx == -1) must be exact zero.
  for (uint32_t l = 0; l < 64; ++l)
    if (act_sc[64 + l] != 0.0f) throw std::runtime_error("two_pass: padded row scale non-zero");
  for (uint32_t i = 0; i < I; ++i)
    if ((act_fp8[I + i] & 0x7fu) != 0) throw std::runtime_error("two_pass: padded row act non-zero");
  // Row 0 must match FP64 reference.
  double err2 = 0.0, ref2 = 0.0;
  for (uint32_t i = 0; i < I; ++i) {
    const double g = bf16_to_f32(h13[i]) * 0.05;
    const double u = bf16_to_f32(h13[I + i]) * 0.05;
    const double ref = ref_gated_act(g, u, 3, 10.0f, 1.0, 0);
    const double got = static_cast<double>(f8_143_to_f32(act_fp8[i])) * act_sc[0];
    err2 += (got - ref) * (got - ref);
    ref2 += ref * ref;
  }
  const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
  std::cout << "scale_act_quant_two_pass_8320 rel_l2=" << rel << "\n";
  if (rel > 0.05) throw std::runtime_error("two_pass: rel_l2 too high");
}

void test_fp8_row_quant_bf16(const Provider& provider, uint32_t K, uint32_t T,
                             float opt_max_val, const char* label) {
  std::mt19937 rng(7777 + K * 3 + T + static_cast<uint32_t>(opt_max_val));
  std::uniform_real_distribution<float> xdist(-3.5f, 3.5f);
  std::vector<uint16_t> x_bf16(T * K, 0);
  for (uint32_t t = 0; t < T; ++t) {
    if (t == T - 1) continue;  // all-zero row -> exact 0 output and 0.0f scale
    for (uint32_t k = 0; k < K; ++k) {
      float v = xdist(rng);
      if (t == 0 && k == K - 1) v = -960.0f;       // large negative value on last element (tests tail max!)
      if (t == 1 && k == 17) v = 1234.0f;          // large positive outlier
      x_bf16[t * K + k] = bf16_rne(v);
    }
  }
  std::vector<uint8_t> out_fp8(T * K, 0x55);
  std::vector<float> out_scale(T * 64, -1.0f);
  std::vector<tpc_tests::TensorDesc2> d{
      make_desc(x_bf16.data(), DATA_BF16, {K, T}),
      make_desc(out_fp8.data(), DATA_F8_143, {K, T}),
      make_desc(out_scale.data(), DATA_F32, {64, T}),
  };
  const float eff_max = (opt_max_val > 0.0f) ? opt_max_val : 240.0f;
  provider.run("gk_fp8_row_quant_bf16_v1",
               {make_tensor(DATA_BF16, {K, T})},
               {make_tensor(DATA_F8_143, {K, T}), make_tensor(DATA_F32, {64, T})}, d,
               (opt_max_val > 0.0f) ? &opt_max_val : nullptr,
               (opt_max_val > 0.0f) ? sizeof(opt_max_val) : 0);

  double err2 = 0.0, ref2 = 0.0;
  uint64_t byte_mismatches = 0;
  for (uint32_t t = 0; t < T; ++t) {
    float amax = 0.0f;
    for (uint32_t k = 0; k < K; ++k)
      amax = std::max(amax, std::fabs(bf16_to_f32(x_bf16[t * K + k])));
    const float ref_sc = (amax > 0.0f) ? std::max(amax / eff_max, 1.0e-30f) : 0.0f;
    const float got_sc = out_scale[t * 64];
    for (uint32_t l = 1; l < 64; ++l) {
      if (out_scale[t * 64 + l] != got_sc)
        throw std::runtime_error(std::string(label) + ": scale not broadcast across 64 lanes");
    }
    if (t == T - 1) {
      if (got_sc != 0.0f)
        throw std::runtime_error(std::string(label) + ": all-zero row has non-zero scale");
      for (uint32_t k = 0; k < K; ++k) {
        if ((out_fp8[t * K + k] & 0x7fu) != 0)
          throw std::runtime_error(std::string(label) + ": all-zero row has non-zero fp8");
      }
      continue;
    }
    if (got_sc != ref_sc)
      throw std::runtime_error(std::string(label) + ": scale not bit-exact vs amax / eff_max");
    for (uint32_t k = 0; k < K; ++k) {
      const float xv = bf16_to_f32(x_bf16[t * K + k]);
      // Direct single-rounding FP32 -> E4M3 reference (no intermediate BF16 double-rounding!).
      const float z_clamped = std::clamp(xv / ref_sc, -eff_max, eff_max);
      const uint8_t ref_b = ref_f8_143_rne(z_clamped);
      const uint8_t got_b = out_fp8[t * K + k];
      if (got_b != ref_b && !(((got_b & 0x7fu) == 0) && ((ref_b & 0x7fu) == 0))) {
        ++byte_mismatches;
      }
      const double deq = static_cast<double>(f8_143_to_f32(got_b)) * got_sc;
      err2 += (deq - xv) * (deq - xv);
      ref2 += static_cast<double>(xv) * xv;
    }
  }
  const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
  std::cout << label << " byte_mismatches=" << byte_mismatches << " rel_l2=" << rel << "\n";
  if (byte_mismatches != 0 || rel > 0.04)
    throw std::runtime_error(std::string(label) + ": fp8_row_quant_bf16 accuracy check failed");
}

uint32_t bf16_ulp_dist(uint16_t a, uint16_t b) {
  if (bf16_to_f32(a) == 0.0f && bf16_to_f32(b) == 0.0f) return 0;
  auto ordered = [](uint16_t h) -> int32_t {
    return (h & 0x8000u) ? (0x8000 - static_cast<int32_t>(h)) : (static_cast<int32_t>(h) + 0x8000);
  };
  return static_cast<uint32_t>(std::abs(ordered(a) - ordered(b)));
}

void test_fp8_row_col_scale(const Provider& provider, uint32_t N, uint32_t M,
                            bool has_bias, const char* label) {
  std::mt19937 rng(8888 + N * 7 + M * 13 + (has_bias ? 1 : 0));
  std::uniform_real_distribution<float> ydist(-40.0f, 40.0f);
  std::uniform_real_distribution<float> sdist(0.02f, 2.5f);
  std::uniform_real_distribution<float> bdist(-3.0f, 3.0f);

  std::vector<uint16_t> y_raw(M * N);
  std::vector<float> x_row_scale(M * 64);
  std::vector<float> w_col_scale(N);
  std::vector<float> bias(N, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    // Distinct per-row scale (including an exact 0.0f row when M > 1).
    const float rs = (m == M - 1 && M > 1) ? 0.0f : (sdist(rng) + 0.03f * static_cast<float>(m));
    for (uint32_t l = 0; l < 64; ++l) x_row_scale[m * 64 + l] = rs;
    for (uint32_t n = 0; n < N; ++n) {
      // Distinct per-column & per-row sign/magnitude to catch any lane permutation bug.
      y_raw[m * N + n] = bf16_rne(ydist(rng) + 0.125f * static_cast<float>((n % 17) - 8));
    }
  }
  for (uint32_t n = 0; n < N; ++n) {
    w_col_scale[n] = sdist(rng) + 0.001f * static_cast<float>(n);
    bias[n] = has_bias ? (bdist(rng) + 0.002f * static_cast<float>(n)) : 0.0f;
  }

  std::vector<uint16_t> y_out(M * N, 0xdead);
  const char* guid = has_bias ? "gk_fp8_row_col_scale_bias_bf16_v1" : "gk_fp8_row_col_scale_bf16_v1";
  std::vector<Tensor> ins{make_tensor(DATA_BF16, {N, M}), make_tensor(DATA_F32, {64, M}),
                          make_tensor(DATA_F32, {N})};
  std::vector<tpc_tests::TensorDesc2> d{
      make_desc(y_raw.data(), DATA_BF16, {N, M}),
      make_desc(x_row_scale.data(), DATA_F32, {64, M}),
      make_desc(w_col_scale.data(), DATA_F32, {N}),
  };
  if (has_bias) {
    ins.push_back(make_tensor(DATA_F32, {N}));
    d.push_back(make_desc(bias.data(), DATA_F32, {N}));
  }
  d.push_back(make_desc(y_out.data(), DATA_BF16, {N, M}));
  provider.run(guid, ins, {make_tensor(DATA_BF16, {N, M})}, d);

  uint32_t max_ulp = 0;
  double err2 = 0.0, ref2 = 0.0;
  for (uint32_t m = 0; m < M; ++m) {
    const float rs = x_row_scale[m * 64];
    for (uint32_t n = 0; n < N; ++n) {
      const float ref_f = bf16_to_f32(y_raw[m * N + n]) * (rs * w_col_scale[n]) +
                          (has_bias ? bias[n] : 0.0f);
      const uint16_t ref_h = bf16_rne(ref_f);
      const uint16_t got_h = y_out[m * N + n];
      max_ulp = std::max(max_ulp, bf16_ulp_dist(got_h, ref_h));
      const double dval = static_cast<double>(bf16_to_f32(got_h)) - static_cast<double>(bf16_to_f32(ref_h));
      err2 += dval * dval;
      ref2 += static_cast<double>(bf16_to_f32(ref_h)) * bf16_to_f32(ref_h);
    }
  }
  const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
  std::cout << label << " max_ulp=" << max_ulp << " rel_l2=" << rel << "\n";
  if (max_ulp > 1 || rel > 1e-4)
    throw std::runtime_error(std::string(label) + ": fp8_row_col_scale accuracy check failed");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <path-to-libgaudi_kernels_bundle.so>\n";
    return 2;
  }
  Provider provider(argv[1]);
  test_glue_rejects(provider);
  test_compact_empty(provider);
  // Legacy 8B mode (cnt=1..4)
  test_stream_chain(provider, 512, 512, 4, 10, 3, 10, 3, 10.0f, 1, true, 0, false,
                    "legacy_deepseek_aligned_512");
  test_stream_chain(provider, 384, 384, 3, 0, 2, 7, 3, 10.0f, 1, true, 0, false,
                    "legacy_deepseek_tail_384");
  test_stream_chain(provider, 512, 256, 4, 4, 2, 8, 0, 0.0f, 0, false, 0, false,
                    "legacy_qwen_bf16_512x256");
  // Compact 12B mode (max_cnt=16, skewed 21->16+5, 7, 4, 3, 2, 1)
  test_stream_chain(provider, 512, 256, 6, 8, 2, 24, 3, 10.0f, 1, true, 16, true,
                    "compact16_skewed21_aligned_512x256_f32");
  test_stream_chain(provider, 512, 256, 6, 8, 2, 24, 0, 0.0f, 0, false, 16, true,
                    "compact16_skewed21_aligned_512x256_bf16");
  test_stream_chain(provider, 384, 384, 6, 0, 2, 23, 3, 10.0f, 1, true, 16, true,
                    "compact16_skewed21_tail_384x384_f32");
  test_dequant_3d_lut_fp8(provider, 512, 128, "dequant3d_lut_fp8_aligned_512");
  test_dequant_3d_lut_fp8(provider, 384, 128, "dequant3d_lut_fp8_tail_384");
  test_dequant_3d_lut_fp8(provider, 416, 128, "dequant3d_lut_fp8_tail_416");
  test_dequant_3d_lut_fp8(provider, 96, 128, "dequant3d_lut_fp8_tail_96");
  // End-to-end FP8 3D SRAM-MME MoE pipeline (col_exp -> dequant_fp8 -> scale_act_quant -> final_acc_scaled)
  test_fp8_3d_mme_pipeline(provider, 512, 256, 3, 4, 6, 3, 2, 7, 3, 10.0f, true,
                           "fp8_3d_mme_aligned_512x256_act3_f32");
  test_fp8_3d_mme_pipeline(provider, 512, 256, 3, 4, 6, 3, 2, 7, 0, 0.0f, false,
                           "fp8_3d_mme_aligned_512x256_act0_bf16");
  test_fp8_3d_mme_pipeline(provider, 512, 256, 3, 4, 5, 2, 2, 6, 1, 0.0f, true,
                           "fp8_3d_mme_aligned_512x256_act1_f32");
  test_fp8_3d_mme_pipeline(provider, 512, 256, 3, 4, 5, 2, 2, 6, 2, 0.0f, false,
                           "fp8_3d_mme_aligned_512x256_act2_bf16");
  test_fp8_3d_mme_pipeline(provider, 384, 192, 3, 4, 5, 3, 2, 6, 3, 10.0f, true,
                           "fp8_3d_mme_tail_384x192_act3_f32");
  test_fp8_3d_mme_pipeline(provider, 384, 64, 3, 4, 5, 3, 2, 6, 3, 10.0f, false,
                           "fp8_3d_mme_tail_384x64_act3_bf16");
  test_col_exp_edges(provider);
  test_scale_act_quant_two_pass(provider);
  test_fp8_row_quant_bf16(provider, 5120, 4, 0.0f, "fp8_row_quant_bf16_5120_default240");
  test_fp8_row_quant_bf16(provider, 5120, 4, 224.0f, "fp8_row_quant_bf16_5120_max224");
  test_fp8_row_quant_bf16(provider, 384, 3, 224.0f, "fp8_row_quant_bf16_odd128_384_max224");
  test_fp8_row_quant_bf16(provider, 16768, 2, 0.0f, "fp8_row_quant_bf16_twopass_16768");
  test_fp8_row_col_scale(provider, 128, 1, false, "fp8_row_col_scale_128x1_nobias");
  test_fp8_row_col_scale(provider, 128, 1, true, "fp8_row_col_scale_128x1_bias");
  test_fp8_row_col_scale(provider, 384, 13, false, "fp8_row_col_scale_384x13_nobias");
  test_fp8_row_col_scale(provider, 384, 13, true, "fp8_row_col_scale_384x13_bias");
  test_fp8_row_col_scale(provider, 512, 13, false, "fp8_row_col_scale_512x13_nobias");
  test_fp8_row_col_scale(provider, 512, 13, true, "fp8_row_col_scale_512x13_bias");
  std::cout << "moe_stream_mxfp4_lut_tpcsim_test: PASS\n";
  return 0;
}
