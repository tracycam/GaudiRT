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
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tpc_lib_api;

namespace {

uint16_t f32_to_bf16(float x) {
  uint32_t u = std::bit_cast<uint32_t>(x);
  if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
    return static_cast<uint16_t>((u >> 16) | 0x0040u);
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

// Gaudi2 IEEE FP8 E4M3-143 (bias 7, max finite 240.0 = 0x77, 0x78=+Inf).
float f8_143_to_f32(uint8_t b) {
  int s = (b >> 7) & 1;
  int e = (b >> 3) & 0xf;
  int m = b & 7;
  if (e == 0 && m == 0) return s ? -0.0f : 0.0f;
  float v = (e == 0) ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
  return s ? -v : v;
}

uint8_t rand_f8_143(std::mt19937& rng) {
  // Valid finite normal/subnormal E4M3-143 codes (exclude exp=15 Inf/NaN).
  std::uniform_int_distribution<int> s_dist(0, 1);
  std::uniform_int_distribution<int> e_dist(1, 10);
  std::uniform_int_distribution<int> m_dist(0, 7);
  return static_cast<uint8_t>((s_dist(rng) << 7) | (e_dist(rng) << 3) | m_dist(rng));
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
      (dtype == DATA_F8_143 || dtype == DATA_U8) ? 0 : ((dtype == DATA_BF16 || dtype == DATA_F16) ? 1 : 2);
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
      throw std::runtime_error(std::string("RunSimulation failed for ") + guid);
    return cycles;
  }
};

double gated_act_ref(double g, double u, int act_mode) {
  double a = 0.0;
  if (act_mode == 0) {
    a = g / (1.0 + std::exp(-g));
  } else if (act_mode == 1) {
    a = g / (1.0 + std::exp(-g * 1.702));
  } else {
    double inner = (g + 0.044715 * g * g * g) * 0.7978845608028654;
    a = 0.5 * g * (1.0 + std::tanh(inner));
  }
  return a * u;
}

void run_moe_case(const Provider& p, bool is_fp8, int act_mode,
                  uint64_t H, uint64_t I, uint64_t E, uint64_t T, uint64_t K_top,
                  bool skewed, bool compact_mode, std::mt19937& rng) {
  const uint64_t i_pad = ((I + 63) / 64) * 64;
  const uint64_t h_pad = ((H + 63) / 64) * 64;
  const uint64_t max_groups = T * K_top;
  const uint64_t pair_rows = max_groups * 4;

  std::normal_distribution<float> nd(0.0f, 0.35f);
  std::uniform_real_distribution<float> sd(0.05f, 0.4f);

  std::vector<float> x(T * H);
  for (auto& v : x) v = nd(rng);

  std::vector<int32_t> topk_ids(T * K_top);
  std::vector<float> topk_weights(T * K_top);
  for (uint64_t t = 0; t < T; ++t) {
    float wsum = 0.0f;
    for (uint64_t k = 0; k < K_top; ++k) {
      if (skewed) {
        topk_ids[t * K_top + k] = static_cast<int32_t>(k % E);
      } else {
        topk_ids[t * K_top + k] = static_cast<int32_t>((t * K_top + k) % E);
      }
      topk_weights[t * K_top + k] = 0.2f + 0.1f * float(k + 1);
      wsum += topk_weights[t * K_top + k];
    }
    for (uint64_t k = 0; k < K_top; ++k) topk_weights[t * K_top + k] /= wsum;
  }

  // Run gk_moe_group_pairs_i32_v1 first.
  const uint64_t scratch_len = std::max<uint64_t>(E + 3 * T * K_top + 16, 64);
  std::vector<int32_t> scratch(scratch_len, 0);
  std::vector<int32_t> group_meta(64 * max_groups, -1);
  std::vector<int32_t> pair_map(T * K_top, -1);
  {
    struct { int32_t local_begin; int32_t local_experts; int32_t max_cnt; } gp{
        0, static_cast<int32_t>(E), compact_mode ? 16 : 4};
    std::vector<tpc_tests::TensorDesc2> descs{
        make_desc(topk_ids.data(), DATA_I32, {K_top, T}),
        make_desc(scratch.data(), DATA_I32, {scratch_len}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(pair_map.data(), DATA_I32, {K_top, T}),
    };
    p.run("gk_moe_group_pairs_i32_v1",
          {make_tensor(DATA_I32, {K_top, T})},
          {make_tensor(DATA_I32, {scratch_len}), make_tensor(DATA_I32, {64, max_groups}),
           make_tensor(DATA_I32, {K_top, T})},
          descs, &gp, compact_mode ? 12 : 8);
  }

  // Prepare weights & scales for canonical {N, K, E}.
  std::vector<uint16_t> w13_bf16, w2_bf16;
  std::vector<uint8_t> w13_fp8, w2_fp8;
  std::vector<float> w13_scale, w2_scale;
  const uint64_t w13_sn = (2 * I + 127) / 128;
  const uint64_t w13_sk = (H + 127) / 128;
  const uint64_t w2_sn = (H + 127) / 128;
  const uint64_t w2_sk = (I + 127) / 128;

  if (is_fp8) {
    w13_fp8.resize(E * H * 2 * I);
    w2_fp8.resize(E * I * H);
    for (auto& b : w13_fp8) b = rand_f8_143(rng);
    for (auto& b : w2_fp8) b = rand_f8_143(rng);
    w13_scale.resize(E * w13_sk * w13_sn);
    w2_scale.resize(E * w2_sk * w2_sn);
    for (auto& s : w13_scale) s = sd(rng);
    for (auto& s : w2_scale) s = sd(rng);
  } else {
    w13_bf16.resize(E * H * 2 * I);
    w2_bf16.resize(E * I * H);
    for (auto& v : w13_bf16) v = f32_to_bf16(nd(rng));
    for (auto& v : w2_bf16) v = f32_to_bf16(nd(rng));
    w13_scale.assign(1, 1.0f);
    w2_scale.assign(1, 1.0f);
  }

  std::vector<float> inter_act(pair_rows * i_pad, 0.0f);
  std::vector<float> pair_out(pair_rows * h_pad, 0.0f);
  std::vector<float> final_out(T * H, 0.0f);

  // 1) Up + Gated Act
  unsigned cyc_up = 0;
  {
    int32_t am = act_mode;
    std::vector<Tensor> ins{
        make_tensor(DATA_F32, {H, T}),
        make_tensor(is_fp8 ? DATA_F8_143 : DATA_BF16, {2 * I, H, E}),
        is_fp8 ? make_tensor(DATA_F32, {w13_sn, w13_sk, E}) : make_tensor(DATA_F32, {1}),
        make_tensor(DATA_I32, {64, max_groups}),
    };
    std::vector<Tensor> outs{make_tensor(DATA_F32, {i_pad, pair_rows})};
    std::vector<tpc_tests::TensorDesc2> descs{
        make_desc(x.data(), DATA_F32, {H, T}),
        make_desc(is_fp8 ? static_cast<void*>(w13_fp8.data()) : static_cast<void*>(w13_bf16.data()),
                  is_fp8 ? DATA_F8_143 : DATA_BF16, {2 * I, H, E}),
        is_fp8 ? make_desc(w13_scale.data(), DATA_F32, {w13_sn, w13_sk, E})
               : make_desc(w13_scale.data(), DATA_F32, {1}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(inter_act.data(), DATA_F32, {i_pad, pair_rows}),
    };
    cyc_up = p.run(is_fp8 ? "gk_moe_stream_up_act_fp8_v1" : "gk_moe_stream_up_act_bf16_v1",
                   ins, outs, descs, &am, sizeof(am));
  }

  // 2) Down + routing weight
  unsigned cyc_down = 0;
  {
    int32_t vi = static_cast<int32_t>(I);
    std::vector<Tensor> ins{
        make_tensor(DATA_F32, {i_pad, pair_rows}),
        make_tensor(is_fp8 ? DATA_F8_143 : DATA_BF16, {H, I, E}),
        is_fp8 ? make_tensor(DATA_F32, {w2_sn, w2_sk, E}) : make_tensor(DATA_F32, {1}),
        make_tensor(DATA_I32, {64, max_groups}),
        make_tensor(DATA_F32, {K_top, T}),
    };
    std::vector<Tensor> outs{make_tensor(DATA_F32, {h_pad, pair_rows})};
    std::vector<tpc_tests::TensorDesc2> descs{
        make_desc(inter_act.data(), DATA_F32, {i_pad, pair_rows}),
        make_desc(is_fp8 ? static_cast<void*>(w2_fp8.data()) : static_cast<void*>(w2_bf16.data()),
                  is_fp8 ? DATA_F8_143 : DATA_BF16, {H, I, E}),
        is_fp8 ? make_desc(w2_scale.data(), DATA_F32, {w2_sn, w2_sk, E})
               : make_desc(w2_scale.data(), DATA_F32, {1}),
        make_desc(group_meta.data(), DATA_I32, {64, max_groups}),
        make_desc(topk_weights.data(), DATA_F32, {K_top, T}),
        make_desc(pair_out.data(), DATA_F32, {h_pad, pair_rows}),
    };
    cyc_down = p.run(is_fp8 ? "gk_moe_stream_down_acc_fp8_v1" : "gk_moe_stream_down_acc_bf16_v1",
                     ins, outs, descs, &vi, sizeof(vi));
  }

  // 3) Group acc F32
  {
    std::vector<tpc_tests::TensorDesc2> descs{
        make_desc(pair_out.data(), DATA_F32, {h_pad, pair_rows}),
        make_desc(pair_map.data(), DATA_I32, {K_top, T}),
        make_desc(final_out.data(), DATA_F32, {H, T}),
    };
    p.run("gk_moe_group_acc_f32_v1",
          {make_tensor(DATA_F32, {h_pad, pair_rows}), make_tensor(DATA_I32, {K_top, T})},
          {make_tensor(DATA_F32, {H, T})}, descs);
  }

  // Compute exact FP64 reference.
  auto get_w13 = [&](uint64_t e, uint64_t k, uint64_t n) -> double {
    if (is_fp8) {
      double wv = f8_143_to_f32(w13_fp8[(e * H + k) * (2 * I) + n]);
      double sc = w13_scale[(e * w13_sk + (k / 128)) * w13_sn + (n / 128)];
      return wv * sc;
    }
    return bf16_to_f32(w13_bf16[(e * H + k) * (2 * I) + n]);
  };
  auto get_w2 = [&](uint64_t e, uint64_t k, uint64_t n) -> double {
    if (is_fp8) {
      double wv = f8_143_to_f32(w2_fp8[(e * I + k) * H + n]);
      double sc = w2_scale[(e * w2_sk + (k / 128)) * w2_sn + (n / 128)];
      return wv * sc;
    }
    return bf16_to_f32(w2_bf16[(e * I + k) * H + n]);
  };

  double max_rel_l2 = 0.0;
  double max_abs = 0.0;
  for (uint64_t t = 0; t < T; ++t) {
    std::vector<double> ref_row(H, 0.0);
    for (uint64_t slot = 0; slot < K_top; ++slot) {
      const uint64_t e = static_cast<uint64_t>(topk_ids[t * K_top + slot]);
      const double rw = topk_weights[t * K_top + slot];
      std::vector<double> mid(I, 0.0);
      for (uint64_t i = 0; i < I; ++i) {
        double gsum = 0.0, usum = 0.0;
        for (uint64_t h = 0; h < H; ++h) {
          const double xv = x[t * H + h];
          gsum += xv * get_w13(e, h, i);
          usum += xv * get_w13(e, h, I + i);
        }
        mid[i] = gated_act_ref(gsum, usum, act_mode);
      }
      for (uint64_t h = 0; h < H; ++h) {
        double dsum = 0.0;
        for (uint64_t i = 0; i < I; ++i) dsum += mid[i] * get_w2(e, i, h);
        ref_row[h] += rw * dsum;
      }
    }
    double err2 = 0.0, ref2 = 0.0;
    for (uint64_t h = 0; h < H; ++h) {
      const double diff = std::fabs(double(final_out[t * H + h]) - ref_row[h]);
      max_abs = std::max(max_abs, diff);
      err2 += diff * diff;
      ref2 += ref_row[h] * ref_row[h];
    }
    max_rel_l2 = std::max(max_rel_l2, std::sqrt(err2) / (std::sqrt(ref2) + 1e-12));
  }

  std::cout << "  " << (is_fp8 ? "FP8 " : "BF16") << " act=" << act_mode
            << " H=" << H << " I=" << I << " E=" << E << " T=" << T << " K=" << K_top
            << (skewed ? " [skew]" : " [bal ]")
            << (compact_mode ? " [cmp]" : " [leg]")
            << " -> max_rel_l2=" << max_rel_l2 << " max_abs=" << max_abs
            << " cyc(up/dn/tot)=" << cyc_up << "/" << cyc_down << "/" << (cyc_up + cyc_down) << "\n";
  if (max_rel_l2 > 2e-5) {
    throw std::runtime_error("MoE stream FP32 parity failed: max_rel_l2=" +
                             std::to_string(max_rel_l2));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <libgaudi_kernels_bundle.so>\n";
    return 2;
  }
  Provider p(argv[1]);
  std::mt19937 rng(20261121);
  std::cout << "=== gk_moe_stream_{up_act,down_acc}_{bf16,fp8}_v1 tpcsim ===\n";

  for (bool is_fp8 : {true, false}) {
    // 1. cnt=1 fast256 + tail128 (narrow-intermediate I=640 geometry, small H=512 for fast sim)
    run_moe_case(p, is_fp8, 0, 512, 640, 4, 1, 2, false, false, rng);
    // 2. cnt=1 / 2 / 4 skewed (tests cnt1, cnt2, cnt4 fast256 paths)
    run_moe_case(p, is_fp8, 0, 512, 512, 4, 2, 2, true, false, rng);
    run_moe_case(p, is_fp8, 0, 512, 512, 4, 4, 2, true, false, rng);
    // 3. QuickGELU (act_mode=1) and GeLU-tanh (act_mode=2)
    run_moe_case(p, is_fp8, 1, 512, 512, 4, 3, 2, true, false, rng);
    run_moe_case(p, is_fp8, 2, 512, 512, 4, 4, 2, false, false, rng);
    // 4. Compact mode cnt=6 (>4 -> mb+=4 chunking!)
    run_moe_case(p, is_fp8, 0, 512, 512, 2, 6, 1, true, true, rng);
    // 5. Unaligned / partial tail (H=320, I=192 -> non-128-multiple inter + partial <128 + sb_lo!=sb_hi)
    run_moe_case(p, is_fp8, 0, 320, 192, 4, 2, 2, true, false, rng);
  }
  std::cout << "ALL PASSED!\n";
  return 0;
}
