// End-to-end tpcsim numerical & cycle verification for gk_causal_conv1d_update_bf16_v1
// and gk_gdn_recurrent_{f32,bf16}_v1 (T==1 decode fast path, multi-token, partial K/V,
// state_len 3 & 4, pad_slot no-write, has_init 0/1, fuse_gating 0/1).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <tpc_kernel_lib_interface.h>
#include <tpc_test_core_api.h>

namespace {

using namespace tpc_lib_api;

uint16_t f32_to_bf16(float x) {
  uint32_t u = std::bit_cast<uint32_t>(x);
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

Tensor make_tensor(TensorDataType dtype, std::initializer_list<uint64_t> sizes) {
  Tensor t{};
  t.geometry.dataType = dtype;
  t.geometry.dims = static_cast<uint32_t>(sizes.size());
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

template <typename T>
tpc_tests::TensorDesc2 make_desc(const Tensor& t, T* data) {
  tpc_tests::TensorDesc2 desc{};
  desc.baseAddrUnion.baseAddr = reinterpret_cast<uint64_t>(data);
  desc.paddingValue = 0;
  desc.pref_stride = 0x00ba0000U;
  const auto dtype = t.geometry.dataType;
  uint32_t elem_size_type =
      (dtype == DATA_F8_143 || dtype == DATA_U8) ? 0 : ((dtype == DATA_BF16 || dtype == DATA_F16) ? 1 : 2);
  std::array<uint64_t, DEF_NUM_DIMS_IN_IRF> full_sizes{1, 1, 1, 1, 1};
  for (unsigned d = 0; d < t.geometry.dims; ++d) full_sizes.at(d) = t.geometry.maxSizes[d];
  uint32_t last_dim = 0;
  for (unsigned d = 0; d < t.geometry.dims; ++d) {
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
  void* dl = nullptr;
  pfnInstantiateTpcKernel instantiate = nullptr;

  explicit Provider(const char* so_path) {
    dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) throw std::runtime_error(dlerror());
    instantiate = reinterpret_cast<pfnInstantiateTpcKernel>(dlsym(dl, "InstantiateTpcKernel"));
    if (!instantiate) throw std::runtime_error("missing InstantiateTpcKernel");
  }
  ~Provider() {
    if (dl) dlclose(dl);
  }

  unsigned run(const char* guid, std::vector<Tensor> ins, std::vector<Tensor> outs,
               std::vector<tpc_tests::TensorDesc2>& descs, const void* params,
               uint32_t params_size) const {
    HabanaKernelParams kp{};
    kp.apiVersion = 1;
    kp.deviceId = DEVICE_ID_GAUDI2;
    std::strcpy(kp.guid.name, guid);
    kp.inputTensorNr = static_cast<uint32_t>(ins.size());
    kp.inputTensors = ins.data();
    kp.outputTensorNr = static_cast<uint32_t>(outs.size());
    kp.outputTensors = outs.data();
    kp.nodeParams.nodeParams = const_cast<void*>(params);
    kp.nodeParams.nodeParamsSize = params_size;

    HabanaKernelInstantiation inst{};
    std::vector<TensorAccessPattern> in_ap(ins.size()), out_ap(outs.size());
    inst.inputTensorAccessPattern = in_ap.data();
    inst.outputTensorAccessPattern = out_ap.data();
    if (instantiate(&kp, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER || !inst.kernel.elfSize) {
      throw std::runtime_error(std::string("ELF size query failed: ") + guid);
    }
    std::vector<uint8_t> elf(inst.kernel.elfSize);
    inst.kernel.kernelElf = elf.data();
    if (instantiate(&kp, &inst) != GLUE_SUCCESS) {
      throw std::runtime_error(std::string("instantiate failed: ") + guid);
    }
    VPEStats stats{};
    const unsigned cycles = tpc_tests::RunSimulation(
        kp, inst, descs, stats, tpc_tests::e_accessPatternDefaultMode);
    if (cycles == 0 || stats.instructionsExecuted == 0) {
      throw std::runtime_error(std::string("RunSimulation failed: ") + guid);
    }
    return cycles;
  }
};

void test_conv1d_update(const Provider& prov, int D, int B, int W, int S, int num_slots,
                        int has_bias, int apply_silu, int pad_slot, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<uint16_t> x(static_cast<size_t>(B) * D);
  for (auto& v : x) v = f32_to_bf16(dist(rng));
  std::vector<float> weight_t(static_cast<size_t>(W) * D);
  for (auto& v : weight_t) v = dist(rng) * 0.5f;
  std::vector<float> bias(has_bias ? D : 1, 0.0f);
  if (has_bias) for (auto& v : bias) v = dist(rng) * 0.2f;

  std::vector<int32_t> state_indices(B);
  for (int b = 0; b < B; ++b) state_indices[b] = (b == B - 1 && B > 1) ? pad_slot : (b % (num_slots - 1));

  std::vector<uint16_t> state(static_cast<size_t>(num_slots) * D * S);
  for (auto& v : state) v = f32_to_bf16(dist(rng));
  std::vector<uint16_t> state_ref = state;
  std::vector<uint16_t> out(static_cast<size_t>(B) * D, 0xbeef);

  // Reference (CPU FP32)
  std::vector<float> out_ref(static_cast<size_t>(B) * D, 0.0f);
  const int hist_len = W - 1;
  const int hist_off = S - hist_len;
  for (int b = 0; b < B; ++b) {
    int slot = state_indices[b];
    bool valid = (slot >= 0 && slot != pad_slot && slot < num_slots);
    for (int d = 0; d < D; ++d) {
      if (!valid) {
        out_ref[b * D + d] = 0.0f;
        continue;
      }
      float acc = has_bias ? bias[d] : 0.0f;
      for (int tw = 0; tw < hist_len; ++tw) {
        float sv = bf16_to_f32(state_ref[(slot * D + d) * S + (hist_off + tw)]);
        acc += sv * weight_t[tw * D + d];
      }
      float xv = bf16_to_f32(x[b * D + d]);
      acc += xv * weight_t[hist_len * D + d];
      if (apply_silu) acc = acc / (1.0f + std::exp(-acc));
      out_ref[b * D + d] = acc;
      for (int s = 0; s < S - 1; ++s) {
        state_ref[(slot * D + d) * S + s] = state_ref[(slot * D + d) * S + s + 1];
      }
      state_ref[(slot * D + d) * S + (S - 1)] = x[b * D + d];
    }
  }

  std::vector<Tensor> ins = {
      make_tensor(DATA_BF16, {static_cast<uint64_t>(D), static_cast<uint64_t>(B)}),
      make_tensor(DATA_F32, {static_cast<uint64_t>(D), static_cast<uint64_t>(W)}),
      make_tensor(DATA_F32, {static_cast<uint64_t>(has_bias ? D : 1)}),
      make_tensor(DATA_I32, {static_cast<uint64_t>(B)}),
      make_tensor(DATA_BF16, {static_cast<uint64_t>(S), static_cast<uint64_t>(D), static_cast<uint64_t>(num_slots)}),
  };
  std::vector<Tensor> outs = {
      make_tensor(DATA_BF16, {static_cast<uint64_t>(S), static_cast<uint64_t>(D), static_cast<uint64_t>(num_slots)}),
      make_tensor(DATA_BF16, {static_cast<uint64_t>(D), static_cast<uint64_t>(B)}),
  };
  std::vector<tpc_tests::TensorDesc2> descs = {
      make_desc(ins[0], x.data()),
      make_desc(ins[1], weight_t.data()),
      make_desc(ins[2], bias.data()),
      make_desc(ins[3], state_indices.data()),
      make_desc(ins[4], state.data()),
      make_desc(outs[0], state.data()),  // in-place RMW!
      make_desc(outs[1], out.data()),
  };
  struct { int32_t has_bias, apply_silu, pad_slot; } p{has_bias, apply_silu, pad_slot};
  uint64_t cyc = prov.run("gk_causal_conv1d_update_bf16_v1", ins, outs, descs, &p, sizeof(p));

  double max_abs = 0.0;
  for (size_t i = 0; i < out.size(); ++i) {
    max_abs = std::max(max_abs, std::abs(static_cast<double>(bf16_to_f32(out[i])) - out_ref[i]));
  }
  int state_mismatches = 0;
  for (size_t i = 0; i < state.size(); ++i) {
    if (state[i] != state_ref[i]) ++state_mismatches;
  }
  std::cout << "  conv1d D=" << D << " B=" << B << " W=" << W << " S=" << S
            << " bias=" << has_bias << " silu=" << apply_silu
            << " -> max_abs=" << max_abs << " st_diff=" << state_mismatches
            << " cyc=" << cyc << "\n";
  if (state_mismatches != 0 || max_abs > 2e-2) {
    throw std::runtime_error("conv1d_update parity failed");
  }
}

void test_gdn_recurrent(const Provider& prov, bool state_bf16, int B, int T_per_seq,
                        int H, int HV, int K, int V, int fuse_gating, int has_init_flag,
                        uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
  const int T = B * T_per_seq;
  const int num_slots = B + 2;
  const int pad_slot = num_slots - 1;
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(K));

  std::vector<uint16_t> q(static_cast<size_t>(T) * H * K);
  std::vector<uint16_t> k(static_cast<size_t>(T) * H * K);
  std::vector<uint16_t> v(static_cast<size_t>(T) * HV * V);
  for (auto& x : q) x = f32_to_bf16(dist(rng));
  for (auto& x : k) x = f32_to_bf16(dist(rng));
  for (auto& x : v) x = f32_to_bf16(dist(rng));

  std::vector<float> a_or_g(static_cast<size_t>(T) * HV);
  std::vector<float> b_or_beta(static_cast<size_t>(T) * HV);
  for (auto& x : a_or_g) x = fuse_gating ? dist(rng) : (-std::abs(dist(rng)) - 0.1f);
  for (auto& x : b_or_beta) x = fuse_gating ? dist(rng) : (0.2f + 0.5f * std::abs(dist(rng)));
  std::vector<float> A_log(HV), dt_bias(HV);
  for (auto& x : A_log) x = dist(rng) * 0.5f;
  for (auto& x : dt_bias) x = dist(rng) * 0.5f;

  std::vector<int32_t> qsl(B + 1), cidx(B), hinit(B, has_init_flag);
  for (int b = 0; b <= B; ++b) qsl[b] = b * T_per_seq;
  for (int b = 0; b < B; ++b) cidx[b] = (b == B - 1 && B > 1) ? pad_slot : b;

  const size_t ssm_elems = static_cast<size_t>(num_slots) * HV * V * K;
  std::vector<float> ssm_f32(ssm_elems);
  std::vector<uint16_t> ssm_bf16(ssm_elems);
  for (size_t i = 0; i < ssm_elems; ++i) {
    float val = dist(rng) * 0.3f;
    ssm_bf16[i] = f32_to_bf16(val);
    ssm_f32[i] = state_bf16 ? bf16_to_f32(ssm_bf16[i]) : val;
  }
  std::vector<float> ssm_ref = ssm_f32;
  std::vector<uint16_t> out(static_cast<size_t>(T) * HV * V, 0xbeef);
  std::vector<float> out_ref(static_cast<size_t>(T) * HV * V, 0.0f);

  const int gqa = HV / H;
  for (int b = 0; b < B; ++b) {
    int slot = cidx[b];
    bool valid = (slot >= 0 && slot != pad_slot && slot < num_slots);
    for (int hv = 0; hv < HV; ++hv) {
      int h_qk = hv / gqa;
      if (!valid) {
        for (int t = qsl[b]; t < qsl[b + 1]; ++t)
          for (int vr = 0; vr < V; ++vr) out_ref[(t * HV + hv) * V + vr] = 0.0f;
        continue;
      }
      std::vector<double> h(static_cast<size_t>(V) * K, 0.0);
      if (hinit[b]) {
        for (int vr = 0; vr < V; ++vr)
          for (int kr = 0; kr < K; ++kr)
            h[vr * K + kr] = ssm_ref[((slot * HV + hv) * V + vr) * K + kr];
      }
      double neg_exp_a = fuse_gating ? -std::exp(static_cast<double>(A_log[hv])) : 0.0;
      for (int t = qsl[b]; t < qsl[b + 1]; ++t) {
        std::vector<double> qv(K), kv(K);
        double sq = 0.0, sk = 0.0;
        for (int kr = 0; kr < K; ++kr) {
          qv[kr] = bf16_to_f32(q[(t * H + h_qk) * K + kr]);
          kv[kr] = bf16_to_f32(k[(t * H + h_qk) * K + kr]);
          sq += qv[kr] * qv[kr];
          sk += kv[kr] * kv[kr];
        }
        double qm = q_scale / std::sqrt(sq + 1e-6);
        double km = 1.0 / std::sqrt(sk + 1e-6);
        for (int kr = 0; kr < K; ++kr) { qv[kr] *= qm; kv[kr] *= km; }
        double ag = a_or_g[t * HV + hv];
        double bb = b_or_beta[t * HV + hv];
        double gv = fuse_gating ? neg_exp_a * std::log1p(std::exp(ag + dt_bias[hv])) : ag;
        double beta = fuse_gating ? (1.0 / (1.0 + std::exp(-bb))) : bb;
        double decay = std::exp(gv);
        for (int vr = 0; vr < V; ++vr) {
          double pred = 0.0;
          for (int kr = 0; kr < K; ++kr) {
            h[vr * K + kr] *= decay;
            pred += h[vr * K + kr] * kv[kr];
          }
          double vv = bf16_to_f32(v[(t * HV + hv) * V + vr]);
          double delta = (vv - pred) * beta;
          double o = 0.0;
          for (int kr = 0; kr < K; ++kr) {
            h[vr * K + kr] += kv[kr] * delta;
            o += h[vr * K + kr] * qv[kr];
          }
          out_ref[(t * HV + hv) * V + vr] = static_cast<float>(o);
        }
      }
      for (int vr = 0; vr < V; ++vr)
        for (int kr = 0; kr < K; ++kr)
          ssm_ref[((slot * HV + hv) * V + vr) * K + kr] = static_cast<float>(h[vr * K + kr]);
    }
  }

  const TensorDataType st_dt = state_bf16 ? DATA_BF16 : DATA_F32;
  std::vector<Tensor> ins = {
      make_tensor(DATA_BF16, {static_cast<uint64_t>(K), static_cast<uint64_t>(H), static_cast<uint64_t>(T)}),
      make_tensor(DATA_BF16, {static_cast<uint64_t>(K), static_cast<uint64_t>(H), static_cast<uint64_t>(T)}),
      make_tensor(DATA_BF16, {static_cast<uint64_t>(V), static_cast<uint64_t>(HV), static_cast<uint64_t>(T)}),
      make_tensor(DATA_F32, {static_cast<uint64_t>(HV), static_cast<uint64_t>(T)}),
      make_tensor(DATA_F32, {static_cast<uint64_t>(HV), static_cast<uint64_t>(T)}),
      make_tensor(DATA_F32, {static_cast<uint64_t>(HV)}),
      make_tensor(DATA_F32, {static_cast<uint64_t>(HV)}),
      make_tensor(DATA_I32, {static_cast<uint64_t>(B + 1)}),
      make_tensor(DATA_I32, {static_cast<uint64_t>(B)}),
      make_tensor(DATA_I32, {static_cast<uint64_t>(B)}),
      make_tensor(st_dt, {static_cast<uint64_t>(K), static_cast<uint64_t>(V), static_cast<uint64_t>(HV), static_cast<uint64_t>(num_slots)}),
  };
  std::vector<Tensor> outs = {
      make_tensor(st_dt, {static_cast<uint64_t>(K), static_cast<uint64_t>(V), static_cast<uint64_t>(HV), static_cast<uint64_t>(num_slots)}),
      make_tensor(DATA_BF16, {static_cast<uint64_t>(V), static_cast<uint64_t>(HV), static_cast<uint64_t>(T)}),
  };
  std::vector<tpc_tests::TensorDesc2> descs = {
      make_desc(ins[0], q.data()),
      make_desc(ins[1], k.data()),
      make_desc(ins[2], v.data()),
      make_desc(ins[3], a_or_g.data()),
      make_desc(ins[4], b_or_beta.data()),
      make_desc(ins[5], A_log.data()),
      make_desc(ins[6], dt_bias.data()),
      make_desc(ins[7], qsl.data()),
      make_desc(ins[8], cidx.data()),
      make_desc(ins[9], hinit.data()),
      state_bf16 ? make_desc(ins[10], ssm_bf16.data()) : make_desc(ins[10], ssm_f32.data()),
      state_bf16 ? make_desc(outs[0], ssm_bf16.data()) : make_desc(outs[0], ssm_f32.data()),
      make_desc(outs[1], out.data()),
  };
  struct { int32_t batch_size, fuse_gating, pad_slot; float q_scale; } p{B, fuse_gating, pad_slot, q_scale};
  const char* guid = state_bf16 ? "gk_gdn_recurrent_bf16_v1" : "gk_gdn_recurrent_f32_v1";
  uint64_t cyc = prov.run(guid, ins, outs, descs, &p, sizeof(p));

  double max_out_abs = 0.0, max_st_abs = 0.0;
  for (size_t i = 0; i < out.size(); ++i)
    max_out_abs = std::max(max_out_abs, std::abs(static_cast<double>(bf16_to_f32(out[i])) - out_ref[i]));
  for (size_t i = 0; i < ssm_elems; ++i) {
    float got = state_bf16 ? bf16_to_f32(ssm_bf16[i]) : ssm_f32[i];
    max_st_abs = std::max(max_st_abs, std::abs(static_cast<double>(got) - ssm_ref[i]));
  }
  const double st_lim = state_bf16 ? 1.5e-2 : 5e-5;
  std::cout << "  gdn_" << (state_bf16 ? "bf16" : "f32 ") << " B=" << B << " T=" << T_per_seq
            << " H=" << H << "/" << HV << " K=" << K << " V=" << V
            << " fg=" << fuse_gating << " init=" << has_init_flag
            << " -> out_abs=" << max_out_abs << " st_abs=" << max_st_abs
            << " cyc=" << cyc << "\n";
  if (max_out_abs > 1.5e-2 || max_st_abs > st_lim) {
    throw std::runtime_error("gdn_recurrent parity failed");
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <libgaudi_kernels_bundle.so>\n";
    return 2;
  }
  Provider prov(argv[1]);
  std::cout << "=== gk_causal_conv1d_update_bf16_v1 tpcsim ===\n";
  test_conv1d_update(prov, 256, 2, 4, 3, 4, 1, 1, 3, 101);
  test_conv1d_update(prov, 256, 2, 4, 4, 4, 1, 0, 3, 102);
  test_conv1d_update(prov, 128, 1, 4, 3, 4, 0, 1, 3, 103);
  test_conv1d_update(prov, 192, 2, 4, 3, 4, 1, 1, 3, 104);
  test_conv1d_update(prov, 128, 1, 3, 3, 4, 1, 1, 3, 105);

  std::cout << "=== gk_gdn_recurrent_{f32,bf16}_v1 tpcsim ===\n";
  test_gdn_recurrent(prov, false, 1, 1, 2, 4, 128, 128, 1, 1, 201);
  test_gdn_recurrent(prov, true,  1, 1, 2, 4, 128, 128, 1, 1, 202);
  test_gdn_recurrent(prov, false, 2, 1, 2, 4, 128, 128, 0, 0, 203);
  test_gdn_recurrent(prov, false, 2, 3, 2, 4, 128, 128, 1, 1, 204);
  test_gdn_recurrent(prov, true,  2, 3, 2, 4, 128, 128, 1, 1, 205);
  test_gdn_recurrent(prov, false, 1, 2, 2, 4, 64,  64,  1, 1, 206);
  test_gdn_recurrent(prov, false, 1, 1, 1, 2, 128, 192, 1, 1, 207);
  std::cout << "ALL GDN DECODE TESTS PASSED!\n";
  return 0;
}
