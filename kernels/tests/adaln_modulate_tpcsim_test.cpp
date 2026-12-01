// SPDX-License-Identifier: Apache-2.0
// TPC simulator verification for DiT/Video-Transformer AdaLN modulation
// (gk_adaln_modulate_bf16_v1) and gated residual add (gk_gated_residual_add_bf16_v1).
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

uint16_t bf16_rne(float v) {
  if (v == 0.0f) return std::signbit(v) ? 0x8000U : 0x0000U;
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

float bf16_to_f32(uint16_t h) {
  return std::bit_cast<float>(static_cast<uint32_t>(h) << 16);
}

int bf16_ordered(uint16_t x) {
  return (x & 0x8000U) ? (32768 - static_cast<int>(x & 0x7fffU))
                       : (32768 + static_cast<int>(x));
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

void test_adaln_modulate(const Provider& provider, uint32_t D, uint32_t num_chunks, uint32_t M,
                         uint32_t L, int32_t shift_chunk, int32_t scale_chunk, int32_t has_gamma,
                         bool dummy_gamma, float eps, const char* label) {
  std::mt19937 rng(4242 + D + shift_chunk * 13 + has_gamma * 7);
  std::normal_distribution<float> nd(0.0f, 1.25f);
  std::uniform_real_distribution<float> gd(0.5f, 1.5f);
  std::uniform_int_distribution<int32_t> idist(0, static_cast<int32_t>(M - 1));

  std::vector<uint16_t> x(static_cast<size_t>(L) * D);
  std::vector<uint16_t> mod_table(static_cast<size_t>(M) * num_chunks * D);
  std::vector<int32_t> adaln_idx(L);
  const uint32_t gamma_len = (has_gamma == 0 && dummy_gamma) ? 1U : D;
  std::vector<uint16_t> gamma(gamma_len);
  std::vector<uint16_t> y(static_cast<size_t>(L) * D, 0x7fc1);

  for (auto& v : x) v = bf16_rne(nd(rng));
  for (auto& v : mod_table) v = bf16_rne(nd(rng) * 0.5f);
  for (uint32_t t = 0; t < L; ++t) adaln_idx[t] = idist(rng);
  for (auto& v : gamma) v = bf16_rne(gd(rng));

  struct {
    float epsilon;
    int32_t shift_chunk;
    int32_t scale_chunk;
    int32_t has_gamma;
  } p{eps, shift_chunk, scale_chunk, has_gamma};

  std::vector<tpc_tests::TensorDesc2> d{
      make_desc(x.data(), DATA_BF16, {D, L}),
      make_desc(mod_table.data(), DATA_BF16, {static_cast<uint64_t>(num_chunks) * D, M}),
      make_desc(adaln_idx.data(), DATA_I32, {L}),
      make_desc(gamma.data(), DATA_BF16, {gamma_len}),
      make_desc(y.data(), DATA_BF16, {D, L}),
  };
  provider.run("gk_adaln_modulate_bf16_v1",
               {make_tensor(DATA_BF16, {D, L}),
                make_tensor(DATA_BF16, {static_cast<uint64_t>(num_chunks) * D, M}),
                make_tensor(DATA_I32, {L}),
                make_tensor(DATA_BF16, {gamma_len})},
               {make_tensor(DATA_BF16, {D, L})}, d, &p, sizeof(p));

  double max_rel_l2 = 0.0;
  double max_cancel_abs = 0.0;
  int max_ulp = 0;
  for (uint32_t t = 0; t < L; ++t) {
    double ss = 0.0;
    for (uint32_t c = 0; c < D; ++c) {
      double xv = static_cast<double>(bf16_to_f32(x[static_cast<size_t>(t) * D + c]));
      ss += xv * xv;
    }
    double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(D) + static_cast<double>(eps));
    const size_t m = static_cast<size_t>(adaln_idx[t]);
    const size_t shift_base = m * num_chunks * D + static_cast<size_t>(shift_chunk) * D;
    const size_t scale_base = m * num_chunks * D + static_cast<size_t>(scale_chunk) * D;
    double err2 = 0.0, ref2 = 0.0;
    for (uint32_t c = 0; c < D; ++c) {
      double xv = static_cast<double>(bf16_to_f32(x[static_cast<size_t>(t) * D + c]));
      double gv = has_gamma ? static_cast<double>(bf16_to_f32(gamma[c])) : 1.0;
      double sv = static_cast<double>(bf16_to_f32(mod_table[shift_base + c]));
      double cv = static_cast<double>(bf16_to_f32(mod_table[scale_base + c]));
      double term = (xv * inv_rms * gv) * (1.0 + cv);
      double ref = term + sv;
      uint16_t ref_bf16 = bf16_rne(static_cast<float>(ref));
      uint16_t got_bf16 = y[static_cast<size_t>(t) * D + c];
      double got = static_cast<double>(bf16_to_f32(got_bf16));
      double diff = got - ref;
      err2 += diff * diff;
      ref2 += ref * ref;
      const double scale_mag = std::abs(term) + std::abs(sv);
      if (std::abs(ref) >= 1e-3 * scale_mag && std::abs(ref) >= 1e-5) {
        max_ulp = std::max(max_ulp, std::abs(bf16_ordered(got_bf16) - bf16_ordered(ref_bf16)));
      } else {
        max_cancel_abs = std::max(max_cancel_abs, std::abs(diff));
      }
    }
    if (ref2 > 0.0) max_rel_l2 = std::max(max_rel_l2, std::sqrt(err2 / ref2));
  }
  std::cout << label << " max_row_rel_l2=" << max_rel_l2
            << " max_ulp=" << max_ulp << " max_cancel_abs=" << max_cancel_abs << "\n";
  if (!(max_rel_l2 < 5e-3) || max_ulp > 1 || !(max_cancel_abs < 1e-4)) {
    throw std::runtime_error(std::string(label) + ": accuracy threshold exceeded");
  }
}

void test_gated_residual_add(const Provider& provider, uint32_t D, uint32_t num_chunks, uint32_t M,
                             uint32_t L, int32_t gate_chunk, const char* label) {
  std::mt19937 rng(7777 + D + gate_chunk * 19);
  std::normal_distribution<float> nd(0.0f, 1.5f);
  std::uniform_int_distribution<int32_t> idist(0, static_cast<int32_t>(M - 1));

  std::vector<uint16_t> res(static_cast<size_t>(L) * D);
  std::vector<uint16_t> sub(static_cast<size_t>(L) * D);
  std::vector<uint16_t> mod_table(static_cast<size_t>(M) * num_chunks * D);
  std::vector<int32_t> adaln_idx(L);
  std::vector<uint16_t> out(static_cast<size_t>(L) * D, 0x7fc1);

  for (auto& v : res) v = bf16_rne(nd(rng));
  for (auto& v : sub) v = bf16_rne(nd(rng));
  for (auto& v : mod_table) v = bf16_rne(nd(rng) * 0.5f);
  for (uint32_t t = 0; t < L; ++t) adaln_idx[t] = idist(rng);

  std::vector<tpc_tests::TensorDesc2> d{
      make_desc(res.data(), DATA_BF16, {D, L}),
      make_desc(sub.data(), DATA_BF16, {D, L}),
      make_desc(mod_table.data(), DATA_BF16, {static_cast<uint64_t>(num_chunks) * D, M}),
      make_desc(adaln_idx.data(), DATA_I32, {L}),
      make_desc(out.data(), DATA_BF16, {D, L}),
  };
  provider.run("gk_gated_residual_add_bf16_v1",
               {make_tensor(DATA_BF16, {D, L}),
                make_tensor(DATA_BF16, {D, L}),
                make_tensor(DATA_BF16, {static_cast<uint64_t>(num_chunks) * D, M}),
                make_tensor(DATA_I32, {L})},
               {make_tensor(DATA_BF16, {D, L})}, d, &gate_chunk, sizeof(gate_chunk));

  double max_rel_l2 = 0.0;
  uint64_t exact_mismatches = 0;
  for (uint32_t t = 0; t < L; ++t) {
    const size_t m = static_cast<size_t>(adaln_idx[t]);
    const size_t gate_base = m * num_chunks * D + static_cast<size_t>(gate_chunk) * D;
    double err2 = 0.0, ref2 = 0.0;
    for (uint32_t c = 0; c < D; ++c) {
      double rv = static_cast<double>(bf16_to_f32(res[static_cast<size_t>(t) * D + c]));
      double sv = static_cast<double>(bf16_to_f32(sub[static_cast<size_t>(t) * D + c]));
      double gv = static_cast<double>(bf16_to_f32(mod_table[gate_base + c]));
      double ref = rv + gv * sv;
      uint16_t ref_bf16 = bf16_rne(static_cast<float>(ref));
      uint16_t got_bf16 = out[static_cast<size_t>(t) * D + c];
      double got = static_cast<double>(bf16_to_f32(got_bf16));
      double diff = got - ref;
      err2 += diff * diff;
      ref2 += ref * ref;
      if (got_bf16 != ref_bf16 && !(bf16_to_f32(got_bf16) == 0.0f && bf16_to_f32(ref_bf16) == 0.0f)) {
        if (std::abs(bf16_ordered(got_bf16) - bf16_ordered(ref_bf16)) > 1) ++exact_mismatches;
      }
    }
    if (ref2 > 0.0) max_rel_l2 = std::max(max_rel_l2, std::sqrt(err2 / ref2));
  }
  std::cout << label << " max_row_rel_l2=" << max_rel_l2
            << " gt1_ulp_mismatches=" << exact_mismatches << "\n";
  if (!(max_rel_l2 < 5e-3) || exact_mismatches != 0) {
    throw std::runtime_error(std::string(label) + ": accuracy threshold exceeded");
  }
}

void test_glue_rejects(const Provider& provider) {
  struct AdalnParams { float eps; int32_t s, c, g; };
  // Bad unaligned width 192
  AdalnParams ok{1e-5f, 0, 1, 0};
  if (provider.query("gk_adaln_modulate_bf16_v1",
                     {make_tensor(DATA_BF16, {192, 4}), make_tensor(DATA_BF16, {1152, 2}),
                      make_tensor(DATA_I32, {4}), make_tensor(DATA_BF16, {1})},
                     {make_tensor(DATA_BF16, {192, 4})}, &ok, sizeof(ok)) !=
      GLUE_INCOMPATIBLE_INPUT_SIZE)
    throw std::runtime_error("adaln accepted unaligned width 192");
  // Out-of-range chunk index
  AdalnParams bad_chunk{1e-5f, 0, 6, 0};
  if (provider.query("gk_adaln_modulate_bf16_v1",
                     {make_tensor(DATA_BF16, {256, 4}), make_tensor(DATA_BF16, {1536, 2}),
                      make_tensor(DATA_I32, {4}), make_tensor(DATA_BF16, {1})},
                     {make_tensor(DATA_BF16, {256, 4})}, &bad_chunk, sizeof(bad_chunk)) !=
      GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
    throw std::runtime_error("adaln accepted out-of-range scale_chunk");
  // has_gamma=1 with dummy {1} gamma rejected
  AdalnParams need_gamma{1e-5f, 0, 1, 1};
  if (provider.query("gk_adaln_modulate_bf16_v1",
                     {make_tensor(DATA_BF16, {256, 4}), make_tensor(DATA_BF16, {1536, 2}),
                      make_tensor(DATA_I32, {4}), make_tensor(DATA_BF16, {1})},
                     {make_tensor(DATA_BF16, {256, 4})}, &need_gamma, sizeof(need_gamma)) !=
      GLUE_INCOMPATIBLE_INPUT_SIZE)
    throw std::runtime_error("adaln accepted dummy gamma when has_gamma=1");
  // Negative epsilon rejected
  AdalnParams neg_eps{-1e-5f, 0, 1, 0};
  if (provider.query("gk_adaln_modulate_bf16_v1",
                     {make_tensor(DATA_BF16, {256, 4}), make_tensor(DATA_BF16, {1536, 2}),
                      make_tensor(DATA_I32, {4}), make_tensor(DATA_BF16, {1})},
                     {make_tensor(DATA_BF16, {256, 4})}, &neg_eps, sizeof(neg_eps)) !=
      GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
    throw std::runtime_error("adaln accepted negative epsilon");
  // Gated residual out-of-range gate_chunk rejected
  int32_t bad_gate = 6;
  if (provider.query("gk_gated_residual_add_bf16_v1",
                     {make_tensor(DATA_BF16, {256, 4}), make_tensor(DATA_BF16, {256, 4}),
                      make_tensor(DATA_BF16, {1536, 2}), make_tensor(DATA_I32, {4})},
                     {make_tensor(DATA_BF16, {256, 4})}, &bad_gate, sizeof(bad_gate)) !=
      GLUE_UNSUPPORTED_LAYER_CONFIGURATION)
    throw std::runtime_error("gated_residual_add accepted out-of-range gate_chunk");
  std::cout << "adaln_glue_rejects: PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: " << argv[0] << " <path-to-libgaudi_kernels_bundle.so>\n";
    return 2;
  }
  Provider provider(argv[1]);
  test_glue_rejects(provider);
  // Large DiT AdaLN dims (D=5376, 6 chunks, M=9, L=17): MSA (0,1,2) & MLP (3,4,5)
  test_adaln_modulate(provider, 5376, 6, 9, 17, 0, 1, 0, true, 1e-5f, "h3_msa_5376_nogamma_dummy");
  test_adaln_modulate(provider, 5376, 6, 9, 17, 3, 4, 0, false, 1e-5f, "h3_mlp_5376_nogamma_full");
  test_adaln_modulate(provider, 5376, 6, 9, 17, 0, 1, 1, false, 1e-5f, "h3_msa_5376_gamma");
  test_gated_residual_add(provider, 5376, 6, 9, 17, 2, "h3_msa_gate_5376");
  test_gated_residual_add(provider, 5376, 6, 9, 17, 5, "h3_mlp_gate_5376");
  // Non-H3 dimensions (D=1024 final-norm 2 chunks; odd tile count D=384)
  test_adaln_modulate(provider, 1024, 2, 4, 5, 0, 1, 1, false, 1e-6f, "generic_1024_2chunk_gamma");
  test_adaln_modulate(provider, 384, 6, 3, 4, 3, 4, 0, true, 1e-5f, "generic_384_odd_tiles");
  test_gated_residual_add(provider, 1024, 6, 4, 5, 2, "generic_1024_gate");
  test_gated_residual_add(provider, 384, 6, 3, 4, 5, "generic_384_odd_tiles_gate");
  std::cout << "adaln_modulate_tpcsim_test: PASS\n";
  return 0;
}
