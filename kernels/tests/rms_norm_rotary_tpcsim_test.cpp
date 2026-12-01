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
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
  return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

int bf16_ulp_diff(uint16_t a, uint16_t b) {
  auto to_ordered = [](uint16_t u) -> int32_t {
    return (u & 0x8000u) ? (0x8000 - static_cast<int32_t>(u))
                         : static_cast<int32_t>(u);
  };
  return std::abs(to_ordered(a) - to_ordered(b));
}

bool bf16_is_nan(uint16_t u) {
  return (u & 0x7f80u) == 0x7f80u && (u & 0x007fu) != 0u;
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

void test_rms_norm_case(const Provider& p, uint64_t width, uint64_t rows, float eps,
                        float weight_offset, bool use_8byte_params, bool edge_rows,
                        std::mt19937& rng, int& overall_max_ulp) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> x(rows * width), gamma(width), out(rows * width, 0xdead);

  for (uint64_t c = 0; c < width; ++c) {
    gamma[c] = f32_to_bf16(0.5f + 0.5f * nd(rng));
  }
  for (uint64_t r = 0; r < rows; ++r) {
    // Distinct per-row scale so any cross-row lane mixup fails loudly.
    const float row_scale = std::ldexp(1.0f, static_cast<int>((r % 11) - 5));
    for (uint64_t c = 0; c < width; ++c) {
      x[r * width + c] = f32_to_bf16(row_scale * nd(rng));
    }
  }
  if (edge_rows && rows >= 8) {
    // Row 1: all zeros.
    for (uint64_t c = 0; c < width; ++c) x[1 * width + c] = f32_to_bf16(0.0f);
    // Row 2: huge finite (x^2 overflows to +Inf -> inv = 0 -> out = 0).
    for (uint64_t c = 0; c < width; ++c) x[2 * width + c] = f32_to_bf16(1e20f);
    // Row 3: tiny (1e-6).
    for (uint64_t c = 0; c < width; ++c) x[3 * width + c] = f32_to_bf16(1e-6f * (1.0f + float(c % 7)));
    // Row 4: NaN in one lane -> whole row becomes NaN.
    x[4 * width + (width - 1)] = 0x7fc0u;
    // Row 5: uniform 3.5f.
    for (uint64_t c = 0; c < width; ++c) x[5 * width + c] = f32_to_bf16(3.5f);
    // Row 6: extreme dynamic range (+1000 / -0.001).
    for (uint64_t c = 0; c < width; ++c) {
      x[6 * width + c] = f32_to_bf16((c % 17 == 0) ? 1000.0f : -0.001f);
    }
    // Row 7: large 1000.0f normal.
    for (uint64_t c = 0; c < width; ++c) x[7 * width + c] = f32_to_bf16(1000.0f * nd(rng));
  }

  std::vector<tpc_tests::TensorDesc2> descs{
      make_desc(x.data(), DATA_BF16, {width, rows}),
      make_desc(gamma.data(), DATA_BF16, {width}),
      make_desc(out.data(), DATA_BF16, {width, rows}),
  };
  float params2[2] = {eps, weight_offset};
  const unsigned cycles = p.run(
      "gk_rms_norm_bf16_v1",
      {make_tensor(DATA_BF16, {width, rows}), make_tensor(DATA_BF16, {width})},
      {make_tensor(DATA_BF16, {width, rows})},
      descs, params2, use_8byte_params ? 8 : 4);

  int case_max_ulp = 0;
  for (uint64_t r = 0; r < rows; ++r) {
    float sum_sq = 0.0f;
    for (uint64_t c = 0; c < width; ++c) {
      const float v = bf16_to_f32(x[r * width + c]);
      sum_sq += v * v;
    }
    const float mean_sq = sum_sq * (1.0f / static_cast<float>(width)) + eps;
    float inv = 0.0f;
    if (std::isnan(mean_sq)) {
      inv = mean_sq;
    } else if (std::isinf(mean_sq)) {
      inv = 0.0f;
    } else {
      inv = 1.0f / std::sqrt(mean_sq);
    }
    for (uint64_t c = 0; c < width; ++c) {
      const float xv = bf16_to_f32(x[r * width + c]);
      const float gw = bf16_to_f32(gamma[c]) + (use_8byte_params ? weight_offset : 0.0f);
      const float ref_f = (xv * inv) * gw;
      const uint16_t ref_b = f32_to_bf16(ref_f);
      const uint16_t got_b = out[r * width + c];
      if (std::isnan(ref_f)) {
        if (!bf16_is_nan(got_b)) {
          throw std::runtime_error("rms_norm NaN mismatch at w=" + std::to_string(width) +
                                   " r=" + std::to_string(r) + " c=" + std::to_string(c));
        }
        continue;
      }
      if (bf16_is_nan(got_b)) {
        throw std::runtime_error("rms_norm unexpected NaN at w=" + std::to_string(width) +
                                 " r=" + std::to_string(r) + " c=" + std::to_string(c));
      }
      const int ulp = bf16_ulp_diff(got_b, ref_b);
      case_max_ulp = std::max(case_max_ulp, ulp);
      if (ulp > 1) {
        throw std::runtime_error("rms_norm ULP mismatch (" + std::to_string(ulp) +
                                 ") at w=" + std::to_string(width) + " r=" + std::to_string(r) +
                                 " c=" + std::to_string(c) + " got=" +
                                 std::to_string(bf16_to_f32(got_b)) +
                                 " ref=" + std::to_string(bf16_to_f32(ref_b)));
      }
    }
  }
  overall_max_ulp = std::max(overall_max_ulp, case_max_ulp);
  std::cout << "  rms_norm w=" << width << " rows=" << rows
            << " woff=" << (use_8byte_params ? weight_offset : 0.0f)
            << (edge_rows ? " [edges]" : "")
            << " -> max_ulp=" << case_max_ulp
            << " cycles=" << cycles
            << " (" << (double(cycles) / double(rows)) << " cyc/row)\n";
}

void test_rotary_case(const Provider& p, uint64_t rows, uint64_t q_heads, uint64_t k_heads,
                      int32_t head_dim, int32_t rotary_dim, int32_t is_neox,
                      std::mt19937& rng, int& overall_max_ulp) {
  const uint64_t q_w = q_heads * static_cast<uint64_t>(head_dim);
  const uint64_t k_w = k_heads * static_cast<uint64_t>(head_dim);
  const uint64_t cache_rows = 16;
  const uint64_t cache_w = static_cast<uint64_t>(rotary_dim);

  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> q(rows * q_w), k(rows * k_w);
  std::vector<uint16_t> q_out(rows * q_w, 0xdead), k_out(rows * k_w, 0xdead);
  std::vector<uint16_t> cache(cache_rows * cache_w);
  std::vector<int32_t> pos(rows);

  for (uint64_t i = 0; i < q.size(); ++i) q[i] = f32_to_bf16(nd(rng));
  for (uint64_t i = 0; i < k.size(); ++i) k[i] = f32_to_bf16(nd(rng));

  // Inject special BF16 bit patterns in passthrough region [rotary_dim .. head_dim-1]
  // to verify exact bit-level preservation (including Inf / NaN / -0.0 / subnormal).
  const uint16_t specials[] = {0x7f80u, 0xff80u, 0x7fc1u, 0x8000u, 0x0001u, 0x3f80u};
  if (rotary_dim < head_dim) {
    for (uint64_t r = 0; r < rows; ++r) {
      for (uint64_t h = 0; h < q_heads; ++h) {
        for (int d = rotary_dim; d < head_dim; ++d) {
          if ((d - rotary_dim) < 6) {
            q[r * q_w + h * head_dim + d] = specials[(r + h + d) % 6];
          }
        }
      }
      for (uint64_t h = 0; h < k_heads; ++h) {
        for (int d = rotary_dim; d < head_dim; ++d) {
          if ((d - rotary_dim) < 6) {
            k[r * k_w + h * head_dim + d] = specials[(r + h + d + 3) % 6];
          }
        }
      }
    }
  }

  const int half = rotary_dim / 2;
  for (uint64_t r = 0; r < cache_rows; ++r) {
    for (int i = 0; i < half; ++i) {
      const float theta = static_cast<float>(r + 1) * (0.13f * static_cast<float>(i + 1));
      cache[r * cache_w + i] = f32_to_bf16(std::cos(theta));
      cache[r * cache_w + half + i] = f32_to_bf16(std::sin(theta));
    }
  }
  const int32_t sample_pos[] = {-3, 0, 5, 9999, 11, 2, 15, 7};
  for (uint64_t r = 0; r < rows; ++r) pos[r] = sample_pos[r % 8];

  int32_t rparams[3] = {head_dim, rotary_dim, is_neox};
  std::vector<tpc_tests::TensorDesc2> descs{
      make_desc(q.data(), DATA_BF16, {q_w, rows}),
      make_desc(k.data(), DATA_BF16, {k_w, rows}),
      make_desc(pos.data(), DATA_I32, {rows}),
      make_desc(cache.data(), DATA_BF16, {cache_w, cache_rows}),
      make_desc(q_out.data(), DATA_BF16, {q_w, rows}),
      make_desc(k_out.data(), DATA_BF16, {k_w, rows}),
  };
  const unsigned cycles = p.run(
      "gk_rotary_pos_bf16_v1",
      {make_tensor(DATA_BF16, {q_w, rows}), make_tensor(DATA_BF16, {k_w, rows}),
       make_tensor(DATA_I32, {rows}), make_tensor(DATA_BF16, {cache_w, cache_rows})},
      {make_tensor(DATA_BF16, {q_w, rows}), make_tensor(DATA_BF16, {k_w, rows})},
      descs, rparams, sizeof(rparams));

  int case_max_ulp = 0;
  auto verify_tensor = [&](const std::vector<uint16_t>& in, const std::vector<uint16_t>& out,
                           uint64_t heads, const char* tag) {
    const uint64_t w = heads * static_cast<uint64_t>(head_dim);
    for (uint64_t r = 0; r < rows; ++r) {
      const int p_clamped = std::clamp<int>(pos[r], 0, static_cast<int>(cache_rows - 1));
      for (uint64_t h = 0; h < heads; ++h) {
        const uint64_t base = r * w + h * static_cast<uint64_t>(head_dim);
        if (is_neox != 0) {
          for (int i = 0; i < half; ++i) {
            const float x0 = bf16_to_f32(in[base + i]);
            const float x1 = bf16_to_f32(in[base + half + i]);
            const float c = bf16_to_f32(cache[p_clamped * cache_w + i]);
            const float s = bf16_to_f32(cache[p_clamped * cache_w + half + i]);
            const uint16_t r0 = f32_to_bf16(x0 * c - x1 * s);
            const uint16_t r1 = f32_to_bf16(x1 * c + x0 * s);
            const int u0 = bf16_ulp_diff(out[base + i], r0);
            const int u1 = bf16_ulp_diff(out[base + half + i], r1);
            case_max_ulp = std::max(case_max_ulp, std::max(u0, u1));
            if (u0 > 0 || u1 > 0) {
              throw std::runtime_error(std::string("rotary neox mismatch on ") + tag +
                                       " hd=" + std::to_string(head_dim) +
                                       " rd=" + std::to_string(rotary_dim) +
                                       " r=" + std::to_string(r) + " h=" + std::to_string(h) +
                                       " i=" + std::to_string(i));
            }
          }
        } else {
          for (int i = 0; i < half; ++i) {
            const float x0 = bf16_to_f32(in[base + 2 * i]);
            const float x1 = bf16_to_f32(in[base + 2 * i + 1]);
            const float c = bf16_to_f32(cache[p_clamped * cache_w + i]);
            const float s = bf16_to_f32(cache[p_clamped * cache_w + half + i]);
            const uint16_t r0 = f32_to_bf16(x0 * c - x1 * s);
            const uint16_t r1 = f32_to_bf16(x1 * c + x0 * s);
            const int u0 = bf16_ulp_diff(out[base + 2 * i], r0);
            const int u1 = bf16_ulp_diff(out[base + 2 * i + 1], r1);
            case_max_ulp = std::max(case_max_ulp, std::max(u0, u1));
            if (u0 > 0 || u1 > 0) {
              throw std::runtime_error(std::string("rotary inter mismatch on ") + tag +
                                       " hd=" + std::to_string(head_dim) +
                                       " rd=" + std::to_string(rotary_dim) +
                                       " r=" + std::to_string(r) + " h=" + std::to_string(h) +
                                       " i=" + std::to_string(i));
            }
          }
        }
        // Passthrough must be bit-exact (including +/-Inf, -0.0, subnormals; NaN stays NaN).
        for (int d = rotary_dim; d < head_dim; ++d) {
          const uint16_t exp = in[base + d];
          const uint16_t got = out[base + d];
          const bool ok = bf16_is_nan(exp) ? bf16_is_nan(got) : (got == exp);
          if (!ok) {
            throw std::runtime_error(std::string("rotary passthrough bit mismatch on ") + tag +
                                     " hd=" + std::to_string(head_dim) +
                                     " rd=" + std::to_string(rotary_dim) +
                                     " r=" + std::to_string(r) + " h=" + std::to_string(h) +
                                     " d=" + std::to_string(d));
          }
        }
      }
    }
  };
  verify_tensor(q, q_out, q_heads, "Q");
  verify_tensor(k, k_out, k_heads, "K");
  overall_max_ulp = std::max(overall_max_ulp, case_max_ulp);
  std::cout << "  rotary_pos hd=" << head_dim << " rd=" << rotary_dim << " neox=" << is_neox
            << " rows=" << rows << " Q=" << q_heads << " K=" << k_heads
            << " -> max_ulp=" << case_max_ulp
            << " (passthrough=bit-exact) cycles=" << cycles
            << " (" << (double(cycles) / double(rows * (q_heads + k_heads))) << " cyc/head)\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <libgaudi_kernels_bundle.so>\n";
    return 2;
  }
  Provider p(argv[1]);
  std::mt19937 rng(20261120);

  int rms_max_ulp = 0;
  std::cout << "=== gk_rms_norm_bf16_v1 tpcsim ===\n";
  for (uint64_t rows : {1ULL, 3ULL, 8ULL, 13ULL, 32ULL}) {
    test_rms_norm_case(p, 128, rows, 1e-6f, 0.0f, false, false, rng, rms_max_ulp);
  }
  test_rms_norm_case(p, 128, 16, 1e-6f, 0.0f, false, true, rng, rms_max_ulp);
  test_rms_norm_case(p, 128, 17, 1e-5f, 1.0f, true, true, rng, rms_max_ulp);
  test_rms_norm_case(p, 128, 64, 1e-6f, 0.0f, false, false, rng, rms_max_ulp);
  for (uint64_t rows : {1ULL, 4ULL, 9ULL}) {
    test_rms_norm_case(p, 64, rows, 1e-6f, 0.0f, false, rows >= 8, rng, rms_max_ulp);
    test_rms_norm_case(p, 256, rows, 1e-6f, 1.0f, true, rows >= 8, rng, rms_max_ulp);
  }
  test_rms_norm_case(p, 512, 4, 1e-6f, 0.0f, false, false, rng, rms_max_ulp);
  test_rms_norm_case(p, 576, 3, 1e-6f, 1.0f, true, false, rng, rms_max_ulp);

  int rot_max_ulp = 0;
  std::cout << "=== gk_rotary_pos_bf16_v1 tpcsim ===\n";
  test_rotary_case(p, 5, 10, 6, 128, 96, 1, rng, rot_max_ulp);
  test_rotary_case(p, 5, 5, 1, 128, 128, 1, rng, rot_max_ulp);
  test_rotary_case(p, 5, 6, 2, 128, 64, 1, rng, rot_max_ulp);
  test_rotary_case(p, 5, 5, 3, 128, 128, 0, rng, rot_max_ulp);
  test_rotary_case(p, 5, 6, 2, 128, 64, 0, rng, rot_max_ulp);
  // Generic fallback cases:
  test_rotary_case(p, 3, 4, 2, 64, 64, 1, rng, rot_max_ulp);
  test_rotary_case(p, 3, 4, 2, 64, 64, 0, rng, rot_max_ulp);
  test_rotary_case(p, 3, 4, 2, 128, 96, 0, rng, rot_max_ulp);
  test_rotary_case(p, 3, 4, 2, 128, 32, 1, rng, rot_max_ulp);
  // Wide 56-head DiT RoPE geometry cycle check (4 rows, 56 Q + 56 K heads):
  test_rotary_case(p, 4, 56, 56, 128, 96, 1, rng, rot_max_ulp);

  std::cout << "ALL PASSED! rms_norm_max_ulp=" << rms_max_ulp
            << " rotary_pos_max_ulp=" << rot_max_ulp << "\n";
  return 0;
}
