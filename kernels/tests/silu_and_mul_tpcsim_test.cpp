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

bool bf16_is_nan(uint16_t u) {
  return (u & 0x7f80u) == 0x7f80u && (u & 0x007fu) != 0u;
}

int bf16_ulp_diff(uint16_t a, uint16_t b) {
  auto to_ordered = [](uint16_t u) -> int32_t {
    return (u & 0x8000u) ? (0x8000 - static_cast<int32_t>(u))
                         : static_cast<int32_t>(u);
  };
  return std::abs(to_ordered(a) - to_ordered(b));
}

Tensor make_tensor(std::initializer_list<uint64_t> sizes) {
  Tensor t{};
  t.geometry.dataType = DATA_BF16;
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

tpc_tests::TensorDesc2 make_desc(void* data, std::initializer_list<uint64_t> sizes) {
  tpc_tests::TensorDesc2 desc{};
  desc.baseAddrUnion.baseAddr = reinterpret_cast<uint64_t>(data);
  desc.paddingValue = 0;
  desc.pref_stride = 0x00ba0000U;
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
  desc.configuration = (last_dim << 16) | 0x1f00U | 1U;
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
  unsigned run_2d(uint64_t width, uint64_t rows, std::vector<uint16_t>& in,
                  std::vector<uint16_t>& out) const {
    Tensor in_t = make_tensor({width * 2, rows});
    Tensor out_t = make_tensor({width, rows});
    std::vector<tpc_tests::TensorDesc2> descs{
        make_desc(in.data(), {width * 2, rows}),
        make_desc(out.data(), {width, rows}),
    };
    return run_impl(in_t, out_t, descs);
  }
  unsigned run_3d(uint64_t width, uint64_t rows, uint64_t batch, std::vector<uint16_t>& in,
                  std::vector<uint16_t>& out) const {
    Tensor in_t = make_tensor({width * 2, rows, batch});
    Tensor out_t = make_tensor({width, rows, batch});
    std::vector<tpc_tests::TensorDesc2> descs{
        make_desc(in.data(), {width * 2, rows, batch}),
        make_desc(out.data(), {width, rows, batch}),
    };
    return run_impl(in_t, out_t, descs);
  }

 private:
  unsigned run_impl(Tensor& in_t, Tensor& out_t,
                    std::vector<tpc_tests::TensorDesc2>& descs) const {
    HabanaKernelParams params{};
    params.deviceId = DEVICE_ID_GAUDI2;
    params.apiVersion = 1;
    std::strcpy(params.guid.name, "gk_silu_and_mul_bf16_v1");
    params.inputTensorNr = 1;
    params.outputTensorNr = 1;
    params.inputTensors = &in_t;
    params.outputTensors = &out_t;
    TensorAccessPattern in_ap{}, out_ap{};
    HabanaKernelInstantiation inst{};
    inst.inputTensorAccessPattern = &in_ap;
    inst.outputTensorAccessPattern = &out_ap;
    if (instantiate(&params, &inst) != GLUE_INSUFFICIENT_ELF_BUFFER || !inst.kernel.elfSize)
      throw std::runtime_error("ELF size query failed for gk_silu_and_mul_bf16_v1");
    std::vector<uint8_t> elf(inst.kernel.elfSize);
    inst.kernel.kernelElf = elf.data();
    if (instantiate(&params, &inst) != GLUE_SUCCESS)
      throw std::runtime_error("Instantiation failed for gk_silu_and_mul_bf16_v1");
    VPEStats stats{};
    const unsigned cycles = tpc_tests::RunSimulation(
        params, inst, descs, stats, tpc_tests::e_accessPatternDefaultMode);
    if (cycles == 0 || stats.instructionsExecuted == 0)
      throw std::runtime_error("RunSimulation failed for gk_silu_and_mul_bf16_v1");
    return cycles;
  }
};

double ref_silu_mul(float g, float u) {
  if (std::isnan(g) || std::isnan(u)) return std::numeric_limits<double>::quiet_NaN();
  double s = 0.0;
  if (std::isinf(g)) {
    s = (g > 0.0f) ? std::numeric_limits<double>::infinity() : 0.0;
  } else if (g <= -87.33654475f) {
    s = 0.0;
  } else {
    s = static_cast<double>(g) / (1.0 + std::exp(-static_cast<double>(g)));
  }
  // Gaudi2 FP32 arithmetic flushes subnormals (< 2^-126) to zero (FTZ).
  const double f32_min = static_cast<double>(std::numeric_limits<float>::min());
  if (std::isfinite(s) && std::fabs(s) < f32_min) s = 0.0;
  return s * static_cast<double>(u);
}

void check_element(uint16_t gb, uint16_t ub, uint16_t got, int& max_ulp, uint64_t& zero_ulp,
                   uint64_t& checked, const std::string& ctx) {
  const float g = bf16_to_f32(gb);
  const float u = bf16_to_f32(ub);
  const double ref = ref_silu_mul(g, u);
  if (std::isnan(ref)) {
    if (!bf16_is_nan(got)) {
      throw std::runtime_error(ctx + ": expected NaN for g=" + std::to_string(g) +
                               " u=" + std::to_string(u));
    }
    return;
  }
  if (bf16_is_nan(got)) {
    throw std::runtime_error(ctx + ": unexpected NaN for g=" + std::to_string(g) +
                             " u=" + std::to_string(u));
  }
  if (std::isinf(ref)) {
    const uint16_t exp_inf = (ref > 0.0) ? 0x7f80u : 0xff80u;
    if (got != exp_inf) {
      throw std::runtime_error(ctx + ": Inf mismatch for g=" + std::to_string(g) +
                               " u=" + std::to_string(u));
    }
    return;
  }
  // Gaudi2 FP32 flushes subnormals (< 2^-126) to zero (FTZ); skip subnormal output band.
  if (ref != 0.0 && std::fabs(ref) < 1.1754944e-38) {
    return;
  }
  const uint16_t rb = f32_to_bf16(static_cast<float>(ref));
  const int ulp = bf16_ulp_diff(got, rb);
  max_ulp = std::max(max_ulp, ulp);
  if (ulp == 0) ++zero_ulp;
  ++checked;
  if (ulp > 1) {
    throw std::runtime_error(ctx + ": ULP mismatch (" + std::to_string(ulp) + ") for g=" +
                             std::to_string(g) + " u=" + std::to_string(u) + " got=" +
                             std::to_string(bf16_to_f32(got)) + " ref=" +
                             std::to_string(bf16_to_f32(rb)));
  }
}

void test_exhaustive_65k(const Provider& p) {
  const uint64_t rows = 64, width = 1024;
  std::vector<uint16_t> in(rows * width * 2, 0), out(rows * width, 0xdead);
  for (uint64_t r = 0; r < rows; ++r) {
    for (uint64_t c = 0; c < width; ++c) {
      in[r * 2 * width + c] = static_cast<uint16_t>(r * width + c);
      in[r * 2 * width + width + c] = f32_to_bf16(1.0f);
    }
  }
  p.run_2d(width, rows, in, out);
  int max_ulp = 0;
  uint64_t zero_ulp = 0, checked = 0;
  for (uint64_t r = 0; r < rows; ++r) {
    for (uint64_t c = 0; c < width; ++c) {
      check_element(in[r * 2 * width + c], in[r * 2 * width + width + c], out[r * width + c],
                    max_ulp, zero_ulp, checked, "exhaustive65k");
    }
  }
  std::cout << "  exhaustive 65,536 BF16 inputs (u=1): checked=" << checked
            << " max_ulp=" << max_ulp
            << " 0-ulp=" << (100.0 * double(zero_ulp) / double(checked)) << "% (0 NaN/Inf err)\n";
}

void test_shape_and_dist(const Provider& p, uint64_t width, uint64_t rows, const char* dist_name,
                         bool uniform_100, std::mt19937& rng) {
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> ud(-100.0f, 100.0f);
  std::vector<uint16_t> in(rows * width * 2), out(rows * width, 0xdead);
  for (uint64_t r = 0; r < rows; ++r) {
    for (uint64_t c = 0; c < width; ++c) {
      float g = uniform_100 ? ud(rng) : nd(rng);
      float u = uniform_100 ? (0.1f * ud(rng)) : nd(rng);
      in[r * 2 * width + c] = f32_to_bf16(g);
      in[r * 2 * width + width + c] = f32_to_bf16(u);
    }
  }
  // Inject edge matrix in row 0 when width >= 64.
  const uint16_t edge_g[] = {0x0000u, 0x8000u, 0x7f80u, 0xff80u, 0x7fc0u, f32_to_bf16(-88.0f),
                             f32_to_bf16(-87.5f), f32_to_bf16(-87.0f), f32_to_bf16(88.0f),
                             f32_to_bf16(-100.0f), f32_to_bf16(100.0f), 0x0001u};
  const uint16_t edge_u[] = {f32_to_bf16(1.0f), f32_to_bf16(-2.5f), 0x0000u, 0x7f80u, 0x7fc0u};
  if (width >= 64) {
    uint64_t k = 0;
    for (uint16_t gb : edge_g) {
      for (uint16_t ub : edge_u) {
        if (k < width) {
          in[k] = gb;
          in[width + k] = ub;
          ++k;
        }
      }
    }
  }
  const unsigned cycles = p.run_2d(width, rows, in, out);
  int max_ulp = 0;
  uint64_t zero_ulp = 0, checked = 0;
  for (uint64_t r = 0; r < rows; ++r) {
    for (uint64_t c = 0; c < width; ++c) {
      check_element(in[r * 2 * width + c], in[r * 2 * width + width + c], out[r * width + c],
                    max_ulp, zero_ulp, checked,
                    std::string("2d_w") + std::to_string(width) + "_" + dist_name);
    }
  }
  const double pct0 = 100.0 * double(zero_ulp) / double(checked);
  std::cout << "  2D rows=" << rows << " width=" << width << " [" << dist_name
            << "] -> max_ulp=" << max_ulp << " 0-ulp=" << pct0 << "% cycles=" << cycles
            << " (" << (double(cycles) / (double(rows * width) / 64.0)) << " cyc/vec64)\n";
  if (!uniform_100 && width >= 7168 && pct0 < 99.5) {
    throw std::runtime_error("0-ULP rate fell below 99.5% target on normal distribution");
  }
}

void test_3d(const Provider& p, std::mt19937& rng) {
  const uint64_t width = 384, rows = 4, batch = 3;
  std::normal_distribution<float> nd(0.0f, 1.5f);
  std::vector<uint16_t> in(batch * rows * width * 2), out(batch * rows * width, 0xdead);
  for (uint64_t b = 0; b < batch; ++b) {
    for (uint64_t r = 0; r < rows; ++r) {
      for (uint64_t c = 0; c < width; ++c) {
        const uint64_t row_off = (b * rows + r) * (2 * width);
        in[row_off + c] = f32_to_bf16(nd(rng));
        in[row_off + width + c] = f32_to_bf16(nd(rng));
      }
    }
  }
  const unsigned cycles = p.run_3d(width, rows, batch, in, out);
  int max_ulp = 0;
  uint64_t zero_ulp = 0, checked = 0;
  for (uint64_t b = 0; b < batch; ++b) {
    for (uint64_t r = 0; r < rows; ++r) {
      for (uint64_t c = 0; c < width; ++c) {
        const uint64_t in_off = (b * rows + r) * (2 * width);
        const uint64_t out_off = (b * rows + r) * width;
        check_element(in[in_off + c], in[in_off + width + c], out[out_off + c], max_ulp, zero_ulp,
                      checked, "3d_b3_r4_w384");
      }
    }
  }
  std::cout << "  3D batch=" << batch << " rows=" << rows << " width=" << width
            << " -> max_ulp=" << max_ulp
            << " 0-ulp=" << (100.0 * double(zero_ulp) / double(checked))
            << "% cycles=" << cycles << "\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <libgaudi_kernels_bundle.so>\n";
    return 2;
  }
  Provider p(argv[1]);
  std::mt19937 rng(20261120);
  std::cout << "=== gk_silu_and_mul_bf16_v1 tpcsim ===\n";
  test_exhaustive_65k(p);
  for (uint64_t w : {64ULL, 128ULL, 192ULL, 384ULL, 512ULL}) {
    test_shape_and_dist(p, w, 9, "N(0,1)+edges", false, rng);
    test_shape_and_dist(p, w, 9, "U[-100,100]", true, rng);
  }
  test_shape_and_dist(p, 7168, 8, "N(0,1)+edges", false, rng);
  test_shape_and_dist(p, 14336, 4, "N(0,1)+edges", false, rng);
  test_3d(p, rng);
  std::cout << "ALL PASSED!\n";
  return 0;
}
