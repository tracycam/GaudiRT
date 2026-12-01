// SPDX-License-Identifier: Apache-2.0
// Verify the compressed-key attention kernels through the Gaudi2 simulator:
// row scatter into a cache, last-64 rotation of 128- and 512-wide rows (512 must
// equal gk_rope_tail_bf16_v1 bit for bit), token reach, and the selection mask.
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

float widen(uint16_t b) { return std::bit_cast<float>(uint32_t(b) << 16); }
uint16_t narrow(float v) {
  const auto bits = std::bit_cast<uint32_t>(v);
  return uint16_t((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

// Adjacent-pair rotation of the last 64 values, in FP64 then one BF16 rounding.
void rotate_reference(const std::vector<uint16_t>& in, std::vector<uint16_t>& out, int width,
                      int heads, const std::vector<float>& table, int position) {
  out = in;
  for (int head = 0; head < heads; ++head)
    for (int i = 0; i < 32; ++i) {
      const size_t base = size_t(head) * width + width - 64 + 2 * i;
      const double even = widen(in[base]), odd = widen(in[base + 1]);
      const double c = table[size_t(position) * 128 + 32 + i];
      const double s = table[size_t(position) * 128 + 96 + i];
      out[base] = narrow(float(even * c - odd * s));
      out[base + 1] = narrow(float(odd * c + even * s));
    }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("expected provider");
    Provider provider(argv[1]);
    std::mt19937 rng(7);

    // ---- cache_write_rows_bf16: scatter and keep skipped rows
    {
      constexpr int W = 512, T = 70, C = 64;
      std::vector<uint16_t> src(size_t(W) * T), cache(size_t(W) * C), expected(size_t(W) * C);
      std::vector<int32_t> rows(T);
      for (auto& v : src) v = narrow(float(int(rng() % 2000) - 1000) * 0.001f);
      for (auto& v : cache) v = narrow(float(int(rng() % 2000) - 1000) * 0.001f);
      expected = cache;
      int next = 0;
      for (int t = 0; t < T; ++t) {
        rows[t] = (t % 3 == 0) ? -1 : next++;
        if (rows[t] >= 0)
          for (int c = 0; c < W; ++c) expected[size_t(c) + size_t(rows[t]) * W] = src[size_t(c) + size_t(t) * W];
      }
      // The old cache is the reuse source of the output: both descriptors point at
      // the same memory, as the graph binds them.
      auto descs = std::vector<tpc_tests::TensorDesc2>{
          make_desc(src.data(), DATA_BF16, {W, T}), make_desc(rows.data(), DATA_I32, {T}),
          make_desc(cache.data(), DATA_BF16, {W, C}), make_desc(cache.data(), DATA_BF16, {W, C})};
      provider.run("gk_cache_write_rows_bf16_v1",
                   {make_tensor(DATA_BF16, {W, T}), make_tensor(DATA_I32, {T}),
                    make_tensor(DATA_BF16, {W, C})},
                   {make_tensor(DATA_BF16, {W, C})}, descs);
      if (cache != expected) throw std::runtime_error("cache write mismatch");
      std::cout << "cache_write rows=" << T << " cache=" << C << " exact\n";
    }

    // ---- rope_last64_bf16: 128-wide index heads and 512-wide keys
    {
      constexpr int positions = 64;
      // cos/sin of the 32 pairs, both laid out as the kernels expect.
      std::vector<float> pairs(size_t(positions) * 128, 0.0f), legacy(size_t(positions) * 128, 0.0f);
      std::vector<double> cosines(size_t(positions) * 32), sines(size_t(positions) * 32);
      for (int p = 0; p < positions; ++p)
        for (int i = 0; i < 32; ++i) {
          const double angle = double(p) * std::pow(160000.0, -2.0 * i / 64.0);
          const double c = std::cos(angle), sn = std::sin(angle);
          cosines[size_t(p) * 32 + i] = c;
          sines[size_t(p) * 32 + i] = sn;
          pairs[size_t(p) * 128 + 2 * i] = pairs[size_t(p) * 128 + 2 * i + 1] = float(c);
          pairs[size_t(p) * 128 + 64 + 2 * i] = pairs[size_t(p) * 128 + 64 + 2 * i + 1] = float(sn);
          legacy[size_t(p) * 128 + 32 + i] = float(c);
          legacy[size_t(p) * 128 + 96 + i] = float(sn);
        }
      std::vector<int32_t> pos(positions);
      for (int p = 0; p < positions; ++p) pos[p] = p;
      for (int width : {128, 512}) {
        const int heads = width == 128 ? 32 : 64;
        const size_t rows = size_t(width) * heads * positions;
        std::vector<uint16_t> x(rows), out(rows, 0x7fc0);
        for (auto& v : x) v = narrow(float(int(rng() % 2000) - 1000) * 0.001f);
        auto run = [&](const char* guid, const std::vector<float>& table, std::vector<uint16_t>& into,
                       const void* params = nullptr) {
          auto descs = std::vector<tpc_tests::TensorDesc2>{
              make_desc(x.data(), DATA_BF16, {uint64_t(width), uint64_t(heads), 1, uint64_t(positions)}),
              make_desc(pos.data(), DATA_I32, {uint64_t(positions)}),
              make_desc(const_cast<float*>(table.data()), DATA_F32, {128, uint64_t(positions)}),
              make_desc(into.data(), DATA_BF16, {uint64_t(width), uint64_t(heads), 1, uint64_t(positions)})};
          provider.run(guid,
                       {make_tensor(DATA_BF16, {uint64_t(width), uint64_t(heads), 1, uint64_t(positions)}),
                        make_tensor(DATA_I32, {uint64_t(positions)}),
                        make_tensor(DATA_F32, {128, uint64_t(positions)})},
                       {make_tensor(DATA_BF16, {uint64_t(width), uint64_t(heads), 1, uint64_t(positions)})},
                       descs, params, params ? 8 : 0);
        };
        run("gk_rope_last64_bf16_v1", pairs, out);
        // FP64 reference of the reference's own operation: adjacent pairs, last 64.
        size_t differing = 0, beyond_one_step = 0;
        for (int t = 0; t < positions; ++t)
          for (int h = 0; h < heads; ++h) {
            const size_t base = size_t(t) * heads * width + size_t(h) * width;
            for (int i = 0; i < 32; ++i) {
              const double e = widen(x[base + width - 64 + 2 * i]);
              const double o = widen(x[base + width - 64 + 2 * i + 1]);
              const double c = cosines[size_t(t) * 32 + i], sn = sines[size_t(t) * 32 + i];
              const uint16_t want_e = narrow(float(e * c - o * sn));
              const uint16_t want_o = narrow(float(o * c + e * sn));
              for (auto [got, want] : {std::pair{out[base + width - 64 + 2 * i], want_e},
                                       std::pair{out[base + width - 64 + 2 * i + 1], want_o}}) {
                if (got == want) continue;
                ++differing;
                // one BF16 step at the magnitude of the reference value
                const double step = std::max(std::abs(double(widen(want))) / 128.0, 1e-38);
                if (std::abs(double(widen(got)) - double(widen(want))) > step) ++beyond_one_step;
              }
            }
            for (int c = 0; c < width - 64; ++c)
              if (out[base + c] != x[base + c]) ++differing;
          }
        if (beyond_one_step) {
          std::cerr << "differing=" << differing << " beyond_one_step=" << beyond_one_step << "\n";
          throw std::runtime_error("rope_last64 differs from the reference at width " +
                                   std::to_string(width));
        }
        if (width == 512) {
          std::vector<uint16_t> other(rows, 0x7fc0);
          struct { int inverse, grouped; } params{0, 0};
          run("gk_rope_tail_bf16_v1", legacy, other, &params);
          if (other != out)
            throw std::runtime_error("512-wide rotation differs from gk_rope_tail_bf16_v1");
        }
        std::cout << "rope_last64 width=" << width << " heads=" << heads
                  << " differing=" << differing << " beyond_one_step=" << beyond_one_step
                  << " vs the FP64 adjacent-pair reference"
                  << (width == 512 ? " and gk_rope_tail_bf16_v1 bit for bit" : "") << '\n';
      }
    }

    // ---- index_rows_i32: reach, slot base and the row's own key window
    {
      constexpr int T = 130, bucket = 128, capacity = 256;
      for (int ratio : {1, 2, 3, 5}) {
        std::vector<int32_t> positions(T), slots(T);
        std::vector<int32_t> limits(T, 0x55555555), base(T, 0x55555555);
        std::vector<int32_t> rows(size_t(bucket) * T, 0x55555555);
        for (int t = 0; t < T; ++t) {
          positions[t] = t + 7;
          slots[t] = t % 3;
        }
        auto descs = std::vector<tpc_tests::TensorDesc2>{
            make_desc(positions.data(), DATA_I32, {T}),
            make_desc(slots.data(), DATA_I32, {T}),
            make_desc(limits.data(), DATA_I32, {T}),
            make_desc(base.data(), DATA_I32, {T}),
            make_desc(rows.data(), DATA_I32, {uint64_t(bucket), uint64_t(T)})};
        struct { int32_t ratio, capacity, bucket; } params{ratio, capacity, bucket};
        provider.run("gk_index_rows_i32_v1",
                     {make_tensor(DATA_I32, {T}), make_tensor(DATA_I32, {T})},
                     {make_tensor(DATA_I32, {T}), make_tensor(DATA_I32, {T}),
                      make_tensor(DATA_I32, {uint64_t(bucket), uint64_t(T)})},
                     descs, &params, sizeof(params));
        for (int t = 0; t < T; ++t) {
          if (limits[t] != (positions[t] + 1) / ratio)
            throw std::runtime_error("limits mismatch");
          if (base[t] != slots[t] * capacity) throw std::runtime_error("base mismatch");
          for (int j = 0; j < bucket; ++j)
            if (rows[size_t(j) + size_t(t) * bucket] != base[t] + j)
              throw std::runtime_error("row window mismatch");
        }
      }
      std::cout << "index_rows tokens=130 ratios 1,2,3,5 bucket=" << bucket << " exact\n";
    }

    // ---- select_mask_i32
    {
      constexpr int K = 512, T = 9;
      std::vector<int32_t> selection(size_t(K) * T), gather(size_t(K) * T, 0x55555555),
          mask(size_t(K) * T, 0x55555555);
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < K; ++i)
          selection[size_t(i) + size_t(t) * K] = i < 3 + t ? i * 7 : -1;
      auto descs = std::vector<tpc_tests::TensorDesc2>{
          make_desc(selection.data(), DATA_I32, {K, T}), make_desc(gather.data(), DATA_I32, {K, T}),
          make_desc(mask.data(), DATA_I32, {K, T})};
      provider.run("gk_select_mask_i32_v1", {make_tensor(DATA_I32, {K, T})},
                   {make_tensor(DATA_I32, {K, T}), make_tensor(DATA_I32, {K, T})}, descs);
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < K; ++i) {
          const auto at = size_t(i) + size_t(t) * K;
          const bool used = selection[at] >= 0;
          if (gather[at] != (used ? selection[at] : 0) || mask[at] != (used ? 0 : -1))
            throw std::runtime_error("select mask mismatch");
        }
      std::cout << "select_mask rows=" << K << " tokens=" << T << " exact\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
