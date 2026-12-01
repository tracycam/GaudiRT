// SPDX-License-Identifier: Apache-2.0
// Exercise the two top-k kernels and their bitmaps through the Gaudi2 simulator.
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
  if (v == 0.0f) return 0x0000U;
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
  return static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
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

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("expected bundle, length and k");
    const int length = std::stoi(argv[2]), k = std::stoi(argv[3]);
    const int rows = 6, words = ((length + 2047) / 2048) * 64, offset = 128;
    Provider provider(argv[1]);
    std::mt19937 rng(9123 + length + k);
    std::normal_distribution<float> random(0.f, 3.f);
    std::vector<uint16_t> scores(rows * length);
    std::vector<int32_t> limits{length, length, length, std::min(length, 37), 0, length / 2};
    for (int r = 0; r < rows; ++r) for (int i = 0; i < length; ++i) {
      float x = r == 1 ? float(i % 5 - 2) : r == 2 ? 0.75f : random(rng);
      scores[r * length + i] = (r == 5 && i % 9 == 0) ? 0xff80u : bf16_rne(x);
    }
    if (length > 3) { scores[0] = 0x8000; scores[1] = 0; scores[2] = 0x0001; scores[3] = 0x8001; }
    std::vector<int32_t> gt(rows * words, 0x55555555), eq(gt), out(rows * k, 0x55555555);
    auto mark_desc = std::vector<tpc_tests::TensorDesc2>{make_desc(scores.data(), DATA_BF16, {uint64_t(length),uint64_t(rows)}),
        make_desc(limits.data(), DATA_I32, {uint64_t(rows)}), make_desc(gt.data(), DATA_I32, {uint64_t(words),uint64_t(rows)}),
        make_desc(eq.data(), DATA_I32, {uint64_t(words),uint64_t(rows)})};
    provider.run("gk_topk_mark_bf16_v1", {make_tensor(DATA_BF16,{uint64_t(length),uint64_t(rows)}),make_tensor(DATA_I32,{uint64_t(rows)})},
      {make_tensor(DATA_I32,{uint64_t(words),uint64_t(rows)}),make_tensor(DATA_I32,{uint64_t(words),uint64_t(rows)})},mark_desc,&k,sizeof(k));
    int params[2]{k,offset};
    auto emit_desc = std::vector<tpc_tests::TensorDesc2>{make_desc(gt.data(), DATA_I32, {uint64_t(words),uint64_t(rows)}),
        make_desc(eq.data(), DATA_I32, {uint64_t(words),uint64_t(rows)}),make_desc(out.data(), DATA_I32, {uint64_t(k),uint64_t(rows)})};
    provider.run("gk_topk_emit_i32_v1", {make_tensor(DATA_I32,{uint64_t(words),uint64_t(rows)}),make_tensor(DATA_I32,{uint64_t(words),uint64_t(rows)})},
      {make_tensor(DATA_I32,{uint64_t(k),uint64_t(rows)})},emit_desc,params,sizeof(params));
    auto key = [](uint16_t v) { return (v & 0x8000) ? unsigned(v ^ 0xffff) : unsigned(v ^ 0x8000); };
    for (int r = 0; r < rows; ++r) {
      std::vector<std::pair<unsigned,int>> eligible;
      for (int i = 0; i < limits[r]; ++i) if (scores[r*length+i] != 0xff80)
        eligible.emplace_back(key(scores[r*length+i]), i);
      std::sort(eligible.begin(), eligible.end(), [](auto a, auto b){ return a.first != b.first ? a.first > b.first : a.second < b.second; });
      unsigned threshold = eligible.empty() ? 0xffff : eligible[std::min<size_t>(k,eligible.size())-1].first;
      std::vector<uint32_t> refgt(words), refeq(words);
      for (auto [v,i] : eligible) {
        if (v > threshold) refgt[i/32] |= 1u << (i%32);
        if (v == threshold) refeq[i/32] |= 1u << (i%32);
      }
      for (int w = 0; w < words; ++w) if (uint32_t(gt[r*words+w]) != refgt[w] || uint32_t(eq[r*words+w]) != refeq[w])
        throw std::runtime_error("bitmap mismatch row=" + std::to_string(r) + " word=" + std::to_string(w));
      std::vector<int> expected;
      for (size_t i = 0; i < std::min<size_t>(k, eligible.size()); ++i) expected.push_back(eligible[i].second + offset);
      std::sort(expected.begin(), expected.end()); expected.resize(k,-1);
      for (int j = 0; j < k; ++j) if (out[r*k+j] != expected[j])
        throw std::runtime_error("output mismatch row=" + std::to_string(r) + " slot=" + std::to_string(j) +
                                 " actual=" + std::to_string(out[r*k+j]) + " expected=" + std::to_string(expected[j]));
    }
    std::cout << "L=" << length << " k=" << k << " rows=" << rows << " exact\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
