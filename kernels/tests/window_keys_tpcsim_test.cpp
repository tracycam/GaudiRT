// SPDX-License-Identifier: Apache-2.0
// Verify the window pool update and indices through the Gaudi2 simulator.
#include <VPEStats.h>
#include <tpc_kernel_lib_interface.h>
#include <tpc_test_core_api.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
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

void run_case(const Provider& provider, int D, int W, int prefill_len, int S, bool include_pad) {
  const int T = prefill_len + 2 + (include_pad ? 1 : 0);
  const int B = S * W;
  const int P = B + T + 16;
  const int mask = W - 1;
  std::vector<uint16_t> kv(size_t(T) * D), pool(size_t(P) * D), expected;
  std::vector<int32_t> seq(T), pos(T), first(T), g(size_t(T) * W, 0x55555555), m(g);
  for (int t = 0; t < T; ++t) {
    if (include_pad && t == T - 1) {
      seq[t] = -1;
      pos[t] = 0;
      first[t] = 0;
    } else if (t < prefill_len) {
      seq[t] = 0;
      pos[t] = t;
      first[t] = 0;
    } else {
      seq[t] = t - prefill_len + 1;
      pos[t] = (t == prefill_len) ? prefill_len : 0;
      first[t] = pos[t];
    }
    for (int d = 0; d < D; ++d) kv[size_t(t) * D + d] = uint16_t(0x3f00 + (t + d) % 100);
  }
  for (size_t i = 0; i < pool.size(); ++i) pool[i] = uint16_t(0x4000 + i % 100);
  expected = pool;
  for (int t = 0; t < T; ++t) {
    if (seq[t] < 0) continue;
    const bool pre = t < prefill_len;
    if (pre) std::copy_n(kv.begin() + size_t(t) * D, D, expected.begin() + size_t(B + t) * D);
    const int later = (t + W < T) ? seq[t + W] : -1;
    if (later != seq[t])
      std::copy_n(kv.begin() + size_t(t) * D, D,
                  expected.begin() + size_t(seq[t] * W + (pos[t] & mask)) * D);
  }
  int32_t params[2]{0, B};
  auto desc = std::vector<tpc_tests::TensorDesc2>{
      make_desc(kv.data(), DATA_BF16, {uint64_t(D), uint64_t(T)}),
      make_desc(seq.data(), DATA_I32, {uint64_t(T)}),
      make_desc(pos.data(), DATA_I32, {uint64_t(T)}),
      make_desc(first.data(), DATA_I32, {uint64_t(T)}),
      make_desc(pool.data(), DATA_BF16, {uint64_t(D), uint64_t(P)}),
      make_desc(pool.data(), DATA_BF16, {uint64_t(D), uint64_t(P)}),
      make_desc(g.data(), DATA_I32, {uint64_t(W), uint64_t(T)}),
      make_desc(m.data(), DATA_I32, {uint64_t(W), uint64_t(T)})};
  provider.run("gk_window_keys_bf16_v1",
               {make_tensor(DATA_BF16, {uint64_t(D), uint64_t(T)}),
                make_tensor(DATA_I32, {uint64_t(T)}),
                make_tensor(DATA_I32, {uint64_t(T)}),
                make_tensor(DATA_I32, {uint64_t(T)}),
                make_tensor(DATA_BF16, {uint64_t(D), uint64_t(P)})},
               {make_tensor(DATA_BF16, {uint64_t(D), uint64_t(P)}),
                make_tensor(DATA_I32, {uint64_t(W), uint64_t(T)}),
                make_tensor(DATA_I32, {uint64_t(W), uint64_t(T)})},
               desc, params, sizeof(params));
  if (pool != expected) throw std::runtime_error("pool mismatch");
  for (int t = 0; t < T; ++t)
    for (int j = 0; j < W; ++j) {
      int e = -1;
      if (seq[t] >= 0) {
        const int q = pos[t] - mask + j;
        e = q < 0 ? -1 : (t < prefill_len ? B + t - (pos[t] - q) : seq[t] * W + (q & mask));
      }
      if (m[size_t(t) * W + j] != e || g[size_t(t) * W + j] != (e < 0 ? 0 : e))
        throw std::runtime_error("index mismatch");
    }
  std::cout << "window simulator D=" << D << " W=" << W << " T=" << T << " pad=" << include_pad
            << " pool and indices exact\n";
}

}  // namespace

int main(int argc,char** argv){
  try {
    if(argc!=2)throw std::invalid_argument("expected provider");
    Provider provider(argv[1]);
    run_case(provider, 512, 128, 130, 3, false);
    run_case(provider, 256, 64, 67, 3, true);
    run_case(provider, 128, 256, 260, 3, true);
    return 0;
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
