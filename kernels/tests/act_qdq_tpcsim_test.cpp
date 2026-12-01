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
#include <fstream>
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

float widen(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
uint16_t bf16(float x) {
  uint32_t b = std::bit_cast<uint32_t>(x);
  return uint16_t((b + 0x7fffu + ((b >> 16) & 1)) >> 16);
}
float fp8(unsigned c) {
  unsigned e = c >> 3, m = c & 7;
  return e ? std::ldexp(1.0f + m / 8.0f, int(e) - 7) : std::ldexp(float(m), -9);
}
std::vector<uint16_t> reference(const std::vector<uint16_t>& x) {
  std::vector<uint16_t> y(x.size());
  for (size_t g = 0; g < x.size(); g += 32) {
    float a = 1e-4f;
    for (int i = 0; i < 32; ++i) a = std::max(a, std::abs(widen(x[g+i])));
    float t = a * std::bit_cast<float>(0x3b124925u);
    float s = std::bit_cast<float>((std::bit_cast<uint32_t>(t) + 0x7fffffu) & 0x7f800000u);
    for (int i = 0; i < 32; ++i) {
      float z = std::min(std::abs(widen(x[g+i]) / s), 448.0f);
      unsigned c = 0;
      while (c < 126 && fp8(c + 1) < z) ++c;
      if (c < 126) {
        float dl = z - fp8(c), dh = fp8(c+1) - z;
        if (dh < dl || (dh == dl && (c & 1))) ++c;
      }
      y[g+i] = bf16(std::copysign(fp8(c) * s, widen(x[g+i])));
    }
  }
  return y;
}
void run_case(const Provider& p, unsigned k, unsigned t, const std::vector<uint16_t>& x,
              const std::string& dump, unsigned id) {
  auto ref = reference(x);
  std::vector<uint16_t> out(x.size(), 0x7fc1);
  std::vector<tpc_tests::TensorDesc2> d{make_desc((void*)x.data(), DATA_BF16, {k,t}),
                                         make_desc(out.data(), DATA_BF16, {k,t})};
  p.run("gk_act_qdq_fp8_g32_bf16_v1", {make_tensor(DATA_BF16, {k,t})},
        {make_tensor(DATA_BF16, {k,t})}, d);
  size_t diff = 0;
  double maxabs = 0, maxrel = 0;
  for (unsigned r = 0; r < t; ++r) {
    double err = 0, denom = 0;
    for (unsigned j = 0; j < k; ++j) {
      size_t i = size_t(r)*k+j;
      if (ref[i] != out[i]) ++diff;
      double delta = double(widen(out[i])) - widen(ref[i]);
      maxabs = std::max(maxabs, std::abs(delta)); err += delta*delta;
      denom += double(widen(ref[i]))*widen(ref[i]);
    }
    maxrel = std::max(maxrel, denom ? std::sqrt(err/denom) : (err ? INFINITY : 0));
  }
  std::cout << "case=" << id << " K=" << k << " T=" << t << " differing=" << diff
            << " max_abs=" << maxabs << " max_row_relative_l2=" << maxrel << std::endl;
  if (!dump.empty()) {
    std::string base = dump + "/" + std::to_string(id) + "_" + std::to_string(k) + "_" + std::to_string(t);
    auto write = [&](const std::string& suffix, const std::vector<uint16_t>& v) {
      std::ofstream f(base+suffix, std::ios::binary); f.write((const char*)v.data(), v.size()*2);
    };
    write("_input.bin", x); write("_reference.bin", ref); write("_output.bin", out);
  }
  if (diff) throw std::runtime_error("bit mismatch");
}
} // namespace
int main(int argc, char** argv) {
  try {
    if (argc < 2 || argc > 3) throw std::runtime_error("usage: test bundle [dump_dir]");
    Provider p(argv[1]); std::string dump = argc == 3 ? argv[2] : ""; unsigned id = 0;
    std::vector<uint16_t> probe(128);
    for (int b=0; b<4; ++b) { for(int j=0;j<32;++j) probe[b*32+j]=bf16(std::ldexp(1.f,b)); probe[b*32+7]=bf16(std::ldexp(448.f,b)); }
    run_case(p,128,1,probe,dump,id++);
    std::mt19937 rng(23801);
    for (unsigned k : {5120u,8192u}) for (unsigned t : {1u,3u,64u}) for(float sd : {0.01f,1.f,100.f}) {
      std::normal_distribution<float> dist(0.f,sd); std::vector<uint16_t> x(size_t(k)*t);
      for(auto& v:x) v=bf16(dist(rng));
      run_case(p,k,t,x,dump,id++);
    }
    std::vector<uint16_t> x(8192,0); size_t g=0;
    auto block=[&](float max, const std::vector<uint16_t>& vals) {
      x[g++]=bf16(max); for(auto v:vals) x[g++]=v; while(g%32) x[g++]=0;
    };
    block(0, {0x8000}); block(1e-6f, {bf16(-1e-6f),0x8000});
    for(int e : {-15,-8,-1,0,4,10}) {
      uint16_t b=bf16(std::ldexp(448.f,e));
      for(int d : {-1,0,1}) block(widen(b+d), {bf16(std::ldexp(1.f,e))});
    }
    block(1e4f,{bf16(1e-6f),bf16(-1e-6f)});
    for(unsigned c=0;c<126;++c) {
      float mid=(fp8(c)+fp8(c+1))*0.5f; uint16_t b=bf16(mid);
      if(widen(b)==mid) block(448.f,{uint16_t(b-1),b,uint16_t(b+1),uint16_t(b|0x8000)});
    }
    run_case(p,8192,1,x,dump,id++);
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
