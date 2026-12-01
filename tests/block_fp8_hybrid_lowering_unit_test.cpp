// SPDX-License-Identifier: Apache-2.0
// Mock-Synapse unit test for FxOp::block_fp8_linear 1K FP16 + 2K FP8_143 hybrid prefill lowering.
#include "bridge_internal.hpp"
#include "bucket_program.hpp"
#include "context.hpp"
#include "fx_geometry.hpp"
#include "fx_op_lowering.hpp"
#include "graph_builder.hpp"
#include "layout_copy.hpp"

#include <ATen/EmptyTensor.h>
#include <ATen/Functions.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/view_native.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <torch/library.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gaudirt::generic {
class AttentionStagingPool {};
class SegmentOutputPool {};
}  // namespace gaudirt::generic

namespace {

struct TensorRecord {
  std::string name;
  synDataType dtype = syn_type_na;
  synTensorType tensor_type = DATA_TENSOR;
  std::vector<uint64_t> sizes;
  synSectionHandle section = nullptr;
  bool has_fp8_metadata = false;
  double fp8_scale = 0.0;
  int fp8_exp_bias = 0;
};

struct SectionRecord {
  bool persistent = false;
  bool rmw = false;
};

struct NodeRecord {
  std::string guid;
  std::string name;
  std::vector<synTensor> inputs;
  std::vector<synTensor> outputs;
  std::vector<uint8_t> params;
};

struct GraphState {
  uint64_t next_id = 1;
  std::unordered_map<synSectionHandle, SectionRecord> sections;
  std::unordered_map<synTensor, TensorRecord> tensors;
  std::vector<NodeRecord> nodes;
  std::vector<std::string> compiled_keys;
  uint64_t launches = 0;

  void clear_graph_records() {
    sections.clear();
    tensors.clear();
    nodes.clear();
  }
};

GraphState g_state;

synStreamHandle mock_stream(uintptr_t id) {
  return reinterpret_cast<synStreamHandle>(id);
}

struct MockEvent {
  bool complete = true;
};

uint64_t g_next_device_addr = 0x10000000ULL;

}  // namespace

extern "C" {

synStatus synDeviceGetMemoryInfo(synDeviceId, uint64_t* free_mem, uint64_t* total_mem) {
  *free_mem = *total_mem = 64ULL << 30;
  return synSuccess;
}

synStatus synDeviceMalloc(synDeviceId, uint64_t size, uint64_t, uint32_t, uint64_t* addr) {
  *addr = g_next_device_addr;
  g_next_device_addr += (size + 4095ULL) & ~4095ULL;
  return synSuccess;
}

synStatus synDeviceFree(synDeviceId, uint64_t, uint32_t) { return synSuccess; }

synStatus synEventCreate(synEventHandle* handle, synDeviceId, uint32_t) {
  *handle = new MockEvent{};
  return synSuccess;
}

synStatus synEventDestroy(synEventHandle handle) {
  delete static_cast<MockEvent*>(handle);
  return synSuccess;
}

synStatus synEventRecord(synEventHandle, synStreamHandle) { return synSuccess; }
synStatus synEventQuery(synEventHandle) { return synSuccess; }
synStatus synEventSynchronize(synEventHandle) { return synSuccess; }
synStatus synStreamWaitEvent(synStreamHandle, synEventHandle, uint32_t) { return synSuccess; }
synStatus synStreamSynchronize(synStreamHandle) { return synSuccess; }

synStatus synDeviceGetAttribute(uint64_t* value, const synDeviceAttribute* attr,
                                unsigned count, synDeviceId) {
  assert(count == 1 && *attr == DEVICE_ATTRIBUTE_MAX_RMW_SIZE);
  *value = 16ULL << 20;  // 16 MiB Gaudi2 SRAM RMW limit
  return synSuccess;
}

synStatus synGraphCreate(synGraphHandle* graph, synDeviceType device_type) {
  assert(device_type == synDeviceGaudi2);
  g_state.clear_graph_records();
  *graph = reinterpret_cast<synGraphHandle>(g_state.next_id++);
  return synSuccess;
}

synStatus synGraphDestroy(synGraphHandle) { return synSuccess; }

synStatus synSectionCreate(synSectionHandle* section, uint64_t, synGraphHandle) {
  auto handle = reinterpret_cast<synSectionHandle>(g_state.next_id++);
  g_state.sections.emplace(handle, SectionRecord{});
  *section = handle;
  return synSuccess;
}

synStatus synSectionDestroy(synSectionHandle) { return synSuccess; }

synStatus synSectionSetPersistent(synSectionHandle section, bool persistent) {
  g_state.sections.at(section).persistent = persistent;
  return synSuccess;
}

synStatus synSectionSetRMW(synSectionHandle section, bool rmw) {
  g_state.sections.at(section).rmw = rmw;
  return synSuccess;
}

synStatus synTensorCreate(synTensor* tensor, const synTensorDescriptor* desc,
                          const synSectionHandle section, uint64_t) {
  auto handle = reinterpret_cast<synTensor>(g_state.next_id++);
  TensorRecord rec;
  rec.name = desc->m_name ? desc->m_name : "";
  rec.dtype = desc->m_dataType;
  rec.tensor_type = desc->m_tensorType;
  rec.sizes.assign(desc->m_sizes, desc->m_sizes + desc->m_dims);
  rec.section = section;
  g_state.tensors.emplace(handle, std::move(rec));
  *tensor = handle;
  return synSuccess;
}

synStatus synTensorDestroy(synTensor) { return synSuccess; }

synStatus synTensorSetQuantizationData(synTensor tensor, synQuantMetadataType prop, void* data,
                                       uint64_t size) {
  assert(prop == SYN_FP_QUANT_METADATA && size == sizeof(synFpQuantMetadata));
  const auto* meta = static_cast<const synFpQuantMetadata*>(data);
  assert(meta->numFpQuantParams == 1 && meta->fpQuantParams != nullptr);
  auto& rec = g_state.tensors.at(tensor);
  rec.has_fp8_metadata = true;
  rec.fp8_scale = meta->fpQuantParams[0].scale;
  rec.fp8_exp_bias = meta->fpQuantParams[0].expBias;
  return synSuccess;
}

synStatus synTensorSetPermutation(synTensor, const synTensorPermutation*) { return synSuccess; }

synStatus synNodeCreate(synGraphHandle, const synTensor* inputs, const synTensor* outputs,
                        uint32_t num_inputs, uint32_t num_outputs, const void* params,
                        uint32_t param_size, const char* guid, const char* name,
                        const char**, const char**) {
  NodeRecord node;
  node.guid = guid ? guid : "";
  node.name = name ? name : "";
  node.inputs.assign(inputs, inputs + num_inputs);
  node.outputs.assign(outputs, outputs + num_outputs);
  if (params && param_size > 0) {
    const auto* bytes = static_cast<const uint8_t*>(params);
    node.params.assign(bytes, bytes + param_size);
  }
  g_state.nodes.push_back(std::move(node));
  return synSuccess;
}

synStatus synWorkspaceGetSize(uint64_t* size, const synRecipeHandle) {
  *size = 256;
  return synSuccess;
}

synStatus synRecipeDestroy(synRecipeHandle) { return synSuccess; }

synStatus synLaunch(synStreamHandle, const synLaunchTensorInfo*, uint32_t, uint64_t,
                    const synRecipeHandle, uint32_t) {
  ++g_state.launches;
  return synSuccess;
}

}  // extern "C"

namespace gaudirt::runtime {

DeviceRuntime::DeviceRuntime(const Config& cfg)
    : cfg_(cfg),
      device_id_(0),
      compute_stream_(mock_stream(1)),
      h2d_stream_(mock_stream(2)),
      d2h_stream_(mock_stream(3)) {}

DeviceRuntime::~DeviceRuntime() = default;

StreamEvent::StreamEvent(synDeviceId) : event_(reinterpret_cast<synEventHandle>(uintptr_t{1})) {}
StreamEvent::~StreamEvent() = default;

PinnedHostPool::PinnedHostPool(synDeviceId device, uint64_t bytes)
    : device_(device), capacity_(bytes) {}
PinnedHostPool::~PinnedHostPool() = default;

synRecipeHandle compile_cached(synGraphHandle, const std::string&, const std::string& key,
                               RecipeCache*) {
  g_state.compiled_keys.push_back(key);
  return reinterpret_cast<synRecipeHandle>(g_state.next_id++);
}

void initialize_launch_tensor_ids(synRecipeHandle, synLaunchTensorInfo* infos, size_t count) {
  for (size_t i = 0; i < count; ++i) infos[i].tensorId = i + 1;
}

}  // namespace gaudirt::runtime

namespace gaudirt::generic {

std::mutex event_mutex;
thread_local c10::StreamId active_stream_id = 0;

StreamRegistry::StreamState::StreamState(synDeviceId device, synStreamHandle s)
    : handle(s),
      metadata_reusable(device),
      metadata_ready(device),
      validation_ready(device),
      validation_completed(device),
      h2d_reusable(device),
      h2d_ready(device),
      d2h_reusable(device),
      d2h_ready(device) {}

StreamRegistry::StreamRegistry(synDeviceId device, synStreamHandle primary) : device_(device) {
  streams_.push_back(std::make_unique<StreamState>(device_, primary));
  primary_ = streams_.front().get();
}

StreamRegistry::~StreamRegistry() = default;

std::vector<synStreamHandle> StreamRegistry::handles() { return {primary_->handle}; }

Context::Context(uint32_t module, uint64_t hbm_bytes, uint64_t pinned_bytes)
    : generation(1),
      device(runtime::DeviceRuntime::Config{module}),
      streams(device.device_id(), device.compute_stream()),
      allocator(device.device_id(), hbm_bytes),
      pinned(device.device_id(), pinned_bytes) {
  allocator.prepare_stream(device.compute_stream());
}

Context::~Context() = default;

synStreamHandle Context::stream() { return device.compute_stream(); }

runtime::GraphPool& Context::ensure_graph_pool(uint64_t budget, synStreamHandle s) {
  if (!graph_pool) {
    graph_pool = std::make_unique<runtime::GraphPool>(allocator, budget, s);
    graph_pool->prepare_stream(s);
  }
  return *graph_pool;
}

uint64_t Context::row_count_address(uint32_t) { return 0x1000; }
uint64_t Context::mxfp4_lut_address() { return 0x2000; }
Context::StreamWorkspace Context::acquire_stream_workspace(synStreamHandle, uint64_t bytes) {
  return StreamWorkspace{{}, bytes ? 0x3000 : 0};
}

namespace {

std::shared_ptr<Context> g_ctx;

void release_mock_allocation(void* ptr) {
  std::unique_ptr<AllocationContext> alloc(static_cast<AllocationContext*>(ptr));
  if (auto owner = alloc->owner.lock()) {
    if (alloc->kind == AllocationKind::graph) owner->graph_pool->free(alloc->address);
    else owner->allocator.free(alloc->address);
  }
}

class MockHooks final : public at::PrivateUse1HooksInterface {
 public:
  bool isBuilt() const override { return true; }
  bool isAvailable() const override { return true; }
};

class MockAllocator final : public c10::Allocator {
 public:
  c10::DataPtr allocate(size_t bytes) override {
    if (!bytes) return {nullptr, c10::Device(c10::kPrivateUse1, 0)};
    auto s = g_ctx->stream();
    const uint64_t addr = g_ctx->allocator.allocate(bytes, s);
    auto* meta = new AllocationContext{g_ctx, addr, bytes, s, AllocationKind::device};
    return {reinterpret_cast<void*>(addr), meta, release_mock_allocation,
            c10::Device(c10::kPrivateUse1, 0)};
  }
  void copy_data(void*, const void*, size_t) const override {}
};

class MockGuard final : public c10::impl::DeviceGuardImplInterface {
 public:
  c10::DeviceType type() const override { return c10::kPrivateUse1; }
  c10::Device exchangeDevice(c10::Device d) const override { return d; }
  c10::Device getDevice() const override { return {c10::kPrivateUse1, 0}; }
  void setDevice(c10::Device) const override {}
  void uncheckedSetDevice(c10::Device) const noexcept override {}
  c10::Stream getStream(c10::Device d) const override {
    return c10::Stream(c10::Stream::DEFAULT, d);
  }
  c10::Stream exchangeStream(c10::Stream s) const override { return s; }
  c10::DeviceIndex deviceCount() const noexcept override { return 1; }
};

void init_mock_backend() {
  static std::once_flag once;
  static MockHooks hooks;
  static MockAllocator alloc;
  static MockGuard guard;
  std::call_once(once, [] {
    at::RegisterPrivateUse1HooksInterface(&hooks);
    c10::SetAllocator(c10::kPrivateUse1, &alloc, 1);
    c10::impl::DeviceGuardImplRegistrar reg(c10::kPrivateUse1, &guard);
  });
}

}  // namespace

c10::DeviceIndex device_count() { return 1; }
c10::DeviceIndex current_device_index() { return 0; }
std::shared_ptr<Context> current() { return g_ctx; }

const AllocationContext& validated_program_input(const at::Tensor& tensor, const Context& ctx) {
  const auto* alloc =
      tensor.storage().data_ptr().cast_context<AllocationContext>(release_mock_allocation);
  assert(alloc && alloc->owner.lock().get() == &ctx);
  return *alloc;
}

CastType cast_type(at::ScalarType type) {
  switch (type) {
    case at::kBFloat16: return {syn_type_bf16, "bf16"};
    case at::kFloat: return {syn_type_float, "f32"};
    case at::kInt: return {syn_type_int32, "i32"};
    case at::kByte: return {syn_type_uint8, "u8"};
    default: assert(false && "unsupported mock cast_type"); return {syn_type_na, ""};
  }
}

at::Tensor bucket_output(const at::Tensor& reference, at::ScalarType dtype, uint32_t bucket,
                         int64_t rows, int64_t width) {
  auto full = at::empty({static_cast<int64_t>(bucket), width}, reference.options().dtype(dtype));
  return rows == static_cast<int64_t>(bucket) ? full : full.narrow(0, 0, rows);
}

Layout::Layout(const at::Tensor& t) : tensor(t), run(1) {}
uint64_t Layout::offset(uint64_t index) const { return index; }
void dma_copy(uint64_t, const Layout*, uint64_t, const Layout*, uint64_t, uint64_t, uint64_t,
              synStreamHandle, synDmaDir) {}
bool try_pack_strided_2d(Context&, uint64_t, uint64_t, const at::Tensor&, synStreamHandle) {
  return false;
}

namespace {
at::Tensor mock_empty(at::IntArrayRef size, std::optional<at::ScalarType> dtype,
                      std::optional<at::Layout>, std::optional<at::Device>,
                      std::optional<bool>, std::optional<at::MemoryFormat> format) {
  return at::detail::empty_generic(size, c10::GetAllocator(c10::kPrivateUse1),
                                   c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
                                   dtype.value_or(at::kFloat), format);
}
}  // namespace

}  // namespace gaudirt::generic

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  m.impl("empty.memory_format", TORCH_FN(gaudirt::generic::mock_empty));
  m.impl("as_strided", TORCH_FN(at::native::as_strided_tensorimpl));
  m.impl("view", TORCH_FN(at::native::view));
  m.impl("_reshape_alias", TORCH_FN(at::native::_reshape_alias));
}

namespace {

using namespace gaudirt::generic;

at::Tensor make_dev_tensor(std::initializer_list<int64_t> sizes, at::ScalarType dtype) {
  return at::empty(sizes, at::TensorOptions().device(c10::Device(c10::kPrivateUse1, 0)).dtype(dtype));
}

size_t count_guid(std::string_view guid) {
  return static_cast<size_t>(std::count_if(
      g_state.nodes.begin(), g_state.nodes.end(),
      [&](const NodeRecord& n) { return n.guid == guid; }));
}

std::vector<const NodeRecord*> find_nodes(std::string_view guid) {
  std::vector<const NodeRecord*> matches;
  for (const auto& n : g_state.nodes) {
    if (n.guid == guid) matches.push_back(&n);
  }
  return matches;
}

const NodeRecord& find_single_node(std::string_view guid) {
  auto matches = find_nodes(guid);
  assert(matches.size() == 1 && "expected exactly one node with GUID");
  return *matches[0];
}

void assert_gemm_nt(const NodeRecord& n) {
  assert(n.params.size() == sizeof(synGEMMParams));
  synGEMMParams params{};
  std::memcpy(&params, n.params.data(), sizeof(params));
  assert(!params.transpose_a && params.transpose_b);
}

void assert_fp8_143_metadata(const TensorRecord& rec) {
  assert(rec.dtype == syn_type_fp8_143);
  assert(rec.has_fp8_metadata && rec.fp8_scale == 1.0 && rec.fp8_exp_bias == 7);
}

void test_small_buckets_keep_batch_gemm() {
  BucketProgram prog({1, 0, 0}, {FxNode{FxOp::block_fp8_linear, {0, 1, 2}, std::monostate{}}});
  auto w = make_dev_tensor({2, 256, 128}, at::kFloat8_e4m3fn);
  auto s = make_dev_tensor({2, 2}, at::kFloat);

  for (int64_t m : {1, 16, 32, 64}) {
    g_state.clear_graph_records();
    auto x = make_dev_tensor({m, 256}, at::kBFloat16);
    auto out = prog.run({x, w, s});
    assert(out.size() == 1 && out[0].sizes().equals({m, 256}));
    assert(count_guid("gk_fp8_block_quant_bf16_v1") == 1);
    assert(count_guid("batch_gemm") == 1);
    assert(count_guid("gk_fp8_block_reduce_bf16_v1") == 1);
    assert(count_guid("gk_fp8_quant_act_fp16_1k_v1") == 0);
    assert(count_guid("gk_fp8_epilogue_bf16_v1") == 0);
  }
}

void test_prefill_fp16_1k_unbiased_and_sram_row_tiling() {
  // K = 7168 (56 groups), N = 9216:
  // - M in {128, 256, 512, 1024} -> row_tiles = 1, column_tiles = 1, g_cnt = 1 (6 nodes, 0 splits/concats)
  // - M = 4096 -> row_tiles = 1 (tile_rows = 4096), column_tiles = 1, g_cnt = 2 (gc = 28),
  //   with col_offset K-slicing on activation and 3-input GEMM K-accumulation
  BucketProgram prog({1, 0, 0}, {FxNode{FxOp::block_fp8_linear, {0, 1, 2}, std::monostate{}}});
  auto w = make_dev_tensor({56, 9216, 128}, at::kFloat8_e4m3fn);
  auto s = make_dev_tensor({72, 56}, at::kFloat);

  for (uint64_t m : {128ULL, 256ULL, 512ULL, 1024ULL}) {
    g_state.clear_graph_records();
    auto x = make_dev_tensor({static_cast<int64_t>(m), 7168}, at::kBFloat16);
    auto out = prog.run({x, w, s});
    assert(out.size() == 1 && out[0].sizes().equals({static_cast<int64_t>(m), 9216}));
    assert(g_state.nodes.size() == 6);
    assert(count_guid("batch_gemm") == 0);
    assert(count_guid("split") == 0);
    assert(count_guid("concat") == 0);
    assert(count_guid("add_fwd_f32") == 0);
    assert(count_guid("gk_fp8_prequant_act_bf16_v1") == 0);
    assert(count_guid("gk_fp8_quant_act_fp8_3k_v1") == 0);
    assert(count_guid("gk_fp8_dequant_weight_fp8_3k_v1") == 0);
    assert(count_guid("gk_fp8_epilogue_bias_bf16_v1") == 0);

    const auto& ars = find_single_node("gk_fp8_act_row_scale_f32_v1");
    const auto& wbs = find_single_node("gk_fp8_weight_blk_scale_f32_v1");
    const auto& rs_rec = g_state.tensors.at(ars.outputs[0]);
    const auto& bs_rec = g_state.tensors.at(wbs.outputs[0]);
    assert(rs_rec.dtype == syn_type_float && (rs_rec.sizes == std::vector<uint64_t>{1, m}) && rs_rec.section == nullptr);
    assert(bs_rec.dtype == syn_type_float && (bs_rec.sizes == std::vector<uint64_t>{1, 72}) && bs_rec.section == nullptr);

    const auto& qa1 = find_single_node("gk_fp8_quant_act_fp16_1k_v1");
    const auto& dw1 = find_single_node("gk_fp8_dequant_weight_fp16_1k_v1");
    assert(qa1.inputs.size() == 2 && qa1.inputs[0] == ars.inputs[0] && qa1.inputs[1] == ars.outputs[0]);
    assert(qa1.params.size() == sizeof(Fp8QuantActParameters));
    Fp8QuantActParameters qa_p{};
    std::memcpy(&qa_p, qa1.params.data(), sizeof(qa_p));
    assert(qa_p.col_offset == 0 && qa_p.tile_tag >= 0);
    assert(dw1.inputs.size() == 3 && dw1.inputs[2] == wbs.outputs[0]);

    const auto& act1 = g_state.tensors.at(qa1.outputs[0]);
    const auto& w1 = g_state.tensors.at(dw1.outputs[0]);
    assert(act1.dtype == syn_type_fp16 && (act1.sizes == std::vector<uint64_t>{7168, m}) && act1.section == nullptr);
    assert(w1.dtype == syn_type_fp16 && (w1.sizes == std::vector<uint64_t>{7168, 9216}) && w1.section == nullptr);
    assert_fp8_143_metadata(g_state.tensors.at(dw1.inputs[0]));

    const auto gemms = find_nodes("gemm");
    assert(gemms.size() == 1);
    assert_gemm_nt(*gemms[0]);
    assert(gemms[0]->inputs.size() == 2 && gemms[0]->inputs[0] == qa1.outputs[0] && gemms[0]->inputs[1] == dw1.outputs[0]);

    const auto& epi_node = find_single_node("gk_fp8_epilogue_bf16_v1");
    assert(epi_node.inputs.size() == 3 && epi_node.outputs.size() == 1);
    assert(epi_node.inputs[0] == gemms[0]->outputs[0] &&
           epi_node.inputs[1] == ars.outputs[0] &&
           epi_node.inputs[2] == wbs.outputs[0]);
    const auto& epi_out = g_state.tensors.at(epi_node.outputs[0]);
    assert(epi_out.dtype == syn_type_bf16 &&
           (epi_out.sizes == std::vector<uint64_t>{9216, m}) &&
           epi_out.section != nullptr && g_state.sections.at(epi_out.section).persistent);
  }

  g_state.clear_graph_records();
  auto out4096 = prog.run({make_dev_tensor({4096, 7168}, at::kBFloat16), w, s});
  assert(out4096.size() == 1 && out4096[0].sizes().equals({4096, 9216}));
  assert(count_guid("split") == 2);
  assert(count_guid("gk_fp8_act_row_scale_f32_v1") == 1);
  assert(count_guid("gk_fp8_weight_blk_scale_f32_v1") == 1);
  assert(count_guid("gk_fp8_quant_act_fp16_1k_v1") == 2);
  assert(count_guid("gk_fp8_dequant_weight_fp16_1k_v1") == 2);
  assert(count_guid("gemm") == 2);
  assert(count_guid("add_fwd_f32") == 0);
  assert(count_guid("gk_fp8_epilogue_bf16_v1") == 1);
  assert(count_guid("concat") == 0);
  const auto qa_4k = find_nodes("gk_fp8_quant_act_fp16_1k_v1");
  for (size_t idx = 0; idx < qa_4k.size(); ++idx) {
    const auto& t = g_state.tensors.at(qa_4k[idx]->outputs[0]);
    assert(t.dtype == syn_type_fp16 && (t.sizes == std::vector<uint64_t>{3584, 4096}) && t.section == nullptr);
    Fp8QuantActParameters qa_p{};
    std::memcpy(&qa_p, qa_4k[idx]->params.data(), sizeof(qa_p));
    assert(qa_p.col_offset == static_cast<int32_t>(idx * 3584) && qa_p.tile_tag >= 0);
  }
  const auto gemms4k = find_nodes("gemm");
  assert(gemms4k.size() == 2);
  assert(gemms4k[0]->inputs.size() == 2 && gemms4k[1]->inputs.size() == 3 &&
         gemms4k[1]->inputs[2] == gemms4k[0]->outputs[0]);

  // K = 22016 (172 groups, Down): M=1024 -> gc=86 (2 chunks).
  BucketProgram prog_down({1, 0, 0}, {FxNode{FxOp::block_fp8_linear, {0, 1, 2}, std::monostate{}}});
  auto w_down = make_dev_tensor({172, 7168, 128}, at::kFloat8_e4m3fn);
  auto s_down = make_dev_tensor({56, 172}, at::kFloat);
  g_state.clear_graph_records();
  auto down1024 = prog_down.run({make_dev_tensor({1024, 22016}, at::kBFloat16), w_down, s_down});
  assert(down1024[0].sizes().equals({1024, 7168}));
  assert(count_guid("gk_fp8_quant_act_fp16_1k_v1") == 2);
  assert(count_guid("gk_fp8_dequant_weight_fp16_1k_v1") == 2);
  assert(count_guid("gemm") == 2);
  assert(count_guid("add_fwd_f32") == 0);
  for (const auto* qa : find_nodes("gk_fp8_quant_act_fp16_1k_v1")) {
    const auto& t = g_state.tensors.at(qa->outputs[0]);
    assert(t.dtype == syn_type_fp16 && (t.sizes == std::vector<uint64_t>{11008, 1024}) && t.section == nullptr);
  }

  assert(!g_state.compiled_keys.empty());
  auto geom = infer_fx_geometry(
      {make_dev_tensor({128, 7168}, at::kBFloat16), w, s}, {1, 0, 0},
      {FxNode{FxOp::block_fp8_linear, {0, 1, 2}, std::monostate{}}}, {});
  assert(!geom.digest.empty());
}

void test_prefill_fp16_1k_biased_bf16_and_fp32() {
  for (at::ScalarType bias_dtype : {at::kBFloat16, at::kFloat}) {
    BucketProgram prog({1, 0, 0, 0},
                       {FxNode{FxOp::block_fp8_linear, {0, 1, 2, 3}, std::monostate{}}});
    auto w = make_dev_tensor({4, 512, 128}, at::kFloat8_e4m3fn);
    auto s = make_dev_tensor({4, 4}, at::kFloat);
    auto b = make_dev_tensor({512}, bias_dtype);

    for (uint64_t m : {512ULL, 1024ULL, 4096ULL}) {
      g_state.clear_graph_records();
      auto x = make_dev_tensor({static_cast<int64_t>(m), 512}, at::kBFloat16);
      auto out = prog.run({x, w, s, b});
      assert(out.size() == 1 && out[0].sizes().equals({static_cast<int64_t>(m), 512}));
      assert(count_guid("cast_bf16_to_f32") == (bias_dtype == at::kBFloat16 ? 1 : 0));
      assert(count_guid("gk_fp8_act_row_scale_f32_v1") == 1);
      assert(count_guid("gk_fp8_weight_blk_scale_f32_v1") == 1);
      assert(count_guid("gk_fp8_quant_act_fp16_1k_v1") == 1);
      assert(count_guid("gk_fp8_dequant_weight_fp16_1k_v1") == 1);
      assert(count_guid("gemm") == 1);
      assert(count_guid("gk_fp8_epilogue_bf16_v1") == 0);

      const auto& epi_node = find_single_node("gk_fp8_epilogue_bias_bf16_v1");
      assert(epi_node.inputs.size() == 4 && epi_node.outputs.size() == 1);
      const auto& bias_in = g_state.tensors.at(epi_node.inputs[3]);
      assert(bias_in.dtype == syn_type_float && (bias_in.sizes == std::vector<uint64_t>{512}));
      const auto& final_out = g_state.tensors.at(epi_node.outputs[0]);
      assert(final_out.dtype == syn_type_bf16 &&
             (final_out.sizes == std::vector<uint64_t>{512, m}) &&
             final_out.section != nullptr && g_state.sections.at(final_out.section).persistent);
    }
  }
}

void test_3d_activation_threshold_and_reshapes() {
  BucketProgram prog({1, 0, 0}, {FxNode{FxOp::block_fp8_linear, {0, 1, 2}, std::monostate{}}});
  auto w = make_dev_tensor({2, 256, 128}, at::kFloat8_e4m3fn);
  auto s = make_dev_tensor({2, 2}, at::kFloat);

  // [32, 2, 256] -> bucket=32, token_rows=64 -> stays on batch_gemm
  g_state.clear_graph_records();
  auto out64 = prog.run({make_dev_tensor({32, 2, 256}, at::kBFloat16), w, s});
  assert(out64[0].sizes().equals({32, 2, 256}));
  assert(count_guid("batch_gemm") == 1);
  assert(count_guid("gk_fp8_quant_act_fp16_1k_v1") == 0);

  // [64, 2, 256] -> bucket=64, token_rows=128 -> takes single-pass 1K FP16 with 2 reshapes
  g_state.clear_graph_records();
  auto out128 = prog.run({make_dev_tensor({64, 2, 256}, at::kBFloat16), w, s});
  assert(out128[0].sizes().equals({64, 2, 256}));
  assert(count_guid("reshape") == 2);
  assert(count_guid("gk_fp8_act_row_scale_f32_v1") == 1);
  assert(count_guid("gk_fp8_weight_blk_scale_f32_v1") == 1);
  assert(count_guid("gk_fp8_quant_act_fp16_1k_v1") == 1);
  assert(count_guid("gk_fp8_dequant_weight_fp16_1k_v1") == 1);
  assert(count_guid("gemm") == 1);
  assert(count_guid("gk_fp8_epilogue_bf16_v1") == 1);
}

void test_large_n_accum_budget_column_tiling() {
  // K = 7168 (56 groups), N = 44032 (gate_up):
  // - At M <= 1024: row_tiles = 1, column_tiles = 1, g_cnt = 1.
  // - At M = 4096: 4096 * 44032 > 4096 * 16384 -> tile_rows = 2048 (row_tiles = 2),
  //   column_tiles = 1 (tile_columns = 44032), gc = 56 (g_cnt = 1),
  //   with dedicated 1-output TPC producers and unique tags per GEMM.
  BucketProgram prog({1, 0, 0, 0},
                     {FxNode{FxOp::block_fp8_linear, {0, 1, 2, 3}, std::monostate{}}});
  auto w = make_dev_tensor({56, 44032, 128}, at::kFloat8_e4m3fn);
  auto s = make_dev_tensor({344, 56}, at::kFloat);
  auto b = make_dev_tensor({44032}, at::kBFloat16);

  for (uint64_t m : {512ULL, 1024ULL}) {
    g_state.clear_graph_records();
    auto x = make_dev_tensor({static_cast<int64_t>(m), 7168}, at::kBFloat16);
    auto out = prog.run({x, w, s, b});
    assert(out[0].sizes().equals({static_cast<int64_t>(m), 44032}));
    assert(count_guid("split") == 0);
    assert(count_guid("gk_fp8_act_row_scale_f32_v1") == 1);
    assert(count_guid("gk_fp8_weight_blk_scale_f32_v1") == 1);
    assert(count_guid("gk_fp8_quant_act_fp16_1k_v1") == 1);
    assert(count_guid("gk_fp8_dequant_weight_fp16_1k_v1") == 1);
    assert(count_guid("gemm") == 1);
    assert(count_guid("gk_fp8_epilogue_bias_bf16_v1") == 1);
    assert(count_guid("concat") == 0);
  }

  g_state.clear_graph_records();
  auto x4096 = make_dev_tensor({4096, 7168}, at::kBFloat16);
  auto out4096 = prog.run({x4096, w, s, b});
  assert(out4096[0].sizes().equals({4096, 44032}));
  assert(count_guid("split") == 1);
  assert(count_guid("gk_fp8_act_row_scale_f32_v1") == 2);
  assert(count_guid("gk_fp8_weight_blk_scale_f32_v1") == 1);
  assert(count_guid("gk_fp8_quant_act_fp16_1k_v1") == 2);
  assert(count_guid("gk_fp8_dequant_weight_fp16_1k_v1") == 2);
  assert(count_guid("gemm") == 2);
  assert(count_guid("add_fwd_f32") == 0);
  assert(count_guid("gk_fp8_epilogue_bias_bf16_v1") == 2);
  assert(count_guid("concat") == 1);
  {
    std::vector<int32_t> qa_tags, dw_tags;
    for (const auto* nd : find_nodes("gk_fp8_quant_act_fp16_1k_v1")) {
      assert(nd->params.size() == sizeof(Fp8QuantActParameters));
      Fp8QuantActParameters p{};
      std::memcpy(&p, nd->params.data(), sizeof(p));
      assert(p.col_offset == 0 && p.tile_tag >= 0);
      qa_tags.push_back(p.tile_tag);
    }
    for (const auto* nd : find_nodes("gk_fp8_dequant_weight_fp16_1k_v1")) {
      assert(nd->params.size() == sizeof(int32_t));
      int32_t tag = -1;
      std::memcpy(&tag, nd->params.data(), sizeof(int32_t));
      assert(tag >= 0);
      dw_tags.push_back(tag);
    }
    assert(qa_tags.size() == 2 && dw_tags.size() == 2);
    std::sort(qa_tags.begin(), qa_tags.end());
    std::sort(dw_tags.begin(), dw_tags.end());
    assert(std::adjacent_find(qa_tags.begin(), qa_tags.end()) == qa_tags.end());
    assert(std::adjacent_find(dw_tags.begin(), dw_tags.end()) == dw_tags.end());
  }
  for (const auto* dw : find_nodes("gk_fp8_dequant_weight_fp16_1k_v1")) {
    const auto& t = g_state.tensors.at(dw->outputs[0]);
    assert(t.dtype == syn_type_fp16 && (t.sizes == std::vector<uint64_t>{7168, 44032}) && t.section == nullptr);
  }
}

void test_moe_router_topk_fused_lowering() {
  // Unbiased FP32 logits: emits scalar zero constant + single router GUID.
  {
    BucketProgram prog({1},
                       {FxNode::moe_router_topk(0, std::nullopt, 4, 1, true, 1.5f),
                        FxNode{FxOp::moe_router_ids, {1}, std::monostate{}}},
                       {1, 2});
    g_state.clear_graph_records();
    auto logits = make_dev_tensor({16, 128}, at::kFloat);
    auto out = prog.run({logits});
    assert(out.size() == 2);
    assert(out[0].scalar_type() == at::kFloat && out[0].sizes().equals({16, 4}));
    assert(out[1].scalar_type() == at::kInt && out[1].sizes().equals({16, 4}));
    assert(count_guid("gk_moe_router_topk_f32_v2") == 1);
    assert(count_guid("gk_moe_router_topk_bf16_v2") == 0);
    assert(count_guid("cast_bf16_to_f32") == 0);
    const auto& router_node = find_single_node("gk_moe_router_topk_f32_v2");
    assert(router_node.inputs.size() == 2 && router_node.outputs.size() == 2);
    const auto& dummy_bias = g_state.tensors.at(router_node.inputs[1]);
    assert(dummy_bias.dtype == syn_type_float && (dummy_bias.sizes == std::vector<uint64_t>{1}));
    const auto& w_out = g_state.tensors.at(router_node.outputs[0]);
    const auto& id_out = g_state.tensors.at(router_node.outputs[1]);
    assert(w_out.dtype == syn_type_float && (w_out.sizes == std::vector<uint64_t>{4, 16}) &&
           w_out.section != nullptr && g_state.sections.at(w_out.section).persistent);
    assert(id_out.dtype == syn_type_int32 && (id_out.sizes == std::vector<uint64_t>{4, 16}) &&
           id_out.section != nullptr && g_state.sections.at(id_out.section).persistent);
    assert(router_node.params.size() == sizeof(gaudirt::generic::RouterTopkParams));
    gaudirt::generic::RouterTopkParams params{};
    std::memcpy(&params, router_node.params.data(), sizeof(params));
    assert(params.top_k == 4 && params.scoring_mode == 1 && params.renormalize == 1 &&
           params.has_bias == 0 && params.routed_scale == 1.5f);
  }

  // Biased BF16 logits + BF16 bias: casts bias to FP32 and runs bf16 router GUID.
  {
    BucketProgram prog({1, 0},
                       {FxNode::moe_router_topk(0, 1, 8, 1, false, 2.5f),
                        FxNode{FxOp::moe_router_ids, {2}, std::monostate{}}},
                       {2, 3});
    g_state.clear_graph_records();
    auto logits = make_dev_tensor({32, 256}, at::kBFloat16);
    auto bias = make_dev_tensor({256}, at::kBFloat16);
    auto out = prog.run({logits, bias});
    assert(out.size() == 2);
    assert(out[0].scalar_type() == at::kFloat && out[0].sizes().equals({32, 8}));
    assert(out[1].scalar_type() == at::kInt && out[1].sizes().equals({32, 8}));
    assert(count_guid("gk_moe_router_topk_bf16_v2") == 1);
    assert(count_guid("gk_moe_router_topk_f32_v2") == 0);
    assert(count_guid("cast_bf16_to_f32") == 1);
    const auto& cast_node = find_single_node("cast_bf16_to_f32");
    const auto& router_node = find_single_node("gk_moe_router_topk_bf16_v2");
    assert(router_node.inputs.size() == 2 && router_node.outputs.size() == 2);
    assert(router_node.inputs[1] == cast_node.outputs[0]);
    const auto& bias_f32 = g_state.tensors.at(router_node.inputs[1]);
    assert(bias_f32.dtype == syn_type_float && (bias_f32.sizes == std::vector<uint64_t>{256}));
    assert(router_node.params.size() == sizeof(gaudirt::generic::RouterTopkParams));
    gaudirt::generic::RouterTopkParams params{};
    std::memcpy(&params, router_node.params.data(), sizeof(params));
    assert(params.top_k == 8 && params.scoring_mode == 1 && params.renormalize == 0 &&
           params.has_bias == 1 && params.routed_scale == 2.5f);
  }
}

void test_fused_moe_and_gdn_supergraph_lowering() {
  // 1. Router + FusedMoE inside a single BucketProgram (verifies row_count masking + stream vs MME).
  {
    BucketProgram prog(
        {1, 1, 0, 0, 0, 0},
        {FxNode::moe_router_topk(1, std::nullopt, 4, 0, true, 1.0f),
         FxNode{FxOp::moe_router_ids, {6}, std::monostate{}},
         FxNode::fused_moe(0, 2, 3, 6, 7, 4, 5, 1, 0, 0, 4)},
        {8});
    auto w13 = make_dev_tensor({8, 256, 256}, at::kFloat8_e4m3fn);
    auto w2 = make_dev_tensor({8, 128, 256}, at::kFloat8_e4m3fn);
    auto s13 = make_dev_tensor({8, 2, 2}, at::kFloat);
    auto s2 = make_dev_tensor({8, 1, 2}, at::kFloat);

    // M = 4 (bucket 4 <= 32, pairs = 4 <= 64): grouped stream path + row_count masking.
    g_state.clear_graph_records();
    auto out4 = prog.run({make_dev_tensor({4, 256}, at::kBFloat16),
                          make_dev_tensor({4, 32}, at::kBFloat16),
                          w13, w2, s13, s2});
    assert(out4.size() == 1 && out4[0].sizes().equals({4, 256}));
    assert(count_guid("gk_moe_router_topk_bf16_v2") == 1);
    assert(count_guid("range_i32") == 1);
    assert(count_guid("gk_moe_group_pairs_i32_v1") == 1);
    assert(count_guid("gk_moe_stream_up_act_fp8_v1") == 1);
    assert(count_guid("gk_moe_stream_down_acc_fp8_v1") == 1);
    assert(count_guid("batch_gemm") == 0);

    // M = 128 (bucket 128 > 32): zero-overflow virtual-tile 3D batch_gemm MME path.
    g_state.clear_graph_records();
    auto out128 = prog.run({make_dev_tensor({128, 256}, at::kBFloat16),
                            make_dev_tensor({128, 32}, at::kBFloat16),
                            w13, w2, s13, s2});
    assert(out128.size() == 1 && out128[0].sizes().equals({128, 256}));
    assert(count_guid("gk_moe_stripe_prepare_i32_v1") == 1);
    assert(count_guid("gk_moe_tile_plan_i32_v1") == 1);
    assert(count_guid("gk_moe_build_tables_i32_v1") == 1);
    assert(count_guid("gather_fwd_bf16") == 1);
    assert(count_guid("gk_fp8_gather_dequant_bf16_v1") == 2);
    assert(count_guid("batch_gemm") == 2);
    assert(count_guid("gk_silu_and_mul_bf16_v1") == 1);
    assert(count_guid("gk_moe_final_acc_bf16_v1") == 1);
  }

  // 1b. Unified MXFP4 FusedMoE (quant_mode=2): EP-invariant (G*K)/E_total >= 1.5 crossover
  // between LUT_256 TPC streaming (max_cnt=4) and lossless MXFP4->FP8 3D SRAM-MME.
  {
    BucketProgram prog(
        {1, 1, 0, 0, 0, 0},
        {FxNode::moe_router_topk(1, std::nullopt, 6, 0, true, 1.0f),
         FxNode{FxOp::moe_router_ids, {6}, std::monostate{}},
         FxNode::fused_moe(0, 2, 3, 6, 7, 4, 5, 2, 0, 0, 4)},
        {8});
    // E_local=96, EP=4 -> E_total=384, K=6, H=256, I=128
    auto w13 = make_dev_tensor({96, 128, 256}, at::kByte);
    auto w2 = make_dev_tensor({96, 64, 256}, at::kByte);
    auto s13 = make_dev_tensor({96, 8, 256}, at::kByte);
    auto s2 = make_dev_tensor({96, 4, 256}, at::kByte);

    // M = 32 -> (32*6)/384 = 0.5 < 1.0 -> LUT_256 TPC stream (max_cnt=4)
    g_state.clear_graph_records();
    auto out32 = prog.run({make_dev_tensor({32, 256}, at::kBFloat16),
                           make_dev_tensor({32, 384}, at::kBFloat16),
                           w13, w2, s13, s2});
    assert(out32.size() == 1 && out32[0].sizes().equals({32, 256}));
    assert(count_guid("gk_moe_group_pairs_i32_v1") == 1);
    assert(count_guid("gk_moe_stream_up_act_mxfp4_lut_v1") == 1);
    assert(count_guid("gk_moe_stream_down_acc_mxfp4_lut_v1") == 1);
    assert(count_guid("gk_moe_group_acc_bf16_v1") == 1);
    assert(count_guid("batch_gemm") == 0);

    // M = 64 -> (64*6)/384 = 1.0 >= 1.0 -> lossless MXFP4->FP8 3D SRAM-MME
    g_state.clear_graph_records();
    auto out64 = prog.run({make_dev_tensor({64, 256}, at::kBFloat16),
                           make_dev_tensor({64, 384}, at::kBFloat16),
                           w13, w2, s13, s2});
    assert(out64.size() == 1 && out64[0].sizes().equals({64, 256}));
    assert(count_guid("gk_mxfp4_col_exp_u8_v1") == 2);
    assert(count_guid("gk_fp8_row_quant_bf16_v1") == 1);
    assert(count_guid("gather_fwd_hf8") == 1);
    assert(count_guid("gk_mxfp4_dequant_3d_lut_fp8_v1") == 2);
    assert(count_guid("gk_mxfp4_dequant_3d_lut_bf16_v1") == 0);
    assert(count_guid("batch_gemm") == 2);
    assert(count_guid("gk_moe_scale_act_quant_fp8_v1") == 1);
    assert(count_guid("gk_moe_final_acc_scaled_bf16_v1") == 1);
  }

  // 1c. Zero-workspace 800-TFLOP/s dynamic & static FxOp::fp8_linear lowering.
  {
    auto w = make_dev_tensor({384, 256}, at::kFloat8_e4m3fn);
    auto s = make_dev_tensor({384}, at::kFloat);
    auto b = make_dev_tensor({384}, at::kBFloat16);

    // Dynamic 2D with bias
    BucketProgram prog_dyn({1, 0, 0, 0}, {FxNode::fp8(0, 1, 2, 3)}, {4});
    g_state.clear_graph_records();
    auto yd = prog_dyn.run({make_dev_tensor({128, 256}, at::kBFloat16), w, s, b});
    assert(yd.size() == 1 && yd[0].sizes().equals({128, 384}));
    assert(count_guid("gk_fp8_row_quant_bf16_v1") == 1);
    assert(count_guid("gemm") == 1);
    assert(count_guid("gk_fp8_row_col_scale_bias_bf16_v1") == 1);
    assert(count_guid("gk_fp8_token_quant_bf16_v1") == 0);

    // Static 3D without bias (DiT static-shape compile)
    BucketProgram prog_stat({0, 0, 0}, {FxNode::fp8(0, 1, 2, std::nullopt)}, {3});
    g_state.clear_graph_records();
    auto ys = prog_stat.run({make_dev_tensor({1, 4140, 256}, at::kBFloat16), w, s});
    assert(ys.size() == 1 && ys[0].sizes().equals({1, 4140, 384}));
    assert(count_guid("gk_fp8_row_quant_bf16_v1") == 1);
    assert(count_guid("gemm") == 1);
    assert(count_guid("gk_fp8_row_col_scale_bf16_v1") == 1);
  }

  // 1d. Coalesced multi-slice FxOp::slice_dim on non-inner axis emits 1 split node.
  {
    std::vector<FxNode> ops;
    std::vector<int64_t> outs;
    for (int64_t i = 0; i < 8; ++i) {
      ops.push_back(FxNode::slice_dim(0, 1, i, 1));
      outs.push_back(1 + i);
    }
    BucketProgram prog({1}, ops, outs);
    g_state.clear_graph_records();
    auto ys = prog.run({make_dev_tensor({5, 8, 256}, at::kBFloat16)});
    assert(ys.size() == 8);
    for (const auto& y : ys) assert(y.sizes().equals({5, 1, 256}));
    assert(count_guid("split") == 1);
  }

  // 2. GDN Attn inside BucketProgram: RMW shared_slot section aliasing + decode split + prefill WY.
  {
    const int64_t h = 2, hv = 4, k = 128, v = 128;
    const int64_t d_total = 2 * h * k + hv * v;  // 1024
    auto conv_st = make_dev_tensor({16, d_total, 3}, at::kBFloat16);
    auto wt = make_dev_tensor({4, d_total}, at::kFloat);
    auto bias = make_dev_tensor({d_total}, at::kFloat);
    auto alog = make_dev_tensor({hv}, at::kFloat);
    auto dtb = make_dev_tensor({hv}, at::kFloat);
    auto ssm_st = make_dev_tensor({16, hv, v, k}, at::kFloat);
    auto qsl_cap = make_dev_tensor({129}, at::kInt);
    auto cidx_cap = make_dev_tensor({128}, at::kInt);
    auto hinit_cap = make_dev_tensor({128}, at::kInt);

    // Decode (is_decode = true): slices static cap=128 metadata to t_bucket=8 and masks via row_count.
    BucketProgram dec_prog(
        {1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0},
        {FxNode::gdn_attn(0, 1, 2, 9, 3, 4, 10, 11, 5, 6, 7, 8,
                          h, hv, k, v, true, 0, true, 0.0883883f)},
        {12});
    g_state.clear_graph_records();
    auto dec_out = dec_prog.run({make_dev_tensor({6, d_total}, at::kBFloat16),
                                 conv_st, wt,
                                 make_dev_tensor({6, hv}, at::kBFloat16),
                                 make_dev_tensor({6, hv}, at::kBFloat16),
                                 qsl_cap, cidx_cap, hinit_cap, ssm_st,
                                 bias, alog, dtb});
    assert(dec_out.size() == 1 && dec_out[0].sizes().equals({6, hv, v}));
    assert(count_guid("gk_causal_conv1d_update_bf16_v1") == 1);
    assert(count_guid("gk_gdn_recurrent_f32_v1") == 1);
    assert(count_guid("range_i32") == 1);
    const auto& conv_node = find_single_node("gk_causal_conv1d_update_bf16_v1");
    const auto& rec_node = find_single_node("gk_gdn_recurrent_f32_v1");
    assert(g_state.tensors.at(conv_node.inputs[4]).section ==
           g_state.tensors.at(conv_node.outputs[0]).section);
    assert(g_state.tensors.at(rec_node.inputs[10]).section ==
           g_state.tensors.at(rec_node.outputs[0]).section);

    // Prefill (is_decode = false, T = 128, static cap = 128): force_wy_eligible triggers WY batch_gemm!
    BucketProgram ext_prog(
        {1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0},
        {FxNode::gdn_attn(0, 1, 2, 9, 3, 4, 10, 11, 5, 6, 7, 8,
                          h, hv, k, v, true, 0, false, 0.0883883f)},
        {12});
    g_state.clear_graph_records();
    auto ext_out = ext_prog.run({make_dev_tensor({128, d_total}, at::kBFloat16),
                                 conv_st, wt,
                                 make_dev_tensor({128, hv}, at::kBFloat16),
                                 make_dev_tensor({128, hv}, at::kBFloat16),
                                 qsl_cap, cidx_cap, hinit_cap, ssm_st,
                                 bias, alog, dtb});
    assert(ext_out.size() == 1 && ext_out[0].sizes().equals({128, hv, v}));
    assert(count_guid("gk_causal_conv1d_fn_bf16_v1") == 1);
    assert(count_guid("gk_gdn_wy_prep_v1") == 1);
    assert(count_guid("gk_gdn_wy_solve64_v1") == 1);
    assert(count_guid("gk_gdn_wy_scan_f32_v1") == 1);
    assert(count_guid("batch_gemm") == 6);
  }
}

}  // namespace

int main() {
  gaudirt::generic::init_mock_backend();
  gaudirt::generic::g_ctx =
      std::make_shared<gaudirt::generic::Context>(0, 32ULL << 30, 4ULL << 20);

  test_small_buckets_keep_batch_gemm();
  test_prefill_fp16_1k_unbiased_and_sram_row_tiling();
  test_prefill_fp16_1k_biased_bf16_and_fp32();
  test_3d_activation_threshold_and_reshapes();
  test_large_n_accum_budget_column_tiling();
  test_moe_router_topk_fused_lowering();
  test_fused_moe_and_gdn_supergraph_lowering();

  gaudirt::generic::g_ctx.reset();
  std::cout << "block_fp8_hybrid_lowering_unit_test PASSED (" << g_state.launches
            << " mock launches)\n";
  return 0;
}
