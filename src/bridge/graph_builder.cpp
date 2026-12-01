// SPDX-License-Identifier: Apache-2.0
#include "graph_builder.hpp"
#include "gaudirt/common/sha256.hpp"

#ifdef GAUDIRT_TORCH_ERRORS
#include <c10/util/Exception.h>
#endif
#include <cctype>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace gaudirt::generic {
namespace {
// RMW-bound addresses are already required to be 256-byte aligned (see the
// state-pool check in bucket_program.cpp), and a slab/section base comes from
// the driver at that granularity, so arena offsets use the same quantum.
constexpr uint64_t kOnChipAlignment = 256;

void require(bool condition, const std::string& message) {
#ifdef GAUDIRT_TORCH_ERRORS
  TORCH_CHECK(condition, message);
#else
  if (!condition) throw std::runtime_error(message);
#endif
}
void check(synStatus status, const char* operation) {
  if (status != synSuccess) require(false, std::string("GaudiRT FX: ") + operation +
                                    " status=" + std::to_string(static_cast<int>(status)));
}
// The graph compiler treats these as logical (data-movement) nodes; an RMW
// tensor on either side of one is either relocated to DRAM or aborts the
// compile (see the arena contract in graph_builder.hpp).
bool is_logical_node(const std::string& guid) {
  return guid == "reshape" || guid == "transpose" || guid == "split" || guid == "concat";
}

// Canonical byte image of the graph: fixed-width little-endian fields and
// length-prefixed text, so the digest does not depend on padding, pointer
// values or host byte order.
void append_u64(std::string& out, uint64_t value) {
  for (int byte = 0; byte < 8; ++byte) out.push_back(static_cast<char>(value >> (8 * byte)));
}
void append_text(std::string& out, std::string_view text) {
  append_u64(out, text.size());
  out.append(text.data(), text.size());
}
// The content hash consumes parameter bytes verbatim, so a parameter type with
// padding would make the key depend on stack garbage. Every NodeParameters
// alternative consists of 4-byte members only (synTensorPermutation has uint8
// members), so these asserts hold and fail the build if a future type breaks
// that. A padded type must be zero-initialized by its caller (`T params{}`
// zeroes padding) and added here with the right size. Checked against the real
// SDK headers only: the mock Synapse simplifies two of these structs.
#ifdef GAUDIRT_REAL_SYNAPSE
static_assert(sizeof(synTransposeParams) == 24, "transpose parameters must be padding-free");
static_assert(sizeof(synAxisParams) == 4, "axis parameters must be padding-free");
static_assert(sizeof(ns_GatherKernel::ParamsV2) == 8, "gather parameters must be padding-free");
static_assert(sizeof(ns_CastKernel::ParamsV3) == 12, "cast parameters must be padding-free");
static_assert(sizeof(ns_ConstantKernel::ParamsV3) == 12, "constant parameters must be padding-free");
static_assert(sizeof(ns_RangeKernel::Params) == 12, "range parameters must be padding-free");
static_assert(sizeof(ns_Reduction::Params) == 4, "reduction parameters must be padding-free");
static_assert(sizeof(ns_BroadcastNonFcd::Params) == 4, "broadcast parameters must be padding-free");
static_assert(sizeof(RotaryParameters) == 12 && sizeof(ArgmaxParameters) == 8 &&
                  sizeof(Fp8QuantActParameters) == 8,
              "part parameter structs must be padding-free");
#endif

void append_raw(std::string& out, const void* data, size_t size) {
  append_u64(out, size);
  if (size) out.append(static_cast<const char*>(data), size);
}

uint64_t type_bytes(synDataType type) {
  switch (type) {
    case syn_type_fp8_143:
    case syn_type_int8:
    case syn_type_uint8:
      return 1;
    case syn_type_bf16:
    case syn_type_int16:
    case syn_type_uint16:
      return 2;
    case syn_type_float:
    case syn_type_int32:
    case syn_type_uint32:
      return 4;
    default:
      require(false, "GaudiRT FX: unsupported data type for an on-chip tensor");
      return 0;
  }
}
}

SynapseGraphBuilder::SynapseGraphBuilder(std::string prefix, ColdRecipe& recipe, synDeviceId device)
    : prefix_(std::move(prefix)), recipe_(recipe), device_(device),
      slot_sections_(recipe.tensors.size(), nullptr) {
  check(synGraphCreate(&graph_, synDeviceGaudi2), "program graph creation failed");
  append_text(content_, "gaudirt-graph-v1");
  append_text(content_, prefix_);
}

SynapseGraphBuilder::~SynapseGraphBuilder() {
  if (graph_) synGraphDestroy(graph_);
  for (auto tensor : tensors_) synTensorDestroy(tensor);
  for (auto section : sections_) synSectionDestroy(section);
}

synTensor SynapseGraphBuilder::create_tensor(synDataType type, const std::vector<uint64_t>& dims,
                                             synSectionHandle section, uint64_t offset,
                                             const std::string& name, bool dynamic,
                                             const std::vector<uint64_t>& min_dims) {
  synTensorDescriptor desc{};
  desc.m_name = name.c_str();
  desc.m_dataType = type;
  desc.m_tensorType = dynamic ? DATA_TENSOR_DYNAMIC : DATA_TENSOR;
  desc.m_dims = dims.size();
  for (size_t dim = 0; dim < dims.size(); ++dim) {
    desc.m_sizes[dim] = dims[dim];
    desc.m_minSizes[dim] = min_dims.empty() ? (dynamic ? 1 : dims[dim]) : min_dims[dim];
    require(desc.m_minSizes[dim] > 0 && desc.m_minSizes[dim] <= dims[dim],
            "GaudiRT FX: invalid dynamic tensor extent");
  }
  synTensor handle = nullptr;
  check(synTensorCreate(&handle, &desc, section, offset), "program tensor creation failed");
  tensors_.push_back(handle);
  if (type == syn_type_fp8_143) {
    synFpQuantParam quant{1.0, 7};
    synFpQuantMetadata metadata{type, &quant, 1};
    check(synTensorSetQuantizationData(handle, SYN_FP_QUANT_METADATA, &metadata, sizeof(metadata)),
          "program FP8 metadata failed");
  }
  return handle;
}

synTensor SynapseGraphBuilder::tensor(synDataType type, const std::vector<uint64_t>& dims, int slot,
                                     int shared_slot, uint64_t offset, bool dynamic,
                                     const std::vector<uint64_t>& min_dims, bool rmw) {
  require(!dims.empty() && dims.size() <= 5,
          "GaudiRT FX: tensor rank must be 1..5 (got " + std::to_string(dims.size()) + ")");
  require(min_dims.empty() || (dynamic && min_dims.size() == dims.size()), "GaudiRT FX: invalid dynamic tensor bounds");
  require(!rmw || (slot < 0 && shared_slot < 0 && offset == 0 && !dynamic), "GaudiRT FX: invalid RMW tensor");
  require(!rmw || !on_chip_section_,
          "GaudiRT FX: a per-tensor RMW section cannot be mixed with the shared on-chip arena");
  require(slot < static_cast<int>(slot_sections_.size()) &&
          (shared_slot < 0 || (slot >= 0 && shared_slot < static_cast<int>(slot_sections_.size()) &&
                               slot_sections_[shared_slot])), "GaudiRT FX: invalid persistent tensor section");
  tensor_names_.push_back(prefix_ + "_t" + std::to_string(tensor_names_.size()));
  synSectionHandle section = nullptr;
  if (slot >= 0) {
    if (shared_slot >= 0) {
      section = slot_sections_[shared_slot];
    } else {
      check(synSectionCreate(&section, 0, graph_), "program section creation failed");
      sections_.push_back(section);
      check(synSectionSetPersistent(section, true), "program section setup failed");
    }
    slot_sections_[slot] = section;
    recipe_.names[slot] = tensor_names_.back();
  } else if (rmw) {
    check(synSectionCreate(&section, 0, graph_), "program RMW section creation failed");
    sections_.push_back(section);
    check(synSectionSetPersistent(section, false), "program RMW persistence failed");
    check(synSectionSetRMW(section, true), "program RMW setup failed");
    legacy_rmw_ = true;
  }
  const std::string& name = slot >= 0 ? recipe_.names[slot] : tensor_names_.back();
  const uint64_t ordinal = tensors_.size();
  synTensor handle = create_tensor(type, dims, section, offset, name, dynamic, min_dims);
  ordinals_.emplace(handle, ordinal);
  if (slot >= 0) persistent_.insert(handle);
  record_tensor(type, dims, min_dims, dynamic, slot, shared_slot, offset, rmw, false, 0);
  if (slot >= 0) {
    auto& binding = recipe_.tensors[slot];
    binding.tensorName = recipe_.names[slot].c_str();
    binding.tensorType = dynamic ? DATA_TENSOR_DYNAMIC : DATA_TENSOR;
    for (size_t dim = 0; dim < dims.size(); ++dim) binding.tensorSize[dim] = dims[dim];
  }
  return handle;
}

bool SynapseGraphBuilder::tensor_on_chip(synDataType type, const std::vector<uint64_t>& dims,
                                         synTensor& out) {
  require(!dims.empty() && dims.size() <= 5,
          "GaudiRT FX: tensor rank must be 1..5 (got " + std::to_string(dims.size()) + ")");
  require(!legacy_rmw_,
          "GaudiRT FX: the shared on-chip arena cannot be mixed with per-tensor RMW sections");
  const uint64_t width = type_bytes(type);
  uint64_t elements = 1;
  for (uint64_t dim : dims) {
    require(dim > 0, "GaudiRT FX: an on-chip tensor needs static extents");
    require(elements <= std::numeric_limits<uint64_t>::max() / dim,
            "GaudiRT FX: on-chip tensor size overflow");
    elements *= dim;
  }
  require(elements <= std::numeric_limits<uint64_t>::max() / width,
          "GaudiRT FX: on-chip tensor size overflow");
  const uint64_t bytes = elements * width;
  const uint64_t offset = (on_chip_used_ + kOnChipAlignment - 1) & ~(kOnChipAlignment - 1);
  const uint64_t capacity = on_chip_capacity();
  if (offset > capacity || bytes > capacity - offset) return false;
  if (!on_chip_section_) {
    check(synSectionCreate(&on_chip_section_, 0, graph_), "program on-chip arena creation failed");
    sections_.push_back(on_chip_section_);
    check(synSectionSetPersistent(on_chip_section_, false), "program on-chip arena persistence failed");
    check(synSectionSetRMW(on_chip_section_, true), "program on-chip arena setup failed");
  }
  tensor_names_.push_back(prefix_ + "_t" + std::to_string(tensor_names_.size()));
  const uint64_t ordinal = tensors_.size();
  out = create_tensor(type, dims, on_chip_section_, offset, tensor_names_.back(), false, {});
  ordinals_.emplace(out, ordinal);
  record_tensor(type, dims, {}, false, -1, -1, 0, false, true, offset);
  on_chip_tensors_.push_back(out);
  on_chip_used_ = offset + bytes;
  return true;
}

bool SynapseGraphBuilder::in_on_chip_arena(synTensor tensor) const {
  for (auto candidate : on_chip_tensors_) {
    if (candidate == tensor) return true;
  }
  return false;
}

uint64_t SynapseGraphBuilder::on_chip_capacity() {
  if (!on_chip_capacity_) {
    synDeviceAttribute attribute = DEVICE_ATTRIBUTE_MAX_RMW_SIZE;
    check(synDeviceGetAttribute(&on_chip_capacity_, &attribute, 1, device_),
          "on-chip arena capacity query failed");
    require(on_chip_capacity_ > 0, "GaudiRT FX: device reports no on-chip (RMW) capacity");
  }
  return on_chip_capacity_;
}

uint64_t SynapseGraphBuilder::ordinal_of(synTensor tensor) const {
  const auto found = ordinals_.find(tensor);
  require(found != ordinals_.end(), "GaudiRT FX: tensor does not belong to this graph");
  return found->second;
}

void SynapseGraphBuilder::record_tensor(synDataType type,
                                        const std::vector<uint64_t>& dims,
                                        const std::vector<uint64_t>& min_dims, bool dynamic,
                                        int slot, int shared_slot, uint64_t offset, bool rmw,
                                        bool on_chip, uint64_t arena_offset) {
  // Section kind: what the tensor's storage is bound to, which the compiler
  // bakes into the recipe. Slot -1/-1 is an ordinary internal tensor.
  const uint64_t kind = on_chip ? 3 : rmw ? 2 : slot >= 0 ? 1 : 0;
  content_.push_back('T');
  append_u64(content_, tensors_.size() - 1);
  append_u64(content_, static_cast<uint64_t>(type));
  append_u64(content_, kind);
  append_u64(content_, static_cast<uint64_t>(slot));
  append_u64(content_, static_cast<uint64_t>(shared_slot));
  append_u64(content_, offset);
  append_u64(content_, arena_offset);
  append_u64(content_, dynamic ? 1 : 0);
  append_u64(content_, dims.size());
  for (uint64_t dim : dims) append_u64(content_, dim);
  append_u64(content_, min_dims.size());
  for (uint64_t dim : min_dims) append_u64(content_, dim);
}

void SynapseGraphBuilder::permutation(synTensor tensor, const synTensorPermutation& permutation) {
  check(synTensorSetPermutation(tensor, &permutation), "tensor permutation failed");
  content_.push_back('P');
  append_u64(content_, ordinal_of(tensor));
  append_u64(content_, permutation.dims);
  append_raw(content_, permutation.permutation, sizeof(permutation.permutation));
}

void SynapseGraphBuilder::node(const NodeSpec& node) {
  require(!node.outputs.empty(), "GaudiRT FX: a graph node needs an output");
  // Rule 1 of the arena contract: a logical node must not touch an on-chip
  // tensor. The compiler would either move the tensor back to DRAM (the arena
  // then buys nothing) or abort the compile with a message about a different
  // tensor, so refuse the combination here instead of at compile time.
  if (is_logical_node(node.guid)) {
    for (const auto* list : {&node.inputs, &node.outputs}) {
      for (auto tensor : *list) {
        require(!in_on_chip_arena(tensor),
                "GaudiRT FX: on-chip tensor cannot be an input or output of logical node " +
                    node.guid + " (rule: arena tensors must not touch reshape/transpose/split/concat)");
      }
    }
  }
  const auto name = prefix_ + "_n" + std::to_string(next_node_++);
  content_.push_back('N');
  append_text(content_, node.guid);
  // A tensor that belongs to another graph is a caller bug; name the node so the
  // failure does not need a debugger.
  for (size_t i = 0; i < node.inputs.size(); ++i)
    if (node.inputs[i] != nullptr)
      require(ordinals_.count(node.inputs[i]) != 0,
              "GaudiRT FX: node " + node.guid + " input " + std::to_string(i) +
                  " does not belong to this graph");
  for (size_t i = 0; i < node.outputs.size(); ++i)
    if (node.outputs[i] != nullptr)
      require(ordinals_.count(node.outputs[i]) != 0,
              "GaudiRT FX: node " + node.guid + " output " + std::to_string(i) +
                  " does not belong to this graph");
  append_u64(content_, node.inputs.size());
  for (auto tensor : node.inputs)
    append_u64(content_, tensor ? ordinal_of(tensor) : std::numeric_limits<uint64_t>::max());
  append_u64(content_, node.outputs.size());
  for (auto tensor : node.outputs)
    append_u64(content_, tensor ? ordinal_of(tensor) : std::numeric_limits<uint64_t>::max());
  std::visit([&](const auto& params) {
    using Parameters = std::decay_t<decltype(params)>;
    const void* data = nullptr;
    size_t size = 0;
    if constexpr (std::is_same_v<Parameters, std::vector<uint8_t>>) {
      data = params.empty() ? nullptr : params.data();
      size = params.size();
    } else if constexpr (!std::is_same_v<Parameters, std::monostate>) {
      data = &params;
      size = sizeof(params);
    }
    // The parameters are part of the graph identity, byte for byte: a different
    // expert range, pool offset or rounding mode must not share a recipe.
    append_raw(content_, data, size);
    const synStatus status = synNodeCreate(graph_, node.inputs.data(), node.outputs.data(),
                                           node.inputs.size(), node.outputs.size(), data, size,
                                           node.guid.c_str(), name.c_str(), nullptr, nullptr);
    if (status != synSuccess)
      require(false, "GaudiRT FX: node " + node.guid + " creation failed status=" +
                         std::to_string(static_cast<int>(status)));
  }, node.parameters);
}

std::string SynapseGraphBuilder::content_key() const {
  // The cache accepts [A-Za-z0-9_.-] only; the prefix is hashed as emitted, so
  // replacing other characters with '_' cannot make two graphs collide.
  std::string key = prefix_;
  for (char& character : key) {
    const unsigned char value = static_cast<unsigned char>(character);
    if (std::isalnum(value) == 0 && character != '_' && character != '-') character = '_';
  }
  return key + "-" + common::sha256_bytes(reinterpret_cast<const uint8_t*>(content_.data()),
                                          content_.size()).substr(0, 16);
}

void SynapseGraphBuilder::compile(runtime::RecipeCache& cache) { compile(cache, content_key()); }

void SynapseGraphBuilder::compile(runtime::RecipeCache& cache, const std::string& key) {
  recipe_.recipe = runtime::compile_cached(graph_, prefix_, key, &cache);
  check(synWorkspaceGetSize(&recipe_.workspace, recipe_.recipe), "program workspace query failed");
  bool has_unused = false;
  for (const auto& t : recipe_.tensors) {
    if (t.tensorName == nullptr) {
      has_unused = true;
      break;
    }
  }
  if (has_unused) {
    std::vector<std::string> compact_names;
    std::vector<synLaunchTensorInfo> compact_tensors;
    recipe_.launch_slots.clear();
    compact_names.reserve(recipe_.tensors.size());
    compact_tensors.reserve(recipe_.tensors.size());
    recipe_.launch_slots.reserve(recipe_.tensors.size());
    for (size_t i = 0; i < recipe_.tensors.size(); ++i) {
      if (recipe_.tensors[i].tensorName == nullptr) continue;
      compact_names.push_back(std::move(recipe_.names[i]));
      compact_tensors.push_back(recipe_.tensors[i]);
      recipe_.launch_slots.push_back(i);
    }
    recipe_.names = std::move(compact_names);
    recipe_.tensors = std::move(compact_tensors);
    for (size_t i = 0; i < recipe_.tensors.size(); ++i) {
      recipe_.tensors[i].tensorName = recipe_.names[i].c_str();
    }
  }
  runtime::initialize_launch_tensor_ids(recipe_.recipe, recipe_.tensors.data(), recipe_.tensors.size());
}

}  // namespace gaudirt::generic
