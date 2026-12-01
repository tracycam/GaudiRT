// SPDX-License-Identifier: Apache-2.0
// Test-only pybind module for the multi-rank collective step test.
//
// It exposes exactly what tests/collective_step_gather_smoke.py cannot reach
// from Python: the production collectives of src/bridge/collective_gather.cpp
// (all_gather on FP32 and on raw bytes, all_to_all), called with device
// addresses and a stream, plus the HCCL group the call needs.
// The group is formed here rather than in the extension so the production
// module's API does not grow a test entry point.
//
// Addresses come from torch tensors on the gaudirt device (`data_ptr()`), the
// stream from `torch.accelerator.current_stream().cuda_stream`, which is the
// Synapse stream handle the extension launches its graphs on.
#include <hccl.h>
#include <pybind11/pybind11.h>
#include <synapse_api.h>

#include "../src/bridge/collective_gather.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using gaudirt::generic::all_gather;
using gaudirt::generic::all_gather_bytes;
using gaudirt::generic::all_to_all_bytes;
using gaudirt::generic::GatherGroup;

namespace {

hcclComm_t g_comm = nullptr;
GatherGroup g_group{};

void require(hcclResult_t status, const char* what) {
  if (status != hcclSuccess) {
    throw std::runtime_error(std::string(what) + " failed, status " + std::to_string(status));
  }
}

}  // namespace

PYBIND11_MODULE(_gaudirt_collective_test, m) {
  m.doc() = "Test-only bindings: the production all_gather on a test-group";
  m.def("unique_id_size", [] { return static_cast<int64_t>(sizeof(hcclUniqueId)); });
  m.def("unique_id", [] {
    hcclUniqueId uid{};
    require(hcclGetUniqueId(&uid), "hcclGetUniqueId");
    return py::bytes(reinterpret_cast<const char*>(&uid), sizeof(uid));
  }, "A fresh HCCL unique id, as bytes for torch.distributed to broadcast.");
  m.def("init", [](py::bytes uid_bytes, int rank, int world_size) {
    if (g_comm) throw std::runtime_error("init called twice");
    const std::string raw = uid_bytes;
    if (raw.size() != sizeof(hcclUniqueId)) {
      throw std::runtime_error("unique id has the wrong size");
    }
    hcclUniqueId uid{};
    std::memcpy(&uid, raw.data(), sizeof(uid));
    require(hcclCommInitRank(&g_comm, world_size, uid, rank), "hcclCommInitRank");
    g_group = GatherGroup{g_comm, static_cast<uint64_t>(rank), static_cast<uint64_t>(world_size)};
  }, py::arg("uid"), py::arg("rank"), py::arg("world_size"));
  m.def("all_gather", [](uint64_t src, uint64_t dst, uint64_t elements, uint64_t stream) {
    if (!g_comm) throw std::runtime_error("all_gather before init");
    // Addresses and stream handles are 64-bit values that do not fit int64,
    // so pybind passes them as unsigned words.
    require(all_gather(g_group, src, dst, elements, hcclFloat32,
                       reinterpret_cast<synStreamHandle>(stream)),
            "all_gather");
  }, py::arg("src"), py::arg("dst"), py::arg("elements"), py::arg("stream"));
  m.def("all_gather_bytes", [](uint64_t src, uint64_t dst, uint64_t bytes, uint64_t stream) {
    if (!g_comm) throw std::runtime_error("all_gather_bytes before init");
    require(all_gather_bytes(g_group, src, dst, bytes,
                             reinterpret_cast<synStreamHandle>(stream)),
            "all_gather_bytes");
  }, py::arg("src"), py::arg("dst"), py::arg("bytes"), py::arg("stream"));
  m.def("all_to_all_bytes", [](uint64_t src, uint64_t dst, uint64_t block_bytes,
                               uint64_t stream) {
    if (!g_comm) throw std::runtime_error("all_to_all_bytes before init");
    require(all_to_all_bytes(g_group, src, dst, block_bytes,
                             reinterpret_cast<synStreamHandle>(stream)),
            "all_to_all_bytes");
  }, py::arg("src"), py::arg("dst"), py::arg("block_bytes"), py::arg("stream"));
  m.def("destroy", [] {
    if (!g_comm) return;
    hcclCommDestroy(g_comm);
    g_comm = nullptr;
    g_group = GatherGroup{};
  });
}
