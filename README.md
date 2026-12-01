# GaudiRT

**A clean-room, zero-legacy-bridge PyTorch 2 `PrivateUse1` runtime, `torch.compile` FX graph compiler, HCCL distributed backend, and Gaudi2 TPC kernel library for Intel Gaudi2 accelerators.**

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)](#building)
[![PyTorch 2](https://img.shields.io/badge/PyTorch-2.x%20PrivateUse1-EE4C2C.svg)](#quickstart)

---

## Why GaudiRT?

Traditional Gaudi PyTorch stacks rely on lazy-mode bridge layers (`habana_frameworks` / `PT_HPU_LAZY_MODE`) that introduce heavy host dispatch overhead, hidden graph breaks, implicit stream synchronizations, and opaque fallbacks.

**GaudiRT** replaces that entire stack from first principles:

- **Zero legacy bridge**: Enforces `TORCH_DEVICE_BACKEND_AUTOLOAD=0` and audits `/proc/self/maps` + `sys.modules` at import time to guarantee no `habana_frameworks` or `gaudi-pytorch-bridge` libraries are ever loaded.
- **Native PyTorch 2 `PrivateUse1` (`gaudirt`)**: Standard `torch.device("gaudirt:0")`, `torch.Stream`, `torch.Event`, `torch.compile(..., backend="gaudirt")`, and `torch.distributed` (`backend="gaudirt"`).
- **Bucketed Synapse super-graph compilation**: Compiles FX graphs into power-of-2 static-shape `BucketProgram`s (`1..8192` rows) with content-hashed, multi-process atomic on-disk `.recipe` caching and PEP 699 (`PyDict_Watch`) fast guard validation.
- **Self-contained Gaudi2 TPC kernel library**: Ships 112 custom Gaudi2 TPC C kernels compiled in parallel by CMake into `libgaudi_kernels_bundle.so` and auto-discovered at runtime (no external kernel repo or manual `GC_KERNEL_PATH` setup required).
- **Async host-device overlap**: Non-blocking `PinnedHostPool` (per-fence pooled events + `synEventQuery` reaping), $O(\log F)$ `BlockCachingAllocator`, and async eager indexing unlock full host-device overlap scheduling in serving frameworks such as SGLang.
- **Fail-Fast & Framework-Agnostic**: Rejects unsupported ops, invalid layouts, or illegal device states at the entry boundary with zero silent CPU fallbacks and zero hardcoded upper-framework dependencies.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│        PyTorch 2 Applications & Serving Frameworks (e.g. SGLang)        │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ torch.device("gaudirt") / torch.compile
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Python Compiler Frontend (python/gaudirt/)                             │
│  • FX canonicalization & Core ATen decomposition                        │
│  • Convex DAG partitioner (1 collective = 1 super-graph boundary)       │
│  • PEP 699 PyDict_Watch static-binding fast path                        │
│  • Pluggable collective registry (register_collective_op / comm group)  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  C++ Graph Bridge & Execution Engine (src/bridge/)                      │
│  • Single RAII SynapseGraphBuilder → BucketProgram & ColdRecipe         │
│  • SegmentedRunner (ASAP collective start + ALAP wait overlap)          │
│  • PagedAttention (multi-tile prefill + batched 3D decode + SWA/cap)    │
│  • Hybrid Linear Attention (Chunkwise WY Gated DeltaNet / KDA / Conv1d) │
│  • FusedMoE (BF16 / Block-FP8 / MXFP4, TPC stream + SRAM-bundled MME)   │
│  • SDPA / BlockSparseSDPA / Sink-SDPA / AdaLN / 4-stream mHC / Sampling │
│  • ProcessGroupGaudiRT (HCCL collectives + AbortCoordinator)            │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Runtime Core (src/, include/gaudirt/) & TPC Kernel Bundle (kernels/)   │
│  • DeviceRuntime (compute / H2D / D2H streams) & EventPool              │
│  • O(log F) BlockCachingAllocator & Non-Blocking PinnedHostPool         │
│  • Content-Fingerprinted RecipeCache (SHA-256 + atomic disk persistence)│
│  • 112 Gaudi2 TPC C kernels (safe math, 0 VRF spills, 256B aligned)     │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
             Intel SynapseAI SDK · HCCL · Gaudi2 (MME + 24 TPC + RDMA)
```

---

## Key Capabilities

| Subsystem | Highlights |
| :--- | :--- |
| **Memory & Streams** | Stream-ordered $O(\log F)$ `BlockCachingAllocator` with `GraphPool` reuse; non-blocking `PinnedHostPool` with per-fence pooled `synEventHandle`s; zero-sync D2D / staged-H2D copies; async `aten::index_select` / `aten::index_put_` with on-device bounds guard. |
| **FX Graph Compiler** | Power-of-2 bucketed compilation (`1..8192` rows, up to 1M KV descriptor slots); single-consumer side-branch merging; static tensor binding via CPython 3.12 PEP 699 (`PyDict_Watch` / `PyType_Watch`); multi-process atomic `.recipe` cache keyed on graph + kernel bundle SHA-256. |
| **Attention & Linear Attention** | Head-major `PagedAttention` (`head_dim ∈ {64, 128, 256}`, arbitrary `page_size`, GQA, SWA, logit softcap, batched 3D MME decode); `FlashAttention` / `SDPA` (BF16 & FP8, learned sink, variable-degree block-sparse); **Chunkwise WY Gated DeltaNet (GDN)**, **KDA**, and **Causal Conv1d** with in-kernel mid-extend checkpoint split (`has_init == -2`) for fine-grained prefix caching. |
| **MoE & Quantization** | Unified `[E, K, N]` (`Synapse {N, K, E}`) `FusedMoE` supporting BF16, Block-FP8 (`128×128`), and MXFP4 (`group=32`) with 24-core round-robin TPC streaming for small batches and SRAM-bundled 3D MME `batch_gemm` for large batches; online per-row FP8 linear (`FP8Linear` + `pad_to_128`); OCP E4M3FN ↔ Gaudi2 IEEE-FP8 codec (`gaudirt.fp8_codec`). |
| **Multimodal & Generative Ops** | Native 1D/2D/3D/ConvTranspose convolution lowering, fused `AdaLN` modulation, 3-axis M-RoPE / single-pass `apply_rope`, 4-stream `mHC` with Sinkhorn-Knopp stabilization, clamped SwiGLU (`act_mode=4`), and device-side Philox vocabulary sampling (`temperature`, `top_k`, `top_p`, `min_p`, grammar bitmask). |
| **Multi-Card Distributed** | Native `c10d::Backend` (`ProcessGroupGaudiRT`) over HCCL (`all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `broadcast`, `barrier`); `TP > 2` `AllGather` + fused consumer-graph `gk_rank_sum`; store-backed `AbortCoordinator` for clean multi-rank fault shutdown (`<= 200 ms`). |

---

## Prerequisites

- **Hardware**: Intel Gaudi2 accelerator(s) with Habana Linux driver (`habanalabs`)
- **Toolchain**: Intel SynapseAI SDK (`libSynapse.so`, `libhcl.so`), `tpc-clang` (`habanalabs-tools`), CMake `>= 3.24`, Ninja (recommended), C++20 compiler (GCC 11+ / Clang 16+)
- **Python**: Python `3.10+` (3.12 recommended for PEP 699 guard acceleration) and PyTorch `2.x`

---

## Building

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0

cmake -B build -G Ninja -DGAUDIRT_BUILD_TORCH=ON
cmake --build build -j"$(nproc)"
```

Build outputs inside `build/`:
- `_gaudirt_C*.so` — PyTorch `PrivateUse1` C++ extension
- `libgaudi_kernels_bundle.so` — Bundled Gaudi2 TPC kernel library (auto-discovered on import)
- C++ unit and device test executables

Useful CMake flags:
- `-DGAUDIRT_BUILD_TORCH=ON` — Build the Python/PyTorch `PrivateUse1` extension (default `OFF` for C++-only runtime builds)
- `-DGAUDIRT_BUILD_KERNELS=ON` — Build the bundled Gaudi2 TPC kernel library (default `ON`)

---

## Quickstart

### Single-Card PyTorch & `torch.compile`

```python
import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import torch
import torch.nn as nn
import gaudirt  # registers "gaudirt" PrivateUse1 device & "gaudirt" compile backend

device = torch.device("gaudirt:0")

model = nn.Sequential(
    nn.Linear(4096, 4096, bias=False, dtype=torch.bfloat16, device=device),
    nn.SiLU(),
    nn.Linear(4096, 4096, bias=False, dtype=torch.bfloat16, device=device),
).eval()

compiled = torch.compile(model, backend="gaudirt", fullgraph=True)

with torch.no_grad():
    x = torch.randn(16, 4096, dtype=torch.bfloat16, device=device)
    y = compiled(x)
    print(y.shape, y.device)
```

### Multi-Card Distributed (`torch.distributed`)

```python
import os
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import torch
import torch.distributed as dist
import gaudirt

rank = int(os.environ["RANK"])
world_size = int(os.environ["WORLD_SIZE"])
gaudirt.set_device(0)  # pair with HABANA_VISIBLE_MODULES=<module_id> per rank

dist.init_process_group(backend="gaudirt", rank=rank, world_size=world_size)
t = torch.ones(4096, dtype=torch.bfloat16, device="gaudirt:0") * (rank + 1)
dist.all_reduce(t)
dist.destroy_process_group()
```

---

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `TORCH_DEVICE_BACKEND_AUTOLOAD` | *(required `0`)* | Must be set to `0` before importing `torch` to prevent legacy bridge auto-loading. |
| `HABANA_VISIBLE_MODULES` | all visible | Comma-separated Gaudi2 module IDs exposed to the process (e.g. `0` or `0,1,2,3`). |
| `GAUDIRT_RECIPE_CACHE` | *(unset)* | Directory for persistent content-hashed Synapse `.recipe` files across runs. |
| `GAUDIRT_CHECK_INDICES` | `0` | Set to `1` to enable synchronous host-side bounds checks on eager `index_select` / `index_put_` (for debugging). |
| `GC_KERNEL_PATH` | *(auto)* | Automatically prepends `libgaudi_kernels_bundle.so` alongside `/usr/lib/habanalabs/libtpc_kernels.so` on import. |

---

## Repository Layout

```text
GaudiRT/
├── CMakeLists.txt           # Top-level C++20 / TPC kernel / PyTorch extension build
├── include/gaudirt/         # Public runtime, allocator, stream, event & recipe cache headers
├── src/                     # Core runtime implementation
│   └── bridge/              # PyTorch PrivateUse1 ops, FX lowering, PagedAttn, MoE, GDN, HCCL
├── kernels/                 # Self-contained Gaudi2 TPC C kernels (112 .c files) & host glue
│   ├── csrc/tpc/            # Safe math headers + generic_dense & block_fp8 TPC kernels
│   ├── csrc/host/           # Synapse custom-kernel GUID registration & index-space glue
│   └── tests/               # TPC simulator unit tests
├── python/gaudirt/          # Python PrivateUse1 frontend, torch.compile FX compiler, FP8/quant utils
├── tests/                   # C++ unit/device tests & Python FX/operator/multi-card smoke tests
└── docs/DESIGN.md           # Runtime, compiler & multi-card communication architecture specification
```

---

## Testing

### Host-Only C++ Unit Tests (No Hardware Required)

```bash
ctest --test-dir build --output-on-failure -R "unit_test|recipe_cache|host_policy"
```

### Gaudi2 Device & Python Smoke Tests

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export HABANA_VISIBLE_MODULES=0
export PYTHONPATH="$(pwd)/python:$(pwd)/build"

# Runtime & allocator device tests
./build/block_allocator_device_test
LD_PRELOAD=./build/libgaudirt_synapse_call_counter.so ./build/pinned_host_fence_coalescing_device_test

# Operator, FX compiler, attention, GDN & MoE smoke tests
python3 tests/generic_private_use1_smoke.py
python3 tests/dynamic_eager_ops_smoke.py
python3 tests/paged_attention_smoke.py
python3 tests/gdn_linear_attn_smoke.py
python3 tests/fused_moe_quant_smoke.py
python3 tests/sdpa_device_smoke.py
python3 tests/multimodal_primitives_smoke.py
```

---

## Documentation & License

- Architecture & design specification: [docs/DESIGN.md](docs/DESIGN.md)
- License: [Apache-2.0](LICENSE) — see [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party attributions.
