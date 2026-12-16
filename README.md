<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gaudirt-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gaudirt-logo-light.svg" />
    <img alt="GaudiRT — CUDA for Gaudi" src="assets/gaudirt-logo-light.svg" width="440" />
  </picture>
</p>

<p align="center">
  <a href="https://github.com/tracycam/GaudiRT/actions/workflows/ci.yml"><img src="https://github.com/tracycam/GaudiRT/actions/workflows/ci.yml/badge.svg" alt="Host CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C.svg" alt="C++20" />
  <img src="https://img.shields.io/badge/Hardware-Intel_Gaudi2_(HL--225)-0071C5.svg" alt="Intel Gaudi2" />
  <a href="https://github.com/tracycam/FlashInferGaudi"><img src="https://img.shields.io/badge/Python_L3-FlashInferGaudi-2ea44f.svg" alt="FlashInferGaudi" /></a>
</p>

# GaudiRT v2.0

**A bare-metal, CUDA-like C++20 runtime, operator library, and zero-`tpc-clang` VLIW JIT for Intel Gaudi2 (HL-225).**

GaudiRT talks directly to Gaudi2's **2×MME, 24×TPC, 5×EDMA, and 48 MiB on-chip SRAM** through `libhl-thunk.so` and `libscal.so` alone — with **zero `libSynapse.so`**, **zero `libhcl.so`**, **zero `libtorch`**, and **zero vendor headers** in the public API.

Looking for Python bindings, Paged Attention, or PyTorch `PrivateUse1`? See the companion repos **[FlashInferGaudi](https://github.com/tracycam/FlashInferGaudi)** and **[torch-gaudirt](https://github.com/tracycam/torch-gaudirt)** (Apache 2.0).

---

## Why GaudiRT?

- **CUDA-like Eager, Batched Eager & Graph Capture**: Write normal sequential C++ on a `Stream` for immediate eager execution (`~4.3 µs`), wrap multi-op eager operators in `Stream::run_batched()` to coalesce dispatches via automatic Virtual SOBs, or capture the exact same code with `begin_capture()` / `end_capture()` for **`< 0.5 µs`** static replay and **`~1 µs`** hot-patched replay (`PatchSlot`) without recompiling.
- **Bare-Metal Scale-Up RDMA & Fork-Join Overlap (`Comm`)**: Multi-card BF16/FP32 collectives (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`, `Broadcast`) directly over Gaudi2 NICs (`libibverbs` / `hbl_ib`, zero `libhcl.so`) with `Device`-owned ports, per-`Comm` ordering, and single-graph compute/communication Fork-Join overlap.
- **Explicit 48 MiB On-Chip SRAM & Auto-Sync**: Allocate on-chip SRAM explicitly with `SramArena` (fail-fast OOM, no silent HBM spills). `Graph::compile()` tracks read/write intervals and emits minimal hardware Virtual SOBs automatically across **5×EDMA ↔ 2×MME ↔ 24×TPC**.
- **Full LLM Serving Operator Suite (`libgaudirt_ops.so`)**: Multi-geometry BF16/FP16/FP8 GEMM & strided 3D BMM, SRAM FlashAttention & Paged Attention (up to 16K), BF16 / Block-FP8 / **OCP MXFP4** MoE blocks, true in-place Causal Conv1d, and **Gated DeltaNet / KDA** Linear Attention.
- **In-House Zero-Clang VLIW JIT (`Gaudi2VliwAsm`)**: Compiles fused pointwise and row-reduction DAGs directly to compressed 128-bit Gaudi2 VLIW machine code in-process — **`~0.1 ms` emit (`1–2 ms` cold load, 70–140× faster than `tpc-clang`)** and **1.36–2.90× faster on silicon** than `tpc-clang -O2`.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│ L3  Python / Frameworks (separate repos)                             │
│     • FlashInferGaudi (C11 ABI + zero-dep Python ctypes, Apache-2.0) │
│     • torch-gaudirt (PrivateUse1 'gaudi' peer sharing libgaudirt_c)  │
│     • sglang-gaudirt (out-of-tree SGLang 1.0+ platform plugin)       │
├──────────────────────────────────────────────────────────────────────┤
│ L2  libgaudirt_ops.so — Programmable LLM Ops & Direct VLIW Codegen   │
│     • Gaudi2VliwAsm: 4-layer zero-clang VLIW assembler + DAG JIT     │
│     • SRAM FlashAttention / PagedAttention · BF16/FP8/MXFP4 MoE      │
│     • Causal Conv1d · DeltaRule Recurrent & SRAM 2×MME WY Prefill    │
│     • >4 GiB 64-bit Quantized Row Gather (BF16 / FP8 / MXFP4, PMMU)  │
│     • 89 curated 0-LUT AOT TPC kernels + KernelCache                 │
├──────────────────────────────────────────────────────────────────────┤
│ L1  Fixed-Function Silicon Primitives (inside libgaudirt.so)         │
│     • MME: 3 systolic geometries (4w1h/2w2h/1w4h), SB reuse, RMW,    │
│       strided 2D/3D BMM (lda/ldb/ldc), BF16 / FP16 / FP8 E4M3 & E5M2 │
│     • 5×EDMA: async 1D & 2D strided HBM <-> 48 MiB SRAM transfers    │
│     • Scale-Up RDMA Comm: multi-group BF16/FP32 collectives (0 HCL)  │
├──────────────────────────────────────────────────────────────────────┤
│ L0  libgaudirt.so — Bare-Metal Runtime (Pure C++20 Public Headers)   │
│     • Device · Buffer / THP HostBuffer / HostMapping (PMMU) · SRAM   │
│     • Unified Stream (Eager + Batched + Capture) · Event · GraphExec │
│     • Automatic 3-engine Virtual SOBs + EDMA/Fork-Join safety guards │
└──────────────────────────────────────────────────────────────────────┘
        Links ONLY libhl-thunk.so + libscal.so + pthread
```

---

## Silicon Performance (Intel Gaudi2 HL-225)

All numbers below are measured on single-card Gaudi2 (HL-225) silicon in Release mode (0 warnings).

### 1. Core Silicon Primitives (L0 / L1)

| Primitive | Workload | Measured Result |
| :--- | :--- | :--- |
| **MME BF16 GEMM** | Prefill `N=K=5120` (`2w2h`) | **374.8 TFLOPS** (86.8% peak, `286.5 µs`) |
| **MME BF16 Decode** | `M=1..64, N=K=5120` (`4w1h`) | **1.78–2.03 TB/s** (`29.0–29.9 µs`) |
| **MME FP8 (`E4M3`) GEMM** | Prefill `N=K=5120` | **784.9 TFLOPS** (90.7% peak, `136.8 µs`) |
| **MME FP8 Decode** | `M=1..64, N=K=5120` (`4w1h`) | **1.79–1.81 TB/s** (`14.6–15.2 µs`) |
| **5×EDMA HBM ↔ SRAM** | 32 MiB transfer across 5 engines | **881–949 GB/s** |
| **Zero-Copy Pinned PDMA** | 32 MiB THP Host PMMU H2D / D2H | **24.68 GB/s** H2D · **25.89 GB/s** D2H (`8.5×` vs pageable) |
| **Graph Replay** | Static / 256-op hot-patched `set+launch` | **`< 0.5 µs`** / **`1.0–1.3 µs`** |

### 2. LLM Serving Operators (L2)

| Operator | Shape / Config | Measured Result |
| :--- | :--- | :--- |
| **SRAM FlashAttention** | 8K causal (`512×512`, `35.1 MiB` SRAM, 1 graph) | **10.47 ms** (`26.2 TFLOPS`) |
| **SRAM FlashAttention** | 16K causal (`512×512`, `35.1 MiB` SRAM, 3 graphs) | **39.95 ms** (`27.5 TFLOPS`) |
| **OCP MXFP4 MoE Block** | `H=2048, I=768, E=128, top_k=8` (`306 MiB` weights, -73.4% vs BF16) | `T=512`: **1.18 ms** (`0` HBM scratch) · `T=4096`: **4.59 ms** (`67.9 TFLOPS`) natural / **5.29 ms** skewed · `T=8192`: **8.70 ms** (`71.6 TFLOPS`) |
| **Gated DeltaNet WY Prefill** | `H=16/32, D=128`, `41.25 MiB` SRAM (`C=64`) | `T=512`: **652 µs** · `T=4096`: **4.92 ms** (`0.83 Mtok/s`) |
| **DeltaRule Decode (GDN/KDA)** | `H=16/32, D=128`, FP32 / BF16 state | `B=1`: **23.0 µs** · `B=64`: **414–428 µs** (`628 GB/s`) |
| **Real Layer 0 (`GatedDeltaNet`)** | `H=2560, H_k=16, H_v=48, D=128` via [FlashInferGaudi](https://github.com/tracycam/FlashInferGaudi) | Prefill `T=512`: **1.58 ms** (1 graph) · Decode `T=1`: **84.2 µs** steady-state (`6.0×` vs eager) |
| **>4 GiB Quantized Row Gather** | `48 GiB` FP8+UE8M0 THP Host PMMU (`201M × 256`, 1 graph) | `N=8`: **`5.37 µs`** · `N=64`: **`7.22 µs`** · `N=4096`: **`99.0 µs`** (`10.92 GB/s` random PCIe, `0` errors) |

### 3. `Gaudi2VliwAsm` vs `tpc-clang -O2` (Direct Codegen JIT, ABBA)

| Fused Kernel | Cold JIT (VLIW vs Clang) | Code Size | Steady-State Runtime | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `swiglu_bf16` (`256×4096`) | **`0.97 ms`** vs `138.0 ms` (`142×`) | `5,056 B` vs `4,832 B` | **`23.01 µs`** vs `35.66 µs` | **1.55×** |
| `geglu_tanh_bf16` (`256×4096`) | **`1.21 ms`** vs `135.5 ms` (`112×`) | `6,016 B` vs `5,888 B` | **`26.07 µs`** vs `35.33 µs` | **1.36×** *(0 bit diff)* |
| `row_softmax_f32` (`256×4096`) | **`1.85 ms`** vs `131.3 ms` (`71×`) | `16,480 B` vs `11,648 B` | **`29.82 µs`** vs `75.30 µs` | **2.53×** |
| `rms_norm_fp8` (`256×4096`) | **`1.96 ms`** vs `174.6 ms` (`89×`) | `21,472 B` vs `14,656 B` | **`134.78 µs`** vs `212.40 µs` | **1.58×** |
| `gdn_gates` (`2048×128`) | **`1.39 ms`** vs `172.2 ms` (`124×`) | **`6,368 B`** vs `11,168 B` | **`17.63 µs`** vs `51.16 µs` | **2.90×** |

*(Cold JIT includes ELF wrapping and PDMA upload; pure in-memory `swiglu_bf16` emission takes `~103 µs`. Native VLIW JIT fails fast on incomplete IR or `> 20` scalar SRF args; set `GAUDIRT_CODEGEN_BACKEND=tpc-clang` explicitly for A/B reference compilation.)*

### 4. Multi-Card Scale-Up RDMA (`Comm`, Zero `libhcl.so`)

| Collective / Workload | Topology | Measured Result |
| :--- | :--- | :--- |
| **BF16 AllReduce (64 MiB)** | 7× Gaudi2 (HL-225 Scale-Up) | **`649.1 µs`** (`103.38 GB/s` algbw · **`177.22 GB/s` busbw**) |
| **Fork-Join Single-Graph Overlap** | 2× Gaudi2 (`16 MiB` AR ∥ independent GEMM) | `889.2 µs` serial → **`551.2 µs`** overlapped (**`1.61×`**, `0` bit diff) |

---

## Quick Start

### 1. Capture a 48 MiB SRAM Ping-Pong Pipeline (L0 / L1)

```cpp
#include "gaudirt/gaudirt.hpp"
using namespace gaudirt;

auto dev    = Device::open(2);
auto stream = dev->create_stream(StreamKind::Compute);
auto sram   = dev->sram_arena();
auto k_ep   = TpcKernel::load(*dev, "bf16_scale_bias.o");

SramSlice slot[2] = {sram.alloc(tile_bytes), sram.alloc(tile_bytes)};

stream.begin_capture();
auto x_ptr = stream.param_addr();
auto alpha = stream.param_srf_f32(1.5f);
for (uint32_t t = 0; t < 6; ++t) {
  auto dst = slot[t & 1u];
  stream.gemm({x_ptr + t * tile_a, d_b.addr(), dst, tile_m, N, K,
               DType::BF16, DType::BF16, /*trans_b=*/true});
  stream.tpc(k_ep,
             {TensorDesc::read(dst, DType::BF16, {N, tile_m}),
              TensorDesc::write(d_y.addr() + t * tile_y, DType::BF16, {N, tile_m})},
             {grid, box, {}, {alpha, SrfArg::f32(-2.25f)}});
}
auto exec = stream.end_capture();  // Emits minimal hardware Virtual SOBs automatically

exec.set_addr(x_ptr, next_x.addr());
exec.set_srf_f32(alpha, 2.25f);
stream.launch(exec);               // Race-free hot-patched replay, zero HBM spill
stream.sync();
```

### 2. Fuse Custom Vector Ops Without `tpc-clang` (L2 `Gaudi2VliwAsm`)

```cpp
#include "gaudirt/ops.hpp"
using namespace gaudirt;
using namespace gaudirt::ops;

PointwiseBuilder b("swiglu_bf16");
auto [gate, up] = b.input_split_pair(DType::BF16);
b.output(b.mul(b.silu(gate), up), DType::BF16);
auto spec = b.build();

// Compiles in-process to 128-bit Gaudi2 VLIW (~0.1 ms, zero subprocesses)
launch_pointwise(stream, cache, spec,
                 std::vector<AddrRef>{d_gate_up.addr()},
                 std::vector<AddrRef>{d_out.addr()},
                 rows, inter_dim);
```

---

## Build & Test

### Pure-Host Build (Any Linux Machine, Zero Gaudi SDK Required)

Runs header hygiene, ELF dependency guards, numerical/hazard unit tests, planner tests, and `Gaudi2VliwAsm` ISA/DAG tests:

```bash
cmake -S . -B build-host -DGAUDIRT_BUILD_DEVICE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j$(nproc)
ctest --test-dir build-host --output-on-failure
```

### Full Gaudi2 Device Build & Silicon Test Suite

Requires Intel Gaudi2 drivers (`libhl-thunk.so`, `libscal.so`) and `tpc-clang` for the 89 AOT kernels. Pass `-DGAUDIRT_TEST_MODULE_ID=<id>` to select the target card (default `2`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGAUDIRT_TEST_MODULE_ID=2
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

---

## Repository Guide & Deep Docs

| Path | What's Inside |
| :--- | :--- |
| [include/gaudirt/](include/gaudirt/) | L0/L1 pure C++20 public headers (`Device`, `Stream`, `Graph`, `SramArena`, `mme_desc`, `tpc_elf`) |
| [include/gaudirt/ops/](include/gaudirt/ops/) | L2 operator headers (`ops`, `codegen`, `kernel_cache`, `attention_plan`, `moe_plan`, `linear_attn_plan`) |
| [src/ops/vliw/](src/ops/vliw/) | 4-layer `Gaudi2VliwAsm` (ISA encoder, 128-bit compressor, scoreboard, SSA DAG scheduler, math & backend) |
| [kernels/](kernels/) | 89 curated 0-SFU-LUT Gaudi2 TPC-C AOT kernels (Attention, MoE BF16/FP8/MXFP4, Conv1d, DeltaRule, >4 GiB Gather, Norm, Sampling) |
| [docs/DESIGN.md](docs/DESIGN.md) | Full 4-layer architecture, contracts, staged roadmap, and complete silicon verification ledger |
| [docs/gaudi2-pitfalls.md](docs/gaudi2-pitfalls.md) | **37 hardware-verified Gaudi2 silicon & firmware pitfalls** (MME EU banks, Virtual SOBs, FP8/MXFP4, VLIW ISA hazards, Scale-Up RDMA & per-QP DB FIFOs, Static-CQ predicates, 4 GiB CQ_PTR_LO, MME DISPATCH_BARRIER & Host PMMU hugepages) |
| [FlashInferGaudi](https://github.com/tracycam/FlashInferGaudi) | Companion L3 C11 ABI + zero-dep Python package (Paged Attention, `GaudiGraph`, real-weight Layer 0) |
| [torch-gaudirt](https://github.com/tracycam/torch-gaudirt) | Companion PyTorch `PrivateUse1` (`torch.gaudi`) backend & `ProcessGroupGaudi` over `libgaudirt_c.so` |
| [sglang-gaudirt](https://github.com/tracycam/sglang-gaudirt) | Out-of-tree upstream SGLang 1.0+ hardware platform plugin (TP=1/2/4, FP8/BF16, ViT, Speculative, Radix Cache) |

---

## Roadmap

- **Done**: L0 Bare-Metal Runtime & Auto-SOB Graph Engine (`Stream::run_batched`, Fork-Join overlap) · L1 Multi-Geometry MME, 5×EDMA & Bare-Metal Scale-Up RDMA (`Comm`, zero `libhcl.so`) · L2 FlashAttention / PagedAttention, BF16/FP8/MXFP4 MoE, Causal Conv1d & DeltaRule/WY · 4-Layer Zero-Clang `Gaudi2VliwAsm` · L3 [`FlashInferGaudi`](https://github.com/tracycam/FlashInferGaudi), [`torch-gaudirt`](https://github.com/tracycam/torch-gaudirt) (`PrivateUse1`), and [`sglang-gaudirt`](https://github.com/tracycam/sglang-gaudirt).
- **Next**: Scale-Out multi-node RDMA & EP AllToAll overlap · expanded `Gaudi2VliwAsm` coverage (multi-pass reductions & fused quantization epilogues) · cross-repo ABI versioning and release packaging.
- **Archive**: Legacy Synapse / HCL / FX v1.2 is preserved at git tag `archive/v1.2-synapse`.

---

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
