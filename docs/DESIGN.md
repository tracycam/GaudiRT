# GaudiRT v2.0 — First-Principles Architecture & Design (`docs/DESIGN.md`)

**Goal**: Deliver a CUDA-grade — simple, general-purpose, peak-performance — bare-metal software stack for Intel Gaudi2 (HL-225), linking **only** `libhl-thunk.so` + `libscal.so` + `pthread` (+ `libibverbs` / `libhbldv` for Scale-Up RDMA). **Zero `libSynapse.so`, zero `libSynapseMme.so`, zero `libhcl.so`, zero `libtorch` in the runtime.**

> Legacy v1.2 (Synapse / HCL / PyTorch `PrivateUse1` / FX) is archived at git tag `archive/v1.2-synapse`.

---

## 1. First-Principles Premise: CUDA's Essence vs. Gaudi2's Silicon Physics

CUDA is simultaneously elegant, general-purpose, and fast not because of surface syntax, but because it decomposes the accelerator stack into **4 strictly orthogonal layers**, each solving exactly one physical problem without leaking across boundaries.

At the same time, Gaudi2 differs from an NVIDIA SM-unified GPU in **one irreducible hardware fact**:

| Property | NVIDIA GPU (Unified SM) | Intel Gaudi2 (4-Engine Heterogeneous + 48 MiB SRAM) |
| :--- | :--- | :--- |
| Where matrix & vector meet | Same SM: shared **registers + Shared Memory** | Physically separate **2×MME** and **24×TPC**, connected via **48 MiB unified on-chip SRAM** |
| Zero-HBM-spill mechanism | Single fused kernel keeping intermediates in SM registers | **Two-level fusion**: (1) Intra-TPC vector/reduction fusion in VRF/VLM via 1 ELF; (2) Cross-engine `EDMA ↔ MME ↔ TPC ↔ NIC` pipelining in **48 MiB SRAM + hardware Virtual SOBs** |
| Parallelism source | Single kernel saturates all SMs; FIFO stream is naturally full | 4 independent physical engine families; naive op-by-op HBM execution leaves 3 engine families idle |

**Why closed-source graph compilers (`libSynapse.so`) fail**: hiding the 4 engines and 48 MiB SRAM behind a monolithic black-box runtime compiler turns global tiling, SRAM allocation, and Virtual SOB scheduling into an NP-hard runtime pass — causing multi-minute compile stalls, fragile heuristics, silent HBM spills, and tens of thousands of lines of workaround glue.

---

## 2. The Four-Layer Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ L3  Upper Ecosystems (physically separate; NEVER leak into L0/L1/L2)    │
│     • Pure C++ inference engine (minimal latency)                       │
│     • FlashInferGaudi (~500 LOC thin Python FlashInfer API over L2)     │
│     • Thin torch-gaudirt (PrivateUse1 Eager + Graph Capture + compile)  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Pure C++20 public headers (zero HW/SCAL leak)
┌───────────────────────────────┴─────────────────────────────────────────┐
│ L2  Programmable Compute & Serving Ops: libgaudirt_ops.so               │
│     • KernelCache (AOT curated ELFs + multi-process SHA-256 JIT cache)  │
│     • Minimal TPC-C Fusion Codegen (~500 LOC: Pointwise + RowReduce)    │
│     • Curated Gaudi2 VPU/SRAM kernels (FlashInfer plan()/run() contract)│
├─────────────────────────────────────────────────────────────────────────┤
│ L1  Fixed-Function Silicon Primitives (Gaudi2 cuBLASLt + NCCL)          │
│     • MME descriptor engine (named bitfields · full geometries · SB)    │
│     • 5×EDMA async HBM <-> 48 MiB SRAM prefetch + ping-pong template    │
│     • Comm (zero libhcl.so · NIC ARC + EDMA collectives, no graph split)│
├─────────────────────────────────────────────────────────────────────────┤
│ L0  Zero-Magic Bare-Metal Runtime: libgaudirt.so (~2.5k LOC C++20)      │
│     • Device / Buffer / HostBuffer / explicit 48 MiB SramArena          │
│     • Unified Stream (Eager + begin_capture/end_capture) + Event        │
│     • Graph / GraphExec (deterministic RAW/WAR Virtual SOBs + hot patch)│
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Links ONLY libhl-thunk + libscal (+ ibverbs)
┌───────────────────────────────┴─────────────────────────────────────────┐
│ Silicon: Intel Gaudi2 (2×MME · 24×TPC · 5×EDMA · 48 MiB SRAM · 24×100G) │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Layer Contracts & Hard Invariants

### L0 — Bare-Metal Runtime (`runtimes/GaudiRT`, `libgaudirt.so`)
1. **Zero Hardware / Vendor Header Leakage**: Public `include/gaudirt/*.hpp` includes **only** C++20 standard library headers. `scal.h`, `hlthunk.h`, and all Gaudi2 ARC/QMAN/register headers stay strictly private under `src/hw/`.
2. **Zero Magic Strings & Zero Internal Plumbing**: Users open `Device::open(module_id)` and request typed streams (`dev.compute_stream()`, `dev.dma_stream(...)`) — never passing SCAL names (`"compute_completion_queue0"`) or internal PDMA streams into `TpcKernel::load()` or `Graph::compile()`.
3. **Explicit Memory Domains — Zero Silent HBM Spills**: `SramArena` allocates explicitly inside the 48 MiB on-chip SRAM and throws immediately on OOM. HBM `Buffer` and `SramSlice` share the same unified 64-bit device address space so every op (`gemm`, `tpc`, `edma_copy`) operates transparently on HBM or SRAM.
4. **Unified `Stream` (Eager + Stream Capture), Exclusive Queue Ownership & RAII Lifetimes**:
   - Outside capture: `stream.gemm(...)` / `stream.tpc(...)` / `stream.copy_*` execute immediately in FIFO order (CUDA eager semantics, zero recipe compile stall).
   - Inside `stream.begin_capture()` … `auto exec = stream.end_capture()`: the exact same user code records into a `GraphExec` replaying in `< 0.5 µs` (pure static). `stream.abort_capture()` (`noexcept`, idempotent) cleanly discards an unfinished capture on error unwind and restores Eager mode.
   - **Exclusive Physical Queue Ownership**: `Device` enforces exclusive ownership of every physical SCAL queue (`compute0/1`, `pdma_tx0`, `pdma_rx0`) and reserves `pdma_tx1`/`pdma_rx1` privately for `Device::copy_*` and compile uploads.
   - **End-to-End RAII Ownership to Completion**: `Graph` and `GraphExec` retain `TpcKernel` code buffers, in-flight `Stream` tickets retain `GraphExec` and Eager `TpcKernel` buffers until `completed_target >= target`, and `~Stream()` drains all in-flight device commands before freeing command buffers or releasing the queue slot. `Event` tracks `Stream::Impl` via `std::weak_ptr` (move-safe).
   - **Stage 1 Cross-Stream `Stream::wait(Event)` Contract**: Same-stream or already-destroyed-stream waits are no-ops; waiting on an `Event` from a different live `Stream` explicitly blocks the host thread on `ev.sync()` before enqueueing consumer work (device-side cross-stream fences are planned in a later stage).
5. **Deterministic Automatic Hazard Engine & Runtime Alias Guard**:
   - Every op declares its accessed device address intervals (`Read`, `Write`, `ReadWrite`) via `GemmParams` / `TensorDesc::read|write|read_write` / `EdmaCopy`.
   - `Graph::compile()` runs `detail::HazardEngine` (`src/hazard_engine.hpp`, also tested standalone on host CI): exact same-domain RAW/WAR/WAW interval tracking with transitive reduction, emitting minimal per-engine **delta-encoded hardware Virtual SOBs** (`WD_FENCE_AND_EXE`), while preserving `restrict`-style cross-engine overlap across distinct `PatchSlot`s / disjoint SRAM slots.
   - Unordered cross-domain read/write and write/write **bounding byte intervals** — both **inter-op** (preserving holes and respecting `barrier()` / transitive Virtual SOB ordering) and **intra-op** (blocking late-bound overlapping distinct `PatchSlot` / fixed operands within any MME, TPC, or EDMA op) — are validated once at `launch()` whenever bound addresses change, allowing clean two-slot swaps without intermediate false rejection and zero scan overhead when only SRFs change or addresses stay unchanged. For intentional in-place ops or interleaved strided layouts whose bounding spans overlap (e.g. 2D EDMA), callers share **one** `PatchSlot` via `slot + offset`.
   - `stream.barrier()` provides an explicit escape hatch for indirect/aliased indexing (e.g. gather/scatter, MoE).
6. **Race-Free Zero-Recompile Parameter Patching (`PatchSlot`)**:
   - `PatchSlot`s carry monotonic `graph_id` + kind (`Addr`/`Srf`) validated at both op recording and `set_addr()`/`set_srf()`. Unused unbound slots do not block `launch()`.
   - Immutable op descriptors stay resident in static `base[0]` (HBM for pure-static graphs; write-once `host_shared` for mixed graphs to match Gaudi2's `CQ_PTR_HI` window), while ONLY ops referencing `PatchSlot`s are snapshotted per `launch()` into the `Stream`'s 8 MiB `host_shared` ring (`base[1]` or `base[0]`). Back-to-back unsynced `set_addr()` + `launch()` calls never race in-flight hardware (applying ring/CG backpressure automatically when resources fill).
7. **Zero Dead Code**: Every file in `runtimes/GaudiRT` is part of the active CMake build and covered by CTest. Legacy v1.2 code stays strictly in git history (`archive/v1.2-synapse`).

### L1 — Fixed-Function Silicon Primitives
1. **MME (`mme_desc` — Gaudi2 `cuBLASLt`)**:
   - Named hardware bitfield structs (`src/hw/mme_regs.hpp`, zero unexplained hex constants).
   - Table-driven **3 native Gaudi2 systolic geometries** per Master MME (4× `128×128` EUs):
     - `4w×1h` (`128×512` per MME → `128×1024` dual-MME): small-M LLM decode (`M <= 128 && N > 256`);
     - `2w×2h` (`256×256` per MME → `256×512` / `512×256`): balanced & prefill;
     - `1w×4h` (`512×128` per MME → `1024×128` dual-MME): tall-M narrow-N projections / Attention / LoRA.
   - Symmetric **A-SB & B-SB reuse**, native **3D Batched GEMM** (`batch, stride_a, stride_b, stride_c` via hardware `OUTER_LOOP`), and **hardware RMW output accumulation** (`accumulate = true` → `C += A @ B` for residual add fusion, K-chunked SB reuse on large `K = 5120+`, and Split-K).
   - Formats: `BF16`, `FP16`, native IEEE `FP8_143` (`E4M3`) & `FP8_152` (`E5M2`); `FP32` / `BF16` outputs.
   - **5×EDMA (`edma_copy` / `edma_copy_2d`)**:
     - First-class high-bandwidth HBM ↔ 48 MiB SRAM transfers (1D linear + 2D strided slice) working identically in Eager mode, Capture mode, and `AddrRef` hot patching.
     - Automatically routes EDMA descriptors & per-launch snapshots through `hbm_shared` (`0x10016001_52xxxxxx`) because Gaudi2 hardware blocks EDMA QMANs from accessing Host PCIe (`host_shared`), while keeping MME/TPC graphs on the zero-PDMA `host_shared` ring.
     - Extends `Graph`'s deterministic interval hazard + transitive-reduction engine to all 3 compute engines (`EDMA`, `MME`, `TPC`) via `VIRTUAL_SOB_INDEX_EDMA`, enabling zero-HBM-spill **5×EDMA ↔ 2×MME ↔ 24×TPC** double-buffered SRAM streaming with zero manual syncs.
3. **Scale-Up RDMA (`Comm`, zero `libhcl.so`)**: Direct `libibverbs` / `libhbldv` + NIC ARC queues + EDMA reduction synchronized via hardware Sync Manager SOBs — collectives live inside the same `Stream` / `Graph` without splitting graphs or bouncing to the CPU.

### L2 — Programmable Compute & FlashInfer-Aligned Serving Ops (`libgaudirt_ops.so`)
- **Strict Separation**: Built as a standalone shared library (`libgaudirt_ops.so`) linking **only** `libgaudirt.so` via public `include/gaudirt/*.hpp` headers (zero `src/internal.hpp`, zero `scal.h`, zero `libtorch`, zero Python). Public headers live under `include/gaudirt/ops/`.
- **`KernelCache` (AOT + Content-Addressed Two-Stage JIT)**: Curated kernels under `kernels/` are AOT-compiled by CMake (`tpc-clang -O2 -ffp-contract=off -mcpu=gaudi2`); cold JIT calls spawn `tpc-clang` over atomic `pipe2(O_CLOEXEC)` pipes with thread-local `SIGPIPE`/`EPIPE` protection, running Stage 1 `-E -P -x c -` to produce an immutable preprocessed byte stream (expanding `include_dir`, extra `-I/-D/-include`, and implicit `tpc-defs.h`), hash `(compiler_id, eff_flags, preprocessed_source)` as the content-addressed disk key, and compile that exact stream via Stage 2 `-no-tpc-defs -Qunused-arguments -x cpp-output -c -` with atomic `tmp -> rename` publish (zero header TOCTOU, zero concurrent-fork pipe deadlock). Same-process `KernelCache` hits reuse the immutable loaded `TpcKernel` with zero filesystem/subprocess I/O (whereas a fresh process hitting the disk ELF cache still runs Stage-1 preprocess, disk read, and PDMA upload).
- **Minimal TPC-C Fusion Codegen (~610 LOC)**: Non-copyable, non-movable `PointwiseBuilder` & `RowReduceBuilder` in FP32 VRF (`float64` × 2 = `bfloat128`) with branch-free clamped inner loops + `#pragma loop_unroll(2)` VLIW pipelining, owner-tagged `Val` handles, explicit `cast(Val, DType)` precision boundaries, row-uniform reciprocal hoisting in `div`, single-source `tpc_math_safe.h` math (`TPC_EXP2_NEG_F32_QUAD`, full-range bit-level `tpc_rcp_f32_safe`, single-rounding `tpc_round_f32_to_e4m3`), built-in 0-LUT `v_f32_reduce_nolut_{add,max}`, and lossless physical tensor ABI export (`CodegenKernelSpec::input_params` distinguishing `Full2D`/`RowVec`/`ColVec`/`SplitPair` + `output_params` distinguishing 2D vs row-scalar) driving pure-host `resolve_codegen_tensors()` and address-only `launch_pointwise`/`launch_row_reduce` overloads (allowing in-place `Access::ReadWrite` strictly for exact same-element-size `Full2D` aliasing while failing fast on broadcast/split/row-scalar/partial overlaps):
  1. `PointwiseBuilder`: arbitrary N-in / M-out DAG with `Full2D` / `RowVec` / `ColVec` / `SplitHalf` (`gate_up`) broadcast + hot-patchable `SrfArg` scalars (covers `SwiGLU`, `Dequant+SwiGLU`, `GeGLU`, `SwiGLU-OAI/Clamp`, `Bias+RowScale+ColScale+Cast`, `ResidualAdd`, `AdaLN`, etc.).
  2. `RowReduceBuilder`: 1- or 2-stage row reduction (`Sum` / `SumSq` / `Max` / `AbsMax`, branch-free full-chunk pass + tail) fused with arbitrary pointwise epilogues and 2D + per-row scalar outputs (covers contract-exact overflow/underflow-safe `RMSNorm+FP8RowQuant`, `RowSoftmax`, wide `cols > 8192` `RMSNorm` / `FusedAddRMSNorm` / `RMSNormGated`, etc.).
- **Curated Gaudi2 VPU/SRAM Kernels, SRAM Pipelined Blocks & Long-Sequence Attention**:
  - Migrates the high-value, VPU/VLM-tuned kernels from `archive/v1.2-synapse` while stripping Synapse artifacts (`old_pool`/`state_in` dummy inputs, `tile_tag` hacks, `block_fp8_framework`, and duplicate variants), and drives all 24 TPC cores via hardware `enable_two_boxes` load balancing (including 1D 64-row-block 256B-aligned dispatch for SRAM Attention softmax/merge).
  - Every op takes `(Stream&, KernelCache&, ...)` with `AddrRef` + `SrfArg` + explicit workspace/SRAM slices — working identically in Eager, Graph Capture, and zero-recompile `PatchSlot` hot patching.
  - **`fp8_mlp_sram`**: Composes existing L2 FP8 ops with an automatic 1-slot (`rows <= 256`) / 2-slot software-pipelined MME ∥ TPC Ping-Pong (`rows > 256`) 48 MiB SRAM schedule (`0` HBM intermediate scratch, `SramArena` mark restored on return), hiding ~80% of MME GEMM latency behind 24×TPC vector stages.
  - Variable-length / Paged-KV / Sliding-Window (`window_size` intersected with `causal`) / Heterogeneous Ragged-Batch (`BatchAttentionPlan::plan()` automatic prefix packing) Attention uses a FlashInfer-inspired two-phase `plan()` / `run()` contract with single-source `AttentionSramLayout`, GQA `M`-folding (`M = G * cur_q`, `batch = cur_kv_heads`), and capture pre-flight exact hardware activation budgeting (`kMaxGraphTpcOps = 1023`, `kMaxGraphMmeOps = 8191`, checked via `count_gemm_activations()`). Single-graph layer capture calls `flash_attention_sram()` / `paged_attention_sram()` directly (8K causal prefill fits in 1 `GraphExec`: `575` TPC / `272` MME / `35.125 MiB` SRAM); standalone long-sequence (`>= 16K`) Attention uses `CompiledAttention::compile_flash()` / `compile_paged()`, which greedily partitions work units against both TPC and MME budgets into `1..N` `GraphExec` segments with RAII `abort_capture()` exception rollback and unified logical Q/K/V/Out hot patching reusing the same SRAM sequentially on one Compute Stream (no caller sync between segments; launches exceeding Stream's 32 in-flight completion targets — e.g. 64K / 38 segments — automatically apply host backpressure; nested launch inside capture is rejected).
  - **RMSNorm FP32 Accumulation Domain**: All `rms_norm*` ops (`rms_norm`, `fused_add_rms_norm`, `rms_norm_gated`, `rms_norm_fp8_quant`) accumulate per-row `sum_i(x_i^2)` in FP32 to preserve single-pass VLM speed; callers must keep `sum_i(x_i^2) <= FLT_MAX` (verified on Mod 2: `cols=4096, x=2^60` overflows `sum_sq=2^132` to `+Inf` → `inv_rms=0`).

### L3 — Thin Python Ecosystems (`FlashInferGaudi` & `torch-gaudirt`, Separate Packages)
- Physically isolated from `libgaudirt.so` and `libgaudirt_ops.so` (zero `libtorch` in `runtimes/GaudiRT`).
- **Context & Warm-up Ownership**: L3 holds per-`Device` `KernelCache` instances and manages non-overlapping `SramArena` partitions across concurrent streams (keeping L0/L2 explicit and stateless). Kernel JIT compilation is driven naturally by model load / graph capture for the exact specs used, rather than a generic L2 `warmup_common_ops()`.
- **`FlashInferGaudi`**: ~500 LOC thin Python binding exposing `libgaudirt_ops.so` under standard `flashinfer` APIs (finalizing paged-batch page-table/offset/workspace mapping when the first L3 caller integrates), enabling SGLang / vLLM to run directly on bare-metal Gaudi2 with zero custom Synapse glue.
- **`torch-gaudirt`**: Thin PyTorch `PrivateUse1` backend (`CachingAllocator` → `Device::alloc_hbm`, Eager ATen dispatch, `with torch.gaudi.graph(g):` → `Stream::begin_capture()/end_capture()`, minimal `torch.compile` lowering to L2 Codegen + SRAM ping-pong `GraphExec`).

---

## 4. Staged Execution Plan & Acceptance Gates

| Stage | Scope | Verification Gate (Real HL-225 Silicon) | Status |
| :--- | :--- | :--- | :---: |
| **Stage 0** | Purge Synapse/HCL/PrivateUse1; prove bare-metal Device, PDMA, 24×TPC, MME BF16/FP8, 48 MiB SRAM Virtual SOB ping-pong | `ldd` zero-Synapse guard; 4/4 CTest PASS; 323.9T BF16 / 735.9T FP8; `0.45 µs` launch | **Done** (`664031f`) |
| **Stage 1** | **L0 Finalization & Hardening**: Private `src/hw/`, clean CUDA-like `Device`/`Stream`/`Event`, Eager + Capture unified API, deterministic automatic RAW/WAR Virtual SOB engine with transitive reduction & runtime alias guard, race-free `base[0]/base[1]` hot parameter patching, end-to-end RAII ownership to completion, exclusive physical queue ownership, move-safe `Event`, strict full-buffer numerical verification, host-only CI (`-DGAUDIRT_BUILD_DEVICE=OFF`) | 2/2 pure-host CI + 7/7 Mod 2 CTests PASS (0 warnings); zero HW headers in `include/gaudirt/`; 6-tile SRAM ping-pong exact `10` auto-SOBs (`0.479 µs` submit, `22.69 µs` HW); `326.1T` BF16 / `738.0T` FP8; unsynced hot-patch `1.643 µs/run` (small 3.6 KiB) & `1.028 µs/run` (256-act graph: `375 KiB` static `base[0]` + `1.47 KiB` ring `base[1]`) | **Done** |
| **Stage 2** | **L1 Single-Card Full Silicon + Hardening**: Named MME bitfields (`src/hw/mme_regs.hpp`), table-driven 3 geometries (`4w×1h` / `2w×2h` / `1w×4h`) + Roofline/SB-port auto-picker, symmetric A/B-SB reuse, K-chunked on-chip EU FP32 accumulation (`K=5120`), alignment-safe `!trans_b` B-SB, 3D BMM (`OUTER_LOOP`), hardware AXI RMW `accumulate` / Split-K; 5×EDMA (`edma_copy` / `edma_copy_2d`) integrated into 3-engine auto-SOB; per-engine-group `UPDATE_RECIPE_BASE_V2`; persistent per-queue CCB/`PI`; zero-alloc drain quarantine | 2/2 pure-host CI + 8/8 Mod 2 CTests PASS (0 warnings); `N=K=5120` Roofline: BF16 **374.8 TFLOPS** (86.8% peak) / FP8 **784.9 TFLOPS** (90.7% peak) / Decode **1.78–2.03 TB/s**; 5×EDMA **881–949 GB/s**; Static-EDMA + Dynamic-MME/TPC **3.5 µs** submit / **8.0–12.2 µs** e2e (12–18× faster); dual `UpdateBase3Cmd` + host/HBM ring wraps PASS | **Done** (`8decc61`) |
| **Stage 2.5a** | **L2 Core (`libgaudirt_ops.so`) + Fusion Codegen + Dense/Attention/Sampling Ops (Sealed & Hardened)**: Content-addressed 2-stage JIT `KernelCache` (`pipe2(O_CLOEXEC)` + thread-local `SIGPIPE/EPIPE` guard, `-E -P` → `-no-tpc-defs -x cpp-output`), branch-free 2×-unrolled non-copy/non-move Codegen Builders + physical ABI metadata (`input_params`/`output_params` + alias-safe address-only launchers) + owner-tagged `Val` + `cast(DType)` + `dequant_swiglu` + contract-exact `rms_norm_fp8_quant` + `fp8_mlp_sram` (2-slot SRAM MME ∥ TPC Ping-Pong) + `TPC_EXP2_NEG_F32_QUAD` + full-range `tpc_rcp_f32_safe` + single-rounding `tpc_round_f32_to_e4m3`, 20 de-Synapsed 0-LUT Tier-1 AOT kernels (incl. 0-spill 24-core 64-row-block softmax & `-DSOFTMAX_SOFTCAP` variant), unified `TensorDesc` 64-bit stride validation, `HazardEngine` inter-op & intra-op late-bound aliasing + `finalize_graph()`, `Stream::abort_capture()`, `AttentionPlan` (GQA `M`-folding `1,088→272` MME acts) / prefix-packed `BatchAttentionPlan` + capture pre-flight budgeting + multi-segment `CompiledAttention`, strict `check_elf_deps.sh` guard | 4/4 pure-host CI (incl. 8-thread concurrent cold JIT, >73 KiB `SIGPIPE`, physical ABI & intra-op/inter-op late-bound alias rejection) + 12/12 Mod 2 CTests PASS (**0 warnings** GCC 15.2.0 & 23 `tpc-clang` kernels); 20/20 AOT kernels audited `ver=20, specialFunctionUsed=0`; `rms_norm_fp8_quant` extreme-range overflow (`x=4,g=2^126`) & underflow (`x=2^-40,g=2^-88`) PASS (`rel<=6e-8`, all `0x77`); `1k` 32×128 `ColVec` late-bound alias guard & `3i-rollback` `2^32` K-stride `abort_capture()` recovery PASS; 16/16 byte-exact FP8_143 rounding, full-range `rcp`, TOCTOU anti-poisoning, `8192` AOT vs `8448` Codegen `max_ulp=0`, 10-case `enable_two_boxes`, Pitfall #16 regression + **3/3 cold-process identical full-buffer BF16 SHA-256** (`3a..3f-nc`), hardcoded `[2,6]` non-causal window, 4-req prefix-packed ragged PagedAttn, `dequant_swiglu` `0/1048576` bit-exact parity, 2-layer SRAM reuse bit-exact; **Mod 2 Release Benchmarks**: **8K Causal FlashAttn** (`512×512`, `35.125 MiB` SRAM, `575` TPC / `272` MME, 1 seg) **`10.47 ms (26.2T, 3.30× vs 34.57 ms pre-tune)`** (`CompiledAttention` `10.48 ms`, bit-exact); **16K Causal FlashAttn** (`512×512`, `35.125 MiB` SRAM, `2,175` TPC / `1,056` MME, 3 segs, `imm=2412 KiB`, `patched=425 KiB`, compile `14.1 ms`) **`39.95 ms (27.5T)`** (both boundary random `max_abs<=2.2e-5` AND **full-buffer `33,554,432/33,554,432` NaN→analytic exact**, `max_rel<=0.0055` across 2× unsynced swapped replays); **BF16 Layer** (`S=256,D=2048,Inter=4096`, `set+launch=1.1 µs`) **`170.7 µs (108.5T, 1.41× vs 241.5 µs)`**; **FP8 MLP** (`D=2048,Inter=4096`, clean contract-exact `rms_norm_fp8_quant`): `S=256` **`105.9 µs (121.7T)`**; `S=1024` 3-arm ABBA **`333.7 µs [154.5T, HBM]` → `324.0 µs [159.1T, SRAM 1-slot T=1]` / `337.1 µs [152.9T, SRAM 1-slot T=2]` → `277.4 µs [185.8T, 1.20×, SRAM 2-slot PP]`** (`0/2,097,152` BF16 bit diffs vs HBM; `S=1025` `512+512+1` 3-tile slot-reuse **`0/2,099,200` diffs** Cap & Eager); `S=2048` **`634.3 → 536.1 µs (192.3T, 1.18×, 0 HBM scratch)`** | **Done** |
| **Stage 2.5b** | **L2 MoE/MXFP4 + Linear Attention/SSM Tier-2 Migration**: `moe_router_topk`, `moe_stream_up/down` (+MXFP4 LUT), `mxfp4_dequant*`, `dequant_fp8_g32`, cleaned MoE prefill tables/quant; `gdn_recurrent`, `kda_recurrent`, `gdn_wy_*`, true in-place `causal_conv1d_fn/update`, `mamba_slot_op` | Mod 2 FP64 accuracy + Roofline for MoE Block (Decode VPU-stream & Prefill MME) + GDN/Conv1d Block | Planned |
| **Stage 3** | **L1 Multi-Card `Comm` (Zero `libhcl.so`) + Device-Side Cross-Stream SOB**: Bare-metal Scale-Up RDMA over `ibverbs`/`hbldv` + NIC ARC + EDMA reduction synchronized inside `Stream`/`Graph` | 4-card / 8-card AllReduce, ReduceScatter, AllGather, AllToAll bit-exact + BW & small-message latency + comm/compute overlap benchmarks | Planned |
| **Stage 4** | **L3 `FlashInferGaudi` + `torch-gaudirt` & End-to-End Multi-Card Model Validation**: Thin Python `flashinfer` drop-in over `libgaudirt_ops.so` + thin `PrivateUse1` (Eager + Graph Capture + light compile) + real multi-card LLM/MoE serving | Multi-card real LLM end-to-end TTFT, TPOT, and high-concurrency throughput vs baseline | Planned |

---

## 5. Hardware & Firmware Invariants

Verified Gaudi2 hardware and ARC firmware constraints (Pitfalls #1–#18: `scal_init` `sync_scheme_mode = 1`, TPC `0xBADC` invariant, Virtual SOB delta accumulation, MME `0xB008..0xB2DC` layout, EU 4-bank `roll_accum` half-bank rule, `MmeSyncObject` `0x0001BF7F`, `1w4h` `hx2` layout, AXI RMW dtypes, EDMA PCIe-blocked HBM residency, EDMA `dma_core_ctx`/`edma_wd_ctxt_t` contract, PDMA 64-bit memset, CG `sos_num` ring depth, unaligned `!trans_b` B-SB CL doubling, SCAL CCB `PI`/`CI` persistence, TPC 24-box dispatch limit, bare-metal SFU LUT unmapped / `.tpc_metadata` offset 4 vs 12, shared TPC Virtual SOB counter forging, IEEE-143 bias-7 FP8 / VPU subnormal DAZ/FTZ, and TPC VLIW inner-loop branch hazards / 64-row 256B block alignment / 0-LUT VPU softmax ceiling) are maintained in [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md).
