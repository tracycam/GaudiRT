# GaudiRT v2.0 — Bare-Metal Architecture (Intel Gaudi2 / HL-225)

**Positioning**: Model-agnostic, framework-agnostic L1 bare-metal runtime (~2,100 LOC C++20) linking **only** `libhl-thunk.so` + `libscal.so` + `pthread`. Zero `libSynapse.so`, zero `libSynapseMme.so`, zero `libhcl.so`, zero `libtorch`.

---

## 1. Architectural Overview

```mermaid
flowchart TB
    subgraph L2["L2 Application / Inference Engine (C++)"]
        APP["Transformer / MoE Runner / Tests"]
    end

    subgraph L1["L1 GaudiRT v2.0 (~2,100 LOC C++20, Zero Synapse)"]
        DEV["Device + SramArena<br/>(hlthunk + scal_init sync_scheme_mode=1 · 48 MiB explicit SRAM)"]
        STR["Stream<br/>(256B-chunked ARC CCB ring · PDMA · CG fence wait)"]
        ELF["TpcKernel<br/>(ELF64 .text + .tpc_metadata loader)"]
        MME["mme_desc<br/>(0xB008..0xB2DC · BF16/FP8 · 2xMME · A-SB reuse)"]
        GRP["GraphBuilder / GraphExec<br/>(Static QMAN + Dynamic WD_FENCE_AND_EXE + Delta Virtual SOBs)"]
    end

    subgraph L0["L0 Gaudi2 Driver & ARC Firmware (libhl-thunk + libscal)"]
        SCHED["Compute & PDMA Scheduler ARCs"]
        ENG["2x Master MME ARCs · 24x TPC ARCs · 48 MiB SRAM · Sync Manager"]
    end

    APP --> DEV & STR & ELF & MME & GRP
    GRP --> MME & ELF & STR
    DEV & STR --> SCHED --> ENG
```

### Core Design Rules

1. **Zero hidden compilers or graph passes**: No runtime graph compilation, no recipe serialization, no hidden synchronization. A `GraphExec` uploads static QMAN register blobs, dynamic work-distribution contexts, and 256B-chunked ECB lists **once**; each `launch()` pushes 4 compact ARC scheduler commands (~140 B) into the CCB ring in `< 0.5 µs`.
2. **Zero silent HBM spills**: `SramArena` exposes the 48 MiB on-chip SRAM directly as a deterministic bump allocator. Exceeding the 48 MiB budget throws immediately instead of silently falling back to HBM.
3. **Hardware-native synchronization (`WD_FENCE_AND_EXE` + Virtual SOBs)**: Every MME activation and 24×TPC dispatch executes through the ARC firmware's `ARC_FW_GAUDI2_SYNC_SCHEME` pipeline. Cross-engine and intra-engine dependencies use hardware Sync Objects (Virtual SOBs) armed by ARC monitors — zero host involvement and zero HBM roundtrips between producer and consumer.

---

## 2. The Five Primitives

### 2.1 `Device` & `SramArena` (`device.hpp`, `device.cpp`)
- Opens a Gaudi2 module via `hlthunk_open_by_module_id` and initializes SCAL (`:/default.json`) with an explicit 64-byte `Gaudi2ArcFwConfig` setting `sync_scheme_mode = 1` (`ARC_FW_GAUDI2_SYNC_SCHEME`).
- Queries device geometry (`dram_base`, `dram_size`, `sram_base`, `sram_size = 48 MiB`, engine counts, and `barrier_target_all = mme_comp + tpc_comp + edma_comp + rtr_comp`).
- Exposes RAII pools (`alloc_hbm`, `alloc_hbm_shared`, `alloc_host_shared`, `alloc_host_pinned`) and `make_sram_arena()` over `[sram_base, sram_base + sram_size)`.

### 2.2 `Stream` (`stream.hpp`, `stream.cpp`)
- Binds a SCAL scheduler stream (e.g. `compute0`, `pdma_tx0`, `pdma_rx0`) and its completion group (`compute_completion_queue0`, etc.).
- Allocates a 64 KiB `host_shared` CCB ring buffer aligned to `SCHED_ARC_CCB_STREAM_BUFF_SIZE` (256 B). `push_cmd()` automatically pads with `SCHED_COMPUTE_ARC_CMD_NOP` when a command would cross a 256 B boundary.
- `commit()` advances the hardware doorbell via `scal_stream_submit`; `sync()` waits on the completion group long-SOB target via `scal_completion_group_wait`.

### 2.3 `TpcKernel` (`tpc_elf.hpp`, `tpc_elf.cpp`)
- Parses standard ELF64 binaries emitted by `tpc-clang -march=greco`.
- Extracts `.text` (256 B aligned) and `.tpc_metadata` (detecting `small_vlm`), and uploads the machine code once into device HBM via PDMA.

### 2.4 Bare-Metal MME Descriptor Generator (`mme_desc.hpp`, `mme_desc.cpp`)
- Generates exact 182-DWORD (`0xB008..0xB2DC`, 728 B) register blocks for both Gaudi2 master MMEs (`MME0 = DCORE0+DCORE1`, `MME1 = DCORE2+DCORE3`), each split into a 256×256 systolic geometry (`2×2` EUs per master MME).
- Supports `DType::BF16`, `DType::FP16`, `DType::FP8_143` (IEEE E4M3 with configurable bias `{3, 7, 11, 15}`), `DType::FP8_152` (IEEE E5M2), `FP32`/`BF16` outputs, `AB` and `ABT` (`Y = X @ W^T`) layouts, optional ReLU, and hardware A-SB reuse when `K` fits inside the on-chip SB.
- Emits one `PACKET_WREG_BULK` (`91 QWORDs`, `swtc=1, mb=1`) per master MME per activation.

### 2.5 `GraphBuilder` & `GraphExec` (`graph.hpp`, `graph.cpp`)
- Records a DAG of `add_gemm()` and `add_tpc()` ops connected by lightweight `SyncToken` handles (carrying per-engine monotonic thresholds and supporting `SyncToken::merge`).
- `compile()` packs:
  1. **Static QMAN blobs** (`base[0]` in HBM): MME `WREG_BULK` descriptors and TPC tensor/kernel/SRF `WREG_32` descriptors.
  2. **Dynamic work-distribution contexts** (`base[2]` in `hbm_shared`): `mme_wd_ctxt_t` (36 B) and `tpc_wd_ctxt_t` (88 B) with delta-encoded `virt_sob_ids` per engine.
  3. **256B-chunked Engine ECB lists** (in `hbm_shared`): Dynamic + per-engine Static ECBs (`ECB_CMD_LIST_SIZE`, `ECB_CMD_STATIC_DESC_V2`, `ECB_CMD_SCHED_DMA`, `ECB_CMD_WD_FENCE_AND_EXE`).
- `launch(Stream&)` emits 4 CCB commands to `compute0`:
  1. `UPDATE_RECIPE_BASE_V2` (`base[0]`, `base[2]`)
  2. `ALLOC_BARRIER_V2` (`allocate_so_set=1, rel_so_set=1`, `target = barrier_target_all + force_order_inc`)
  3. `STATIC_DESC_V2` (MME and/or TPC ECB dispatch)
  4. `DISPATCH_BARRIER` (signals completion group upon full engine drain)

---

## 3. Double-Buffered 48 MiB SRAM Ping-Pong Execution

```mermaid
sequenceDiagram
    participant MME as 2x Master MMEs
    participant SRAM as 48 MiB On-Chip SRAM (2 slots)
    participant SOB as Hardware Virtual SOBs
    participant TPC as 24x TPC Cores

    MME->>SRAM: Tile 0 GEMM -> slot[0]
    MME->>SOB: MME SOB += 1 (threshold=1)
    par Tile 1 MME || Tile 0 TPC
        MME->>SRAM: Tile 1 GEMM -> slot[1]
        MME->>SOB: MME SOB += 1 (threshold=2)
    and
        SOB-->>TPC: Wait MME >= 1 (delta=+1)
        SRAM->>TPC: Read slot[0] -> epilogue -> HBM[0]
        TPC->>SOB: TPC SOB += 32 (TPC0:+9, TPC1..23:+1)
    end
    SOB-->>MME: Wait TPC >= 32 (delta=+1)
    MME->>SRAM: Tile 2 GEMM -> slot[0] (zero HBM spill!)
```

- Verified end-to-end across 6 tiles (3 full double-buffered rounds in 1 MiB of SRAM) and 320 consecutive launches (>2.5× completion-group 128 wraparounds): **`0.454 µs`** host submit, **`23.02 µs`** total hardware execution per 6-tile fused graph.
