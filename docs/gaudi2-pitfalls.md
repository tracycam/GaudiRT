# Gaudi2 Bare-Metal Hardware & Firmware Pitfalls (`docs/gaudi2-pitfalls.md`)

Verified on Intel Gaudi2 (HL-225) silicon and ARC firmware BFMs. Each entry records: **(1) symptom**, **(2) verified root cause**, **(3) hard rule**, and **(4) code/test verification point**.

---

## 1. `scal_init` Requires `fwCfg.sync_scheme_mode = 1` (`ARC_FW_GAUDI2_SYNC_SCHEME`)

- **Symptom**: Passing `fwCfg = nullptr` to `scal_init(fd, ":/default.json", &scal, nullptr)` initializes SCAL without errors, and `DISPATCH_BARRIER` completes cleanly, **but** MME `WD_FENCE_AND_EXE` leaves output buffers untouched and TPC Virtual SOB waits are silently skipped.
- **Root Cause**: `Scal_Gaudi2::Scal_Gaudi2` copies 64 bytes from `fwCfg` into `engine_config_t + 0x6c..0xab` (zeroing it when `fwCfg == nullptr`). Word 0 (`+0x6c`) is `sync_scheme_mode`. In firmware `EngineBFM::post_init_mme_ctxt` and `EngineBFM::post_init_tpc_ctxt`, when `sync_scheme_mode == 0`, firmware sets QMAN predicate `= 1` (always-false / NOP) on all `WD_FENCE_AND_EXE` packets (MME commit `0xB004`, FENCE, SOB signaling, and monitor arming).
- **Hard Rule**: Always pass a 64-byte `Gaudi2ArcFwConfig` with `sync_scheme_mode = 1` to `scal_init`. Never bypass `WD_FENCE_AND_EXE` with raw static `WREG32(0xB004, 0x3FF)` — doing so disables hardware Virtual SOBs and breaks zero-HBM-spill SRAM ping-pong.
- **Verification**: [src/device.cpp](../src/device.cpp), verified by `test_02_tpc_kernel` and `test_03_mme_sram_fused`.

---

## 2. Never Write `qm_sync_object.message` (`0xBADC`) in TPC Static Descriptors

- **Symptom**: Under `sync_scheme_mode = 1`, single TPC ops and `MME -> TPC` Virtual SOB waits succeed, while `TPC -> TPC` and `TPC -> MME` Virtual SOB waits time out (`SCAL_TIMED_OUT`).
- **Root Cause**: Under `ARC_FW_GAUDI2_SYNC_SCHEME`, all 24 TPC cores increment the same Virtual SOB by a total of `+32` per op: TPC 0 (`cpu_index == 0`) executes `WREG32(0xBADC, 0x80000009)` (`ADD +9`), while `post_init_tpc_ctxt` predicates OFF `WREG32(0xBADC)` on TPC 1..23 (`cpu_index != 0`), relying on `0xBADC` staying at `0x80000001` (`ADD +1`) across ops (`9 + 23 × 1 = 32`). Writing `0x80000000` (`ADD +0`) to `0xBADC` in a broadcast static descriptor clobbers TPC 1..23, capping the Virtual SOB increment at `9` instead of `32`.
- **Hard Rule**: Never write `0xBADC` (`qm_sync_object.message`) in TPC static QMAN descriptors. Let ARC firmware own `0xBADC` and `0xBAE0` (`qm_sync_object.addr`) exclusively.
- **Verification**: [src/graph.cpp](../src/graph.cpp), verified by `test_02_tpc_kernel` (Test B) and `test_03_mme_sram_fused` (Test D 6-tile bidirectional ping-pong).

---

## 3. Virtual SOB `virt_sob_ids` Fields Are Per-Engine Deltas, Not Absolute Thresholds

- **Symptom**: Single-stage `MME -> TPC` waits pass, but multi-stage graphs (e.g. double-buffered ping-pong where an engine waits on thresholds `1, 2, 3, ...`) deadlock on the second wait.
- **Root Cause**: In ARC firmware (`EngineBFM::tpc_arm_monitor`, `mme_arm_monitor`, `edma_arm_monitor`, `rot_arm_monitor`), each engine resets per-producer accumulators (`prev_wait = 0`) on `topology_start` / `reset_soset`, and on every wait adds the incoming 16-bit `virt_sob_ids.<eng>.raw` to its accumulator (`prev_wait += delta`) before computing the hardware monitor `sync_value`.
- **Hard Rule**: Track `prev_waited` independently per consumer engine stream (MME, TPC, etc.) when compiling a graph. Only set the engine's bit in `virtual_sob_bitmap` when `wait_threshold > prev_waited`, and encode `delta = wait_threshold - prev_waited`. Enforce compile-time upper bounds (`<= 1023` TPC ops, `<= 8191` MME activations) to prevent silent 16-bit counter wraparound.
- **Verification**: `encode_virtual_sobs_delta` in [src/graph.cpp](../src/graph.cpp), verified by `test_03_mme_sram_fused` (Test D 6-tile / 3-round ping-pong).

---

## 4. Gaudi2 MME Hardware Descriptor (`0xB008..0xB2DC`) Exact Encodings

- **Symptom**: Zero output, shifted tiles, or low throughput when programming MME registers directly.
- **Root Cause**:
  1. Spatial sizes in `tensor_*` are `minus_1` encoded where required by hardware, whereas AGU loop counts and `sb_repeat` follow exact `0..N-1` / `N` semantics;
  2. `rate_limiter` must be non-zero (`0x40004` / `0x10002`); zero stalls issue;
  3. Dual-MME execution maps `cpu_index 0` to `DCORE0+DCORE1` and `cpu_index 1` to `DCORE2+DCORE3`, with `MME_CTRL_LO_CMD = 0x3FF` (`agu_in=0x1F | eu=1 | ap=1 | agu_cout=0x3 | copy_and_inc=1`) issued via `mme_wd_ctxt_t::mme_commit_reg`.
- **Hard Rule**: Emit the entire 182-DWORD block (`0xB008..0xB2DC`) atomically in a single `PACKET_WREG_BULK` (`91 QWORDs`, `swtc=1, mb=1`) and trigger execution exclusively via `ECB_CMD_WD_FENCE_AND_EXE`.
- **Verification**: [src/mme_desc.cpp](../src/mme_desc.cpp), verified bit-exact on BF16 AB/ABT (FP32 & BF16 out) and native IEEE FP8_143 (735.9 TFLOPS) in `test_03_mme_sram_fused`.

---

## 5. Completion Group SOB Ring Depth & `force_order_inc_value`

- **Symptom**: Burst-submitting more operations than a completion group's `sos_num` without syncing wraps the hardware SOB ring and hangs; omitting `force_order_inc_value` in `ALLOC_BARRIER_V2` when `cg.force_order == true` causes barrier target mismatch.
- **Root Cause**: SCAL `default.json` provisions `pdma_tx_completion_queue0` with `sos_num = 4` (only 4 in-flight barriers) and `compute_completion_queue0` with `sos_num = 128`. Additionally, when `force_order` is enabled on a completion group, the completion SOB requires `target_value = barrier_target_all + force_order_inc_value`.
- **Hard Rule**: Query `scal_completion_group_get_infoV3` at stream creation to obtain `force_order_inc_value` and `sos_num`, always add `cg_force_order_inc()` to `ALLOC_BARRIER_V2.target_value`, and never leave more than `sos_num - 1` barriers un-synced in flight on a stream.
- **Verification**: [src/stream.cpp](../src/stream.cpp), [src/graph.cpp](../src/graph.cpp), verified by `test_01_device_pdma` (500 PDMA barriers in bursts of 2) and `test_03_mme_sram_fused` (320 compute graph launches crossing >2.5× the 128 CG ring).

---

## 6. `host_shared` (`ARC_REGION9_PCIE`) Direct Execution & PDMA Chained D2D RAW Ordering

- **Verified Silicon Capability (`host_shared` Zero-PDMA Path for MME & TPC)**:
  - SCAL's `host_shared` pool (`128 MiB`, `core_base = 0x90000000`, `dev_addr = 0xfff0f800_90000000..`) is directly readable by **MME and TPC** Engine ARCs (ECB + dynamic WD contexts) and QMANs (static register blobs) over PCIe with zero PDMA upload and zero host sync (note: **EDMA** is hardware-blocked from PCIe access — see Pitfall #10).
  - **Architecture Split**: MME/TPC Eager mode and per-launch hot-patch snapshots share a 16 MiB `host_shared` ring buffer per `Stream` with automatic ticket-overlap backpressure; EDMA Eager mode and hot-patched graphs containing EDMA use a 4 MiB `hbm_shared` ring (`0x10016001_52xxxxxx`) backed by a pre-pinned host staging buffer; pure-static `GraphExec` keeps descriptors in HBM (`base[0]`) for minimum HW latency.
- **PDMA Chained `H2D -> D2D -> D2D` RAW Hazard**:
  - **Symptom**: Submitting back-to-back `PDMA_BATCH_TRANSFER` commands (`copy_h2d(A)` followed immediately by `copy_d2d(B, A)`) on `pdma_tx0` without draining reads stale zeros from `A`, because `PDMA_BATCH_TRANSFER` does not insert an intra-engine memory barrier across consecutive transfers.
  - **Hard Rule**: `Stream::copy_d2d()` drains any prior uncompleted transfer on the same `DmaH2D` stream before issuing the D2D transfer, preserving strict CUDA-like FIFO semantics while leaving consecutive independent `copy_h2d()` uploads fully pipelined.
  - **Verification**: [src/stream.cpp](../src/stream.cpp), verified by `test_01_device_pdma` and `test_04_eager_capture_patch`.

---

## 7. `ECB_CMD_STATIC_DESC_V2` Shares `CQ_PTR_HI` Across `base[0]` and `base[1]`

- **Symptom**: Launching a graph whose `ECB_CMD_STATIC_DESC_V2` uses `addr_index = 1` pointing to `host_shared` (`0xfff0f800_9004xxxx`) when `base[0]` was either uninitialized (`0x0`) or pointed to HBM (`0x10016001_5axxxxxx`) faults immediately in LowerQM with `PMMU page fault on va 0x00000000_9004xxxx` or `undefined OPCODE 0x0` at `ptr 0x10016001_9004xxxx`.
- **Root Cause**: Gaudi2 Engine ARC firmware's Static CP-DMA path reuses `recipe_base[0]`'s upper 32 bits (`CQ_PTR_HI`) when fetching static descriptors from `addr_index = 1`, assuming all static/patching descriptor buffers reside within the same upper 32-bit address space (as in Synapse where both execution and patching blobs live in HBM).
- **Hard Rule**:
  1. Pure-static graphs place all ops on `base[0]` in HBM (`addr_index = 0`).
  2. All-patched graphs (zero immutable ops) emit all patched ops directly on `base[0]` (`addr_index = 0`) pointing at the `Stream`'s `host_shared` ring snapshot so `base[0]` always programs both `CQ_PTR_HI` and `CQ_PTR_LO`.
  3. Mixed graphs (both immutable and patched ops) place write-once immutable ops (`base[0]`) in `host_shared` alongside the `Stream`'s per-launch ring snapshot (`base[1]`), guaranteeing identical upper 32 bits (`0xfff0f800`) while copying only patched ops on every `launch()`. `Stream::dispatch()` enforces `(base[0] >> 32) == (base[1] >> 32)` fail-fast.
- **Verification**: [src/graph.cpp](../src/graph.cpp), [src/stream.cpp](../src/stream.cpp), verified by `test_04_eager_capture_patch` (Test B all-patched + Test C 256-activation mixed `375,360 B` `base[0]` / `1,472 B` `base[1]`).

---

## 8. MME EU Accumulator Ring (`roll_accum` Half-Banks) & `MmeSyncObject` (`0xB148`) Exact Layout

- **Symptom**: On-chip K-chunked MME accumulation (`K > SB`, `accum_en = 1`, `store_en0 = 0` on non-final K-chunks) either times out (`SCAL_TIMED_OUT`) or writes corrupted/shifted tiles on `steps < 4`.
- **Root Cause**:
  1. **`MmeSyncObject` (`0xB148`, descriptor offset `+0x140`) bit 7 is `reserved0`**: bits `[5:0]` are `signal_mask0`, bit `6` is `signal_en0`, **bit `7` is `reserved0`**, bits `[13:8]` are `signal_mask1`, bit `14` is `signal_en1`, bit `15` is `master_wait_for_slv`, bit `16` is `slave_send_less2m`, bit `17` is `slave_signal_en`. Omitting bit 7 shifts bits `8..17` down by 1 (`0x0001FFFF` instead of `0x0001BF7F`), corrupting master-wait-for-slave signaling on non-storing K-chunks.
  2. **EU Accumulator Ring has 4 full banks (`double_accums = 1`), but `roll_accum` counts in half-banks**: Under standard GEMM (`header.double_accums = 1`), the 8 hardware half-banks pair into **4** full-size FP32 accumulator banks (`max_steps <= 4`). Hardware `header.roll_accum` advances in **half-banks**, so non-final K-chunks MUST set `roll_accum = (2 * (4 - steps)) & 0x7` (`6, 4, 2, 0` for `steps = 1, 2, 3, 4`), and the final storing chunk sets `roll_accum = 0`.
  3. **Non-storing K-chunks must keep `brains.agu_out0/1` enabled (`0xC0`)**: Disabling `agu_out` on `store_en0 = 0` suppresses COUT0 completion signaling and deadlocks the sync object.
- **Hard Rule**: Enforce `static_assert` and unit checks on `sync_object.ctrl == 0x0001BF7Fu`, cap K-chunked SB reuse to `kEuAccumBanks = 4`, compute `roll_accum = (2u * (4u - steps)) & 0x7u` on non-final chunks, and keep `brains.agu_out0/1` enabled on every K-chunk.
- **Verification**: [src/hw/mme_regs.hpp](../src/hw/mme_regs.hpp), [src/mme_desc.cpp](../src/mme_desc.cpp), verified by `test_00_host_unit` and `test_05_stage2_mme_edma` (Sections `[1]`–`[5]`).

---

## 9. MME `1w4h` (`hx2 = 1`) Two-Half A-Layout & Hardware AXI RMW Dtype Support

- **Symptom**: `1w4h` (`512×128`) GEMMs produce wrong bottom-256 rows if A is configured like `2w2h`/`4w1h`; setting `accumulate = true` on `FP8_143` outputs corrupts data.
- **Root Cause**:
  1. In `1w4h`, each Master MME processes 512 rows by splitting A into two 256-row halves (`header.hx2 = 1`, `agu_reads_a = 0x1E`, `agu_reads_b = 0x01`, `eus = {0x00001105, 0x00001106}`). The 4 local A-SB ports stream 64 rows each (256 rows total per half), and the hardware advances `256 * K` between half 0 and half 1.
  2. Gaudi2's AXI RMW reduction unit (`axi_user_data`, `make_reduction_cmd`) natively supports `FP32`, `BF16`, `FP16`, and `FP8_152`, but **does not support `FP8_143`** (`E4M3`). Additionally, on K-chunked GEMMs, `axi_user_data` must ONLY be set on the final storing K-chunk (`store_en0 = 1`).
- **Hard Rule**: Model all 3 geometries via a single `GeometrySpec` table (`4w1h`, `2w2h`, `1w4h`), fail-fast on `accumulate = true` with `DType::FP8_143`, and apply `axi_user_data` + `relu` strictly on final storing chunks.
- **Verification**: [src/mme_desc.cpp](../src/mme_desc.cpp), verified by `test_00_host_unit` and `test_05_stage2_mme_edma` (Sections `[1]`, `[3]`).

---

## 10. Gaudi2 Compute EDMA Is Hardware-Blocked From Accessing PCIe (`host_shared`)

- **Symptom**: Any `GraphExec` or Eager op containing a compute 5×EDMA transfer whose static QMAN descriptor blob (or ECB/WD buffer) resides in `host_shared` (`0xfff0f800_90000000`) immediately fails on silicon with `hlthunk_wait_for_interrupt_by_handle failed rc=-5 status=4096 errno=5 (EIO)` (triggering a driver card soft-reset) or times out (`SCAL_TIMED_OUT`), even though identical descriptors for MME and TPC succeed in `host_shared`.
- **Root Cause**: On Gaudi2 silicon (also confirmed in `hl-thunk`: `"EDMA is blocked from accessing the PCIe in Gaudi2"`), compute EDMA QMANs are hardware-blocked from issuing PCIe/Host reads. Every EDMA static QMAN descriptor, dynamic WD context, and ECB list must reside in on-chip HBM (`global_hbm` or `hbm_shared`, `0x10016001_...`).
- **Hard Rule**:
  1. Emit independent per-engine-group `SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2` commands for `{MME, TPC}` vs `{EDMA}` (each Engine ARC maintains its own `recipe_base_addr[]` and `CQ_PTR_HI`).
  2. Pure-static EDMA graphs — **including mixed graphs with static EDMA + hot-patched MME/TPC** — keep EDMA descriptors in `global_hbm` while MME/TPC hot-patched descriptors stay on `Stream`'s zero-PDMA 16 MiB `host_shared` ring (`set+launch` drops from `141.6 µs` to `3.5 µs` and end-to-end from `147.5 µs` to `12.2 µs` on Mod 2).
  3. Eager EDMA ops and graphs with **patched EDMA ops** route EDMA patched descriptors through `Stream`'s 4 MiB `hbm_shared` ring (`0x10016001_52xxxxxx`) via a lazily allocated pre-pinned staging buffer + `sys_tx` PDMA upload; mixed immutable+patched EDMA places EDMA `base[0]` in `hbm_shared` so EDMA `base[0]` and `base[1]` share the exact same upper 32 bits (`0x10016001`).
- **Verification**: [src/graph.cpp](../src/graph.cpp), [src/stream.cpp](../src/stream.cpp), verified by `test_05_stage2_mme_edma` (Sections `[6]`, `[7]`, `[8a]`/`[8b]` dual `UpdateBase3Cmd` + host/HBM ring wrap).

---

## 11. Compute 5×EDMA `dma_core_ctx` / `edma_wd_ctxt_t` Contract & PDMA 64-Bit Memset

- **Symptom**: Compute 5×EDMA transfers hang (`SCAL_TIMED_OUT`) if `wr_comp_addr_hi` (`0xB8BC`) is zeroed or `commit.add_offset_0` is omitted; `Stream::memset_u32()` leaves every odd 32-bit lane zero if `src_addr` only carries a 32-bit value.
- **Root Cause**:
  1. Compute EDMA ARC firmware (`libeng_edma_cmpt_bfm.so`) dynamically patches `src/dst_offset_lo/hi`, `tsize`, `wr_comp_addr_lo` (`0xB8C0`), `FENCE`, and `commit` (`0xB8EC`), but **never** writes `wr_comp_addr_hi` (`0xB8BC`) or `wr_comp_wdata` (`0xB8C4`). The static QMAN blob must initialize `wr_comp_addr_hi = 0x1000007Fu` (Gaudi2 CFG/LBW upper 32 bits) and `wr_comp_wdata = 0x80000001u` (`SOB ADD +1`).
  2. `edma_wd_ctxt_t` requires `commit.wr_comp_en = 1`, `commit.add_offset_0 = 1`, `commit.lin = 1` (for `EDMA_OP_MEMCPY_LINEAR`) or `0` (for `EDMA_OP_MEMCPY_TENSOR`), `sig_inc_value = 1`, `grid_size[1..4] = 1` / `box_size[1..4] = 1` for linear, and byte-denominated `box_offset[0..4]` for both linear and 2D tensor copies.
  3. Gaudi2 PDMA `memset` (`SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER` with `memset = 1`) replicates the full 64-bit `src_addr` across 8-byte beats.
- **Hard Rule**: Program `ctx.wr_comp_addr_hi = 0x1000007Fu`, `ctx.wr_comp_wdata = 0x80000001u`, and `commit.add_offset_0 = 1` for every compute EDMA op; replicate 32-bit `value` into `(uint64_t(value) << 32) | value` in `Stream::memset_u32()`.
- **Verification**: [src/graph.cpp](../src/graph.cpp), [src/stream.cpp](../src/stream.cpp), verified bit-exact by `test_05_stage2_mme_edma` (128 B..16 MiB linear, 2D strided extract/scatter + hot patching, and 32 MiB 881–949 GB/s sweep) and `test_01_device_pdma` (asymmetric `0x12345678`/`0x9ABCDEF0` lane checks).

---

## 12. Unaligned MME A/B Scratchpad Reuse Doubles Cacheline Occupancy Across All Reuse Paths (Deadlock Above 2,768 CLs)

- **Symptom**: GEMMs with MME Scratchpad Buffer reuse (`ReuseA` or `ReuseB`, both `trans_b = false` and `trans_b = true`) succeed at `K = 2560` (BF16) / `K = 5120` (FP8) when row/batch strides and base address are 128 B cacheline-aligned, but **deadlock on silicon** (`SCAL_TIMED_OUT`) whenever the reused operand's row stride, batch stride, or base address is not 128 B-aligned — e.g. `!trans_b` `ReuseB` (`N = 254, K = 1408` BF16; `N = 252, K = 5120` FP8) AND `ReuseA` / `trans_b` (`M = 256, N = 1152, K = 1424 / 2448 / 4304` BF16 where `K % 64 = 16`, encountered in vision transformer MLPs).
- **Root Cause**: Each Gaudi2 MME Scratchpad Buffer holds **2,768** 128 B cachelines (`0xAD0`). Whenever a reused operand's row stride (`lda * in_bytes` / `ldb * in_bytes`), batch stride, or base address is not 128 B-aligned, **every** 128 B AGU fetch (not merely one boundary per row) straddles **two** cachelines, doubling SB occupancy across the entire tile (`2×` multiplier). Silicon sweep on `2w2h` (`64` rows/stream, `K % 64 = 16` BF16) confirmed the exact 2,768-CL hardware boundary: `K = 1296` (`64 × 21 × 2 = 2,688 <= 2,768`) passes, while `K = 1424` (`64 × 23 × 2 = 2,944 > 2,768`) deadlocks — refuting the earlier assumption that `ReuseA` / `trans_b` only needed `+1 CL/row`.
- **Hard Rule**: Apply a unified 128 B alignment predicate (`is_a_cl_aligned` / `is_b_cl_aligned`: row stride, batch stride, and fixed non-patched base VA all 128 B-aligned) across `a_sb_cachelines()`, `b_sb_cachelines()`, and `choose_k_chunk()` for **all** reuse modes (`ReuseA`, `ReuseB trans_b`, and `ReuseB !trans_b`). Charge `1×` CLs only when proven 128 B-aligned; otherwise charge `2×` CLs so unaligned or hot-patched GEMMs K-chunk cleanly inside `2,560 <= 2,768` CLs with zero penalty to aligned workloads.
- **Verification**: [src/mme_desc.cpp](../src/mme_desc.cpp), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp) (`6f` + `6f-2`), `test_05_stage2_mme_edma` (Section `[2]`), and Gaudi2 silicon verification at `M=256, N=1152, K={1424, 2448, 4304}` (`max_abs <= 9.8e-4` BF16) + 27-layer vision transformer (`S={16, 256, 576}`).

---

## 13. SCAL Stream CCB Rebind Never Resets Hardware ARC `CI`/`PI` (`PI == CI` Silent Hang)

- **Symptom**: Destroying a `Stream` (e.g., `pdma_tx0`) after submitting a command of size `N` bytes, then re-creating a `Stream` on the same physical queue and submitting another command of size `N` bytes, silently hangs until `SCAL_TIMED_OUT` (`rc=-2`).
- **Root Cause**: `scal_stream_get_info()` always returns `current_pi = 0` and `scal_stream_set_commands_buffer()` does **not** reset the Scheduler ARC's hardware `CI` pointer back to 0. If the new `Stream` resets software `pi = 0` and writes a command of size `N` bytes, `scal_stream_submit(st, N, ...)` writes `PI = N == hardware CI`, which the Scheduler ARC interprets as an empty ring and ignores completely.
- **Hard Rule**: Bind each physical SCAL queue's 128 KiB `ccb_buf` **once** for the lifetime of `Device::Impl` (`PhysicalQueueState`) and persist its monotonic `pi`, `expected_target`, and `completed_target` across `Stream` create/destroy cycles. Never free or rebind a physical stream's CCB until `Device::~Device()`.
- **Verification**: [src/internal.hpp](../src/internal.hpp), [src/stream.cpp](../src/stream.cpp), [src/device.cpp](../src/device.cpp), verified by `test_01_device_pdma` (5× consecutive `DmaH2D(0)` destroy/re-acquire cycles with asymmetric `memset_u32`).

---

## 14. Gaudi2 TPC ARC `WD_FENCE_AND_EXE` Dispatches At Most 24 Index-Space Boxes (1 Box/Core)

- **Symptom**: A TPC kernel launched with `prod_d(ceil(grid[d] / box[d])) > 24` (e.g., `rows = 128, box = 3` → 43 boxes) completes with exit status 0, produces exact numerical output on the first 24 boxes (`rows 0..71`), and **silently skips all boxes `>= 24`** (`rows 72..127` untouched).
- **Root Cause**: Gaudi2 TPC ARC work-distribution firmware (`tpc_wd_ctxt_t::ist`) uses static 1-box-per-core assignment (`box_id = (tpc_id - shuffle_index) mod 24`) across the 24 compute TPC cores rather than looping over excess boxes.
- **Hard Rule**: Always enforce `grid[d] > 0`, `box[d] > 0`, and `prod_{d=0..4}(ceil(grid[d] / box[d])) <= 24` at TPC op validation time (`validate_tpc_launch_grid` in `Graph::add_tpc` and `pack_single_tpc`), rejecting oversized grids before submission instead of silently dropping work.
- **Verification**: [src/graph.cpp](../src/graph.cpp), [src/ops/ops.cpp](../src/ops/ops.cpp), verified across all 24×TPC Codegen, AOT, and SRAM Attention kernels in `test_06_stage2_5a_ops_transformer`.

---

## 15. Bare-Metal `libscal.so` Leaves TPC SFU `LUT_FUNC*_BASE_ADDR` Unmapped (`0x0`) & `.tpc_metadata` Offset 4 vs 12

- **Symptom**: Launching any TPC ELF that executes Gaudi2 SFU lookup instructions (`lookup_1c` / `lookup_2c`, emitted by `v_rsqrt_f32`, `v_f32_reduce_add`, `v_f32_reduce_max`, `v_i32_reduce_min`, etc.) triggers an immediate MMU page fault and card reset (`scal_completion_group_wait failed (rc=-1)`). Separately, reading `.tpc_metadata` offset 12 reads `scalarNum` (SRF count) instead of `specialFunctionUsed` (offset 4), wrongly setting `kernel_config.small_vlm = 1` (16 KiB VLM cap) on 0-LUT 32 KiB VLM kernels.
- **Root Cause**:
  1. In Synapse, `libSynapse.so` uploads the SFU lookup tables into HBM and programs `TPC_CFG_LUT_FUNC{32,64,128,256}_BASE{,2}_ADDR_LO/HI`. Bare-metal `libscal.so` leaves those registers at `0x0`, so any hardware `lookup_*` instruction faults at HBM address `0`.
  2. In `TPCMetadataSection` v20 (`0x14`), byte offset `0..3` is `version`, byte offset `4` is `specialFunctionUsed`, bytes `8..11` are `march = 4` (Gaudi2), and byte offset `12` is `scalarNum`.
- **Hard Rule**: Keep all bare-metal GaudiRT TPC kernels 100% SFU-LUT-free (`specialFunctionUsed == 0`) using pure-VPU math (`kernels/common/tpc_math_safe.h` and `v_*_reduce_nolut_*`), which also unlocks the full 64 KiB VLM (`small_vlm = 0`) and eliminates SFU LUT discontinuities. Fail fast in `TpcKernel::load_bytes()` if `.tpc_metadata` byte 4 (`specialFunctionUsed`) is non-zero.
- **Verification**: [src/tpc_elf.cpp](../src/tpc_elf.cpp), [src/tpc_elf_parse.hpp](../src/tpc_elf_parse.hpp), [kernels/common/norm_math.h](../kernels/common/norm_math.h), [kernels/norm/rms_norm_bf16.c](../kernels/norm/rms_norm_bf16.c), [kernels/sampling/argmax_parts.h](../kernels/sampling/argmax_parts.h); all 19 AOT kernels audited `specialFunctionUsed == 0` and verified on Mod 2 in `test_06_stage2_5a_ops_transformer`.

---

## 16. Shared TPC Virtual SOB Counter Forging Across 24 Cores

- **Symptom**: In a multi-op `GraphExec` where TPC op `k` is waited on by another engine (e.g. MME reading SRAM written by `TPC_k`, or `MME` WAR-waiting on `TPC_k`) and a subsequent disjoint `TPC_{k+1}` has no wait on `TPC_k`, fast TPC cores finish `TPC_k` and immediately execute `TPC_{k+1}` before slower TPC cores finish `TPC_k`. Reproducing with an asymmetric slow Core 1 on `TPC_1` + fast disjoint `TPC_2` + MME reading `TPC_1`'s output reads `0.0` instead of `1.0`; on real 48 MiB SRAM FlashAttention (`3b`, 300×300 softcap), cold I-cache skew across cores caused non-deterministic output drift (`max_abs = 2.62e-3` vs `4.27e-3` vs `5.82e-3`).
- **Root Cause**: Unlike MME (`2` dedicated per-engine SOBs monitored as a pair) and EDMA (`5` dedicated per-engine SOBs monitored as a 5-tuple), all 24 TPC cores increment **one single shared Virtual SOB** (`+9` from TPC 0 + `23 × +1` from TPC 1..23 = `+32` per op; see `tpc_virt_sob_id_t` in `gaudi2_arc_eng_packets.h`). If any fast core completes `TPC_{k+1}` before all 24 cores complete `TPC_k`, its extra `+9` or `+1` increment pushes the shared SOB to `>= 32 * k` prematurely, forging completion of `TPC_k`.
- **Hard Rule**: In `Graph::compile()`, run `HazardEngine::finalize_graph()` before packing ECB/WD descriptors: (1) for every TPC op `k` (`1 <= k < N_tpc`) waited on by ANY op (MME, EDMA, or TPC), ensure `TPC_{k+1}` waits on `TPC_k` (`wait.tpc = max(wait.tpc, k)`) whenever `TPC_{k+1}` does not already transitively wait on `TPC_k`; (2) recompute exact `start_closure` / `end_closure` across all ops strictly from explicit wait edges (never treating adjacent independent TPC submission order as full-core completion order; preserving multi-step MME/EDMA `start_seq` wait vs `end_seq` completion); (3) filter cross-domain alias pairs strictly by `earlier.end_seq` completion before `later` start.
- **Verification**: [src/hazard_engine.hpp](../src/hazard_engine.hpp), [src/graph.cpp](../src/graph.cpp), verified by pure-host `test_00_host_unit` (`7d` covering allowed post-barrier reuse, rejected unordered reuse, and multi-step MME ops), `test_03_mme_sram_fused` (14 exact VSOBs), and Mod 2 silicon `test_06_stage2_5a_ops_transformer` (`1j` slow-Core-1 regression + 3/3 independent cold-process identical full-buffer BF16 SHA-256 across `3a..3f-nc`, `3b = e2c3258e39d33db4...`).

---

## 17. Gaudi2 IEEE-143 (`FP8_143`, Bias 7) NaN Encoding, Double-Rounding & TPC VPU Subnormal DAZ/FTZ

- **Symptom**: (1) Converting FP32 via `FP32 -> BF16 -> FP8_143` causes double-rounding errors at E4M3 midpoints (`1.064453125f` > `1.0625f` rounds to `1.0f` / `0x38` instead of `1.125f` / `0x39`), and Gaudi2's default **IEEE-143 (bias 7)** encodes qNaN as `0x7F` (not FNUZ `0x80`). (2) Mod 2 VPU silicon probe confirms Gaudi2 TPC FP32 `add` / `mul` flush subnormal inputs (`2^-127`, `2^-128`, `2^-149`) to zero (DAZ/FTZ), whereas `sel_grt_f32` does not — naive float scaling or `xabs`-based reciprocal breaks on `2^-127` (whose true reciprocal `2^127` is finite!) and on `2^127` (whose reciprocal `2^-127` is subnormal).
- **Root Cause**: (1) Gaudi2 IEEE-143 bias 7 uses `exp = 14, mant = 7` (`0x77` = `240.0`) as max finite and `exp = 15` (`0x78` Inf, `0x7F` canonical qNaN) for non-finites. (2) VPU FP arithmetic flushes subnormals, while integer bit operations and `v_convert_i32_to_f32_b` preserve exact 23-bit subnormal mantissas.
- **Hard Rule**: Share single-rounding `tpc_round_f32_to_e4m3()` across AOT & Codegen; in `tpc_rcp_f32_safe()`, classify `±0 / subnormal / normal / ±Inf / NaN` by raw bit patterns, normalize subnormals via exact `v_convert_i32_to_f32_b` + exponent splitting onto `[1.0, 2.0)`, and assemble normal/subnormal outputs in integer registers (keeping `tpc_rcp_nonneg_f32` exclusively for `x <= 0 -> 0` normalization paths; documenting Codegen `div(a, b) = a * rcp(b)` as approximate division subject to VPU DAZ/FTZ on subnormal operands).
- **Verification**: [kernels/common/tpc_math_safe.h](../kernels/common/tpc_math_safe.h), [src/ops/codegen.cpp](../src/ops/codegen.cpp), verified byte-exact on Mod 2 in `test_06_stage2_5a_ops_transformer` (`1f` 16/16 FP8 codes; `1g` `±0->±Inf`, `2^-127<->2^127` bit-exact, `2^-128->+Inf`, `1.5*2^-128` finite, `0/0=NaN`).

---

## 18. Gaudi2 TPC VLIW Inner-Loop Branch Hazards, 256B Cacheline Dispatch & 0-LUT VPU Softmax Ceiling

- **Symptom**: (1) Codegen pointwise kernels (`swiglu`, `epilogue`) emitted `if (c >= cols) continue;` inside the inner column loop and only processed 2 `float64` vectors per iteration, resulting in 42% pure `NOP` packets (`swiglu` `S=1024` took `154.9 µs` for 24 MB). (2) `sram_online_softmax_bf16` ran at `228.2 µs/tile` (`31.04 ms` out of `34.56 ms` on 8K FlashAttention) due to 16/24 core dispatch on `heads=16`, inner-loop `use_softcap`/`row_lo`/`use_vlm` branches breaking VLIW pipelining, and single-row horizontal reductions. (3) Fusing `dequant + SwiGLU + FP8 row quant` into a 2-pass `RowReduceBuilder` kernel was **2.07× slower** (`413.9 µs` vs `200.3 µs` at `S=1024`) because `silu` and 32-bit `gu_f32` reads were executed twice.
- **Root Cause**: (1) `tpc-clang` cannot software-pipeline loops containing internal `jmpr` branches, and 2 independent `float64` vectors cannot hide Gaudi2's 4–6 cycle VPU FMA/MUL latency. (2) Gaudi2 TPC L1D cachelines are 256 B (`64 × FP32`), so flattening `(cur_q, cur_q_heads)` across 24 cores must align per-core chunks to 64-row blocks to avoid cross-core cacheline false sharing on FP32 `tile_max`/`tile_sum`/`run_max`/`run_sum`. (3) Under the bare-metal 0-LUT constraint (Pitfall #15), 24-core pure-VPU `exp2` (~18 VPU ops/elem) has a hard physical ceiling around `~4.5–6 ms` for 8K `D=128` (`570M` score elements), making 8K FlashAttention TPC VPU-bound (`~7 ms` softmax vs `2.53 ms` folded MME `QK^T + PV`).
- **Hard Rule**:
  1. Always clamp loop bounds outside TPC inner loops and use `#pragma loop_unroll(2)` (or 4-vector `TPC_EXP2_NEG_F32_QUAD` interleaving with 2+2 Pass 2 to stay within 32 VRF regs and **0 VLM spills**); isolate cold high-VRF features like `tanh` softcap into compile-time AOT variants (`-DSOFTMAX_SOFTCAP`).
  2. Never split FP32 row-stat tensors across TPC cores finer than 64-row (256 B) blocks; dispatch `div_ceil(total_rows, 64)` via `enable_two_boxes`.
  3. Never fuse expensive nonlinear activations (`silu`, `gelu`) into 2-pass `RowReduce` recomputation loops — use 1-pass `Pointwise` fusion (`dequant_swiglu`) feeding the VLM-cached AOT `fp8_row_quant`.
- **Verification**: [kernels/common/tpc_math_safe.h](../kernels/common/tpc_math_safe.h), [kernels/attention/sram_online_softmax_bf16.c](../kernels/attention/sram_online_softmax_bf16.c), [kernels/attention/sram_online_merge_f32.c](../kernels/attention/sram_online_merge_f32.c), [src/ops/codegen.cpp](../src/ops/codegen.cpp), [src/ops/ops.cpp](../src/ops/ops.cpp); Mod 2 Release ABBA (`f3cafb5` vs tuned): 8K FlashAttn `34.57 → 10.48 ms` (`3.30×`, `softmax full` `228.2 → 50.6 µs`, `97%` of VLIW cycle ceiling), BF16 Layer `241.5 → 168.9 µs` (`1.43×`), FP8 MLP `S=256` `145.0 → 102.5 µs` (`1.41×`, `0/1048576` bit diffs), `S=1024` `462.8 → 324.4 µs` (`1.43×`).

---

## 19. Gaudi2 TPC `shuffle` Index Geometry, `set_lut_256` `specialFunctionUsed=1`, & `mul.bf16` Subnormal DAZ (`E8M0 u==0`)

- **Symptom**:
  1. Legacy MXFP4 kernels using `set_lut_256` + `v_bf16_lookup_2c(..., SW_LUT_PTR)` emit `.tpc_metadata` `specialFunctionUsed = 1` (violating bare-metal Pitfall #15, halving VLM to 16 KiB, and requiring an extra HBM LUT tensor).
  2. Pure-VRF `v_u8_shuffle_b` returns `0` for indices `0..15` unless bit 7 (`0x80`, hardware lane-enable) is set; when writing unpacked even bytes `[0,2,...,62]`, indices `0xA0..0xBF` (`32..63`) drop bit 5 on odd source indices (`0xA1 -> byte 1` instead of `byte 33`). `v_bf16_shuffle_b` shuffles within each 32-byte Group (**16** BF16 lanes, reading only `bits[3:0]`; bit 4 `0x10` wraps back to lanes `0..15`).
  3. On Mod 2 silicon, `v_bf16_mul_b(6.0, 0x0040)` (`2^-127`, OCP E8M0 `u == 0`) flushes the subnormal BF16 input `0x0040` to **`0.0` (BF16 DAZ)** at runtime — even though a literal-constant probe is silently constant-folded by LLVM to `0x0140` (`1.5 * 2^-125`)!
- **Root Cause**: (1) `set_lut_256` uses the TPC SFU lookup path (`specialFunctionUsed = 1`). (2) `shuffle.u8` uses bit 7 as valid-lane mask, `shuffle.bf16` has 16-lane Group granularity, and hardware `LD_TNSR UNPCK_8_TO_16` already unpacks 128 bytes linearly into even bytes on the Load unit at 0 VPU cycles. (3) Gaudi2 VPU `mul.bf16` flushes subnormal inputs `< 2^-126` to zero just like FP32 DAZ (Pitfall #17).
- **Hard Rule**:
  1. Decode 4-bit OCP E2M1 nibbles strictly in VRF via `v_u8_shuffle_b(lut_fp8_32, (nib & 15) | u0_or, 0, 0)` with indices strictly in `0x80..0x9F` (`0..31`, bit 5 == 0): lanes `0..15` hold exact IEEE-143 FP8 `E2M1[0..15]`, lanes `16..31` hold exact IEEE-143 FP8 `0.5 * E2M1[0..15]`.
  2. For linear BF16 SRAM dequantization (`moe_dequant_mxfp4_to_bf16.c`), load 128-byte halves with `v_u8_ld_tnsr_b(..., SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1)` + `v_u8_shuffle_b(lut_fp8_32, ...)` + `v_convert_f8_to_bf16_b(...)` (`0` VPU unpack ops, `0` spills).
  3. For `E8M0 u == 0` (`2^-127`), never emit BF16 subnormal `0x0040`: in BF16 paths, select lanes `16..31` (`0.5 * E2M1`, `u0_or = 0x90`) and multiply by normal `0x0080` (`2^-126`, exact for all `|E2M1| >= 2.0`, zero extra inner-loop ops); in FP32 VPU paths (`tpc_mxfp4_scale_f32`), compute `(acc * 0.5f) * 2^-126` (exact for all 16 E2M1 codes). Always test DAZ behavior on non-constant runtime inputs.
- **Verification**: [kernels/moe/tpc_moe_mxfp4.h](../kernels/moe/tpc_moe_mxfp4.h), [kernels/moe/moe_dequant_mxfp4_to_bf16.c](../kernels/moe/moe_dequant_mxfp4_to_bf16.c), [tests/test_07_stage2_5b_moe.cpp](../tests/test_07_stage2_5b_moe.cpp); 43/43 AOT ELFs audited `ver=20, specialFunctionUsed=0`, 0 inner-loop VRF spills, 61/61 Mod 2 silicon gates PASS.

---

## 20. Gaudi2 TPC Blocking Scalar `s_bf16_ld_g` (`ld_g %S`) vs Non-Blocking Vector Broadcast `v_bf16_ld_g` (`ld_g %V`) & SRAM Dequant Fabric Ceiling

- **Symptom**:
  1. Initial MXFP4 `VpuStreaming` kernels using scalar `s_bf16_ld_g(gen_addr(...))` / `s_f32_ld_g(...)` (plus scalar FP32→BF16 conversion in `down_acc`) stalled at `1.14 TFLOPS` (`up_mx4 cnt4`) / `1.07 TFLOPS` (`dn_mx4 cnt4`) on Mod 2 silicon (`18.98 ms` at `T=256`, `781.9 µs` at `T=8`), even though raw `mac.bf16 acc_fp32` issues at 1/cycle (`2×` `mac.f32` throughput).
  2. In `HybridMme`, MXFP4 effective HBM weight bandwidth reads `209–349 GB/s` even when the hardware is saturated, because dequantizing `306 MiB` of 4-bit weights into `1,152 MiB` of BF16 in 48 MiB SRAM generates **`7.5×` byte amplification** on the on-chip SRAM fabric (`3.76 B` SRAM write by 24×TPC + `3.76 B` SRAM read by 2×MME per 1 B of HBM MXFP4). Standalone Mod 2 measurements confirm `deq_mx4` writes SRAM at `1,393 GB/s` (`370 GB/s` HBM), `MME w13 (M=64)` reads SRAM at `1,427 GB/s` (`91.3 TFLOPS` raw), and overlapped `deq_mx4 || MME` sustains `~2.5+ TB/s` aggregate SRAM traffic (`650.9 µs` for 128E `w13`, beating `721.7 µs` BF16-from-HBM).
- **Root Cause**:
  1. Gaudi2 TPC scalar global loads (`ld_g %S`, emitted by `s_*_ld_g`) stall the scalar/VPU scoreboard behind the scalar load unit and cannot overlap HBM/SRAM latency with vector MACs, whereas vector broadcast global loads (`ld_g %V`, emitted by `v_bf16_ld_g(gen_addr(...))`) are **non-blocking**, broadcast a single BF16 element across all 128 VRF lanes on the Load unit, and software-pipeline cleanly across 1-step-ahead iterations.
  2. Reading `x_bf16` directly from HBM via `v_bf16_ld_g` hits HBM latency on every K step; staging `x_bf16` into 48 MiB SRAM (overlapped with Router GEMM) and storing `inter_act` as `BF16` eliminates both HBM activation misses and scalar FP32→BF16 stalls in `down_acc` (and halves `inter_act` SRAM from `12 → 6 MiB` at `T=512`).
  3. In 4-token inner loops (`cnt4`), prefetching both even and odd `v_bf16_ld_g` activations simultaneously consumes 16 VRFs and triggers `st_l_v=1, ld_l_v=4` VLM spills; staggering even/odd loads halves live activation VRFs to 8 (`st_l_v=0, ld_l_v=0`).
  4. Per-stage `w13` / `w2` dequant Ping-Pong incurred 16 cold-start/drain bubbles per layer across 8 chunks; carrying `w_slot` continuously across `w13 -> w2 -> next chunk w13` eliminates 15/16 bubbles at zero extra SRAM.
- **Hard Rule**:
  1. Never use scalar `s_bf16_ld_g` / `s_f32_ld_g` inside TPC GEMM/GEMV K-loops when broadcasting an activation scalar into VRF; stage activations in 48 MiB SRAM and use software-pipelined non-blocking `v_bf16_ld_g` (`ld_g %V`) with staggered even/odd prefetch for `cnt >= 4` (`0` inner-loop `st_l_v`/`ld_l_v` spills).
  2. Store quantized VPU `inter_act` in the consumer's native input dtype (`BF16` for MXFP4 `mac.bf16`) to halve SRAM and avoid per-K scalar conversion stalls.
  3. In 2-slot SRAM dequant `HybridMme`, keep a single continuous cross-stage Ping-Pong stream (`w13 -> w2 -> next chunk w13`) across all chunks.
- **Verification**: [kernels/moe/tpc_moe_mxfp4.h](../kernels/moe/tpc_moe_mxfp4.h), [kernels/moe/moe_stream_up_act.c](../kernels/moe/moe_stream_up_act.c), [src/ops/ops.cpp](../src/ops/ops.cpp), [src/ops/moe_plan.cpp](../src/ops/moe_plan.cpp); Mod 2 silicon: standalone `up_mx4 cnt4` jumped `1.14 → 5.36 TFLOPS` (`4.7×`), `0` inner-loop VRF spills across all MXFP4 kernels (`43/43` AOT `ver=20, specialFunctionUsed=0`), end-to-end Qwen3-30B-A3B MXFP4 `T=1/8/16` (`65.1 / 342.0 / 591.4 µs`) beats both BF16 and Block-FP8, `T=256/512` VPU (`5.78 / 14.26 ms`) is `3.29×` faster (beating BF16 & FP8 VPU), `T=512` Zipfian skew (`2,931.8 µs`) beats BF16 (`3,014.0 µs`) and FP8 (`3,300.1 µs`), and cross-stage Ping-Pong cuts `~100–110 µs` on both Block-FP8 (`1,698.2 µs`, ABBA `-657.2 µs`) and MXFP4 (`1,558.8 µs`, `40.84 MiB` SRAM, ABBA `-659.4 µs`, `0` bit diffs).

---

## 21. MME Dual-Core Imbalance on Odd `total_n_tiles` Batched GEMMs (`batch >= 2`)

- **Symptom**: On Qwen3-MoE Gate+Up GEMMs (`M <= 128`, `N = 1536 = 3 × 512` under `G_4w1h`, `total_n_tiles = 3`), splitting N-tiles across the two MME cores (`n0 = (rem+1)/2 = 2`, `n1 = rem/2 = 1`) leaves MME1 idle for **50%** of every batched expert wave (`2 × batch` tiles on MME0 vs `1 × batch` on MME1) and reads matrix `A` twice across the two cores.
- **Root Cause**: `build_gemm_activations()` split `N` inside each `A-SB` reuse chunk independently of `batch`, so any odd `total_n_tiles` (`1, 3, 5, ...`) suffered up to `2:1` dual-core work skew even when `batch` was even (`2, 4, 8, 16`).
- **Hard Rule**: When `A-SB` reuse encounters an odd `total_n_tiles` with `b_chunk >= 2` (and `2 * stride_{a,b,c}` fits in `uint32_t`), split the even prefix (`even_b = b_chunk & ~1u`) **across MME0/MME1 by even/odd batch index** (`base0 = base`, `base1 = base + stride`, `batch_stride = 2 * stride`, each core running all `total_n_tiles` for its half of the batch with single `A` read), falling back to N-tile split only for any trailing single odd batch (`b_chunk & 1u`).
- **Verification**: [src/mme_desc.cpp](../src/mme_desc.cpp), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp), [tests/test_05_stage2_mme_edma.cpp](../tests/test_05_stage2_mme_edma.cpp); Mod 2 silicon (`128E w13` SRAM weights): BF16 `1.31–1.37×` faster (`505.5 → 387.2 µs` at `M=64`, `593.1 → 433.6 µs` at `M=128`), `FP8_143` `1.30–1.34×` faster (`252.7 → 195.1 µs` at `M=64`, `291.2 → 217.8 µs` / **`473.3 TFLOPS`** at `M=128`), benefiting BF16, Block-FP8, and MXFP4 uniformly.

---

## 22. TPC `LD_TNSR UNPCK_4_TO_8` 256B Nibble Circuit, Vector `shl.i32`, `shuffle.u8` Dead-`income`, `form_fp_num.f8_143`, & 24-Core Cyclic `s_*_st_g` False Sharing

- **Symptom**:
  1. **`LD_TNSR UNPCK_4_TO_8` (`SW_UNPACK | SW_UNPCK_4_TO_8`)**: On non-periodic weights with `dim0 > 128` (e.g. `{N/2, K, E}` with `N/2 >= 256`), unpacked bytes had bits `[7:4]` corrupted by `in[128..255]`, causing `shuffle.u8(lut, raw | 0x80)` to read wrong table entries (`l2_rel ~ 0.90`). (A 16-byte periodic probe hid this because `in[128..255] == in[0..127]`.)
  2. **Vector `shl.i32 %V_dst, %V_src1, %V_src2`**: Writing `uint64 << uint64` in TPC-C lowered to variable-shift `shl.i32` which reads **byte-packed** shift counts rather than 32-bit lane values, silently shifting lanes `4..15` by `0`.
  3. **`v_u8_shuffle_b(lut, idx, 0, lut)` `income` register tie**: Passing read-only `lut` as the 4th (`income`) operand forced `tpc-clang` to emit a `mov %V*, lut` before every `shuffle.u8` (8 wasted VPU ops per 4× unroll).
  4. **`form_fp_num.f8_143` (`v_f8_form_fp_num_b`)**: Overwrites the mantissa source's exponent field instead of adding exponents and turns `0x00` (`+0.0`) into non-zero (`0x38 = 1.0`), making it unusable for E2M1 scaling.
  5. **24-Core cyclic `s_f32_st_g` false sharing**: Writing `{1, rows}` FP32 row scales with cyclic `r = wid; r += 24` and scalar `s_f32_st_g` hammered the same 256B SRAM cacheline across all 24 cores, slowing `8× gather_fp8` (16 MiB SRAM→SRAM copy) to `207.6 µs` (`77 GB/s`).
  6. **Dynamic-bound inner loops & non-pipelined HBM loads**: `for (; k + 4 <= k_end; k += 4)` in `moe_dequant_fp8_to_fp8.c` prevented hardware `loop` emission (emitting `jmpr` with serial HBM `ld_tnsr` stalls) and cost `+215 µs` on Qwen3-30B-A3B `BlockFP8_128`.
- **Root Cause**:
  1. Gaudi2's `LD_TNSR UNPCK_4_TO_8` fetches a **256B** bus line `in[0..255]`, unpacking `in[0..127]` into `out[0..255]` **bits `[3:0]`** and `in[128..255]` into `out[0..255]` **bits `[7:4]`** (hardware OOB zero-padding bytes `>= dim0`).
  2. `shuffle.u8` overwrites its `income` operand in place; passing a dead `idx` register (`v_u8_shuffle_b(lut, idx, 0, idx)`) eliminates all `mov` copies.
  3. Gaudi2 SRAM/L1D lines are 256B (`64 × FP32`); contiguous row ranges `[beg[0]..end[0])` via `make_row_launch()` (`enable_two_boxes`) + `v_f32_st_tnsr` eliminate cross-core write-line ping-pong.
- **Hard Rule**:
  1. Store canonical MXFP4 weights as `{N/2, K, E_local}` (`w_scale {N, K/32, E_local}`). For `N > 256 && N % 256 == 0`, bind the bit-identical **4D tensor view `{128, N/256, K, E_local}`** (`dim0 = 128`) so hardware OOB zero-padding clears `in[128..255]` at **0 VPU cycles** (`out = 0x00..0x0F`, indexed via `raw | 0x80` into bytes `0..15` of a 5-op constant-word VRF `lut64`); use 3D `{N/2, K, E}` + `(r & 0x0F) | 0x80` for `N <= 256` or non-256 tails.
  2. Never use variable-vector `uint64 << uint64` shifts in TPC-C; use constant immediate shifts or `v_u32_sel_eq_u32_b` constant-word tables.
  3. Always pass a dead register as the 4th (`income`) argument to `v_u8_shuffle_b(lut, idx, 0, idx)`.
  4. Never write per-row scalar metadata across 24 TPC cores with cyclic `r += 24` + `s_f32_st_g`; dispatch contiguous row slices via `enable_two_boxes` and vector `v_f32_st_tnsr`.
  5. Use constant-trip-count 2-phase Ping-Pong `A/B` software pipelining (`for (int j = 0; j < C; ++j)`) for HBM-reading TPC inner loops (`moe_dequant_fp8_to_fp8`, `tpc_moe_mxfp4.h`) so `tpc-clang` emits zero-spill hardware loops hiding 100% of HBM load latency.
  6. Keep MXFP4 and `BlockFP8_128` HybridMme strictly **zero-BF16** on native `FP8_143` MME (`K % 16 == 0` enforced in `MoePlan`) with linear FP32 `col_scale` (see Pitfall #23 for overflow/DAZ-free scaling & subnormal preservation) and 24-core Virtual-Tile skew splitting.
- **Verification**: [kernels/moe/tpc_moe_mxfp4.h](../kernels/moe/tpc_moe_mxfp4.h), [kernels/moe/moe_dequant_mxfp4_to_fp8.c](../kernels/moe/moe_dequant_mxfp4_to_fp8.c), [kernels/moe/moe_dequant_fp8_to_fp8.c](../kernels/moe/moe_dequant_fp8_to_fp8.c), [kernels/moe/moe_mme_gather_fp8.c](../kernels/moe/moe_mme_gather_fp8.c), [kernels/moe/moe_mme_act_f32_to_fp8.c](../kernels/moe/moe_mme_act_f32_to_fp8.c), [kernels/moe/moe_mme_scatter_acc.c](../kernels/moe/moe_mme_scatter_acc.c), [src/ops/moe_plan.cpp](../src/ops/moe_plan.cpp), [src/ops/ops.cpp](../src/ops/ops.cpp); Mod 2 silicon (`55/55` AOT `ver=20, specialFunctionUsed=0`, `0` inner-loop spills, `68/68` `test_07` & `13/13` CTest PASS): `8× gather_fp8` dropped `207.6 → 43.7 µs` (`4.75×`); `BlockFP8_128` Ping-Pong cut `-215 µs` (`T=256 993.1 µs`, `T=512 1,237.2 µs / 31.46T`, `T=512` skew `2,126.0 µs`); `MXFP4` hit `T=1 62.9–65.8 µs`, `T=16 463.2–465.9 µs`, `T=32 710.4 µs`, `T=256 998.5 µs`, `T=512 1,243.2 µs / 31.31T` (`39.32 MiB` SRAM), `T=512` skew `1,869.7 µs` (`1.53×` faster than BF16 `2,863.3 µs`), with all 16 E2M1 codes at `E8M0 u == 0` matching identically (`max_abs=2.232e-3, l2_rel=2.760e-2`) across VPU `T=1/2/4` and `HybridMme`.

---

## 23. Same-Kernel `st_tnsr` → `ld_g` Ordering Hazard, FP8/MXFP4 Numerical Domain Hardening, & MME `FP8_143` 23-Bit EU Accumulator

- **Symptom**:
  1. **Same-kernel `st_tnsr` → `ld_g` stale read**: Writing a vector reduction flag via `v_u8_st_tnsr` (or `v_i32_st_tnsr`), issuing `cache_flush()` + `cache_invalidate()`, and reading it back in the same TPC kernel with `s_u8_ld_g(..., SW_L0CS)` returns **stale pre-kernel memory (`0`)** on both SRAM and HBM.
  2. **MXFP4 IEEE-143 subnormal flushing**: Clamping shifted E2M1 exponents at `e_out >= 1` zeroed valid IEEE-143 subnormals (`0x01..0x07`, e.g., `smax=127, w=6.0, s=113 → 0x06`, `s=111 → 0x02`) even though Gaudi2 MME hardware multiplies FP8_143 subnormals accurately (`0x06 → 0.01171875`, `0x02 → 0.00390625`), producing 100% error whenever large-scale groups have zero activation.
  3. **Block-FP8 `2*smax` overflow & `rcp(2^127)` DAZ**: Storing `2 * smax` as FP32 overflowed to `+Inf` when `w2_scale = 2^127` even when the final FP32 output (`~1.94e36`) was finite. Additionally, when `smax = 2^127`, `tpc_rcp_f32_safe(2^127) = 2^-127` is an FP32 subnormal that VPU `s * inv` flushed to `0` (DAZ) on other K-blocks (`s = 2^126`), and naive `d * (w * col_scale)` could overflow/underflow at extreme `|w|`.
  4. **MoE activation double-rounding**: Quantizing activations via `FP32 → BF16 → FP8_143` caused double-rounding (e.g., `row_max = 0.75`, `BF16 0x3b5a` rounded to `0x38` instead of exact single-rounding IEEE-143 RHNE `0x39`).
- **Root Cause**:
  1. Gaudi2 TPC `st_tnsr` writes enqueue asynchronously in the Tensor Store FIFO and become visible to scalar `ld_g` only across a kernel `halt` / SOB boundary; `cache_flush` flushes only L0 data cache, not the Tensor Store pipeline.
  2. Gaudi2 MME `FP8_143` silicon probes on Mod 2 verified **full 23-bit IEEE FP32 internal EU accumulation + 16-wide K-chunk pre-reduction**: single-term `2^14 + 2^(14-gap)` is **100.0% exact for `gap = 10..23 bits`** (`16384.001953125` at `gap = 23`, exact RHNE tie-to-even `0` at `gap = 24`), and 1024-term `2^14 + 1024 * 2^(14-gap)` retains **100.0% through `gap = 24 bits`** and **`98.4%` (`63/64`) even at `gap = 25..26 bits`** (vs Hopper WGMMA dropping 100% at `gap = 14`), so Gaudi2 FP8 MME requires zero periodic TPC K-promotion on long K (`2048..16384`).
- **Hard Rule**:
  1. **Cross-kernel SOB flag classification**: Never bounce VRF reductions through `st_tnsr` → `s_*_ld_g` inside the same kernel. Use a lightweight SOB-ordered pre-scanner (`moe_mxfp4_scan_scales.c`, dispatched by contiguous experts with 256B vector stores to `{align_up(n_nb, 64), E}` INT32, overlapped with MME Router GEMM for `~0 µs` exposed cost) to classify each 256-col tile into `0` (`max_depth <= 5 && !nan` → 4-op Ping-Pong fast path) vs `1` (`max_depth >= 6 || any_nan` → 12-op exact IEEE-143 normal + RHNE subnormal via `lut64` words 4..7 `idx 0x90..0x9F` + canonical `0x7F` NaN). Standalone callers passing `use_tile_flags == 0` default safely to the exact 12-op path.
  2. **Overflow/DAZ-free linear `col_scale`**: Never pre-multiply `col_scale` by `2.0f`. MXFP4 uses `col_exp = max(smax - 5, 1)` so `col_scale = 2^(col_exp - 127) >= 2^-126` is strictly normal FP32 even at `E8M0 u == 0`. Block-FP8 stores raw `smax` and pre-scales by `pre = (smax > 1.0f) ? 0.25f : 1.0f` before `tpc_rcp_f32_safe(smax * pre)` so `inv` is strictly normal FP32 across `[2^-126, FLT_MAX]`. Downstream `moe_mme_act_f32_to_fp8` / `moe_mme_scatter_acc` use scalar-hoisted fast `(d * w) * cs` for `|w| in [1e-25, 1e25]` with an exact `0*Inf`-free `tpc_split_scale_{mul,mac}_f32` fallback outside that range.
  3. **Single-source single-rounding FP8 quantization**: Route all FP8_143 row/block quantizers (`fp8_row_quant_bf16`, `moe_quant_bf16_to_fp8_ovf`, `moe_router_gemv_t1_bf16`, `moe_mme_act_f32_to_fp8`, `tpc_mxfp4_quant_store_fp8_256`) through `tpc_fp8_row_scale_240` + `tpc_pack_{f32x4,bf16x2}_to_f8_256` (`TPC_EXACT_DIV_ROUND_E4M3_QUAD`) in `tpc_math_safe.h`.
  4. **Explicit `HybridMme` vs `VpuStreaming` contract**: Document in `include/gaudirt/ops/moe_plan.hpp` that `VpuStreaming` preserves the full 254-octave per-32-K OCP E8M0 range, whereas single-column `FP8_143` `HybridMme` preserves exact normal + RHNE subnormal precision across `s >= smax - 17` per column (groups with `s < smax - 17` underflow cleanly to `0x00`).
- **Verification**: [kernels/common/tpc_math_safe.h](../kernels/common/tpc_math_safe.h), [kernels/moe/tpc_moe_mxfp4.h](../kernels/moe/tpc_moe_mxfp4.h), [kernels/moe/moe_mxfp4_scan_scales.c](../kernels/moe/moe_mxfp4_scan_scales.c), [kernels/moe/moe_dequant_mxfp4_to_fp8.c](../kernels/moe/moe_dequant_mxfp4_to_fp8.c), [kernels/moe/moe_dequant_fp8_to_fp8.c](../kernels/moe/moe_dequant_fp8_to_fp8.c), [kernels/moe/moe_mme_act_f32_to_fp8.c](../kernels/moe/moe_mme_act_f32_to_fp8.c), [kernels/moe/moe_mme_scatter_acc.c](../kernels/moe/moe_mme_scatter_acc.c), [kernels/moe/moe_quant_bf16_to_fp8_ovf.c](../kernels/moe/moe_quant_bf16_to_fp8_ovf.c), [kernels/moe/moe_router_gemv_t1_bf16.c](../kernels/moe/moe_router_gemv_t1_bf16.c), [kernels/quant/fp8_row_quant_bf16.c](../kernels/quant/fp8_row_quant_bf16.c), [tests/test_07_stage2_5b_moe.cpp](../tests/test_07_stage2_5b_moe.cpp); Mod 2 silicon (`56/56` AOT `ver=20, specialFunctionUsed=0`, `79/79` `test_07` & `13/13` CTest PASS): `4a-2c` bit-exact 3D/4D subnormals (`0x06/0x03/0x02/0x01/0x00 + neg`), 52-tile fast/slow scan+dequant coherence (`0x86/0x7F` from zeroed buffer), `x_large == 0` end-to-end subnormal `moe_routed_experts`; `4a-4a/4b` `BlockFP8 w2_scale=2^127+2^126` & `act_scale=4.27` finite PASS; `4a-5a/5b/5c` exact single-rounding `0x3b5a → 0x39`; MXFP4 `HybridMme` jumped to `T=32 631.7 µs` (unifying all 3 formats on `avg >= 2` crossover), `T=64 685.0 µs`, `T=128 742.8 µs`, `T=256 867.5 µs / 22.44T` (beating BF16 `905.0 µs`), `T=512 1,147.7 µs / 33.92T` (`1.78 ms` skew, `1.61×` faster than BF16 `2.86 ms`).

---

## 24. `tpc-clang` Nested-Diamond Predicate Miscompilation & Same-Tensor `ld_tnsr`/`st_tnsr` VLIW Reordering

- **Symptom**:
  1. In `causal_conv1d_update.c` / `causal_conv1d_prefill.c` with repeated inline `if (ch_cnt == 128) { v_bf16_st_tnsr(...); } else { v_bf16_st_tnsr_partial(...); }` helpers inside outer `if (has_bias)` / `if (width == 4)` branches, TPC cores 3..7 silently dropped `st_tnsr` writes (leaving pre-filled `NaN` in `out` and unmodified `conv_state`) while cores 0..2 succeeded on the identical kernel binary.
  2. On true in-place `ReadWrite` tensors (`conv_state`), `tpc-clang` reordered `st_tnsr 0x4, row0, h1` **above** `ld_tnsr %V2, 0x4, row0` in the same basic block, corrupting `h0` with `h1`.
  3. Empty GCC inline assembly `__asm__ __volatile__("" ::: "memory")` crashes `tpc-clang` 2.7.33 with `SIGSEGV` (`exit 139`) in `AsmPrinter::GetBlockAddressSymbol`.
- **Root Cause**:
  1. `tpc-clang`'s if-conversion pass emitted `st_tnsr 0x5, %I14, %V12, %SP8` reading an **uninitialized `%SP8` predicate register** along the `has_bias && ch_cnt == 128` CFG edge, so execution depended on stale `%SP8` left by previous kernels on each TPC core.
  2. `tpc-clang` runs with `-mllvm -dontAnalysis=1` and assumes `ld_tnsr` and `st_tnsr` intrinsics do not alias even when targeting the same tensor ID (`0x4`).
- **Hard Rule**:
  1. Never nest repeated `if (ch_cnt == 128)` full-vs-partial helper diamonds inside complex TPC control flow; split once at the outer tile level (`if (ch_cnt == 128) { /* unconditional full vector */ } else { /* unconditional partial */ }`).
  2. For true in-place `TensorDesc::read_write` TPC kernels, strictly separate **Read-All** → **Compute / Write-Other-Output** → **Write-All-InPlace** across distinct basic blocks or `#pragma clang loop unroll(disable)` loops (never interleave `ld_tnsr` and `st_tnsr` to the same tensor in one basic block, and never use inline `asm`).
- **Verification**: [kernels/conv1d/causal_conv1d_common.h](../kernels/conv1d/causal_conv1d_common.h), [kernels/conv1d/causal_conv1d_prefill.c](../kernels/conv1d/causal_conv1d_prefill.c), [kernels/conv1d/causal_conv1d_update.c](../kernels/conv1d/causal_conv1d_update.c), [tests/test_08_stage2_5b_linear_ssm.cpp](../tests/test_08_stage2_5b_linear_ssm.cpp); Mod 2 silicon (`60/60` AOT `ver=20, specialFunctionUsed=0`, `0` warnings, `test_08` 22/22 checks PASS with `0` bit diffs on all states, NaN canaries, and `prefill(12)` vs `prefill(2)+prefill(8,init=1)+2x update(1)` continuity).

---

## 25. Scalar `s_f32_ld_g` HBM Stall vs Vector `v_f32_ld_tnsr_partial_b`, `mov_group` Immediate Switch, & `SHUFFLE.F32` Group-0 Source

- **Symptom**:
  1. In `delta_wy_prep.c` (`T=512, H_k=16, H_v=32`), reading 128 floats/chunk (`log_decay` + `beta`, `128 KiB` total across all 24 cores) via 4-way unrolled scalar `s_f32_ld_g` took **`780.7 µs`** (`57%` of the entire WY prefill), whereas replacing only those loads with `v_f32_ld_tnsr_partial_b(..., 0, 0)` + VRF broadcast dropped the exact same kernel to **`64.3 µs` (`12.14×` faster, within `1.6 µs` of constant gates at `62.7 µs`)**.
  2. Passing a runtime `int` variable to `v_*_mov_group_b(..., switch_imm, ...)` crashes `tpc-clang` 2.7.33 in SelectionDAG (`Cannot select: intrinsic %llvm.tpc.mov.group`, exit 70).
  3. On Gaudi2 TPC (`march=4`), `v_f32_shuffle_b(src, idx, ...)` with `idx = 128 + k` (`k in 0..7`) reads from **Group 0** (`lanes 0..7`) of each dual-group for **both** Group 0 and Group 1 lanes; permuting Group 1 independently (e.g., an in-VRF `8×8` block transpose across all 8 groups of a `float64`) requires swapping Group 1 into Group 0 via `v_f32_mov_group_b(sw_swap)` and merging back into Group 1.
- **Root Cause**:
  1. Gaudi2 TPC scalar `ld_g %S` paths have far shallower outstanding HBM miss queues than the vector Tensor Load DMA pipeline (`ld_tnsr`) and serialize tightly against `st_l` spills.
  2. `mov_group` encodes group/dual-group enable bits directly in the VLIW instruction immediate.
  3. `SHUFFLE.F32` sources a single 32-byte group (8 FP32 lanes) per dual-group.
- **Hard Rule**:
  1. Never loop `s_f32_ld_g` over strided HBM metadata (such as per-token `log_decay`/`beta` scalars) in hot TPC kernels; load through `v_f32_ld_tnsr_partial_b(..., 0, 0)` and broadcast in VRF via `mov_dual_group_all` + `shuffle(sh0)`.
  2. Always pass compile-time constant switch masks to `v_*_mov_group_b`.
  3. When shuffling both Group 0 and Group 1 of a `float64` independently, wrap with `wy_shuf_g8` (`shuffle(x)` for G0, `shuffle(mov_group_swap(x))` merged to G1).
- **Verification**: [kernels/linear_attn/delta_wy_prep.c](../kernels/linear_attn/delta_wy_prep.c), [kernels/linear_attn/delta_wy_solve64.c](../kernels/linear_attn/delta_wy_solve64.c), [kernels/linear_attn/delta_wy_mme_post.c](../kernels/linear_attn/delta_wy_mme_post.c), [tests/test_08_stage2_5b_linear_ssm.cpp](../tests/test_08_stage2_5b_linear_ssm.cpp); Mod 2 silicon (`72/72` AOT `ver=20, specialFunctionUsed=0, march=4`, `14/14` CTest PASS): `delta_wy_prep` `780.7 → 64.3 µs (12.14×)`, end-to-end Scalar WY prefill on-device steady-state `T=512 649.1 µs` / `T=2048 2,476.6 µs` / `T=4096 4,918.6 µs` (`0.83 Mtok/s`, `41.25 MiB` SRAM; `21.48 → 4.92 ms`, `4.37×` operator-level steady-state speedup at `T=4096` vs initial VRF-scan WY prototype; `T=16,384` verified by pure-host planning & single-graph op-budget unit tests).

---

## 26. Gaudi2 Direct VLIW ISA Hazards: `st_l_v` Early VRF Read, `ld_l_v` 5-Cycle Latency, Hardware `loop` End Guards, & Cross-Slot WAR

- **Symptom**:
  1. **Hardware `loop` hang (`scal_completion_group_wait rc=-2`)**: Emitting a conditional `jmpr` jumping directly to a hardware `loop` end label (`.L_LOOP_x`), placing nested `loop` ends closer than 4 bundles apart, compressing the last 5 bundles of a hardware `loop`, or issuing `add.i32 IRF` → `mov_irf_dim` at 2 cycles / `cmp` → `loop` at 1 cycle hangs the Gaudi2 TPC core.
  2. **Silent stale VLM spills on `mul.f32`/`mac.f32`**: Scheduling `st_l_v` 1 cycle after `mul.f32` or `mac.f32` (which works for `st_tnsr`!) silently stores the **previous** value of the VRF into VLM on real Gaudi2 silicon (reproduced on `SwiGLU-OAI` `idx=193`, `RMSNormGated 8448`, and `delta_rule_prepare_gates [g]`), whereas 4-cycle ALU ops (`add/sub/min/max/sel/conv/mov`) → `st_l_v` succeed at 1 cycle.
  3. **Partial-write dual-group clobber**: In `v_f32_pair_pack_to_fp8`, `mov_dg_all(..., weg={2,1,0,0})` preserves lanes `0..31` in `dst`; omitting the SSA `prev` dependency allocates an uninitialized VRF and zeroes lanes `0..31`.
- **Root Cause** (independently verified bit-for-bit against `tpc-clang -O2 -march=gaudi2` & Mod 2 silicon):
  1. **Exact Gaudi2 VRF → `st_l_v` vs `st_tnsr` pipeline depth**: `st_tnsr` reads VRF 1 cycle after any VPU or LD op via its deeper store pipeline, whereas `st_l_v` (VLM store) reads VRF **2 cycles earlier**: 4-cycle VPU (`add/sub/min/max/sel/conv/mov`) → `st_l_v` = **1 cycle**, 5-cycle VPU (`pack/unpack/shuffle/mov_g`) → `st_l_v` = **2 cycles**, and 6-cycle VPU (`mul.f32/mac.f32/mov_dg`) → `st_l_v` = **3 cycles** (`ld_tnsr`/`ld_l_v` → `st_l_v` = **1 cycle**). Meanwhile `ld_l_v` → VPU is **5 cycles** (vs `ld_tnsr` → VPU = **4 cycles**).
  2. **Exact Gaudi2 SPU/IRF/control-flow latencies & WAR**: `add.i32 IRF` → `mov_irf_dim` = **3 cycles**; `cmp` → `jmpr` = **2 cycles**; `cmp` → `loop` = **3 cycles**; `cmp` → predicated ALU/LD/ST = **1 cycle**; cross-slot same-cycle LOAD-write / VPU-read WAR is disallowed (`min_write_cycle >= last_read + 1`).
  3. **Hardware `loop` & 128-bit pair compression rules**: Each hardware `loop` body requires `>= 6` bundles, `>= 4` uncompressed bundles between nested loop ends, `>= 6` uncompressed bundles after any internal jump target before loop end, and the last `5` bundles uncompressed; 128-bit compressed pairs (`2 × 16 B`) must fit inside one 32-byte fetch line (never straddling a 32B boundary, jump target, or loop instruction) and encode inline small constants (`0..7` → `0x70..0x77`, shift `0..14` → `0x70..0x7e`, `15` → `0x6f`) without occupying the shared 32-bit `IMM32` field.
- **Hard Rule**:
  1. Enforce separate `ready_st` (`st_tnsr`) and `ready_vlm_st` (`st_l_v`: `1/2/3` cycles for `4/5/6`-cycle VPU) plus 5-cycle `ld_l_v` VPU readiness in both `VliwProgram` (`src/ops/vliw/vliw_program.{hpp,cpp}`) and `VliwBlock` (`src/ops/vliw/vliw_dag.cpp`).
  2. Never jump directly to a hardware `loop` end label; predicate Tile-1 commits (`SP1 = c + 128 < bound`) inside a single `2×`-unrolled `step=256` loop (eliminating both the branch hazard and duplicate `1×` remainder loops).
  3. Enforce all hardware `loop` end guards and 32B-aligned 128-bit pair compression automatically inside `VliwProgram::loop_end()` and `VliwProgram::finalize()`.
- **Verification**: [src/ops/vliw/gaudi2_isa.hpp](../src/ops/vliw/gaudi2_isa.hpp), [src/ops/vliw/vliw_program.cpp](../src/ops/vliw/vliw_program.cpp), [src/ops/vliw/vliw_dag.cpp](../src/ops/vliw/vliw_dag.cpp), [src/ops/vliw/gaudi2_vliw_math.cpp](../src/ops/vliw/gaudi2_vliw_math.cpp), [src/ops/vliw/codegen_vliw_backend.cpp](../src/ops/vliw/codegen_vliw_backend.cpp), [tests/test_00_ops_host_unit.cpp](../tests/test_00_ops_host_unit.cpp); `0/161` uncompressed + `0/196` 128-bit compressed bit mismatches vs `tpc-clang -cc1as`, pure-host Release + Debug+UBSan `4/4` PASS, Mod 2 silicon `GaudiRT` `14/14` CTest PASS (`144.28s`, 0 warnings), `FlashInferGaudi` `2/2` CTest + `24/24` pytest PASS (`11.90s`, incl. real Layer 0 `0` Eager/Graph bit diffs), and Mod 2 ABBA `1.36×–2.90×` faster runtime + `71×–143×` faster cold JIT than `tpc-clang -O2`.

---

## 27. Gaudi2 `hbl_ib` Dense `hbl_to_ib_port_map` (`ib_port != hw_port + 1`) & `hbldv_ucontext_attr::ports_mask`

- **Symptom**: On scale-up-only Gaudi2 machines where external scale-out ports `{8, 22, 23}` are disabled (`hw_ports_mask = 0x3FFEFF`, 21 active IB ports exposed in `/sys/class/infiniband/hbl_X/ports/1..21`), assuming `ib_port = hw_port + 1` opens the **wrong physical NIC ports** (`hw_ports {11, 12, 13}` instead of `{10, 11, 12}`): CPU doorbell writes to `uf->regs_cpu_addr` send traffic on `hw_port 11` (and stray packets to unrelated peers on `hw_port 13`), while ARC `LBW_WRITE` doorbells computed for `hw_port 10` (`0xFD680000`) ring an unopened port and time out silently.
- **Root Cause**:
  1. In `drivers/infiniband/hw/hbl/hbl_main.c`, the kernel builds `hdev->hbl_to_ib_port_map[hw]` **densely** (`1..num_of_ports`) over only the enabled bits of `hdev->ports_mask`. When port 8 is disabled, `hw_port 0..7 -> ib_port 1..8`, `hw_port 8 -> 0`, and **`hw_port 9..21 -> ib_port 9..21`** (`ib_port == hw_port`, NOT `hw_port + 1`!).
  2. `hbldv_ucontext_attr::ports_mask` is a **1-based IB port bitmask** (`BIT_ULL(ib_port)`), converted by `to_hbl_port_mask()`. Passing `ports_mask = 0ULL` in DV mode (`hbldv_open_device` sets `use_dvs = 1`) skips eager port init (ports remain lazy until `hbldv_set_port_ex`) and populates the authoritative 0-based `dattr.hw_ports_mask` and `dattr.num_ports` returned by `hbldv_query_device()`.
  3. **Hardware safety**: Writing to unallocated NIC UMR doorbell slots (e.g. `UMR0_15` / `+0xF000`) causes a NIC RAZWI bus error and device reset; always derive the doorbell LBU address exclusively from the `usr_fifo_num` and `regs_offset` returned by `hbldv_create_usr_fifo()` paired with the **true 0-based `hw_port`** (`nic_db_lbu(hw_port, uf->usr_fifo_num, uf->regs_offset)`, guarding `uf_num == 0`).
- **Hard Rule**: Always open `hbldv_open_device()` with `uattr.ports_mask = 0ULL`, query `hbldv_query_device(ctx, &dattr)`, build `hw_to_ib_port[24]` dynamically via `build_hw_to_ib_port_map(dattr.hw_ports_mask, ...)` verifying `mapped == dattr.num_ports`, pass `ib_port` to all `hbldv`/`ibv` calls, and pass the true 0-based `hw_port` to `nic_db_lbu()`.
- **Verification**: [src/comm/comm_protocol.hpp](../src/comm/comm_protocol.hpp), [src/comm/hbl_transport.cpp](../src/comm/hbl_transport.cpp), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp) (`3b` testing both `0xFFFFFF` 24-port and `0x3FFEFF` 21-port masks), and Mod 2 <-> Mod 3 silicon `test_09_stage3_comm_2card` (5/5 PASS, `0` kernel NIC/QP errors, `33.31 GB/s` 32 MiB AllReduce across all 3 direct 100GbE links).

---

## 28. `scaleout_send10` ARC CCB (`NOP = 4`, 256B Submit Alignment) & SM3 60-Bit Long Monitor `SW-67146` WA

- **Symptom**: Submitting unpadded CCB commands to `scaleout_send10` or using `SCHED_COMPUTE_ARC_CMD_NOP` (`0xF`) stalls the scale-out scheduler ARC; arming a 60-bit Long Monitor on SM dcore 3 with a single payload (`wr_num_m1 = 0`) drops or races cross-stream wakeups under load.
- **Root Cause**:
  1. On Gaudi2 `scaleout_send` scheduler ARCs, `SCHED_SCALEOUT_SEND_ARC_CMD_NOP` is **`4`** (whereas Compute/PDMA `SCHED_COMPUTE_ARC_CMD_NOP` is `15`), and `scal_stream_submit` requires padding `PI` to `max(cmd_align, sub_align) = 256 B` using the stream's own NOP opcode.
  2. Gaudi2 SM 60-bit Long Monitors (`long_sob = 1`, 4-aligned monitors `m..m+3`, 8-aligned Long SOs `so..so+3` in SM dcore 3) require the silicon **`SW-67146` workaround**: set `wr_num_m1 = 1` (2 payloads: payload 0 sends `MON_EXP_FENCE_UPDATE(fence_id)` to the consumer scheduler's `dccm_message_queue_address`; payload 1 writes `0` to DCORE0 SOB `8184`), arm upper monitors `m+3, m+2, m+1` **before** activating base `m+0`, and keep per-stream `hw_wait_fence_id` disjoint from any Comm phase fences (`100` vs `101..103`).
- **Hard Rule**: Track `nop_opcode` and `hw_wait_fence_id` per `Stream`, pad `StreamKind::Comm` submissions to `max(cmd_align, sub_align)` bytes, allocate Long SOs (8-aligned) and Long Monitors (4-aligned) from a device-private `SyncPool`, and always emit the 2-payload `SW-67146` WA + top-down arm sequence in `emit_wait_long_so()`.
- **Verification**: [src/hw/sync_pool.hpp](../src/hw/sync_pool.hpp), [src/hw/sync_pool.cpp](../src/hw/sync_pool.cpp), [src/stream.cpp](../src/stream.cpp), [src/comm/comm.cpp](../src/comm/comm.cpp), verified on Mod 2 / Mod 3 silicon by `test_09_stage3_comm_2card` (`1.6 µs` non-blocking `DmaH2D -> Compute0 -> Compute1 -> DmaD2H` hardware `Stream::wait(Event)`, `37.1 µs` 2-card decode TP layer, `600`-round async wraparound, and `1.60×` uninstrumented `Compute || Comm` overlap).

---

## 29. Multi-`Comm` Shared `scaleout_send` Scheduler ARC Fence Space, `Device`-Owned `HblTransport`, & Multi-Port NIC `HW BF16 ADD` Atomicity

- **Symptom**:
  1. Opening two overlapping `Comm` instances on the same Gaudi2 card (e.g. `world_4` + `tp_2`) with separate `hbldv_open_device()` contexts fails with `EBUSY` on `hbldv_set_port_ex` because a physical NIC port's WQ array can only be configured once per card.
  2. Assigning the same hardware fence IDs (e.g. `100..103`) to two `scaleout_send*` streams (`scaleout_send4`, `scaleout_send5`) causes cross-stream fence clobbering and hangs when both `Comm`s execute concurrently.
  3. Allocating `16` sync slots × `3` GP SOBs (`48` SOBs/Comm) exhausts SM dcore 1's real `256`-entry `network_gp_sos` pool (`5 × 48 = 240`, `6 × 48 = 288 > 256`) before reaching `8` concurrent `Comm`s.
  4. In canonical in-place `ReduceScatter` (`recv = send + rank * chunk_bytes`), calling `resolve_peer_va(recv_addr, chunk_bytes, p)` resolves `peer_send + rank * chunk_bytes` (the sender's shard offset!) instead of `peer_send + p * chunk_bytes` (the peer's own shard offset!).
- **Root Cause** (verified directly on 4-card & 7-card Gaudi2 silicon):
  1. **All 12 `scaleout_send0..11` SCAL streams share ONE `scaleout_send` scheduler ARC**: their `stream_info.scheduler_handle` and `dccm_message_queue_address` are identical, so their 7-bit hardware fence IDs `[0..127]` share one namespace (`[0..31]` SCAL internal, `[32..63]` Compute/PDMA, leaving `[64..127]` = **8 disjoint 8-fence blocks** `64 + idx * 8 + {0,1,2,3}` for up to 8 concurrent `Comm` streams `scaleout_send4..11`).
  2. **One `HblTransport` per `Device` cleanly multiplexes QPs per physical port**: hoisting a thread-safe `HblTransport` lazily into `Device::Impl` with `max_num_of_wqs = 16` per port allows multiple overlapping `Comm` instances (`world + tp + ep`) to create independent QPs (`qpns = 1, 2, 3, ...`) on the exact same physical NIC port sharing its `ibv_context`, `ibv_pd`, `cq`, and `usr_fifo`.
  3. **Real SM dcore 1 & 3 pool limits**: `NetworkDcore1` exposes `256` GP SOBs / `384` GP monitors (`8` sync slots × `3` GP SOBs = `24` SOBs/Comm → `8 × 24 = 192 <= 256`); `LongDcore3` exposes `320` SOBs (`40` 8-aligned Long SOs) / `128` monitors (`32` 4-aligned Long Monitors).
  4. **Multi-port concurrent NIC `HW BF16 ADD` is HBM-RMW atomic** (verified with 0 / 8,388,608 mismatches across 10 rounds under 3 simultaneous peers = 9×100GbE hammering the exact same 16 MiB HBM buffer, and across 7-card 18×100GbE full-mesh): this enables 1-phase direct full-mesh `ReduceScatter` and 2-phase fused `AllReduce` without ring hops or TPC staging. Because 3+ peers arrive in arbitrary network order, IEEE BF16 addition is non-associative across runs (causing up to O(1 ULP of operand scale) variance when values cancel near `0.0`), whereas within a single `AllReduce` Phase 2 broadcasts every finalized chunk bit-identically (`0` cross-rank bit diffs across all `W` ranks).
  5. **Canonical in-place `ReduceScatter` peer VA**: when `recv_addr == send_addr + rank * chunk_bytes`, peer `p`'s destination is `resolve_peer_va(send_addr, W * chunk_bytes, p) + p * chunk_bytes` (whereas disjoint out-of-place resolves `resolve_peer_va(recv_addr, chunk_bytes, p)`).
- **Hard Rule**:
  1. Own one thread-safe `HblTransport` lazily on `Device::Impl` (destroyed before `scal_destroy` / `hlthunk_close`), acquire `StreamKind::Comm` slots atomically via `QueueSlotTable::acquire_first_free(6, 13, "Comm")`, and bind each slot `idx in [0..7]` to disjoint fence block `64 + idx * 8 + {0,1,2,3}` and `kNumSyncSlots = 8` (`24` GP SOBs/Comm).
  2. Enforce compile-time composite graph budgets (`<= 16` compute segments, `<= 8` collectives) and drain prior Compute CG rounds at `Stream::launch()` entrance BEFORE step 0 so no rank can stall mid-composite-graph while a peer waits for an internal collective.
- **Verification**: [src/comm/hbl_transport.cpp](../src/comm/hbl_transport.cpp), [src/comm/comm.cpp](../src/comm/comm.cpp), [src/stream.cpp](../src/stream.cpp), [src/graph.cpp](../src/graph.cpp), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp), and [tests/test_10_stage3_comm_multicard.cpp](../tests/test_10_stage3_comm_multicard.cpp) verified on 2-card (`Mod 2..3`), 4-card (`Mod 2..5`: `world_4 + tp_2 + ep_2` concurrent overlap `0` bit diffs, `94.22 GB/s` 64 MiB AR = `83.8%`, `35.8 µs` TP decode), and 7-card (`Mod 1..7`: `177.22 GB/s` 64 MiB AR = `78.8%` of `225 GB/s`, `37.9 µs` TP decode, 3-collective 24× replay) with `0` kernel NIC/QP errors.

---

## 30. Gaudi2 Host PMMU 2 MiB Hugepage Pool (`0xfff0_8000_...`) vs 4 KiB Shmem Fallback (`0xfff0_0001_...`) & Compute EDMA PCIe Guard

- **Symptom**:
  1. Mapping a multi-tens-of-GiB host buffer with `hlthunk_host_memory_map()` into Gaudi2 PMMU can either complete in **`~1.2 s`** (`~40 GB/s`) and deliver **`10.9–13.8 GB/s`** random direct-TPC PCIe gather throughput, OR stall for **`111–343 s`** during mapping and lose **`> 2×`** random PCIe gather bandwidth (`6.02 GB/s`).
  2. Passing a Host PMMU device VA (`0xfff0_...`) to **Compute EDMA** (`Stream::edma_copy` / `edma_copy_2d` or hot-patched `GraphExec::set_addr()`) silently stalls or faults the EDMA QMAN (see Pitfall #10), whereas **TPC** (`v_u8_ld_tnsr_b`, `v_f8_ld_tnsr_b`, `v_bf16_ld_tnsr_b`, `gen_addr + s_i32_ld_g`) and **MME** read Host PMMU directly and PCIe-cache-coherently up to **`> 190 GiB`** (`2 × 95 GiB` mapped simultaneously on HL-225).
- **Root Cause** (verified directly on HL-225 `Mod 5`):
  1. **PMMU VA pool split (`0xfff0_...`)**: Gaudi2 places all Host PMMU mappings under upper 16 bits **`0xfff0`** (`(addr >> 48) == 0xfff0`):
     - **2 MiB hugepage PMMU pool**: `0xfff0_8000_0000_0000 .. 0xfff0_ffff_ffff_ffff` (`(dev_addr >> 47) == 0x1ffe1`, e.g. `0xfff0800000800000`; SCAL `host_shared` also lives here at `0xfff0f80090000000`).
     - **4 KiB PMMU pool**: `0xfff0_0000_0000_0000 .. 0xfff0_7fff_ffff_ffff` (`(dev_addr >> 47) == 0x1ffe0`, e.g. `0xfff0000100400000`).
  2. **Linux THP vs `shmem` `memfd` default**: On hosts with `/sys/kernel/mm/transparent_hugepage/enabled = [madvise]` and `shmem_enabled = never`, a `2 MiB`-aligned anonymous `mmap(..., MAP_PRIVATE | MAP_ANONYMOUS)` with `madvise(..., MADV_HUGEPAGE)` faults genuine 2 MiB pages so `habanalabs` promotes the entire region into the 2 MiB PMMU pool (`49.5 GiB` mapped in `1.17 s`). By contrast, a default `memfd_create(..., 0)` (`MAP_SHARED`) falls back to 4 KiB PTEs (~25M PTEs for 95 GiB), taking `111–343 s` to map and thrashing the PMMU TLB on random gathers (`174.2 µs` vs `75.9 µs` for 4K rows). Multi-process shared mappings that need 2 MiB PMMU speed must use `MFD_HUGETLB | MFD_HUGE_2MB` (or enable `shmem` THP).
  3. **Hardware `> 4 GiB` 3D slabbed TPC addressing**: TPC `TensorDesc` accepts total spans `> 4 GiB` (`48–95+ GiB`) cleanly when rows are folded into 3D `{row_elems, slab_rows, num_slabs}` with power-of-2 `slab_rows` keeping every hardware stride `<= 64 MiB` (`< INT32_MAX`).
- **Hard Rule**:
  1. `Device::alloc_host_pinned(bytes)` automatically uses `2 MiB` alignment + `madvise(MADV_HUGEPAGE)` when `bytes >= 2 MiB`, and `Device::register_host_memory(host_ptr, bytes)` preserves `2 MiB` alignment when provided while exposing `is_hugepage_mapped()`.
  2. Reject any Host PMMU address (`(addr >> 48) == 0xfff0`) on **Compute EDMA** fail-fast at capture/eager planning (`for_each_edma_linear_chunk`, `plan_edma_2d_ops`) and atomically in `GraphExec::set_addr()` Phase 1 (`validate_addr_slot_bounds` before mutating any blob byte), while allowing Host PMMU on TPC and MME targets.
- **Verification**: [include/gaudirt/device.hpp](../include/gaudirt/device.hpp), [src/device.cpp](../src/device.cpp), [src/runtime_guards.hpp](../src/runtime_guards.hpp), [src/ops/quantized_gather_plan.hpp](../src/ops/quantized_gather_plan.hpp), [kernels/common/quantized_embedding_gather.c](../kernels/common/quantized_embedding_gather.c), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp), and HL-225 `Mod 5` silicon verification: `48 GiB` FP8 + `1.5 GiB` UE8M0 THP Host PMMU mapped in `1.19 s` (`0xfff0800000800000`, `2MiB_HP=True`), live CPU in-place mutation visible with `0` H2D copies, bit-exact across `BF16`/`FP8_E4M3_UE8M0`/`MXFP4_UE8M0` (`0` errors, `specialFunctionUsed=0`), single-graph `GraphExec` hot-patched replay `5.37 µs` (`N=8`) / `99.0 µs` (`N=4096`, `10.92 GB/s`), and zero-copy pinned async PDMA `24.68 GB/s` H2D / `25.89 GB/s` D2H (`8.5×` vs pageable).

## 31. Native FP8 activation scales and in-place epilogue ownership

A compensating residual plane doubled the MME row count and accumulator size to improve local agreement with BF16. That changes the work of W8A8 inference. For channel-scaled FP8_143 weights, the [activation producer](../kernels/quant/fp8_pow2_quant_bf16.c) rounds BF16 once with a binary scale per row. A native FP8 producer supplies one FP32 scale or one per flattened row and skips this launch. Both use a single M-row FP8 product with FP32 accumulation. The [epilogue](../kernels/quant/fp8_linear_epilogue.c) applies both factors, bias and residual before the BF16 store.

[SRAM layout](../src/ops/fp8_linear_plan.hpp) reserves 4N bytes per row for the product. A dynamic producer needs another K bytes and a 256-byte broadcast line. Align each region to 256 bytes. At N=1792 and K=5120 one row occupies 7168 bytes with native inputs and 12544 bytes with dynamic inputs. Gaudi2 M=512 graph replay with dynamic inputs fell from 39.145 to 31.115 µs in an ABBA comparison. M=1 changed from 13.76 to 13.635 µs, too close to infer a decode gain. Quantization error increases, so evaluate both a single-rounding reference and downstream quality separately.

Machine unrolling issued all four epilogue stores. With an arbitrary row partition, a core could reach the next core's rows. In-place residuals exposed the repeated addition. Partition in complete four-row groups, preserve cache-line ownership, and leave only the tensor boundary to mask the last stores. [Host tests](../tests/test_00_ops_host_unit.cpp) cover the SRAM limit and one byte below. Device regression SHA256 `6b220a00a7f72f94d029e6bd633a77c70fa1a280beaf0f074bdcffa493348f14`.

## 32. Block scales along the reduction dimension

Arbitrary FP32 block scales vary along K and cannot be factored out of the product. Switching to TPC matrix multiplication at small M made the latency discontinuous. Separate launches per K block repeatedly streamed the running accumulator. Use the MME outer loop with A and B batch strides of 128 elements and the original leading dimension. A short K tail requires its own descriptor with K divisible by 16. [Reduce in FP32 registers](../kernels/quant/block_fp8_scale_acc.c) in block order. Budget 4 bytes for each tile row, column and K block in SRAM. Split columns to reuse quantized rows. The [planner](../src/ops/fp8_linear_plan.hpp) rejects a workspace that cannot hold a minimum strip.

On Gaudi2 with N=12288, K=4096 and 128 × 128 scales, M=512 replay took 10717.71 µs originally. Batched products with scalar loads took 6445.48 µs. Vector broadcasts and moving the common scale-layout branch outside the K loop reduced this to 1781.77 µs. Tiling columns reduced it to 1362.10 µs with identical BF16 results at M=512. M=1 and 16 differed from the old TPC reduction by at most 0.00006104. Checks include nonuniform scales, aligned K tails, arbitrary group widths and in-place replay. Four logs in measurement order have SHA256 `a93bfe8b75d9d9fef982a278f0ea5b59ca3af60d05cfead90d494c511e2cbb8a`.

## 33. Packed writes into disjoint row intervals

Reading indices and lengths back for row-by-row copies drains the queue. [Row span scatter](../src/ops/ops_indexing.cpp) computes an exclusive scan of lengths and optionally narrows packed integers in SRAM. Reserve the entire 3 or 4 TPC launches before recording. The [writer](../kernels/common/row_span_scatter.c) owns one complete interval per work item. The caller guarantees distinct valid rows, valid bounds and an exact total length. Arbitrary permutations can place rows sharing a cache line on different cores. Use parallel boxes only when both base and row pitch guarantee independent lines. Graph tests change the lengths of 70 spans across replays, including empty intervals and widths of 257 and 512.

All five audited TPC kernels had zero lookup or vector local-memory instructions in generated assembly. Audit SHA256 `03ed90d94f0a612ab82cc2b5abbbafe4cb6665ceba16e00e3266f44141c1dda5`.

---

## 34. Static-CQ Hardware Predication Inline Sync: `ComputeDcore0` GP Pool vs `ComputeDcore2` SFG Interference & Exclusive 1-SOB-per-Producer Invariant

- **Symptom**:
  1. Rotating a small pool (e.g., 4) of shared invariant inline SOBs across multiple predicated stages (`comp_pred_id`) produces **silent data races**: when an earlier stage `t=0` is active (`pred=1`, e.g. MME writing `dots_sram`) and a later stage `t=k` (`pred=0`, `comp_pred=1`) shares the same SOB slot, `t=k` skips its predicated waits and executes `MSG_LONG(sob, +N, comp_pred, eb=0)` immediately on idle or ahead-running cores, prematurely waking `t=0`'s downstream consumer before `t=0` completes.
  2. Allocating `> 16` inline SOBs from `ComputeDcore2` (`compute_completion_queues_sfg_sos`, `base=62, size=256`) triggers deterministic hangs and spurious SOB mutations past offset `~30` (`sm2[93..95]`, `sm2[142..165]`, missing `-1` increments or premature `done_mon` triggers) because SCAL SFG firmware actively uses that pool beyond the first 16 entries.
- **Root Cause** (verified directly on HL-225 `Mod 4` and `Mod 5`):
  1. **Out-of-order `comp_pred` signals break cumulative shared-SOB thresholds**: a cumulative target `sob >= cum(P)` only implies producer `P` finished if NO later producer `Q > P` can increment `sob` before `P` finishes. Predicated skip signals (`comp_pred`) intentionally bypass engine completion barriers (`eb=0`) and run ahead on asymmetric core subsets (e.g., 24-core gather vs 16-core reduce), violating FIFO accumulation on any shared SOB.
  2. **SCAL SFG pool ownership in `ComputeDcore2`**: `compute_completion_queues_sfg_sos` is backing storage for SCAL's internal SFG completion-queue machinery. By contrast, `ComputeDcore0` exposes `compute_gp_sos` (`base=392, size=632`, all inside 2048-SOB group `0`) and `dcore_0_reserved_monitors` (`base=1124, cap=101`), completely free of SCAL SFG traffic.
- **Hard Rule**:
  1. Allocate Static-CQ `static_seg_done_sob` (1 SOB), `static_pipe_sync` (`128` contiguous SOBs + `26` monitors: 24 TPC + 2 MME targeting `CP_FENCE3_RDATA_4`), and `done_mon` exclusively from `SyncDomain::ComputeDcore0`, asserting that all `128` SOBs lie within one 2048-SOB monitor group.
  2. Assign **one exclusive SOB slot per signaling producer** within each Static-CQ epoch (`plan_static_pred_inline_dag`), apply transitive pruning strictly along `(!v.pred || same_pred(u, v))` happens-before edges (never pruning `pred_line_preds` through predicated ops), emit `comp_pred_id` only for producers with cross-predicate consumers, and open a new hard-barrier epoch if an epoch exceeds `128` producers.
  3. Separate `before_pred_load` unconditional waits (`pred_line_preds`) from predicated data waits (`hazard_preds`), and use compile-time per-core lookahead (`next_same_kernel`) to choose unconditional delta-`WREG` (for repeated MME/TPC loops) vs predicated `WREG` (dropping register writes in 1–2 cycles on alternating skipped kernels).
- **Verification**: [src/static_pred_plan.hpp](../src/static_pred_plan.hpp), [src/device.cpp](../src/device.cpp), [src/graph.cpp](../src/graph.cpp), [src/stream.cpp](../src/stream.cpp), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp), [tests/test_11_static_pred_corerange.cpp](../tests/test_11_static_pred_corerange.cpp) (`32`-stage 96-op inline-fenced pipeline all-ON/prefix/sparse/all-OFF + Dynamic-WD recovery PASS; `8×` MME skip `1.39 µs/GEMM`), and `torch-gaudirt` `paged_weighted_score_topk` diff-Q mixed-length `B=1,2,16` `L=0..131072` parity (`7/7` PASS, `B=16 L=128` `58.4 µs` / `47.3 µs` HW, `B=16 L=16384` `820.4 µs` = `4.0×` vs TPC-only).

---

## 35. `ECB_CMD_STATIC_DESC_V2` 32-Bit `CQ_PTR_LO` Wraparound Across 4 GiB `global_hbm` Boundaries

- **Symptom**:
  1. Replaying a compiled `GraphExec` or `StaticPredSegment` whose immutable QMAN descriptor buffer in `global_hbm` happens to straddle any 4 GiB VA boundary (`0x10016002_00000000 .. 0x10016018_00000000`) causes immediate ASIC faults (`DCORE*_TPC*_QM: LowerQM. err cause: CP error due to undefined OPCODE` or `CP WRREG32 or WRBULK returned error` / `External I/F write sec violation`) followed by full device reset.
  2. The faulting `LowerQM. CQ: {ptr ...}` reports the **pre-boundary upper 32 bits** paired with a small post-wrap lower 32-bit offset (4 GiB backwards in HBM!), executing unrelated HBM tensor data as QMAN instructions.
- **Root Cause** (deterministically reproduced on HL-225 `Mod 4` by stamping `0x5A` at `0x10016002_00000000` and landing `StaticPredSubSeg::tpc_code_buf` at `0x10016002_fffea700 .. 0x10016003_00011e00`, triggering `LowerQM. CQ: {ptr 0x1001600200001200, size 6456}, CP: {instruction 0x5a5a5a5a5a5a5a5a}`):
  1. Extending Pitfall #7, Gaudi2 Engine ARC firmware sets `CQ_PTR_HI = recipe_base[0] >> 32` once on `SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2` and computes each `ECB_CMD_STATIC_DESC_V2` fetch pointer via 32-bit unsigned addition `(uint32_t)(recipe_base[addr_index] & 0xFFFFFFFFu) + sd.addr_offset` with **no carry into `CQ_PTR_HI`**.
  2. While SCAL's `hbm_shared` (`0x10016001_52000000`, `128 MiB`) and `host_shared` (`0xfff0f800_90000000`, `128 MiB`) never cross 4 GiB, `global_hbm` (`0x10016001_5a000000`, `97.4 GiB`) spans 24 separate 4 GiB windows, and `scal_allocate_aligned_buffer()` aligns relative to pool base rather than absolute 4 GiB boundaries.
- **Hard Rule**:
  1. Every QMAN recipe/descriptor buffer (`GraphExec::Impl::hbm_immutable_buf`, `StaticPredSubSeg::{tpc,mme}_code_buf`, `TpcKernel::code_buf_`, plus all `hbm_shared` and `host_shared` descriptor allocations) must be allocated via `Device::Impl::alloc_from_pool_within_4g()`, which enforces `(dev_addr >> 32) == ((dev_addr + size - 1) >> 32)` (temporarily holding any boundary-straddling slice while retrying so SCAL advances past the 4 GiB mark, then releasing the held slice via RAII with zero permanent HBM waste).
  2. `Stream::Impl::dispatch()` and `Stream::Impl::dispatch_static_pred_seg()` assert `detail::require_same_4g_window()` fail-fast before emitting `SCHED_COMPUTE_ARC_CMD_UPDATE_RECIPE_BASE_V2`.
- **Verification**: [src/runtime_guards.hpp](../src/runtime_guards.hpp), [src/device.cpp](../src/device.cpp), [src/graph.cpp](../src/graph.cpp), [src/tpc_elf.cpp](../src/tpc_elf.cpp), [src/stream.cpp](../src/stream.cpp), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp), and HL-225 `Mod 4` 4 GiB boundary straddle + multi-graph stability silicon gates (exact same `0x10016002_fffea700` reproducer passes with bit-exact parity and `0` kernel faults).

---

## 36. SCAL MME `DISPATCH_BARRIER` Hang After Partial Unconditional MME Descriptor Hoisting (`0xB030..0xB034` Without Full Tensor Geometry)

- **Symptom**:
  1. On a freshly opened Gaudi2 device (`scal_init` with zero prior MME operations), executing a Static-CQ predicated MME epoch containing `>= 4` varying-geometry GEMMs (e.g., mutually-exclusive batch/M/N buckets) whose runtime predicates all evaluate to false (`0`) hangs deterministically in `scal_completion_group_wait` with `rc=-2` (zero kernel `dmesg` faults).
  2. The exact same compiled QMAN binary completes cleanly if any complete MME descriptor was written beforehand (even without executing `MME_COMMIT`), or if any bucket's predicate evaluates to true, or if `emit_zero_engine_barrier()` replaces `DISPATCH_BARRIER` across `SCAL_MME_COMPUTE_GROUP`.
- **Root Cause** (isolated on HL-225 `Mod 4` down to individual 32-bit MME registers):
  1. The Static-CQ MME QMAN program itself finishes cleanly and signals `done_sob`. What hangs is the subsequent `SCHED_COMPUTE_ARC_CMD_DISPATCH_BARRIER` targeting `SCAL_MME_COMPUTE_GROUP`, where SCAL MME Engine ARC firmware drains the MME using the live hardware descriptor register file (`0xB008..0xB2DC`).
  2. Fragmented epoch-invariant hoisting wrote `header.dw0` (`0xB030`, `store_en0=1`) and `header.dw1` (`0xB034`, non-zero `partial_height_loop_{a,b}`) unconditionally (`pred=0`) while leaving varying `tensor_a`/`tensor_b`/`tensor_cout` geometry registers at their power-on zero state whenever every predicated MME op skipped. Writing just `0xB030 + 0xB034` alone (with zero `MME_COMMIT` packets emitted!) suffices to hang `DISPATCH_BARRIER`, whereas writing either dword alone or replacing `DISPATCH_BARRIER` with a zero-engine barrier passes immediately.
- **Hard Rule**:
  1. Never write partial fragments of `0xB008..0xB2DC` unconditionally (`pred=0`) to MME QMAN on a potentially uninitialized MME descriptor register file.
  2. Maintain an explicit MME descriptor state machine (`MmeRegShadow::hw_initialized`) sharing ONE canonical `prepare_static_mme_desc()` and ONE `emit_static_mme_desc()` path for both epoch initialization and per-activation deltas:
     - When the first MME activation in an epoch writes unconditionally (`wreg_pred=0`), it writes all 182 DWORDs (`0xB008..0xB2DC`) directly (`UNKNOWN -> INITIALIZED`).
     - When only 1 predicated-WREG activation exists, it writes all 182 DWORDs under `pred` (zero unconditional register mutation on skip).
     - When the first activation is predicated-WREG and `>= 2` predicated-WREG activations exist in the epoch (exact delta-compression break-even `1 + N*delta < N`), `emit_static_mme_desc()` atomically seeds all 182 DWORDs (`0xB008..0xB2DC`) once with `pred=0` (keeping patched base-address words invalid in shadow so every activation emits its live `PatchSlot` words), guaranteeing self-consistent hardware descriptor state for every runtime predicate combination on cold or warm devices.
- **Verification**: [src/graph.cpp](../src/graph.cpp), [tests/test_11_static_pred_corerange.cpp](../tests/test_11_static_pred_corerange.cpp) (cold-device parameterized `PatchSlot` `GraphExec` running FIRST before any prior MME op across 2-bucket & 4-bucket all-false/single-true/cold-to-warm transitions), and HL-225 `Mod 4` fresh-process `paged_weighted_score_topk` eager + graph `B=16, C=131072, L=128` verification.

---

## 37. Shared Per-Port NIC `usr_fifo` Doorbell `FIRST32`/`SECOND32` Interleaving Across Concurrent `scaleout_send` Streams

- **Symptom**:
  1. Running multiple overlapping `Comm` instances on the same Gaudi2 cards simultaneously (e.g., `world_4` + `tp_2` + `ep_2` sharing physical HLS2 scale-up NIC ports across disjoint `scaleout_send4..11` streams) produces intermittent silent data corruption (wrong AllReduce shards / premature Phase 2 broadcasts) or `Comm stream timed out waiting for target N (current=N-1)` hangs.
  2. Running the exact same collectives sequentially or on a single `Comm` passes `100%` of rounds (`0` errors).
- **Root Cause**:
  1. Each Gaudi2 NIC UMR doorbell FIFO exposes a stateful 2-register 64-bit staging interface: writing `UNSECURE_DB_FIRST32` (`db_lbu + 0`) latches the 32-bit `sq_pi`, and writing `UNSECURE_DB_SECOND32` (`db_lbu + 4`) commits the 64-bit `(sq_pi, qpn)` doorbell into the hardware FIFO.
  2. All `scaleout_send0..11` streams are time-sliced by a single `scaleout_send` Scheduler ARC core (Pitfall #29). When multiple QPs belonging to different `Comm` streams shared a single per-port `hbldv_usr_fifo` (`port_db_lbu_[hw_port]`), the Scheduler ARC could switch streams between the two `SCHED_SCALEOUT_SEND_ARC_CMD_LBW_WRITE` commands (`db_lbu + 0` and `db_lbu + 4`), clobbering `UNSECURE_DB_FIRST32` with another stream's `sq_pi`. Committing `(other_comm.sq_pi, my_comm.qpn)` either fires pre-written Phase 1/Phase 2 WQEs before Phase 0 RTR finishes (silent data corruption) or rings a stale `sq_pi` (WQE never fires -> timeout).
- **Hard Rule**:
  1. Never share a NIC `hbldv_usr_fifo` across multiple QPs or across distinct `Comm` streams. Each physical Gaudi2 NIC port provides `30` independent hardware doorbell FIFOs (`GAUDI2_MIN_DB_FIFO_ID=1 .. GAUDI2_MAX_DB_FIFO_ID=30`, mapped to UMR blocks via `nic_db_lbu(hw_port, usr_fifo_num, regs_offset)`) while `HblTransport` configures `max_num_of_wqs = 16` QPs per port.
  2. Allocate one dedicated `HBLDV_USR_FIFO_TYPE_DB` `hbldv_usr_fifo` per `QpLink` in `HblTransport::create_init_qp()` and destroy it alongside the QP in `HblTransport::destroy_qp()`, guaranteeing strict hardware doorbell isolation across all concurrent `Comm` streams.
- **Verification**: [src/comm/hbl_transport.hpp](../src/comm/hbl_transport.hpp), [src/comm/hbl_transport.cpp](../src/comm/hbl_transport.cpp), and [tests/test_10_stage3_comm_multicard.cpp](../tests/test_10_stage3_comm_multicard.cpp) (20-round concurrent `world_4 + tp_2 + ep_2` overlap stress on both `{0,1,2,3}` and `{4,5,6,7}`: `0` bit diffs, `0` timeouts).

---

## 38. Concurrent `compute0` / `compute1` Dynamic-WD and Static-CQ Dispatch Shares Engine ARC Recipe-Base State

- **Symptom**:
  1. Launching two independent `Stream(StreamKind::Compute)` queues (`compute0` and `compute1`) concurrently on the same Gaudi2 device without an inter-stream dependency—even for two unconditional Dynamic-WD `GraphExec`s with completely disjoint buffers and zero predicates (`gd0.launch(compute0); gd1.launch(compute1); compute0.sync();`)—deadlocks deterministically in `scal_completion_group_wait` with `rc=-2` and zero kernel `dmesg` faults.
  2. The same two graphs pass `100%` of rounds when executed sequentially or when handed off via an explicit on-device Long SO wait.
- **Root Cause**:
  1. Although `compute0` and `compute1` own distinct SCAL scheduler CCBs and completion groups, both target the same physical MME/TPC/EDMA Engine ARC `UPDATE_RECIPE_BASE_V2` register bank and shared scheduler SO-set pool (and Static-CQ predicated epochs additionally share `static_cq` physical stream `compute3` / QMAN fence `3`).
  2. Interleaving `UPDATE_RECIPE_BASE_V2` / `DISPATCH_COMPUTE_ECB_LIST_V3` or `DISPATCH_BARRIER` sequences from two concurrent logical compute streams without epoch-level serialization allows one stream to overwrite the other's live recipe base pointers or stall on a shared SO-set slot.
- **Hard Rule**:
  1. Model compute dispatch as a single `Device`-owned physical resource (`Device::Impl::StaticCqResource` + `StaticCqArbiter`) shared by both `Stream::Impl::dispatch()` (Dynamic-WD) and `Stream::Impl::dispatch_static_pred_seg()` (Static-CQ).
  2. When only one `Compute` stream is active (`active_compute_streams <= 1`), emit zero extra CCB commands or doorbells and acquire no cross-stream wait. When multiple `Compute` streams are active, validate all engine groups and pre-allocate the Long Monitor outside `static_cq.mu`, then insert a non-blocking on-device Long SO handoff (`emit_wait_long_so`) from the previous compute epoch before updating recipe bases (never stalling the host).
- **Verification**: [src/internal.hpp](../src/internal.hpp), [src/stream.cpp](../src/stream.cpp), and [tests/test_11_static_pred_corerange.cpp](../tests/test_11_static_pred_corerange.cpp) (Test 6: `Static||Static`, `Dyn||Dyn`, and `Dyn||Static` concurrent dual-stream `compute0`/`compute1` dispatch, 12 rounds each, 3/3 runs passed on HL-225 `Mod 4` with `0` kernel faults).


---

## 39. Indeterminate SCAL Submission Errors & `HblTransport` Teardown Ordering

- **Symptom**:
  1. Rewinding `pi = saved_pi` after `scal_completion_group_set_expected_ctr()` returns a non-zero error assumes closed-source `libscal.so` left the completion-group counter and scheduler state unmodified.
  2. Closing `HblTransport` before `scal_destroy()` or ignoring a non-zero return from `HblTransport::close()` / `hlthunk_close(fd)` can tear down `ibverbs` `core_fd` state while SCAL still holds queues or allow callers to free/reuse pinned host memory while the kernel driver could not confirm device stop.
  3. Calling `CcbTxGuard::on_commit()` unconditionally after emitting a wait without advancing `expected_target` marks earlier uncovered `pending_waits` as covered by the previous already-in-flight target.
- **Root Cause**:
  1. Closed-source `libscal.so` does not publish a strong rollback guarantee on `scal_completion_group_set_expected_ctr()` or `scal_stream_submit()` failure.
  2. `HblTransport::open()` stores `core_fd` independently of `scal`, so `scal_destroy()` must stop scheduler/engine activity before `HblTransport::close()` releases RDMA QPs/doorbells, and `HblTransport::close()` must complete before `hlthunk_close(core_fd)`.
  3. `Stream::wait(ev_a); Stream::wait(ev_b);` does not bump `expected_target`; covering `ev_a` with the prior target drops `ev_a` when the prior op finishes.
- **Hard Rule**:
  1. Treat any non-zero return from `scal_completion_group_set_expected_ctr()` or `scal_stream_submit()` as `Indeterminate`: transition `DeviceLifetimeState::exec_state` to `Faulted` (sticky fail-stop) and never rewind `pi` or reuse the queue slot.
  2. In `Device::Impl::teardown_locked()`, execute strictly `scal_destroy()` -> `HblTransport::close()` -> `hlthunk_close(fd)`. Only publish `DeviceLifeState::Closed` (and free retired `HostBuffer` pointers / fire deferred C-ABI pin callbacks) when both `HblTransport::close()` and `hlthunk_close(fd)` succeed; otherwise publish `ClosedUnconfirmed` and suppress host frees/callbacks.
  3. Advance `pending_waits.cover_uncovered(expected_target)` strictly when `expected_target` actually increased during the `QueueTxGuard` scope.
- **Verification**: [src/device.cpp](../src/device.cpp), [src/stream.cpp](../src/stream.cpp), [src/runtime_guards.hpp](../src/runtime_guards.hpp), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp), and [tests/test_00_l0_mock_fault.cpp](../tests/test_00_l0_mock_fault.cpp).

---

## 40. `habanalabs` Timestamp Pool Handles, Clock Domain & IRQ Delivery Lag

- **Symptom**:
  1. Immediately after `scal_completion_group_wait()` returns `SCAL_SUCCESS` for a freshly submitted short op (e.g., 4 KiB EDMA), reading the `mmap`'d timestamp slot registered via `scal_completion_group_register_timestamp()` intermittently sees `0` (`hw_timestamps_unresolved: 1`, ~60–80% on cold single-op `test_12_profiler_json`), even though device work is already complete.
  2. Repeated `StreamProfiler` create/destroy cycles leak kernel timestamp buffers if each instance calls `hlthunk_allocate_timestamp_elements()` without caching.
  3. Rejecting timestamp handles with bit 63 set fails every allocation on real HL-225 drivers.
- **Root Cause**:
  1. `scal_completion_group_wait()` observes the device-updated completion-group counter (LongSO), whereas `scal_completion_group_register_timestamp()` delegates to `hlthunk_register_timestamp_interrupt()`. The `habanalabs` kernel user-interrupt handler stores `CLOCK_MONOTONIC` (`ktime_get_ns()`) asynchronously into the `mmap`'d timestamp buffer after the CQ counter reaches `target` (measured `233 ns` to `64,975 ns` lag after `scal_completion_group_wait()` returned on HL-225). Per `hlthunk.h`, callers must observe the entry leaving `TS_NOT_EXP_VAL` (`0` / `UINT64_MAX`) to confirm the driver write has landed.
  2. Per `hlthunk.h`, `hlthunk_allocate_timestamp_elements()` has no explicit free call; kernel timestamp pool memory is released only when `hlthunk_close(fd)` runs.
  3. `habanalabs` intentionally sets bit 63 (`HL_MMAP_TYPE_TS_BUFF`, e.g., `0x8000000000002000`) on returned `mmap` offset handles.
- **Hard Rule**:
  1. After synchronizing the owning completion group (`sync_by_token` / `observe_wait_target`), always drain every registered timestamp slot until it leaves `TS_NOT_EXP_VAL` (with a bounded host-IRQ delivery timeout and `dev.is_faulted()` exit, strictly outside `obs_mu`/`pool_mu`) before reading timestamps in `export_json()`, rewinding `ts_next` in `reset()`, or returning/unmapping `ts_buf` in `~StreamProfiler()`. If a slot does not resolve within the bound, report it unresolved (never fabricate) and do not recycle or unmap the pool.
  2. Cache a single reusable timestamp pool on `Device::Impl`, retain its handle before `mmap()`, and `munmap()` it in `Device::Impl::teardown_locked()` before `hlthunk_close(fd)`. Accept bit-63 handles.
  3. Sample all host-side profiler timestamps (`host_submit_ns`, `scope_begin`/`scope_end`, fork timestamps) from `CLOCK_MONOTONIC` (`detail::monotonic_now_ns()`) to match the kernel driver's clock domain (verified on HL-225: `CLOCK_MONOTONIC` within `+5.7 µs`, vs `CLOCK_MONOTONIC_RAW` offset by `~17.5 s`).
  4. **Observer stream (`pdma_tx2`) `sos_num = 4` silicon verification**: Real-hardware probing on HL-225 confirmed `pdma_tx2` reports `sos_num = 4, force_order = 1`, and SCAL firmware safely queues/streams up to `N = 128` back-to-back zero-engine (`num_engine_group_type == 0`) observer barriers from the 1 MiB CCB behind an active EDMA `LongSoRef` (`128/128` resolved, `reg_fail = 0`, `wait_rc = 0`, `dt = 246.2 µs`, ~1.92 µs/barrier). Do **not** artificially cap zero-engine observer barriers at `sos_num - 2 = 2` (which would drop 3-ref RTR intervals); bound by CCB capacity instead.
- **Verification**: [src/profiler.cpp](../src/profiler.cpp), [src/device.cpp](../src/device.cpp), [tests/test_00_l0_mock_fault.cpp](../tests/test_00_l0_mock_fault.cpp), and [tests/test_12_profiler_json.cpp](../tests/test_12_profiler_json.cpp).

---

## 41. Gaudi2 TPC 32-Bit `HI` (4 GiB) I-Cache Flush, SCAL SRAM `tpc_nop_kernel`, & HBM vs On-Chip SRAM Instruction Fetch

- **Symptom**:
  1. Launching any `<24`-box TPC op (`dg < 24`, e.g., `moe_group_pairs_i32` 1 core, `quant` 5 cores, `acc` 20 cores) immediately followed by a 24-core kernel (`28 KiB` `.text`) under Normal ARC WD incurs a constant, duration-invariant **`+7.0..+7.7 µs`** stall (`~0.258 µs/KiB`) strictly on the previously idle cores (`24 - dg`), even with `invalidate_caches = false`.
  2. Every `DISPATCH_BARRIER` (segment / AllReduce / AllToAll boundary) incurs an additional **`+8.8 µs`** I-cache refill on the next 24-core kernel even when 100% of ops use all 24 cores.
  3. Any kernel whose `.text` exceeds the 64 KiB TPC I-cache (e.g., `84.5 KiB` synthetic or `100–209 KiB` AOT kernels) or multi-kernel layer working sets (`4 × 28 KiB = 112 KiB`) suffer **`0.31 µs/KiB`** cold refill penalties when fetched from HBM2e.
- **Root Cause**:
  1. Disassembly of `libeng_tpc_cmpt_bfm.so` (`EngineBFM::process_eng_wd_fence_and_exec`, `EngineBFM::process_compute_eng_barrier`) and `libscal.so` (`Scal_Gaudi2::loadTPCNopKernel`) + HL-225 address-distance sweep (`+32 KiB`, `+128 KiB`, `+16 MiB`, `+512 MiB`, `+4 GiB`, `SRAM`) proved the exact silicon rule: **Gaudi2 TPC hardware automatically flushes its entire 64 KiB I-cache whenever `qm.kernel_base_address[63:32]` (the 32-bit `HI` 4 GiB VA window) changes on that core** (`+32 KiB .. +512 MiB` within the same 4 GiB window: `-0.10 µs` delta; `+4 GiB` `HI` flip: `+64.50 µs` across 8 pairs; `SRAM`: `+61.15 µs`).
  2. Both idle cores in `WD_FENCE_AND_EXE` (`valid_work == 0`) and all 24 cores in `DISPATCH_BARRIER` execute SCAL's default `tpc_nop_kernel`, which `libscal.so` allocates in **on-chip SRAM (`HI = 0x1000ffff`)**. When `TpcKernel` `.text` lives in HBM (`HI = 0x1001xxxx`), every `<24`-core op and every `DISPATCH_BARRIER` flips `HI` (`0x1001xxxx -> 0x1000ffff -> 0x1001xxxx`), wiping the 64 KiB I-cache. In 40+ GiB models, AOT vs VLIW-JIT kernels split across a 4 GiB HBM boundary suffer the same wipe.
  3. Even without `HI` flushes, cold I-cache capacity-miss refills from HBM2e cost `0.307 µs/KiB` vs **`0.188 µs/KiB` from on-chip SRAM** (`-39%` refill penalty; `84.5 KiB` kernel `117.86 -> 77.58 µs`, **`1.52×` speedup**).
- **Hard Rule**:
  1. Reserve a disjoint **2 MiB on-chip SRAM TPC Kernel Code Pool** (`kDefaultSramCodePoolBytes`) at the top of `scal_get_sram_size()` in `Device::open()` (exposing the remaining `~46 MiB` via `props.sram_size` and `kDefaultDataSramCapacityBytes` as the single source of truth for `SramArena`, `sram_promote`, and `MoePlan` / `AttentionPlan` / `LinearAttnPlan` — preserving DeepSeek-V4.1 MXFP4's `45.00 MiB` 2-slot FP8 `W13` Split-SRAM Ping-Pong across `T=64..8K`).
  2. Allocate all `TpcKernel` `.text` (AOT, VLIW JIT, and Comm internal kernels) from `Device::Impl::sram_code_pool` (coalescing 256 B-aligned free-list with fault-quarantine on `Device::is_faulted()` and live `Device::sram_code_pool_stats()` telemetry), automatically sharing `HI = 0x1000ffff` with SCAL's built-in SRAM `tpc_nop_kernel` with zero `24× sdesc` (`+0.71 µs/op`) ECB expansion, zero `use_gc_nop` overhead, and transparent fallback to `alloc_hbm_within_4g` if >2 MiB are resident simultaneously.
- **Verification**: [src/sram_code_pool.hpp](../src/sram_code_pool.hpp), [src/device.cpp](../src/device.cpp), [src/tpc_elf.cpp](../src/tpc_elf.cpp), [tests/test_00_host_unit.cpp](../tests/test_00_host_unit.cpp) (`[34]`), and [tests/test_00_l0_mock_fault.cpp](../tests/test_00_l0_mock_fault.cpp) (`CE19`); HL-225 silicon verification (`8× [k_tiny(5c)+k_big(24c)]`: `169.90 -> 98.76 µs`, `-41.9%`; `8× warm k_big`: `101.61 -> 92.73 µs`; `112 KiB` thrash: `161.49 -> 134.74 µs`; `84.5 KiB` `iters=4`: `942.88 -> 620.65 µs`).
