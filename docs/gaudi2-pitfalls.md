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

- **Verified Silicon Capability (`host_shared` Zero-PDMA Path)**:
  - SCAL's `host_shared` pool (`128 MiB`, `core_base = 0x90000000`) is directly readable by **all** Gaudi2 Engine ARCs (ECB + dynamic WD contexts) and QMANs (static register blobs) over PCIe with zero PDMA upload and zero host sync.
  - Measured on HL-225: 24×TPC op HW e2e is `4.95 µs` when descriptors reside in HBM vs `8.86 µs` when fetched from `host_shared` (PCIe fetch delta `~3.9 µs`).
  - **Architecture Split**: Eager mode uses a 4 MiB `host_shared` ring buffer (`2.82 µs` submit, zero PDMA); static `GraphExec` resides in HBM for minimum latency; patchable `GraphExec` keeps `static_blobs` in `host_shared` for `~1.3 µs` zero-recompile hot patching (`set_addr`/`set_srf`) while keeping WD/ECB in `hbm_shared`.
- **PDMA Chained `H2D -> D2D -> D2D` RAW Hazard**:
  - **Symptom**: Submitting back-to-back `PDMA_BATCH_TRANSFER` commands (`copy_h2d(A)` followed immediately by `copy_d2d(B, A)`) on `pdma_tx0` without draining reads stale zeros from `A`, because `PDMA_BATCH_TRANSFER` does not insert an intra-engine memory barrier across consecutive transfers.
  - **Hard Rule**: `Stream::copy_d2d()` drains any prior uncompleted transfer on the same `DmaH2D` stream before issuing the D2D transfer, preserving strict CUDA-like FIFO semantics while leaving consecutive independent `copy_h2d()` uploads fully pipelined.
  - **Verification**: [src/stream.cpp](../src/stream.cpp), verified by `test_01_device_pdma` and `test_04_eager_capture_patch`.

