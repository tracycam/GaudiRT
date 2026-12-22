// SPDX-License-Identifier: Apache-2.0
// Pure C11 Shared Native Execution Runtime ABI for GaudiRT v2.0 (L3a).
// Single source of truth for single-card shared Context, ref-counted Device/Stream/
// KernelCache/SramArena ownership, async-deferred HBM Buffer lifecycle, external
// host owner pinning, exclusive workspace leases, and composable outer GraphExec
// capture & hot-patched replay across peer frontends.
//
// Strictly self-contained C11 header: depends ONLY on <stddef.h> and <stdint.h>.
// Zero C++, Python, framework, or vendor headers.
#ifndef GAUDIRT_C_API_H_
#define GAUDIRT_C_API_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GRT_C_API_VERSION 30005u

typedef enum grt_status_t {
  GRT_OK = 0,
  GRT_ERR_INVALID_ARG = -1,
  GRT_ERR_RUNTIME = -2,
  GRT_ERR_UNSUPPORTED = -3,
  GRT_ERR_OUT_OF_RANGE = -4,
  // v20005+: Operation failed after a hardware transfer may already have been accepted
  // and could not be proved drained. Any supplied external pin ownership STILL transferred
  // to GaudiRT (quarantined until Device teardown) — caller MUST NOT free opaque or
  // invoke release_fn.
  GRT_ERR_INFLIGHT = -5,
} grt_status_t;

typedef enum grt_dtype_t {
  GRT_DTYPE_FP32    = 0,
  GRT_DTYPE_BF16    = 1,
  GRT_DTYPE_FP16    = 2,
  GRT_DTYPE_FP8_143 = 3,
  GRT_DTYPE_FP8_152 = 4,
  GRT_DTYPE_INT32   = 5,
  GRT_DTYPE_UINT8   = 6,
} grt_dtype_t;

// Returns runtime GRT_C_API_VERSION for ABI compatibility verification.
uint32_t grt_c_api_version(void);
size_t grt_dtype_size(uint32_t dtype);

// Optional release callback for pinning unmanaged/foreign host tensor owners across
// async Compute submissions and captured graphs without leaking upper-layer runtimes into C11 ABI.
typedef void (*grt_release_fn_t)(void* opaque);

// Device address reference mirroring gaudirt::AddrRef:
//   - Fixed device address : patch_id == 0, graph_id == 0, patch_offset == 0, addr == dev_ptr (0 = absent)
//   - Patchable graph slot : patch_id > 0, graph_id > 0, patch_offset == byte offset from patched base
typedef struct grt_addr_t {
  uint64_t addr;
  uint64_t graph_id;
  uint32_t patch_id;
  int64_t patch_offset;
} grt_addr_t;

// Operand byte span tracked per op for PatchSlot minimum-capacity validation and in-flight pinning.
typedef struct grt_operand_span_t {
  grt_addr_t addr;
  size_t bytes;
} grt_operand_span_t;

typedef struct grt_graph_stats_t {
  uint64_t num_mme_ops;
  uint64_t num_tpc_ops;
  uint64_t num_edma_ops;
  uint64_t num_virtual_sob_waits;
  uint64_t immutable_blob_bytes;
  uint64_t patched_blob_bytes;
  uint64_t peak_capture_sram_bytes;
} grt_graph_stats_t;

typedef struct grt_graph_sram_promotion_stats_t {
  uint64_t promoted_count;
  uint64_t hbm_bytes_saved;
  uint64_t peak_sram_bytes;
} grt_graph_sram_promotion_stats_t;

typedef struct grt_graph_fusion_stats_t {
  uint64_t fused_tpc_clusters;
  uint64_t fused_tpc_ops_eliminated;
} grt_graph_fusion_stats_t;

typedef struct grt_sram_code_pool_stats_t {
  uint32_t capacity_bytes;
  uint32_t used_bytes;
  uint32_t peak_bytes;
  uint32_t live_unique_kernels;
  uint32_t live_hbm_spill_count;
  uint64_t live_hbm_spill_bytes;
  uint64_t total_hbm_spill_count;
  uint64_t total_hbm_spill_bytes;
  uint64_t dedup_hits;
} grt_sram_code_pool_stats_t;

typedef struct grt_context_t grt_context_t;
typedef struct grt_buffer_t grt_buffer_t;
typedef struct grt_host_mapping_t grt_host_mapping_t;
typedef struct grt_graph_t grt_graph_t;
typedef struct grt_lease_t grt_lease_t;
typedef struct grt_comm_t grt_comm_t;
typedef struct grt_event_t grt_event_t;

// Collective out-of-band allgather callback for grt_comm_create / grt_comm_register_buffer.
// Given `elem_bytes` at `send_buf`, writes `world_size * elem_bytes` into `recv_buf`
// ordered by rank [0 .. world_size - 1]. Must return 0 on success (non-zero = error).
typedef int32_t (*grt_oob_allgather_fn_t)(void* user_ctx,
                                          const void* send_buf,
                                          void* recv_buf,
                                          size_t elem_bytes);

// Thread-local error message from the most recent failing grt_* C API call.
const char* grt_last_error(void);

// =============================================================================
// Shared Single-Card Native Execution Context
// =============================================================================

int32_t grt_context_create(uint32_t module_id,
                           const char* aot_dir,
                           const char* include_dir,
                           const char* cache_dir,
                           grt_context_t** out_ctx);

// Retains an additional shared handle to the exact same native Device, Compute Stream,
// KernelCache, SramArena, and buffer lifetime registry (for zero-copy peer frontend interop).
int32_t grt_context_retain(grt_context_t* ctx, grt_context_t** out_ctx);

// Terminal or intermediate physical-teardown state reported by grt_context_close_v2()
// and grt_teardown_done_fn_t (v20007+). Separates handle release, drain completion, and
// confirmed physical Device teardown.
typedef enum grt_context_close_state_t {
  // Non-final context handle released; context remains open and healthy (device NOT closed).
  GRT_CLOSE_STATE_HANDLE_RELEASED_OPEN = 1,
  // Non-final context handle released; context is faulted or has retired host mappings
  // pending teardown (hardware NOT yet confirmed stopped; borrowed memory NOT safe to reuse).
  GRT_CLOSE_STATE_HANDLE_RELEASED_FAULTED = 2,
  // Final context handle released and all in-flight work drained cleanly, but surviving
  // child handles (e.g. grt_buffer_t) defer physical Device::close() until they are freed.
  GRT_CLOSE_STATE_DRAINED_CHILDREN_ALIVE = 3,
  // Final context handle released and physical Device teardown confirmed stopped cleanly.
  GRT_CLOSE_STATE_CLOSED_CLEAN = 4,
  // Final context handle released; context was faulted or drain failed, and physical
  // Device teardown was confirmed stopped (retired/borrowed host memory is safe to reuse).
  GRT_CLOSE_STATE_CLOSED_AFTER_FAULT = 5,
  // Physical Device teardown could NOT be confirmed stopped (ClosedUnconfirmed); deferred
  // pin callbacks were suppressed and retired/borrowed host memory is NOT safe to reuse.
  GRT_CLOSE_STATE_CLOSED_UNCONFIRMED = 6,
} grt_context_close_state_t;

// Callback invoked exactly once outside the context lock when physical Device teardown
// finishes for a retired borrowed host mapping (grt_host_unregister_v3).
// `close_state` is always a terminal grt_context_close_state_t:
//   - GRT_CLOSE_STATE_CLOSED_CLEAN / GRT_CLOSE_STATE_CLOSED_AFTER_FAULT : safe to reuse/free.
//   - GRT_CLOSE_STATE_CLOSED_UNCONFIRMED                                : NOT safe to reuse/free.
typedef void (*grt_teardown_done_fn_t)(void* opaque, uint32_t close_state);

// Releases one handle, closes the shared context when the final handle drops, and
// atomically reports the observed `grt_context_close_state_t` in `*out_close_state`
// (if non-NULL). Passing NULL `ctx` is a safe no-op returning GRT_OK.
// Return code mapping:
//   - GRT_OK           : HANDLE_RELEASED_OPEN, DRAINED_CHILDREN_ALIVE, or CLOSED_CLEAN.
//   - GRT_ERR_RUNTIME  : CLOSED_AFTER_FAULT (hardware confirmed stopped; safe to reuse).
//   - GRT_ERR_INFLIGHT : HANDLE_RELEASED_FAULTED or CLOSED_UNCONFIRMED (NOT confirmed stopped).
int32_t grt_context_close_v2(grt_context_t* ctx, uint32_t* out_close_state);

// Convenience void wrapper around grt_context_close_v2(ctx, NULL); logs to stderr on GRT_ERR_INFLIGHT.
void grt_context_destroy(grt_context_t* ctx);

uint64_t grt_context_id(const grt_context_t* ctx);
uint32_t grt_context_module_id(const grt_context_t* ctx);
uint32_t grt_context_handle_count(const grt_context_t* ctx);

// Reentrant per-context lock/unlock for grouping multi-op submissions atomically.
// All ExternalPin release callbacks, zero-length direct release callbacks, and teardown
// notifications generated while the context lock is held (at any nesting depth, including
// calls made from C++ gaudirt::capi::ContextLock or inside grt_* functions) are queued
// and delivered strictly after the OUTERMOST unlock releases the mutex (before that
// outermost grt_context_unlock() or grt_* call returns). Callbacks may safely acquire the
// context lock on the same thread or on another thread without deadlocking on ctx_mu.
void grt_context_lock(grt_context_t* ctx);
void grt_context_unlock(grt_context_t* ctx);

int32_t grt_context_sync(grt_context_t* ctx);

// Checks and resets the per-context device-side sticky indexing out-of-bounds flag.
// Zero-cost no-op (0 locks, 0 syncs, 0 PDMA) when no OOB-checked indexing op ran since last check.
// Returns GRT_ERR_OUT_OF_RANGE (leaving the context clean for subsequent ops) if any OOB occurred.
int32_t grt_context_check_and_clear_oob(grt_context_t* ctx);

uint64_t grt_context_sram_base_addr(const grt_context_t* ctx);

// Monotonic submission sequence counter and non-blocking completion poll (also reaps retired buffers).
// Clears grt_last_error() on entry and records any internal reaping error in grt_last_error().
uint64_t grt_context_last_submit_seq(const grt_context_t* ctx);
uint64_t grt_context_poll_completed_seq(grt_context_t* ctx);

uint64_t grt_context_sram_capacity(const grt_context_t* ctx);
uint64_t grt_context_sram_used(const grt_context_t* ctx);
int32_t grt_context_sram_code_pool_stats(const grt_context_t* ctx,
                                         grt_sram_code_pool_stats_t* out_stats);
// Explicit RAII-friendly on-chip SRAM scope mark/restore & 5xEDMA HBM->SRAM prefetch
// (overlaps concurrently with Comm::*_async RDMA; works in Eager and Capture).
int32_t grt_sram_mark(const grt_context_t* ctx, size_t* out_mark);
int32_t grt_sram_restore(grt_context_t* ctx, size_t mark);
int32_t grt_sram_prefetch(grt_context_t* ctx,
                          grt_addr_t hbm_src,
                          size_t bytes,
                          size_t alignment,
                          uint64_t* out_sram_addr);
uint64_t grt_context_hbm_allocated_bytes(const grt_context_t* ctx);
uint64_t grt_context_hbm_peak_bytes(const grt_context_t* ctx);
int32_t grt_context_hbm_mem_info(grt_context_t* ctx,
                                 uint64_t* out_free_bytes,
                                 uint64_t* out_total_bytes);

int32_t grt_context_is_capturing(const grt_context_t* ctx);
int32_t grt_context_is_eager_batching(const grt_context_t* ctx);
// Monotonic non-zero ID of the currently active capture (0 when not capturing).
uint64_t grt_context_capture_id(const grt_context_t* ctx);
// Lock-free monotonic logical op index of the currently active capture (0 when not capturing).
uint64_t grt_context_capture_op_index(const grt_context_t* ctx);
uint64_t grt_context_captured_tpc_ops(const grt_context_t* ctx);
uint64_t grt_context_captured_mme_ops(const grt_context_t* ctx);

// Pins an unmanaged external host owner to either the active capture (when expected_capture_id > 0)
// or the most recent Eager submission (when expected_capture_id == 0).
// On GRT_OK, ownership transfers to the native context and release_fn(opaque) is invoked once
// the owning graph/submission completes; on error, release_fn is NOT invoked.
int32_t grt_context_pin_external(grt_context_t* ctx,
                                 uint64_t expected_capture_id,
                                 void* opaque,
                                 grt_release_fn_t release_fn);

// Pre-allocates in-flight buffer retention for an upcoming Eager Compute op emitted while
// holding grt_context_lock(ctx) (v20007+). Call BEFORE emitting the hardware command, then
// invoke grt_context_commit_op(ctx) (zero-alloc, noexcept in Eager mode) on success or
// grt_context_abort_op(ctx) on failure. If grt_context_prepare_op() fails (e.g. OOM), no
// command was emitted and the context remains Healthy. Nesting prepare_op calls is rejected
// with GRT_ERR_INVALID_ARG. If the caller exits the outermost grt_context_unlock() without
// committing or aborting, any pending prepared op is automatically aborted/published
// according to whether the Compute stream's submit epoch advanced.
int32_t grt_context_prepare_op(grt_context_t* ctx,
                               const grt_operand_span_t* read_spans,
                               size_t num_reads,
                               const grt_operand_span_t* write_spans,
                               size_t num_writes,
                               size_t op_sram_bytes);

// Publishes the currently prepared op (v20007+). Strictly zero-alloc and non-throwing in
// Eager mode. Returns GRT_ERR_INVALID_ARG if no op is currently prepared.
int32_t grt_context_commit_op(grt_context_t* ctx);

// Resolves a prepared op when submission did not complete (v20007+, zero-alloc, noexcept):
//   - If the Device faulted after prepare: quarantines retained buffers until close.
//   - Else if the Compute stream's submit epoch advanced (partial multi-chunk submit):
//     publishes retention onto the in-flight queue until completion.
//   - Else (nothing submitted): discards retention cleanly; Device stays Healthy.
void grt_context_abort_op(grt_context_t* ctx);

// Records additional scratch SRAM peak bytes for an op just emitted during active stream capture
// (v30000+). Fails with GRT_ERR_INVALID_ARG if `ctx` is null or not currently capturing.
int32_t grt_capture_record_sram_bytes(grt_context_t* ctx, size_t op_sram_bytes);

// =============================================================================
// Managed Async-Deferred HBM Buffers & Synchronized Transfers
// =============================================================================

int32_t grt_buffer_alloc(grt_context_t* ctx, size_t bytes, grt_buffer_t** out_buf);

// Releases caller's buffer handle; underlying HBM remains allocated until all in-flight ops complete.
void grt_buffer_free(grt_buffer_t* buf);

uint64_t grt_buffer_addr(const grt_buffer_t* buf);
size_t grt_buffer_size(const grt_buffer_t* buf);

// Synchronous host<->device transfers; automatically wait for in-flight Compute dependencies
// on the target address range before overwriting (H2D/memset) or reading back (D2H).
// All grt_copy_* and grt_memset_u32 functions treat bytes == 0 as a no-op accepting null
// addresses/pointers (and releasing any supplied pin callback immediately when allowed).
int32_t grt_copy_h2d(grt_context_t* ctx, uint64_t dst_addr, const void* src, size_t bytes);
int32_t grt_copy_d2h(grt_context_t* ctx, void* dst, uint64_t src_addr, size_t bytes);
int32_t grt_memset_u32(grt_context_t* ctx, uint64_t dst_addr, uint32_t value, size_t bytes);

// Stream-ordered asynchronous host->device transfer for bytes <= grt_copy_h2d_async_max_bytes()
// (4 MiB): copies `src` into an internal pinned TX ring (so caller may mutate or free `src`
// immediately upon return), orders PDMA after prior Compute/Comm/D2H work via Sync Manager
// fences (zero host blocking), and IMMEDIATELY submits the PDMA doorbell for independent
// hardware progression (no deferred flush on wait/query/sync).
// Transfers exceeding grt_copy_h2d_async_max_bytes() are rejected with GRT_ERR_UNSUPPORTED
// (no silent synchronous fallback); use grt_copy_h2d() or grt_copy_h2d_pinned_async_v2().
int32_t grt_copy_h2d_async(grt_context_t* ctx, uint64_t dst_addr, const void* src, size_t bytes);

// Maximum byte size accepted by grt_copy_h2d_async() and maximum total 64-byte-aligned
// staged payload accepted by grt_copy_h2d_batch_async() (4 MiB).
size_t grt_copy_h2d_async_max_bytes(void);

// Maximum number of non-zero descriptors packed into ONE physical PDMA submission by
// grt_copy_h2d_batch_async() on `ctx` (derived directly from the H2D queue's CCB geometry,
// v20007+). Returns 0 if `ctx` is null, closed, or the H2D queue cannot be queried.
size_t grt_copy_h2d_batch_async_max_descs(grt_context_t* ctx);

// Descriptor for explicit batched staged H2D submission (v20006+).
typedef struct grt_h2d_copy_desc_t {
  uint64_t dst_addr;
  const void* src;
  size_t bytes;
} grt_h2d_copy_desc_t;

// Atomically validates `count` staged H2D descriptors (preserving caller descriptor order
// while checking destination overlaps in O(N log N)), copies all non-zero payloads into one
// contiguous slice of the internal pinned TX ring, and submits them immediately under one
// completion ticket.
// Logical batch vs. physical submissions:
//   - When live non-zero descriptor count <= grt_copy_h2d_batch_async_max_descs(ctx), the
//     entire batch is issued as ONE physical PDMA doorbell.
//   - Larger logical batches are chunked into ceil(live_count / max_descs) consecutive
//     physical PDMA doorbells on the same FIFO H2D queue.
// Rejects overlapping non-zero destination ranges within the same batch with
// GRT_ERR_INVALID_ARG (before mutating ring state or issuing any doorbell), and total
// 64-byte-aligned payload > grt_copy_h2d_async_max_bytes() with GRT_ERR_UNSUPPORTED.
int32_t grt_copy_h2d_batch_async(grt_context_t* ctx,
                                 const grt_h2d_copy_desc_t* descs,
                                 size_t count);

// Unpinned asynchronous device->host transfer is NOT supported on Gaudi2 without deferred
// host-side copying during wait/query (PDMA requires PMMU-mapped destination memory).
// For bytes == 0 (when not capturing), validates arguments, invokes `dst_pin_release_fn`
// once (outside internal locks), and returns GRT_OK.
// For bytes > 0, returns GRT_ERR_UNSUPPORTED without invoking `dst_pin_release_fn`;
// use grt_copy_d2h() for synchronous unpinned readback or grt_copy_d2h_pinned_async_v2()
// for true zero-copy asynchronous PDMA readback.
int32_t grt_copy_d2h_async(grt_context_t* ctx,
                           void* dst,
                           uint64_t src_addr,
                           size_t bytes,
                           void* dst_pin_opaque,
                           grt_release_fn_t dst_pin_release_fn);

// Asynchronous device-to-device copy on ctx's Compute Stream via 5xEDMA (works in Eager & Capture).
// Identical dst_addr == src_addr is a no-op; distinct overlapping ranges return GRT_ERR_INVALID_ARG.
int32_t grt_copy_d2d(grt_context_t* ctx, uint64_t dst_addr, uint64_t src_addr, size_t bytes);

// =============================================================================
// Native Host PMMU Registration, Owned Pinned Host Memory & Zero-Copy PDMA
// =============================================================================

// Maps caller-owned host memory [host_ptr, host_ptr + bytes) into Gaudi2 PMMU VA space.
// Caller retains ownership of host_ptr and must keep it mapped until grt_host_unregister_v3().
int32_t grt_host_register(grt_context_t* ctx,
                          void* host_ptr,
                          size_t bytes,
                          uint64_t* out_dev_addr,
                          grt_host_mapping_t** out_mapping);

// Drains in-flight work on the owning context, unmaps caller-owned host memory, and frees
// the `grt_host_mapping_t` handle (v20007+).
// Returns:
//   - GRT_OK           : mapping unmapped immediately (or owning context already closed
//                        with confirmed hardware stop). Caller host memory is safe to free
//                        or reuse immediately; `on_done` is NOT invoked.
//   - GRT_ERR_INFLIGHT : drain failed, context is faulted, PMMU unmap failed, or teardown
//                        is unconfirmed; mapping was retired without unsafe unmap and caller
//                        MUST NOT free or reuse host memory yet. If `on_done != NULL`, it is
//                        guaranteed to be invoked exactly once outside the context lock
//                        (at outermost unlock) with a terminal `grt_context_close_state_t`
//                        once physical Device teardown completes (including
//                        GRT_CLOSE_STATE_CLOSED_UNCONFIRMED so waiters never hang, and even
//                        when the final context handle is closed by another thread or when
//                        teardown had already ended as ClosedUnconfirmed).
// Passing NULL `mapping` is a safe no-op returning GRT_OK (`on_done` not invoked).
int32_t grt_host_unregister_v3(grt_host_mapping_t* mapping,
                               void* done_opaque,
                               grt_teardown_done_fn_t on_done);

// Allocates GaudiRT-owned page-locked, NUMA-local, PMMU-mapped host memory
// (automatically 2 MiB THP-aligned for bytes >= 2 MiB).
int32_t grt_host_alloc_pinned(grt_context_t* ctx,
                              size_t bytes,
                              void** out_host_ptr,
                              uint64_t* out_dev_addr,
                              grt_host_mapping_t** out_mapping);

// Releases GaudiRT-owned pinned host memory allocated by grt_host_alloc_pinned()
// immediately without waiting on the Compute Stream. The caller must ensure no in-flight
// PDMA transfer still references the mapping (e.g. pass its release wrapper via
// `src_pin_release_fn` / `dst_pin_release_fn` to grt_copy_*_pinned_async or
// grt_context_pin_external, or synchronize the owning stream first).
void grt_host_free_pinned(grt_host_mapping_t* mapping);

// Returns 1 if the host mapping resides in Gaudi2's 2 MiB PMMU hugepage pool, else 0.
int32_t grt_host_mapping_is_hugepage(const grt_host_mapping_t* mapping);

// True zero-copy stream-ordered asynchronous H2D from a PMMU-mapped host address
// (`src_host_dev_va` from grt_host_alloc_pinned / grt_host_register). Submits immediately
// to PDMA for any size with zero staging-ring memcpy.
// 3-state external pin ownership contract (v20005+):
//   - GRT_OK: ownership transfers to GaudiRT; released once after PDMA completion (or
//     strictly after Device close if drain fails).
//   - GRT_ERR_INFLIGHT: transfer failed after a hardware command may have been accepted
//     and could not be proved drained; ownership STILL transfers to GaudiRT (quarantined
//     until Device close) — caller MUST NOT free `src_pin_opaque` or call `release_fn`.
//   - Any other GRT_ERR_*: zero PDMA ops remain referencing the buffer (never submitted
//     or drained cleanly); caller retains ownership and `release_fn` is NOT called.
int32_t grt_copy_h2d_pinned_async_v2(grt_context_t* ctx,
                                     uint64_t dst_addr,
                                     uint64_t src_host_dev_va,
                                     size_t bytes,
                                     void* src_pin_opaque,
                                     grt_release_fn_t src_pin_release_fn);

// True zero-copy stream-ordered asynchronous D2H directly into a PMMU-mapped host address
// (`dst_host_dev_va` from grt_host_alloc_pinned / grt_host_register). Completion is tracked
// via grt_event_sync() / grt_event_query() / grt_context_sync(). Uses the same 3-state
// pin ownership contract (GRT_OK / GRT_ERR_INFLIGHT / other GRT_ERR_*) as
// grt_copy_h2d_pinned_async_v2 (v20005+).
int32_t grt_copy_d2h_pinned_async_v2(grt_context_t* ctx,
                                     uint64_t dst_host_dev_va,
                                     uint64_t src_addr,
                                     size_t bytes,
                                     void* dst_pin_opaque,
                                     grt_release_fn_t dst_pin_release_fn);

// Legacy v20004 pinned async entry points. Callers compiled against v20005+ should use
// grt_copy_{h2d,d2h}_pinned_async_v2. Because the legacy 2-state contract allows callers
// to free or reuse the buffer on any non-GRT_OK return, an undrainable indeterminate PDMA
// fault triggers a fail-safe abort (regardless of whether `release_fn` is NULL or non-NULL)
// rather than returning and risking DMA use-after-free.
int32_t grt_copy_h2d_pinned_async(grt_context_t* ctx,
                                  uint64_t dst_addr,
                                  uint64_t src_host_dev_va,
                                  size_t bytes,
                                  void* src_pin_opaque,
                                  grt_release_fn_t src_pin_release_fn);

int32_t grt_copy_d2h_pinned_async(grt_context_t* ctx,
                                  uint64_t dst_host_dev_va,
                                  uint64_t src_addr,
                                  size_t bytes,
                                  void* dst_pin_opaque,
                                  grt_release_fn_t dst_pin_release_fn);

// =============================================================================
// Generic Exclusive Workspace Lease & Capture Topology Epoch Guard
// =============================================================================

// Claims exclusive ownership of [addr, addr + bytes) on ctx so concurrent planners or
// unrelated host writes cannot silently corrupt metadata resident in that interval.
int32_t grt_lease_create(grt_context_t* ctx,
                         uint64_t addr,
                         size_t bytes,
                         grt_lease_t** out_lease);

// Resizes the claimed interval at the same base address; if bump_epoch != 0, increments
// topology_epoch so any outer GraphExec bound to the prior epoch fails fast before launch.
int32_t grt_lease_update(grt_lease_t* lease, size_t new_bytes, uint32_t bump_epoch);

// Returns current monotonic topology_epoch of a live lease (0 if null).
uint64_t grt_lease_epoch(const grt_lease_t* lease);

// Drains any in-flight Compute uses of this lease's range (plus optional wider drain_bytes)
// and copies host bytes into the lease's base address (bypassing self-overlap checks).
int32_t grt_lease_wait_and_copy_h2d(grt_lease_t* lease,
                                    const void* src,
                                    size_t copy_bytes,
                                    size_t drain_bytes);

// Attaches the active capture to `lease` at its current topology_epoch; verified before every
// grt_graph_launch() of the resulting graph.
int32_t grt_lease_attach_to_capture(grt_context_t* ctx, grt_lease_t* lease);

// Marks lease invalid for future outer-graph launches, drains any in-flight uses of its range,
// and releases the exclusive interval claim.
void grt_lease_destroy(grt_lease_t* lease);

// =============================================================================
// Composable Outer Single-Graph Stream Capture & Hot-Patched Replay
// =============================================================================

int32_t grt_capture_begin(grt_context_t* ctx);

int32_t grt_capture_param_addr(grt_context_t* ctx,
                               uint64_t initial_addr,
                               grt_addr_t* out_param);

typedef struct grt_patch_slot_t {
  uint64_t graph_id;
  uint32_t patch_id;
  uint32_t reserved;
} grt_patch_slot_t;

int32_t grt_capture_param_srf(grt_context_t* ctx,
                              uint32_t initial_val,
                              grt_patch_slot_t* out_slot);

int32_t grt_capture_param_edma_bytes(grt_context_t* ctx,
                                     size_t max_bytes,
                                     grt_patch_slot_t* out_slot);

int32_t grt_capture_edma_copy_dynamic(grt_context_t* ctx,
                                      grt_addr_t dst_addr,
                                      grt_addr_t src_addr,
                                      grt_patch_slot_t bytes_slot,
                                      size_t max_bytes);

int32_t grt_capture_param_comm_slices(grt_context_t* ctx,
                                      uint32_t world_size,
                                      const size_t* max_send_bytes,
                                      const size_t* max_recv_bytes,
                                      grt_patch_slot_t* out_slot);

// Queries the captured byte upper bounds of an active CommSlices PatchSlot during Capture.
int32_t grt_capture_comm_slice_bounds(const grt_context_t* ctx,
                                      grt_patch_slot_t slot,
                                      uint32_t* out_world_size,
                                      size_t* out_max_send_bytes,
                                      size_t* out_max_recv_bytes);

// Declares HBM allocation [hbm_addr, hbm_addr + bytes) as graph-internal ephemeral during
// capture logical op window [op_begin, op_end) (v30004+). Validated fail-closed during
// grt_capture_end() and promoted into 48 MiB on-chip SRAM around pre-existing SRAM uses.
int32_t grt_capture_mark_ephemeral(grt_context_t* ctx,
                                   uint64_t hbm_addr,
                                   size_t bytes,
                                   size_t op_begin,
                                   size_t op_end);

int32_t grt_capture_end(grt_context_t* ctx, grt_graph_t** out_graph);

void grt_capture_abort(grt_context_t* ctx);

// Queries the owning module_id of a compiled graph.
int32_t grt_graph_get_module_id(const grt_graph_t* graph, uint32_t* out_module_id);

// Updates a root PatchParam slot address after verifying that `tensor_ctx` matches `graph`'s
// owning device context AND validating against the slot's recorded minimum required byte span.
int32_t grt_graph_set_addr_checked_ctx(grt_graph_t* graph,
                                       const grt_context_t* tensor_ctx,
                                       grt_addr_t param,
                                       uint64_t new_addr,
                                       size_t buffer_bytes,
                                       void* external_opaque,
                                       grt_release_fn_t external_release_fn);

// Updates a root PatchParam slot address after validating against the slot's recorded minimum
// required byte span. On error, prior binding stays intact so the graph remains launchable.
// If external_release_fn != NULL, pins external_opaque across every launch using this binding.
int32_t grt_graph_set_addr_checked(grt_graph_t* graph,
                                   grt_addr_t param,
                                   uint64_t new_addr,
                                   size_t buffer_bytes,
                                   void* external_opaque,
                                   grt_release_fn_t external_release_fn);

// Low-overhead PatchSlot hot-patch & launch for caller-managed Eager op templates
// (validates graph ownership + GraphExec alignment contract; caller handles buffer tracking).
int32_t grt_stream_require_aligned(grt_context_t* ctx, grt_addr_t addr, size_t alignment);
int32_t grt_graph_set_addr_raw(grt_graph_t* graph, grt_addr_t param, uint64_t new_addr);
int32_t grt_graph_launch_raw(grt_context_t* ctx, grt_graph_t* graph);

// Core L1 Compute Stream primitives (GEMM / 2D EDMA; Eager & Capture).
typedef struct grt_gemm_params_t {
  grt_addr_t addr_a;
  grt_addr_t addr_b;
  grt_addr_t addr_c;
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t dtype_in;     // grt_dtype_t
  uint32_t dtype_out;    // grt_dtype_t
  uint32_t trans_b;      // 0 or 1
  uint32_t relu;         // 0 or 1
  uint32_t accumulate;   // 0 or 1
  uint32_t batch;        // >= 1
  int64_t stride_a;      // < 0 => contiguous default
  int64_t stride_b;      // < 0 => contiguous default
  int64_t stride_c;      // < 0 => contiguous default
  uint32_t lda;          // 0 => contiguous default
  uint32_t ldb;          // 0 => contiguous default
  uint32_t ldc;          // 0 => contiguous default
  uint32_t geometry;     // 0=Auto, 1=4xh, 2=2xh, 3=2xw, 4=4xw
  uint8_t fp8_bias_a;
  uint8_t fp8_bias_b;
  uint8_t fp8_bias_out;
  uint8_t reserved;
} grt_gemm_params_t;

typedef struct grt_edma_copy_2d_params_t {
  grt_addr_t dst;
  grt_addr_t src;
  uint32_t row_bytes;
  uint32_t rows;
  uint32_t dst_stride;   // 0 => row_bytes
  uint32_t src_stride;   // 0 => row_bytes
} grt_edma_copy_2d_params_t;

int32_t grt_stream_gemm(grt_context_t* ctx, const grt_gemm_params_t* params);
int32_t grt_stream_edma_copy(grt_context_t* ctx, grt_addr_t dst, grt_addr_t src, size_t bytes);
int32_t grt_stream_edma_copy_2d(grt_context_t* ctx, const grt_edma_copy_2d_params_t* params);

int32_t grt_graph_set_addr(grt_graph_t* graph, grt_addr_t param, uint64_t new_addr);

int32_t grt_graph_set_srf(grt_graph_t* graph, grt_patch_slot_t slot, uint32_t new_val);

int32_t grt_graph_set_edma_bytes(grt_graph_t* graph,
                                 grt_patch_slot_t slot,
                                 size_t actual_bytes);

int32_t grt_graph_set_comm_slices(grt_graph_t* graph,
                                  grt_patch_slot_t slot,
                                  const size_t* send_bytes,
                                  const size_t* recv_bytes);

uint64_t grt_graph_slot_required_bytes(const grt_graph_t* graph, grt_addr_t param);

int32_t grt_graph_launch(grt_context_t* ctx, grt_graph_t* graph);

int32_t grt_graph_stats(const grt_graph_t* graph, grt_graph_stats_t* out_stats);
int32_t grt_graph_sram_promotion_stats(const grt_graph_t* graph,
                                       grt_graph_sram_promotion_stats_t* out_stats);
int32_t grt_graph_fusion_stats(const grt_graph_t* graph,
                               grt_graph_fusion_stats_t* out_stats);

void grt_graph_destroy(grt_graph_t* graph);

// =============================================================================
// Minimal Multi-Card Scale-Up Communicator (Demand-Driven TP Path)
// =============================================================================

int32_t grt_comm_create(grt_context_t* ctx,
                        uint32_t rank,
                        uint32_t world_size,
                        grt_oob_allgather_fn_t oob_fn,
                        void* oob_user_ctx,
                        grt_comm_t** out_comm);

void grt_comm_destroy(grt_comm_t* comm);

int32_t grt_comm_register_buffer(grt_comm_t* comm,
                                 uint64_t dev_addr,
                                 size_t bytes);

int32_t grt_comm_unregister_buffer(grt_comm_t* comm,
                                   uint64_t dev_addr);

// Returns 1 if [dev_addr, dev_addr + bytes) falls within a collectively registered buffer
// on `comm`, else 0.
int32_t grt_comm_is_registered(const grt_comm_t* comm,
                               uint64_t dev_addr,
                               size_t bytes);

// BF16 Sum AllReduce on ctx's Compute Stream (works identically in Eager and outer
// grt_capture_begin/end GraphExec capture with PatchParam hot-patching and automatic
// managed-buffer lifetime / readback completion tracking).
int32_t grt_comm_all_reduce_bf16_sum(grt_comm_t* comm,
                                     grt_context_t* ctx,
                                     grt_addr_t send_addr,
                                     grt_addr_t recv_addr,
                                     size_t count);

// Pure RDMA-Write (red_op=0) + 24-TPC canonical ascending-rank FP32 reduction on ctx's
// Compute Stream (is_fp32 == 0 -> BF16, is_fp32 != 0 -> FP32; works in Eager & Capture).
int32_t grt_comm_all_reduce_deterministic_fp32(grt_comm_t* comm,
                                               grt_context_t* ctx,
                                               grt_addr_t send_addr,
                                               grt_addr_t recv_addr,
                                               size_t count,
                                               uint32_t is_fp32);

int32_t grt_comm_reduce_scatter_deterministic_fp32(grt_comm_t* comm,
                                                   grt_context_t* ctx,
                                                   grt_addr_t send_addr,
                                                   grt_addr_t recv_addr,
                                                   size_t recv_count,
                                                   uint32_t is_fp32);

// =============================================================================
// Cross-Stream Events & Fork-Join Compute || Comm Overlap (Eager & Capture)
// =============================================================================
// Works identically in Eager mode and inside grt_capture_begin() .. grt_capture_end():
//   1. grt_event_record_compute(ctx, &ev_fork)
//   2. grt_comm_wait_event(comm, ev_fork)
//   3. grt_comm_all_reduce_bf16_sum_on_comm_stream(comm, ctx, send, recv, count)
//   4. grt_event_record_comm(comm, &ev_join)
//   5. ... independent Compute ops on ctx run concurrently with NIC ...
//   6. grt_stream_wait_event(ctx, ev_join)
int32_t grt_event_record_compute(grt_context_t* ctx, grt_event_t** out_event);
int32_t grt_event_record_comm(grt_comm_t* comm, grt_event_t** out_event);
int32_t grt_stream_wait_event(grt_context_t* ctx, const grt_event_t* event);
int32_t grt_comm_wait_event(grt_comm_t* comm, const grt_event_t* event);
int32_t grt_event_sync(const grt_event_t* event);
// Non-blocking completion check; returns 1 if complete (materializing any pending async D2H
// up to this event), 0 if still in flight, or a negative grt_status_t error code.
int32_t grt_event_query(const grt_event_t* event);
void grt_event_destroy(grt_event_t* event);

// BF16 Sum AllReduce on comm's dedicated logical Comm stream (canonical in-place only).
// Supports Eager async Compute || Comm overlap and Fork-Join single-graph capture
// (when comm is attached via grt_comm_wait_event() during active capture on ctx).
int32_t grt_comm_all_reduce_bf16_sum_on_comm_stream(grt_comm_t* comm,
                                                    grt_context_t* ctx,
                                                    grt_addr_t send_addr,
                                                    grt_addr_t recv_addr,
                                                    size_t count);

// BF16 Sum ReduceScatter (`send` holds world_size * recv_count BF16 elements; `recv` receives
// this rank's `recv_count`-element reduced shard). Works in Eager and outer Capture on either
// Compute (`on_comm_stream == 0`) or logical Comm stream (`on_comm_stream != 0`, in-place only).
int32_t grt_comm_reduce_scatter_bf16_sum(grt_comm_t* comm,
                                         grt_context_t* ctx,
                                         grt_addr_t send_addr,
                                         grt_addr_t recv_addr,
                                         size_t recv_count,
                                         uint32_t on_comm_stream);

// Pure-byte AllGather (`send` holds `send_bytes` bytes; `recv` receives
// `world_size * send_bytes` bytes ordered by rank). Supports Compute or logical Comm stream.
int32_t grt_comm_all_gather(grt_comm_t* comm,
                            grt_context_t* ctx,
                            grt_addr_t send_addr,
                            grt_addr_t recv_addr,
                            size_t send_bytes,
                            uint32_t on_comm_stream);

// Pure-byte AllToAll (`send` and `recv` each hold `world_size * chunk_bytes` bytes;
// requires disjoint out-of-place buffers on ctx's Compute Stream; Eager & Capture).
int32_t grt_comm_all_to_all(grt_comm_t* comm,
                            grt_context_t* ctx,
                            grt_addr_t send_addr,
                            grt_addr_t recv_addr,
                            size_t chunk_bytes);

// Pure-byte Broadcast (`root` rank broadcasts `total_bytes` bytes at `buf_addr` to all peers).
// Works in Eager and outer Capture on Compute (`on_comm_stream == 0`) or logical Comm stream.
int32_t grt_comm_broadcast(grt_comm_t* comm,
                           grt_context_t* ctx,
                           grt_addr_t buf_addr,
                           size_t total_bytes,
                           uint32_t root,
                           uint32_t on_comm_stream);

// Descriptor-driven variable-length collectives in BYTES (`byte_counts` / `send_bytes` /
// `recv_bytes` have `world_size` entries; zero-length edges and all-zero rounds preserve exact
// completion signals). Pass `slice_slot.patch_id == 0` for static byte arrays, or a valid
// byte-unit `CommSlices` slot during Capture.
int32_t grt_comm_all_gather_v(grt_comm_t* comm,
                              grt_context_t* ctx,
                              grt_addr_t send_addr,
                              grt_addr_t recv_addr,
                              const size_t* byte_counts,
                              uint32_t on_comm_stream,
                              grt_patch_slot_t slice_slot);

int32_t grt_comm_reduce_scatter_v_bf16_sum(grt_comm_t* comm,
                                           grt_context_t* ctx,
                                           grt_addr_t send_addr,
                                           grt_addr_t recv_addr,
                                           const size_t* recv_bytes,
                                           uint32_t on_comm_stream,
                                           grt_patch_slot_t slice_slot);

int32_t grt_comm_all_to_all_v(grt_comm_t* comm,
                              grt_context_t* ctx,
                              grt_addr_t send_addr,
                              grt_addr_t recv_addr,
                              const size_t* send_bytes,
                              const size_t* recv_bytes,
                              uint32_t on_comm_stream,
                              grt_patch_slot_t slice_slot);

// Single-source L1 async Fork-Join collectives (Eager & Capture, including CommSlices slots):
//   Always executes asynchronously on `comm.stream()` and sets `*out_join_event` to a Comm Join
//   event (caller calls `grt_stream_wait_event(ctx, ev)` before consuming results). Sets
//   `*out_join_event = NULL` only for zero-length payloads or AllReduce with `count < world_size`
//   (which cannot shard across ranks for 2-phase In-NIC RS+AG). `reserved_flags` is retained for
//   C11 ABI v20001 compatibility and ignored (pass 0).
int32_t grt_comm_all_reduce_bf16_sum_async(grt_comm_t* comm,
                                           grt_context_t* ctx,
                                           grt_addr_t send_addr,
                                           grt_addr_t recv_addr,
                                           size_t count,
                                           uint32_t reserved_flags,
                                           grt_event_t** out_join_event);

int32_t grt_comm_broadcast_async(grt_comm_t* comm,
                                 grt_context_t* ctx,
                                 grt_addr_t buf_addr,
                                 size_t total_bytes,
                                 uint32_t root,
                                 grt_event_t** out_join_event);

int32_t grt_comm_all_gather_v_async(grt_comm_t* comm,
                                    grt_context_t* ctx,
                                    grt_addr_t send_addr,
                                    grt_addr_t recv_addr,
                                    const size_t* byte_counts,
                                    grt_patch_slot_t slice_slot,
                                    grt_event_t** out_join_event);

int32_t grt_comm_reduce_scatter_v_bf16_sum_async(grt_comm_t* comm,
                                                 grt_context_t* ctx,
                                                 grt_addr_t send_addr,
                                                 grt_addr_t recv_addr,
                                                 const size_t* recv_bytes,
                                                 grt_patch_slot_t slice_slot,
                                                 grt_event_t** out_join_event);

int32_t grt_comm_all_to_all_v_async(grt_comm_t* comm,
                                    grt_context_t* ctx,
                                    grt_addr_t send_addr,
                                    grt_addr_t recv_addr,
                                    const size_t* send_bytes,
                                    const size_t* recv_bytes,
                                    grt_patch_slot_t slice_slot,
                                    grt_event_t** out_join_event);

typedef struct grt_p2p_op_t {
  uint32_t is_recv;  // 0 = Send, 1 = Recv
  uint32_t peer;
  grt_addr_t addr;
  size_t bytes;
  int32_t tag;       // matched strictly per (peer, tag) in FIFO order
  uint32_t reserved; // must be 0
} grt_p2p_op_t;

typedef struct grt_p2p_work_t grt_p2p_work_t;

// Asynchronous batched point-to-point RDMA (pure byte transport; zero global barrier).
// Only participating ranks need to call this function. Sets `*out_join_event` to a Comm
// Join event when remote transfers executed on `comm.stream()`, or NULL for empty/self-only.
int32_t grt_comm_p2p_batch_async(grt_comm_t* comm,
                                 grt_context_t* ctx,
                                 const grt_p2p_op_t* ops,
                                 size_t count,
                                 grt_event_t** out_join_event);

// Non-blocking P2P batch submission returning an independent-progress `grt_p2p_work_t` handle.
// Safe for reverse-order tags across separate non-coalesced send/recv calls as well as batches.
int32_t grt_comm_p2p_batch_submit(grt_comm_t* comm,
                                  grt_context_t* ctx,
                                  const grt_p2p_op_t* ops,
                                  size_t count,
                                  grt_p2p_work_t** out_work);
int32_t grt_p2p_work_is_completed(grt_p2p_work_t* work, int32_t* out_completed);
int32_t grt_p2p_work_is_success(grt_p2p_work_t* work, int32_t* out_success);
int32_t grt_p2p_work_wait_compute(grt_p2p_work_t* work, grt_context_t* ctx);
int32_t grt_p2p_work_wait_host(grt_p2p_work_t* work);
void grt_p2p_work_destroy(grt_p2p_work_t* work);

// =============================================================================
// Zero-Stall Hardware Completion-Group Timestamp Profiler
// =============================================================================

typedef enum grt_prof_category_t {
  GRT_PROF_OTHER = 0,
  GRT_PROF_MME = 1,
  GRT_PROF_TPC = 2,
  GRT_PROF_EDMA = 3,
  GRT_PROF_COMM = 4,
  GRT_PROF_GRAPH = 5,
  GRT_PROF_HOST = 6,
} grt_prof_category_t;

int32_t grt_profiler_set_enabled(grt_context_t* ctx, uint32_t enabled);
int32_t grt_profiler_is_enabled(const grt_context_t* ctx);
int32_t grt_profiler_reset(grt_context_t* ctx);
uint64_t grt_profiler_scope_begin(grt_context_t* ctx,
                                  const char* name,
                                  uint32_t category,
                                  uint64_t flops,
                                  uint64_t hbm_bytes,
                                  uint64_t comm_bytes);
void grt_profiler_scope_end(grt_context_t* ctx, uint64_t handle);
int32_t grt_profiler_export_json(grt_context_t* ctx, char** out_json);
int32_t grt_profiler_empty_report_json(char** out_json);
void grt_profiler_free_string(char* str);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // GAUDIRT_C_API_H_
