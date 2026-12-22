// SPDX-License-Identifier: Apache-2.0
// Silicon regression test for L0-27 / F6 C-ABI contract consistency.
#include "gaudirt/c_api.h"
#include "gaudirt/c_ops.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "FAIL at %s:%d: %s (last_error='%s')\n", __FILE__,         \
              __LINE__, #cond, grt_last_error() ? grt_last_error() : "");        \
      return 1;                                                                  \
    }                                                                            \
  } while (0)

extern "C" void inc_release(void* opaque) {
  int* counter = (int*)opaque;
  (*counter) += 1;
}

int main(int argc, char** argv) {
  uint32_t module_id = 4u;
  if (argc >= 2) {
    module_id = (uint32_t)strtoul(argv[1], NULL, 10);
  }
  printf("=== Test 01 C-ABI Contract (mod=%u) ===\n", module_id);

  CHECK(grt_c_api_version() == GRT_C_API_VERSION);
  CHECK(grt_default_data_sram_capacity() == 46ull * 1024ull * 1024ull);

  grt_context_t* ctx = NULL;
  CHECK(grt_context_create(module_id, NULL, NULL, NULL, &ctx) == GRT_OK);
  CHECK(ctx != NULL);
  grt_sram_code_pool_stats_t cp_st;
  memset(&cp_st, 0, sizeof(cp_st));
  CHECK(grt_context_sram_code_pool_stats(NULL, &cp_st) == GRT_ERR_INVALID_ARG);
  CHECK(grt_context_sram_code_pool_stats(ctx, NULL) == GRT_ERR_INVALID_ARG);
  CHECK(grt_context_sram_code_pool_stats(ctx, &cp_st) == GRT_OK);
  CHECK(cp_st.capacity_bytes == 2u * 1024u * 1024u);
  CHECK(grt_context_sram_capacity(ctx) <= grt_default_data_sram_capacity());

  // 1. Zero-length copy/memset calls accept null device/host pointers uniformly
  //    and invoke supplied pin release callbacks exactly once on GRT_OK.
  int pin_count = 0;
  CHECK(grt_copy_h2d(ctx, 0ull, NULL, 0u) == GRT_OK);
  CHECK(grt_copy_d2h(ctx, NULL, 0ull, 0u) == GRT_OK);
  CHECK(grt_copy_h2d_async(ctx, 0ull, NULL, 0u) == GRT_OK);
  CHECK(grt_copy_d2h_async(ctx, NULL, 0ull, 0u, &pin_count, inc_release) == GRT_OK);
  CHECK(pin_count == 1);
  CHECK(grt_copy_h2d_pinned_async(ctx, 0ull, 0ull, 0u, &pin_count, inc_release) == GRT_OK);
  CHECK(pin_count == 2);
  CHECK(grt_copy_d2h_pinned_async(ctx, 0ull, 0ull, 0u, &pin_count, inc_release) == GRT_OK);
  CHECK(pin_count == 3);
  CHECK(grt_copy_h2d_pinned_async_v2(ctx, 0ull, 0ull, 0u, &pin_count, inc_release) == GRT_OK);
  CHECK(pin_count == 4);
  CHECK(grt_copy_d2h_pinned_async_v2(ctx, 0ull, 0ull, 0u, &pin_count, inc_release) == GRT_OK);
  CHECK(pin_count == 5);
  CHECK(grt_memset_u32(ctx, 0ull, 0x12345678u, 0u) == GRT_OK);
  CHECK(grt_copy_d2d(ctx, 0ull, 0ull, 0u) == GRT_OK);

  // Non-zero length with null device address still fails with GRT_ERR_INVALID_ARG.
  uint32_t word = 0u;
  CHECK(grt_copy_h2d(ctx, 0ull, &word, sizeof(word)) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_d2h(ctx, &word, 0ull, sizeof(word)) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_h2d_async(ctx, 0ull, &word, sizeof(word)) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_d2h_async(ctx, &word, 0ull, sizeof(word), &pin_count, inc_release) ==
        GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_h2d_pinned_async_v2(ctx, 0ull, 0x1000ull, 4u, &pin_count, inc_release) ==
        GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_d2h_pinned_async_v2(ctx, 0x1000ull, 0ull, 4u, &pin_count, inc_release) ==
        GRT_ERR_INVALID_ARG);
  CHECK(pin_count == 5);  // error must NOT invoke pin release callback
  CHECK(grt_memset_u32(ctx, 0ull, 0u, 4u) == GRT_ERR_INVALID_ARG);

  // 2. grt_context_poll_completed_seq() clears stale grt_last_error() on entry.
  CHECK(grt_last_error() != NULL && grt_last_error()[0] != '\0');
  (void)grt_context_poll_completed_seq(ctx);
  CHECK(grt_last_error() == NULL || grt_last_error()[0] == '\0');

  // 3. grt_copy_d2d rejects 64-bit overflow and distinct overlapping ranges;
  //    accepts identical self-copy and adjacent disjoint copies.
  grt_buffer_t* buf = NULL;
  CHECK(grt_buffer_alloc(ctx, 8192u, &buf) == GRT_OK);
  const uint64_t base = grt_buffer_addr(buf);
  CHECK(base != 0ull);
  CHECK(grt_copy_d2d(ctx, UINT64_MAX - 15ull, base, 32u) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_d2d(ctx, base, UINT64_MAX - 15ull, 32u) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_d2d(ctx, UINT64_MAX - 15ull, UINT64_MAX - 15ull, 32u) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_d2d(ctx, base + 16u, base, 64u) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_d2d(ctx, base, base + 16u, 64u) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_d2d(ctx, base, base, 64u) == GRT_OK);

  uint32_t src_host[16];
  uint32_t dst_host[16];
  for (int i = 0; i < 16; ++i) {
    src_host[i] = 0xA5000000u + (uint32_t)i;
    dst_host[i] = 0u;
  }
  CHECK(grt_copy_h2d(ctx, base, src_host, sizeof(src_host)) == GRT_OK);
  CHECK(grt_copy_d2d(ctx, base + 64u, base, 64u) == GRT_OK);  // adjacent disjoint
  CHECK(grt_copy_d2h(ctx, dst_host, base + 64u, sizeof(dst_host)) == GRT_OK);
  CHECK(memcmp(src_host, dst_host, sizeof(src_host)) == 0);

  // 4. grt_sram_prefetch does not double-count sram.used() in capture peak_capture_sram_bytes.
  size_t mark = 0u;
  CHECK(grt_sram_mark(ctx, &mark) == GRT_OK);
  CHECK(grt_capture_begin(ctx) == GRT_OK);
  grt_addr_t src_ref = {base, 0ull, 0u, 0ll};
  uint64_t sram_addr = 0ull;
  CHECK(grt_sram_prefetch(ctx, src_ref, 4096u, 256u, &sram_addr) == GRT_OK);
  CHECK(sram_addr != 0ull);
  const uint64_t used_after = grt_context_sram_used(ctx);
  CHECK(used_after >= 4096u);
  grt_graph_t* g = NULL;
  CHECK(grt_capture_end(ctx, &g) == GRT_OK);
  grt_graph_stats_t stats;
  memset(&stats, 0, sizeof(stats));
  CHECK(grt_graph_stats(g, &stats) == GRT_OK);
  CHECK(stats.peak_capture_sram_bytes == used_after);
  grt_graph_destroy(g);
  CHECK(grt_sram_restore(ctx, mark) == GRT_OK);

  // 5. grt_context_pin_external on idle context commits & releases cleanly.
  CHECK(grt_context_sync(ctx) == GRT_OK);
  CHECK(grt_context_pin_external(ctx, 0ull, &pin_count, inc_release) == GRT_OK);
  CHECK(grt_context_sync(ctx) == GRT_OK);
  CHECK(pin_count == 6);
  // Mismatched capture_id fails without invoking release callback.
  CHECK(grt_context_pin_external(ctx, 999ull, &pin_count, inc_release) == GRT_ERR_INVALID_ARG);
  CHECK(pin_count == 6);

  // 6. Staged async H2D (immediate submit, >4 MiB rejected), explicit batch H2D,
  //    and unpinned async D2H (>0 rejected without calling release_fn).
  CHECK(grt_copy_h2d_async_max_bytes() == 4u * 1024u * 1024u);
  CHECK(grt_copy_d2h_async(ctx, dst_host, base, sizeof(dst_host), &pin_count, inc_release) ==
        GRT_ERR_UNSUPPORTED);
  CHECK(pin_count == 6);  // GRT_ERR_UNSUPPORTED must NOT invoke release_fn
  CHECK(grt_copy_h2d_async(ctx, base, src_host, 4u * 1024u * 1024u + 64u) ==
        GRT_ERR_UNSUPPORTED);
  // Overflow & overlapping destinations in explicit batch rejected atomically.
  CHECK(grt_copy_h2d_batch_async(ctx, NULL, 1u) == GRT_ERR_INVALID_ARG);
  CHECK(grt_copy_h2d_batch_async(ctx, NULL, 0u) == GRT_OK);
  uint32_t batch_a[16], batch_b[16], batch_out[32];
  for (uint32_t i = 0; i < 16u; ++i) {
    batch_a[i] = 0x11000000u + i;
    batch_b[i] = 0x22000000u + i;
  }
  memset(batch_out, 0, sizeof(batch_out));
  grt_h2d_copy_desc_t bad_overlap[2] = {
      {base + 256u, batch_a, sizeof(batch_a)},
      {base + 256u + 16u, batch_b, sizeof(batch_b)},
  };
  CHECK(grt_copy_h2d_batch_async(ctx, bad_overlap, 2u) == GRT_ERR_INVALID_ARG);
  grt_h2d_copy_desc_t good_batch[3] = {
      {base + 256u, batch_a, sizeof(batch_a)},
      {0ull, NULL, 0u},  // zero-length skipped
      {base + 256u + sizeof(batch_a), batch_b, sizeof(batch_b)},
  };
  CHECK(grt_copy_h2d_batch_async(ctx, good_batch, 3u) == GRT_OK);
  // Single staged async H2D immediately submits; mutate caller buffer right after return.
  uint32_t staged_src[16];
  for (uint32_t i = 0; i < 16u; ++i) staged_src[i] = 0x77000000u + i;
  CHECK(grt_copy_h2d_async(ctx, base + 512u, staged_src, sizeof(staged_src)) == GRT_OK);
  memset(staged_src, 0xEE, sizeof(staged_src));
  CHECK(grt_copy_d2h(ctx, batch_out, base + 256u, sizeof(batch_out)) == GRT_OK);
  CHECK(memcmp(batch_out, batch_a, sizeof(batch_a)) == 0);
  CHECK(memcmp(batch_out + 16, batch_b, sizeof(batch_b)) == 0);
  uint32_t staged_out[16];
  memset(staged_out, 0, sizeof(staged_out));
  CHECK(grt_copy_d2h(ctx, staged_out, base + 512u, sizeof(staged_out)) == GRT_OK);
  for (uint32_t i = 0; i < 16u; ++i) CHECK(staged_out[i] == 0x77000000u + i);

  // 7. Real v2 pinned async H2D -> D2H round-trip with prepared no-throw wait & pin release,
  //    plus grt_host_unregister_v3 and grt_context_close_v2.
  void* hp_src = NULL;
  void* hp_dst = NULL;
  uint64_t va_src = 0ull;
  uint64_t va_dst = 0ull;
  grt_host_mapping_t* hm_src = NULL;
  grt_host_mapping_t* hm_dst = NULL;
  CHECK(grt_host_alloc_pinned(ctx, 4096u, &hp_src, &va_src, &hm_src) == GRT_OK);
  CHECK(grt_host_alloc_pinned(ctx, 4096u, &hp_dst, &va_dst, &hm_dst) == GRT_OK);
  uint32_t* ps = (uint32_t*)hp_src;
  uint32_t* pd = (uint32_t*)hp_dst;
  for (uint32_t i = 0; i < 1024u; ++i) {
    ps[i] = 0x5A000000u ^ (i * 2654435761u);
    pd[i] = 0u;
  }
  CHECK(grt_copy_h2d_pinned_async_v2(ctx, base, va_src, 4096u, &pin_count, inc_release) == GRT_OK);
  CHECK(grt_copy_d2h_pinned_async_v2(ctx, va_dst, base, 4096u, &pin_count, inc_release) == GRT_OK);
  CHECK(grt_context_sync(ctx) == GRT_OK);
  CHECK(pin_count == 8);
  CHECK(memcmp(ps, pd, 4096u) == 0);
  // 8. v20007 contracts: grt_copy_h2d_batch_async_max_descs, prepare_op/commit_op/abort_op,
  //    grt_host_unregister_v3 (immediate GRT_OK must not fire on_done), and grt_context_close_v2.
  CHECK(grt_copy_h2d_batch_async_max_descs(NULL) == 0u);
  const size_t max_descs = grt_copy_h2d_batch_async_max_descs(ctx);
  CHECK(max_descs > 0u);
  {
    grt_buffer_t* b2 = NULL;
    CHECK(grt_buffer_alloc(ctx, 4096u, &b2) == GRT_OK);
    const grt_operand_span_t rd = {{base, 0ull, 0u, 0ll}, 256u};
    const grt_operand_span_t wr = {{grt_buffer_addr(b2), 0ull, 0u, 0ll}, 256u};
    grt_context_lock(ctx);
    CHECK(grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_OK);
    CHECK(grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_ERR_INVALID_ARG);
    grt_context_abort_op(ctx);
    CHECK(grt_context_prepare_op(ctx, &rd, 1u, &wr, 1u, 0u) == GRT_OK);
    CHECK(grt_stream_edma_copy(ctx, wr.addr, rd.addr, 256u) == GRT_OK);
    CHECK(grt_context_commit_op(ctx) == GRT_OK);
    grt_context_unlock(ctx);
    uint32_t tmp_out[64] = {0};
    CHECK(grt_copy_d2h(ctx, tmp_out, grt_buffer_addr(b2), sizeof(tmp_out)) == GRT_OK);
    CHECK(memcmp(tmp_out, ps, sizeof(tmp_out)) == 0);
    grt_buffer_free(b2);
  }
  grt_context_t* retained = NULL;
  CHECK(grt_context_retain(ctx, &retained) == GRT_OK);
  uint32_t cs_ret = 0u;
  CHECK(grt_context_close_v2(retained, &cs_ret) == GRT_OK);
  CHECK(cs_ret == GRT_CLOSE_STATE_HANDLE_RELEASED_OPEN);
  int unreg_cb_calls = 0;
  CHECK(grt_host_unregister_v3(
            hm_src, &unreg_cb_calls,
            [](void* p, uint32_t) { ++(*static_cast<int*>(p)); }) == GRT_OK);
  CHECK(unreg_cb_calls == 0);
  CHECK(grt_host_unregister_v3(NULL, NULL, NULL) == GRT_OK);
  grt_host_free_pinned(hm_dst);

  // Verify grt_capture_record_sram_bytes rejects non-capturing context.
  CHECK(grt_capture_record_sram_bytes(NULL, 64u) == GRT_ERR_INVALID_ARG);
  CHECK(grt_capture_record_sram_bytes(ctx, 64u) == GRT_ERR_INVALID_ARG);

  grt_buffer_free(buf);
  CHECK(grt_context_close_v2(NULL, NULL) == GRT_OK);
  uint32_t cs_final = 0u;
  CHECK(grt_context_close_v2(ctx, &cs_final) == GRT_OK);
  CHECK(cs_final == GRT_CLOSE_STATE_CLOSED_CLEAN);
  printf("=== TEST 01 C-ABI CONTRACT PASSED ===\n");
  return 0;
}
