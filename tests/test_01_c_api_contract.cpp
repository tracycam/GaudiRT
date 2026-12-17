// SPDX-License-Identifier: Apache-2.0
// Silicon regression test for L0-27 / F6 C-ABI contract consistency.
#include "gaudirt/c_api.h"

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

  grt_context_t* ctx = NULL;
  CHECK(grt_context_create(module_id, NULL, NULL, NULL, &ctx) == GRT_OK);
  CHECK(ctx != NULL);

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

  // 6. Real v2 pinned async H2D -> D2H round-trip with prepared no-throw wait & pin release.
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
  grt_host_unregister(hm_src);
  grt_host_free_pinned(hm_dst);

  grt_buffer_free(buf);
  grt_context_destroy(ctx);
  printf("=== TEST 01 C-ABI CONTRACT PASSED ===\n");
  return 0;
}
