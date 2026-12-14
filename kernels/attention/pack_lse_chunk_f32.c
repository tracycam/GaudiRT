// SPDX-License-Identifier: Apache-2.0
// Chunk-Batched 24-Core LSE Unpacker: packs per-core 256B-isolated SRAM LSE vectors
// produced by 24-core attention softmax across a chunk of tiles into contiguous HBM out_lse.
//   lse_sram : {64, num_tiles * cores_per_tile * spc} FP32 (in 48 MiB SRAM)
//   out_lse  : {total_rows} FP32                           (contiguous HBM output)
//
// Each 1D work unit owns one 64-row slab (256B cache-line isolated across cores).
void main(tensor lse_sram, tensor out_lse,
          int total_rows, int tile_rows, int box_r, int cores_per_tile, int spc) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int num_slabs = (total_rows + 63) >> 6;
  const int s_end = s_i32_min(end[0], num_slabs);
  const uint64 lid = read_lane_id_4b_b();

  for (int s = beg[0]; s < s_end; ++s) {
    const int r0 = s << 6;
    const int rem = s_i32_min(64, total_rows - r0);
    int tk = r0 / tile_rows;
    int lr = r0 - tk * tile_rows;
    int cc = lr / box_r;
    int ic = lr - cc * box_r;
    float64 out_v = (float64)0.0f;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < rem; ++i) {
      const int slot = (tk * cores_per_tile + cc) * spc + (ic >> 6);
      const int lane = ic & 63;
      const float val = s_f32_ld_g(gen_addr((int5){lane, slot, 0, 0, 0}, lse_sram));
      out_v = v_f32_sel_eq_u32_b(lid, (unsigned)i, (float64)val, out_v);
      ++lr;
      ++ic;
      if (lr == tile_rows) {
        lr = 0;
        ++tk;
        cc = 0;
        ic = 0;
      } else if (ic == box_r) {
        ic = 0;
        ++cc;
      }
    }
    if (rem == 64) {
      v_f32_st_tnsr((int5){r0, 0, 0, 0, 0}, out_lse, out_v);
    } else {
      v_f32_st_tnsr_partial((int5){r0, 0, 0, 0, 0}, out_lse, out_v, (char)(rem - 1), 0);
    }
  }
}
