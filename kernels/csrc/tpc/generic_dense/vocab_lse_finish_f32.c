// SPDX-License-Identifier: Apache-2.0
// Finish pass of the head's log-probability: per row, the chosen logit (the
// argmax value the head's greedy token came from) and log(sum(exp(x))).
//
// The parts pass wrote, per (part, lane), the maximum of its slice and the sum
// of exp(x - maximum) over it. The row's logsumexp is
//   max + log(sum_parts sum_lanes part_sum * exp(part_max - max)).
// Scalar per-row arithmetic: 1536 part values at most, once per step.

// Natural log, pure VPU: exponent from the bit pattern, log(m) for m in [1, 2)
// as 2*atanh((m-1)/(m+1)) with the same odd series the shared safe-log uses.
static inline float tpc_scalar_log_f32(float x) {
  if (x != x || x == 0.0f) return -1.f / 0.f;
  if (x < 0.0f) return -1.f / 0.f;
  union {
    float f;
    int i;
  } bits;
  bits.f = x;
  const int exponent = ((bits.i >> 23) & 0xff) - 127;
  bits.i = (bits.i & 0x007fffff) | 0x3f800000;
  const float m = bits.f;
  const float s = (m - 1.0f) / (m + 1.0f);
  const float s2 = s * s;
  float poly = 1.0f / 11.0f;
  poly = poly * s2 + 1.0f / 9.0f;
  poly = poly * s2 + 1.0f / 7.0f;
  poly = poly * s2 + 1.0f / 5.0f;
  poly = poly * s2 + 1.0f / 3.0f;
  poly = poly * s2 + 1.0f;
  return 2.0f * s * poly + (float)exponent * 0.6931471805599453f;
}

static inline float tpc_scalar_exp_f32(float x) {
  if (x != x) return x;
  const float xc = s_f32_max(s_f32_min(x, 88.37626266f), -103.97207708f);
  const int ni = s_convert_f32_to_i32(xc * 1.4426950408889634f, SW_RHNE);
  const float nf = s_convert_i32_to_f32(ni, SW_RHNE);
  const float r = xc - nf * 0.693145751953125f - nf * 1.428606765330187e-6f;
  const float r2 = r * r, r4 = r2 * r2;
  const float p = (1.0f + r) + r2 * (0.5f + 0.1666666716337204f * r) +
                  r4 * (0.0416666679084301f +
                        (0.008333333767950535f + 0.0013888889225199819f * r) * r);
  union {
    float f;
    int i;
  } scale;
  scale.i = (ni + 127) << 23;
  return p * scale.f;
}

void main(tensor part_max, tensor part_sum, tensor chosen_logit, tensor logsumexp, int parts) {
  int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  for (int row = begin[0]; row < end[0]; ++row) {
    float maximum = -1.f / 0.f;
    for (int part = 0; part < parts; ++part) {
      int5 at = {0, part, row, 0, 0};
      maximum = s_f32_max(maximum, s_f32_ld_g(gen_addr(at, part_max)));
    }
    float total = 0.0f;
    for (int part = 0; part < parts; ++part) {
      int5 at = {0, part, row, 0, 0};
      const float part_value = s_f32_ld_g(gen_addr(at, part_max));
      const float part_total = s_f32_ld_g(gen_addr(at, part_sum));
      total += part_total * tpc_scalar_exp_f32(part_value - maximum);
    }
    int5 out = {0, row, 0, 0, 0};
    s_f32_st_g(gen_addr(out, chosen_logit), maximum);
    s_f32_st_g(gen_addr(out, logsumexp), maximum + tpc_scalar_log_f32(total));
  }
}
