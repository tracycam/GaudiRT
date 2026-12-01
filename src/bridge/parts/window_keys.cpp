// SPDX-License-Identifier: Apache-2.0
#include "window_keys.hpp"
#include <climits>
#include <stdexcept>

namespace gaudirt::generic {
// The part owns no intermediate tensor: the pool update is an in-place alias of
// the boundary tensor (`updated` shares the caller's pool slot), so there is
// nothing to place on chip here.
void emit_window_keys(SynapseGraphBuilder& graph,const WindowKeysShape& s,synTensor kv,
                      synTensor seq_slot,synTensor positions,synTensor first_pos,
                      synTensor& pool,synTensor gather_idx,synTensor mask_idx) {
  const bool pow2_window = s.window_size >= 64 && (s.window_size & (s.window_size - 1)) == 0;
  if(!s.tokens || !s.sequences || !s.pool_rows || s.pool_rows>INT_MAX ||
     !s.key_width || (s.key_width%128)!=0 || !pow2_window ||
     s.tokens>INT_MAX-s.window_size || s.sequences>INT_MAX/s.window_size ||
     s.ring_base>s.pool_rows || s.sequences*s.window_size>s.pool_rows-s.ring_base ||
     s.step_base>s.pool_rows || s.tokens>s.pool_rows-s.step_base ||
     !(s.ring_base+s.sequences*s.window_size<=s.step_base || s.step_base+s.tokens<=s.ring_base) ||
     s.pool_input_slot<0 || s.pool_output_slot<0 || s.pool_input_slot==s.pool_output_slot)
    throw std::invalid_argument("invalid window-keys pool shape or alias slots");
  const auto updated=graph.tensor(syn_type_bf16,{s.key_width,s.pool_rows},s.pool_output_slot,s.pool_input_slot);
  struct Parameters {int32_t ring_base,step_base;} params{int32_t(s.ring_base),int32_t(s.step_base)};
  graph.node({"gk_window_keys_bf16_v1",{kv,seq_slot,positions,first_pos,pool},
              {updated,gather_idx,mask_idx},pack_node_params(params)});
  pool=updated;
}
}
