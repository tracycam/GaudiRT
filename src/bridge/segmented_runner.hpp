// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bucket_program.hpp"
#include "communicator.hpp"

#include <ATen/core/Tensor.h>
#include <c10/util/intrusive_ptr.h>
#include <synapse_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace gaudirt::generic {

class SegmentOutputPool {
 public:
  struct Frame {
    uint64_t generation;
    synStreamHandle stream;
    bool busy = false;
    BucketProgram::ReusableOutputs outputs;
    std::vector<at::Tensor> values;
    std::vector<at::Tensor> pending_collectives;
    std::vector<size_t> uses;
    std::vector<at::Tensor> arguments;
  };
  Frame* acquire(uint64_t generation, synStreamHandle stream);
  void release(Frame* frame);
  bool trim();

 private:
  std::mutex mutex_;
  std::vector<std::unique_ptr<Frame>> frames_;
};

enum class SegmentViewKind { feature, reshape, transpose };

struct SegmentView {
  SegmentView(SegmentViewKind kind, std::vector<int64_t> arguments)
      : kind(kind), arguments(std::move(arguments)) {}
  SegmentViewKind kind;
  std::vector<int64_t> arguments;
};

struct SegmentRoute {
  SegmentRoute(bool input, size_t index, std::vector<SegmentView> views)
      : input(input), index(index), views(std::move(views)) {}
  bool input;
  size_t index;
  std::vector<SegmentView> views;
};

// Runs a DAG-scheduled sequence of independent FX programs, stateful attention
// operators, and split-phase HCCL collectives (CollectiveStart / CollectiveWait).
class SegmentedRunner {
 public:
  explicit SegmentedRunner(size_t input_count);
  std::vector<size_t> add_program(std::shared_ptr<BucketProgram> program, std::vector<size_t> inputs,
                                  std::vector<SegmentRoute> outputs, int64_t program_inputs = -1);
  size_t add_attention(std::vector<size_t> inputs, int64_t head_dim, double scale,
                       double softcap = 0.0, int64_t sliding_window = -1);
  uint32_t add_collective_start(uint32_t comm_id, CollectiveKind collective_kind,
                                size_t input_slot, bool dynamic_output);
  size_t add_collective_wait(uint32_t coll_id);
  size_t add_gather_rows(size_t source_slot, size_t index_slot);
  size_t add_causal_conv1d_update(size_t x_slot, size_t conv_state_slot, size_t weight_slot,
                                  int64_t bias_slot, size_t indices_slot,
                                  bool apply_silu, int64_t pad_slot_id);
  size_t add_causal_conv1d_fn(size_t x_slot, size_t conv_state_slot, size_t weight_slot,
                              int64_t bias_slot, size_t query_start_loc_slot,
                              size_t cache_indices_slot, size_t has_initial_state_slot,
                              bool apply_silu, int64_t pad_slot_id);
  size_t add_gdn_recurrent(size_t q_slot, size_t k_slot, size_t v_slot,
                           size_t a_slot, size_t b_slot, int64_t alog_slot, int64_t dt_bias_slot,
                           size_t query_start_loc_slot, size_t cache_indices_slot,
                           size_t has_initial_state_slot, size_t ssm_state_slot,
                           double q_scale, double gate_lower_bound = 0.0);
  size_t add_gdn_attn(size_t mixed_qkv_slot, size_t conv_state_slot, size_t weight_slot,
                      int64_t bias_slot, size_t a_slot, size_t b_slot,
                      int64_t alog_slot, int64_t dt_bias_slot,
                      size_t query_start_loc_slot, size_t cache_indices_slot,
                      size_t has_initial_state_slot, size_t ssm_state_slot,
                      int64_t num_k_heads, int64_t num_v_heads,
                      int64_t head_k_dim, int64_t head_v_dim,
                      bool apply_silu, int64_t pad_slot_id,
                      bool is_decode, double q_scale, double gate_lower_bound = 0.0);
  size_t add_sdpa(size_t q_slot, size_t k_slot, size_t v_slot, int64_t mask_slot,
                  bool is_causal, bool has_scale, double scale, bool enable_gqa,
                  bool is_seq_first = false);
  size_t add_sdpa_with_sink(size_t q_slot, size_t k_slot, size_t v_slot, size_t sinks_slot,
                            int64_t mask_slot, bool is_causal, bool has_scale, double scale,
                            bool enable_gqa, bool is_seq_first = false);
  size_t add_block_sparse_sdpa(size_t q_slot, size_t k_slot, size_t v_slot, size_t idx_slot,
                               int64_t block_size, bool has_scale, double scale, bool use_fp8,
                               bool is_seq_first = false);
  size_t add_block_topk(size_t scores_slot, int64_t k);
  size_t add_pooled_kv_topk(size_t q_slot, size_t k_slot, int64_t bias_slot,
                            int64_t block_size, int64_t k_sel, double keep_ratio,
                            bool is_seq_first = false);
  void set_outputs(std::vector<size_t> outputs);
  void bind_static(const std::vector<size_t>& slots, const std::vector<at::Tensor>& inputs);
  std::vector<at::Tensor> run(const std::vector<at::Tensor>& inputs) const;
  std::vector<at::Tensor> run_bound(const std::vector<at::Tensor>& inputs) const;
  using SegmentTrace = std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>, uint64_t>;
  using TracedResult = std::pair<std::vector<at::Tensor>, std::vector<SegmentTrace>>;
  TracedResult run_traced(const std::vector<at::Tensor>& inputs, const std::vector<size_t>& traced) const;
  TracedResult run_bound_traced(const std::vector<at::Tensor>& inputs, const std::vector<size_t>& traced) const;
  using ProfiledResult = std::pair<std::vector<at::Tensor>, std::vector<double>>;
  ProfiledResult run_profiled(const std::vector<at::Tensor>& inputs, const std::vector<uint64_t>& events) const;
  ProfiledResult run_bound_profiled(const std::vector<at::Tensor>& inputs, const std::vector<uint64_t>& events) const;

  using ScheduleItem = std::tuple<std::string, uint32_t, bool>;
  std::vector<ScheduleItem> schedule_summary() const;

 private:
  struct ProgramStep {
    std::shared_ptr<BucketProgram> program;
    std::vector<SegmentRoute> routes;
    std::vector<bool> reusable_outputs;
    size_t program_input_count = 0;
    std::vector<bool> program_trusted;
  };
  struct AttentionStep {
    int64_t head_dim = 0;
    double scale = 0.0;
    double softcap = 0.0;
    int64_t sliding_window = -1;
  };
  struct CollectiveStartStep {
    uint32_t coll_id = 0;
    uint32_t comm_id = 0;
    CollectiveKind collective_kind = CollectiveKind::AllReduce;
    bool dynamic_output = false;
    bool reusable_collective = false;
    bool use_comm_stream = false;
  };
  struct CollectiveWaitStep {
    uint32_t coll_id = 0;
    uint32_t comm_id = 0;
    bool use_comm_stream = false;
  };
  struct GatherRowsStep {};
  struct CausalConv1dUpdateStep {
    bool has_bias = false;
    bool apply_silu = true;
    int64_t pad_slot_id = 0;
  };
  struct CausalConv1dFnStep {
    bool has_bias = false;
    bool apply_silu = true;
    int64_t pad_slot_id = 0;
  };
  struct GDNRecurrentStep {
    bool has_decay_params = false;
    double q_scale = 1.0;
    double gate_lower_bound = 0.0;
  };
  struct GDNAttnStep {
    bool has_bias = false;
    bool has_decay_params = false;
    int64_t num_k_heads = 1;
    int64_t num_v_heads = 1;
    int64_t head_k_dim = 1;
    int64_t head_v_dim = 1;
    bool apply_silu = true;
    int64_t pad_slot_id = 0;
    bool is_decode = false;
    double q_scale = 1.0;
    double gate_lower_bound = 0.0;
  };

  struct SdpaStep {
    bool has_mask = false;
    bool is_causal = false;
    bool has_scale = false;
    double scale = 0.0;
    bool enable_gqa = false;
    bool is_seq_first = false;
  };

  struct SdpaWithSinkStep {
    bool has_mask = false;
    bool is_causal = false;
    bool has_scale = false;
    double scale = 0.0;
    bool enable_gqa = false;
    bool is_seq_first = false;
  };

  struct BlockSparseSdpaStep {
    int64_t block_size = 128;
    bool has_scale = false;
    double scale = 0.0;
    bool use_fp8 = true;
    bool is_seq_first = false;
  };

  struct BlockTopkStep {
    int64_t k = 1;
  };

  struct PooledKvTopkStep {
    bool has_bias = false;
    int64_t block_size = 128;
    int64_t k_sel = 0;
    double keep_ratio = 0.0;
    bool is_seq_first = false;
  };

  using StepPayload = std::variant<
      ProgramStep, AttentionStep, CollectiveStartStep, CollectiveWaitStep,
      GatherRowsStep, CausalConv1dUpdateStep,
      CausalConv1dFnStep, GDNRecurrentStep, GDNAttnStep, SdpaStep, SdpaWithSinkStep, BlockSparseSdpaStep,
      BlockTopkStep, PooledKvTopkStep>;

  struct CollectiveDescriptor {
    uint32_t comm_id = 0;
    CollectiveKind kind = CollectiveKind::AllReduce;
    size_t src_slot = 0;
    size_t start_step_index = 0;
    bool dynamic_output = false;
    bool waited = false;
  };

  struct Instruction {
    std::vector<size_t> inputs;
    std::vector<bool> trusted;
    std::vector<size_t> outputs;
    StepPayload payload;
  };

  size_t push_single_output_step(std::vector<size_t> inputs, StepPayload payload, const char* context);

  TracedResult execute(const std::vector<at::Tensor>& inputs, const std::vector<bool>& trace,
                       const std::vector<synEventHandle>* events = nullptr, std::vector<double>* host_ms = nullptr,
                       bool bound = false) const;
  TracedResult traced(const std::vector<at::Tensor>& inputs, const std::vector<size_t>& traced, bool bound) const;
  ProfiledResult profiled(const std::vector<at::Tensor>& inputs, const std::vector<uint64_t>& events, bool bound) const;

  size_t input_count_;
  size_t slots_;
  std::vector<Instruction> instructions_;
  std::vector<CollectiveDescriptor> collectives_;
  std::vector<bool> trusted_slots_;
  std::vector<size_t> outputs_;
  std::vector<size_t> uses_;
  std::vector<size_t> static_slots_;
  std::vector<c10::weak_intrusive_ptr<at::TensorImpl, at::UndefinedTensorImpl>> static_inputs_;
  std::vector<size_t> dynamic_slots_;
  std::shared_ptr<SegmentOutputPool> output_pool_;
};

}  // namespace gaudirt::generic
