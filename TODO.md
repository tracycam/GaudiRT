# 通用索引原语的确定性、资源边界和真机吞吐

先验证正确性和确定性，再衡量真实负载延迟、吞吐与显存。

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| I1 SIMD 整数位置生成 | 128K 逐项一致，消除前缀扫描，低于原 5.08 ms | [x] | c124260、a89c059 | int32 和 int64 各 4.23、8.17 µs，无临时张量 |
| I2 并行稳定选择 | 2K、16K、128K 的 K=512 低于 402、2767、21698 µs，含并列值和尾块对拍 | [x] | 7ba6fca、9d95145 | 27.46、54.68、169.81 µs，128K 单行 2 MiB SRAM |
| I2b 整数宽度转换 | 128K 避免步长 EDMA，低于原窄转换 109 µs，逐位对拍 | [x] | c787178、9e5ddc6 | 5.87 µs，18 个硅片用例通过 |
| I2d 并行分页索引 | 消除单行串行 gather，逐槽对拍 | [x] | 244225b、e252953 | 跨步读取、间接寻址逐项通过，共 21 项设备测试 |
| R1 选择和捕获资源 | 每批预留，零工作区可执行，128K 小 K 与大 K 真机对拍 | [x] | 825de83 | UBSan 5 项通过，128K 选 32 约 118 µs，零 SRAM 逐项一致 |
| R4 BF16 并行选择 | 128K 选 512 低于 21.63 ms，值与原始下标逐项一致 | [x] | bfb1111 | 163 µs，37 项设备回归通过 |

## 原生 FP8 Linear

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| F2 清除逐次展开权重的 UE8M0 Linear | 删除 BF16 权重展开及对应接口，构建回归通过，原生 FP8 投影逐项对拍 | [x] | 20b1bb8 | 删除旧算子与 AOT 内核，UBSan 5/5、Release 8/8。K=5120、N=1792 单行 SRAM 为 24832 字节。 |
| F3 以一次 FP8 MME 同时计算 BF16 激活主值和残差 | 同形状对拍原始 BF16 路径和单份 FP8，检查最大误差、相对 L2、SRAM 和回放耗时，禁止回写 HBM 中间结果 | [x] | 20b1bb8 | 合并投影 M=1 从 25.595 降至 13.570 µs，M=512 从 45.130 降至 39.230 µs。物理 M 翻倍，N=512 单独投影在 M=512 增加 4.40 µs。 |

## 原生单平面 W8A8 与执行边界审计

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| W1 原生输入、单平面矩阵乘与输出 | 物理 M 等于逻辑 M，原生输入零拆分，工作区每行 4N 字节加对齐，动态输入与原生输入逐项对拍 | [x] | 380f47d、78f3b67 | N=1792、K=5120 单行动态 12544 B，原生 7168 B。动态 M=512 从 39.145 降至 31.115 µs，M=1 收益未分辨。相关算子返回实际 SRAM 预留 |
| W2 归并 Argmax 工作区 | 仅 L2 选择 SRAM 布局，隐式 HBM 临时分配为零，显式工作区可用 | [x] | 7cf3b28 | 151936 列 BF16，1 行从 12.18 降至 9.18 µs，32 行从 68.655 降至 65.415 µs。原生写最终索引宽度 |
| W3 设备变长行写入 | 每批 0 次主机回读，至多 4 次 TPC 发射，验证空段、跨行、图回放和 128K 行宽实测 | [x] | 837faa1 | SRAM 内转换和前缀扫描，3 或 4 次 TPC。单卡 70 段变长回放通过，128K 行宽 48 行中位 17.98 µs |
| W4 分块尺度原生矩阵乘 | 消除按 M 切引擎的分支，完整 K 块一次批量 GEMM，128×128 真实权重各档延迟与当前路径对照，独立参考与回放 | [x] | 4e73b88 | N=12288、K=4096，M=1/16/128/512 分别 41.81/69.83/374.08/1362.10 µs。与旧路径最大差 0.00006104。主机 UBSan 5/5，构建检查 8/8 |

## Phase A/B/C：图对齐契约、变长写入收敛与通用演进

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| A1 图级地址对齐契约 | 引入 `require_aligned` / `try_require_aligned`，按 `PatchSlot` 合并同余偏移并在 `set_addr()` 原子校验，清除 `ops.cpp` / `ops_indexing.cpp` 全部散落对齐判断 | [x] | ce09da0 | 已新增 `SlotAlignmentConstraint` 同余合并与 `require_aligned`/`try_require_aligned`，清除 14 处散落判断与 `fixed_line_aligned`。Mod 4 真机验证：`row_scatter_` 动态 `PatchSlot` 走 24 核并行（`32×512` 图回放中位 17.15 µs），未对齐重绑定在 `set_addr()` 原子拒收；Release 8/8 主机+ELF、8/8 真机测试通过 |
| A2 变长行写入整数与工作区收敛 | `row_span_scatter` 校验 `int64` 行号高字并直接以 VRF 寄存器融合 `int64 -> int32` 窄化，零 `src` SRAM 临时区，至多 3 次 TPC 发射 | [x] | fb8a431 | `row_span_scatter.c` 已校验 `row_hi != 0` 并以 VRF 原地窄化 `src_i64`（移除 `4*count` SRAM 与 `index_cast`，恒定 3 次 TPC）。Mod 4 真机验证：`int64` 高字溢出跳过精确，128K×48 行图回放中位 23.62 µs |
| A4 通用底层算子补齐（位运算、OCP FP8 转换与 N-D 跨步拷贝） | 补齐 32/64 位整数移位、0-LUT 位精确 OCP E4M3FN↔FP32 转换及通用跨步搬运 | [~] | 87aaaeb、7e753fa | 审计复现标量实现性能不合格：`strided_copy_nd`（0.87 GB/s）导致 `8112×1014×8` 退化 96.6×，`fp8_e4m3fn_cast` 512×5120 耗时 7.87 ms；拆入 P0/P1 原语重构门禁 |
| R5 P0 256B-SIMD 批量转置与跨步代价收敛 | 将 `tpc_transpose_64x64_u32` 推广为 1B/2B/4B/8B/16B `transpose_batched`（整缓存行读写，目标 ≥80–150 GB/s）与小 M 合并写 `transpose_packed_u32`，删除标量 `strided_copy_nd`，与 5×EDMA 做真机 ABBA 对照 | [x] | d9016fd | 已删除 `strided_copy_nd.c`，新增 `transpose_batched_{u16,u32,u64,u128}` 与 `transpose_packed_u32`（支持 `M∈{2,4,8,16,32}`）。Mod 4 实测 `tpc=1`：`BF16 1024×256×8` `49.22 µs`（170.4 GB/s，快于旧 EDMA 10.3×）、`1024×257×8` `48.63 µs`（173.2 GB/s，快于退化版 200×）、`1024×1014×8` `119.32 µs`（278.5 GB/s，快 321×）、`8112×1014×8` `709.84 µs`（370.8 GB/s，快于退化版 427× / 旧 EDMA 4.4×）、`FP32 8109×1014×8` `3.20 ms`（164.5 GB/s） |
| R6 P1 向量化 OCP FP8 转换与单发射索引原语 | `fp8_e4m3fn_cast` 改为 64-lane SIMD 整行访存（512×5120 `< 0.3 ms`，100% 逐位一致）；新增单发射 24-TPC `searchsorted`（含 IEEE `NaN` 归末）与 `scatter_axis`（任意轴单发射，零主机循环） | [x] | d9016fd | Mod 4 实测：`fp8_e4m3fn_cast` 256/256 + 100,025/100,025 逐位一致，`512×5120` `7.87 ms → 54.34 µs`（快 144.8×）；`searchsorted` `N=16/8192/131072` 恒定 `tpc=1`（33.3/136.0/206.7 µs），显式有序指令修好 `f32/bf16` NaN；`scatter_axis` `outer=1..512` 恒定 `tpc=1`；主机 CTest 8/8、真机 `test_01..08` 全过 |
| R7 向量化 64 位整数、单发射块收集/行广播与稀疏注意力宽分块 | `i64_binary`/`i64_cmp` 升级为 64-lane 256B-SIMD（零标量 HBM 读写）；新增单发射 24-TPC `gather_axis_block` 与 `bcast_row_u64`；`sparse_kv_attention_sram` 双缓冲 `tile_t` 上限提至 64 | [x] | bb507ba | Mod 4 实测：53M `i64_cmp` `267 → 2.12 ms`（126×，425 GB/s）；`[7291,7291]` 因果掩码 `267.2 → 3.37 ms`（79.2×）；424 MB `int64` 行广播 `54.37 → 0.41 ms`（131.8×，`tpc=1`）；`[7291,912,8]` 块收集 `226.1 → 18.7 ms`（12.1×，`tpc=1`）；稀疏注意力宽分块 `1,914 → 1,240 ms`（1.54×）；主机 CTest 8/8 全过 |
| B1.0 零停顿硬件物理账单采集器 | 引入 Completion-Group 硬件时间戳采集器，零主机同步统计 MME / TPC / EDMA / RDMA / Host 气泡及单图回放分段耗时 | [x] | d19fa07 | 实测 `hw_timestamps_overflow=0`，8K Prefill 与并发 Decode 图回放主机气泡 0.7%–8.6%，完整输出引擎占比与按算子/通信段拆账 |
| B1.1-B1.3 Q-Block 滑窗 MME、分块 LSE 稀疏注意力、单发射基数 TopK 与 SIMD 原语 | 提供通用 `sliding_window_attention_sram`、`sparse_kv_attention_sram` 分块 LSE 合并、融合 `weighted_relu_reduce`、单发射 24-TPC Nassimi-Sahni 基数 `topk(sorted=False)` 与 SIMD `stream_mix`/布尔/小 K 归约 | [x] | 73f788d | 零模型硬编码；单卡 CTest 8/8 通过；上层 8K Prefill 吞吐较 R7 提升 +46%–+63%（MME 占比提至 52.4%–63.6%，滑窗/稀疏注意力与 `stream_mix`/`topk` 耗时大幅收敛） |
| B2-P0 多引擎重叠与屋顶线物理利用率采集器 | 校准 `profiler.cpp`：为 Compute Stream 与 Comm Stream 分别记录独立硬件区间 `[start_ns, end_ns]`，实测 Compute/Comm 重叠时间与未隐藏通信时间（Exposed Comm）；补齐核心算子 `flops` 与必要理论 `hbm_bytes`（动态间接访存显式标 `DynamicUnknown`，严禁以池容量替代），分别输出 MME 有效算力利用率、TPC 访存效率、HBM 有效带宽与 NIC 有效带宽 | [x] | 0b649aa、d78933d、87a924a、7ae8e04 | 已落地 `HbmBytesMode` 三态（`DenseDescriptor`/`ExactHint`/`DynamicUnknown`，覆盖分页索引、动态切分、变长 EDMA、动态路由 MoE、量化查表与 Phase-2 MoE 权重库，存在未知项时 `accounting_complete=false`、`achieved_gbps=null`）、`pdma_tx2`（slot 14 零引擎硬件时间戳）直测 Compute‖NIC 物理交集 `length(C∩N)` 与图内纯 MME 归因 `mme_kernel_util_pct`；主机 Debug+UBSan 5/5、真机 Release `test_00_*` 8/8 与 1/2 卡门禁全过 |
| B2.0 通用流式原语（动态区间搬运 / 结合扫描 / 轴向归约） | 新增 `slice_copy_dynamic`（读设备标量 `(offset, size)` 仅搬有效行，越界/0 行安全裁剪）、`scan_last_dim`（通用结合前缀扫描 `+`/`*`/`max`）与 `reduce_axis`（任意轴 `sum`/`min`/`max`/`prod`）；**门禁**：零主机循环、零主机同步、24 核满宽 SIMD、中间态驻留 SRAM，允许必要多阶段硬件 SOB 衔接，以真实尺寸延迟与有效带宽验收 | [x] | a3b6c67 | 已落地 3 个 0-LUT 256B-SIMD 原语；Mod 4 实测逐位一致：`slice_copy_dynamic` `4096×4096` BF16 `39.59 µs`（1,694.9 GB/s，69% 峰值），`scan_last_dim` 65536 多块 SRAM 与 `reduce_axis` 2 阶段全通 |
| B2.1 参数化动态图（含空操作完成契约）+ 描述符变长 RDMA | 在 `AddrPatch`/`SrfPatch` 之上新增严格拓扑不变且**完成信号/依赖契约不变**的 `EdmaBytesSlot`（`actual_bytes==0` 仍保证 `sig_inc_value` 与 Virtual SOB 一致，绝不粗暴覆写无信号 `PACKET_NOP`）与 `CommSliceSlot`（纯搬运统一以字节与容量上限为单一契约，空边/全空维持全 rank 一致的 `exp_p1` 与 `LongSO` 完成语义）；基于 `hbl_transport`/`write_wqe` 实现变长 `all_gather_v`/`reduce_scatter_v`/`all_to_all_v`（全支持 `comm.stream()` 异步 SOB）：明确区分**任意合法字节布局搬运**、**硬件 In-NIC `BF16 SUM` 规约**、**必需 `int32/int64/fp32` `SUM/MIN/MAX` 显式设备规约计划**，无需求组合入口直接拒绝 | [x] | 2d02883、612eaf4 | `CommSliceArg`/`CommSliceSlot` 及纯搬运变长集体通信全链收口为字节单一真源与 `unit_bytes` LCM 对齐 + `grt_capture_comm_slice_bounds` 统一容量校验，根治 8 字节动态少传一半；4 卡 Mod 4–7 100× `0`/非`0` 交替零死锁，4 MiB AR `0.088 ms`（66.6 GB/s）、16 MiB `0.273 ms`（85.8 GB/s），单图 `AR 88µs ‖ GEMM 15µs` 墙钟 `0.090 ms`；UBSan 5/5、Release 8/8 全过 |
| B2.3 可组合分页流式打分、块规约与确定性选择 | 新增通用可组合原语（按设备 `page_table` + `seq_lens` 在 SRAM 内分块算分，单遍按需输出紧凑块级 `block_max` 摘要与/或确定性平局序的流式 Top-K，支持 `activation ∈ {None, ReLU}` 与可选头权重，零 `[B, max_seq_len]` HBM 全量得分物化）；短/长上下文（`1..128K`）单图逐位对拍通过 | [x] | fd3f6a4、8416307、ea5f3e6、5e8b51d | 落地 0-LUT 内核并修 `-fno-builtin` 陷阱 #30；下沉设备侧 $L \le K$（含 `bmax_skip_threshold`）零打分短路（128K 单图 `L=128/512` 降至 `B=1: 21.8–24.5 µs`、`B=16: 12.8–15.3 µs`，对比原 `122–212 µs`）；去除尾部 `-inf` 全宽填充并新增真 $O(\text{row\_len})$ `row_topk_dynamic`；落地 48 MiB SRAM 双缓冲 MME 分块 $QK^T$ 路径与单一真源分派 `should_use_paged_score_mme()`（有界/定宽池 `16×16384: 3,260 → 619 µs`、`16×131072: 25.59 → 4.75 ms`，快 `1.92×–6.42×`）；UBSan 5/5、Release 8/8 全过 |
| C1 稳定版本化 C-ABI 与跨机通信扩展 | L2 算子与规划器通过版本化 C-ABI 暴露，解除跨仓锁步编译；评估 Scale-Out | [ ] | — | 规划中 |

## Phase D：根除工程债、QMAN 硬件谓词与物理上限跃迁

| 步骤编号与内容 | 预期目标与判据 | 完成情况 | Commit ID | 实际效果（实测数据与代价） |
| :--- | :--- | :---: | :---: | :--- |
| D0.1 L1 定长通信全字节契约、物理策略收口与动态槽位异步正交 | 将定长 `all_gather`/`all_to_all`/`broadcast` 统一为字节接口并消除 `int64 -> 2×int32` 拆分需求；将 64 KiB 小包直投策略收口至 L1 单一真源；打通 `CommSliceSlot` 热修补与 `comm.stream()` 异步 Fork-Join 正交组合（含 2 卡物理重叠门禁） | [x] | 00f83c8、6d16b97 | 定长集体通信收口为字节单一契约，64 KiB 小包直投收口至 L1 单一真源，`CommSliceSlot` + `*_v_async` 硬件 Fork-Join 正交通过；同步加固 `moe_router_topk` 256B 对齐与缓存行分片（`6d16b97`）；主机 Debug+UBSan 5/5、Release `test_00_*` 8/8、单卡 MoE 回归、2 卡动态异步物理重叠与 8 卡整模 Pass 1/2 账单全过 |
| D1.1 L0 原生 QMAN 硬件谓词（`PredBlock`）与统一 MME 索引/空专家跳过 | 在 L0 封装 `PACKET_LOAD_AND_EXE` 32 位硬件谓词（内置退出前全归零尾声，免疫硅片陷阱 #24）与冒险感知；**连根拆除 `max_cols > 16384` 经验阈值、TPC 硬算 $QK^T$ 平行路径与伪通用参数**，统一走 SRAM 双缓冲 MME + 硬件谓词；接入 `moe.cpp` 硬件跳过空专家（`<0.5 µs`、0 HBM） | [x] | a67a060、7adf4eb、ac2dd39、ff091f4、7a25147 | 落地 L0 QMAN 32 位硬件谓词（`PredicateRef`+`comp_pred_id`）、`CoreRange`、`ComputeDcore0` 128 专属管线 SOB + 26 监视器零 ARC 停顿内联围栏与前瞻增量/谓词 WREG，并沉淀硬件陷阱 #34；连根删除 `paged_score_topk_chunk.c`、`should_use_paged_score_mme()` 与 `bmax_skip_threshold`，统一收口为单主干 SRAM MME + 硬件谓词流式 Top-K（Mod 4 128K 单图：`B=1 L=1/128/512/16K/128K` `36.7/37.5/40.2/280.8/1528.4 µs`，`B=16 L=1/128/512/16K/128K` `58.2/58.4/60.2/820.4/5873.4 µs`，长上下文较旧 TPC 提速 `4.0×–4.37×`）；`HybridMme` 全链路接入 `moe_chunk_pred_prep` + 分块/子组/溢出硬件谓词（Mod 4 `test_07` 全过：`BlockFP8` 稀疏 `1.68×`/空 EP `9.58×`，`MXFP4` 稀疏 `1.60×`/空 EP `7.81×`，`BF16` 空 EP `6.99×`，`T=4096 MXFP4 4.44 ms / 70.17 TFLOPS`）；UBSan 5/5、Release 8/8、`test_11` 4/4 全过 |
| D1.2 L0/L1 硅片提效（SRAM 屏障、子核切分、纯写 FP32 归约与去 `SW_LINEAR`） | 启用 `tpc_barrier_in_sram`；L0 支持 TPC `CoreRange` 子核切分与 MME 真并行；L1 增加纯 RDMA-Write (`red_op=0`) + 24-TPC 确定性 FP32 归约与 RDMA 窗口 SRAM 权重预取；`codegen.cpp` 与 VLIW 融合内核移除非必要 `SW_LINEAR` 并做反汇编/ABBA 验收 | [x] | 27a18df、a401758 | 实证确认 SCAL `:/default.json` 已开启 `"tpc_barrier_in_sram": true`，`CoreRange` 子核切分已于 D1.1 落地；`27a18df` 清除 `codegen.cpp`（`CastBf16`/`CastFp16` 与纯 16 位加载/存储及交错尾掩码）与全部纯 BF16 通道独立 AOT 内核（`causal_conv1d_{prefill,update,verify}`、`rms_norm_gated_bf16`、`gated_norm_residual_bf16`、`stream_mix` op0/1/sum_sq、`fp8_row_quant_bf16`、`moe_quant_bf16_to_fp8_ovf`、`moe_router_gemv_t1_bf16`）中的非必要 `SW_LINEAR`，`tpc-clang -S` 反汇编确认目标内核 `unpack/pack/mov_dg` 全归零，Mod 4 `test_06/07/08` 全过；`a401758` 落地 `ReduceMode::DeterministicFp32` + 原生 `DType::FP32` 纯写 RDMA (`red_op=0`) + 24-TPC 升序 FP32 归约 VLIW 核（任意 `count>=1` 含标量 `<W`）、`Stream::prefetch_to_sram` 与对应 C-ABI；2/4 卡 `test_10_stage3_comm_multicard` 全过：全 rank×10 轮×Eager/Graph/PatchSlot 0 位差（4 卡 16 MiB FP32 AR `321.1 µs`，8 MiB SRAM 权重预取完全隐藏于 4 MiB AR 窗口 `ABBA seq=118.6 vs ovl=118.0 µs`）；UBSan 5/5、Release 8/8 全过 |
| D2.1 存算正交低比特 KV SRAM Loader（`FP8_143` / `MXFP4 e2m1`） | 在统一 SRAM Loader 层实现 `BF16`/`FP8_143`/`MXFP4` 在线解包（MME/Softmax 计算核零改动）；分项验收容量、HBM 流量、解包开销与精度 | [ ] | — | 待执行 |
| D2.2 双引擎混合 MoE（冷 TPC `pk256` ∥ 热 2×MME）与 2-VPU MXFP4 解码 | 升级 MXFP4 解压为 2-VPU 精确路径；新增寄存器内 `pk256` TPC GEMV 承担小 token 冷专家，由统一屋顶线规划器与 2×MME 并发执行 | [ ] | — | 待执行 |
| D2.3 设备侧融合 Radix Top-K/Top-P 采样与标量统计原语 | 单核实现设备侧 Radix Top-K/Top-P 过滤、确定性采样与 12B 标量统计输出（`next_token`/`chosen_logit`/`logsumexp`），彻底消除大词表主机回传 | [ ] | — | 待执行 |
