# 工程探索笔记（Notebook）

> 本文件是 `docs/DESIGN.md` 与 `docs/gaudi2-pitfalls.md` 之前的**探索缓冲区**（定位与纪律见 [AGENTS.md](../AGENTS.md) 第四节）。记录尚未定稿或待进一步验证的硬件摸底、ISA 线索、数值模拟与发散构想；每条明确区分 `[已实测]`、`[模拟]` 与 `[推断/待测]`，结论收敛后升格迁入正式文档并清理旧条目。

---

## 已升格归档记录

- **MXFP4 / FP8-MME / VPU 硬件摸底、MME 奇 `total_n_tiles` 双核均衡、`{N/2, K, E}` + `UNPCK_4_TO_8` 4D 视图、`shuffle.u8` 死 `income`、零 BF16 `FP8_143` MoE（MXFP4 & Block-FP8 统一）与 24-core Virtual-Tile 调度**：全部验证并落地，已升格迁入 [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md)（Pitfall #21–#22）与 [docs/DESIGN.md](DESIGN.md)（L1 MME / L2 MoE / Stage 2.5b 验收表）。
- **Gaudi2 MME `FP8_143` 23-bit IEEE FP32 EU 累加器实卡探针、同核 `st_tnsr` → `ld_g` 乱序陷阱、SOB 分级预扫 (`moe_mxfp4_scan_scales`) + 4-op/12-op IEEE-143 次正规数完整保留、Block-FP8 `2*smax` 溢出与 `rcp(2^127)` DAZ 防护及全线单次舍入 FP8 量化**：全部实卡闭环，已升格迁入 [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md)（Pitfall #23）与 [docs/DESIGN.md](DESIGN.md)。
- **Round 1 大批量 `tile_m / V_max` 解耦 + 24 核 `O(P/24)` 基数分桶路由 + 空块早退 (`053331d`)、Step 3a 零溢出 Phase 3 布局/算子剪枝 (`d285686`) 与 Step 3b 热 SRAM（权重双槽 + 元数据/缩放） / 冷 HBM（线性流激活）双域工作区**：已实卡闭环并升格至 [docs/DESIGN.md](DESIGN.md)（`T=4096` MXFP4 自然 `4.59 ms / 67.88T`、偏斜 `5.29 ms / 58.83T`，`T=8192` 自然 `8.70 ms / 71.60T`；`T=1024/2048` 零 HBM 工作区全驻 SRAM）。
- **Stage 2.5b 封板（L1 带行距矩阵视图 `lda`/`ldb`/`ldc`、真原地 `causal_conv1d_{prefill,update}`、统一 `delta_rule_recurrent` Scalar GDN & PerKey KDA、`DeltaRulePlan` + 48 MiB SRAM 2×MME Scalar WY Chunked Prefill `C=64`、`tpc-clang` 嵌套菱形与原地乱序 Pitfall #24、`s_f32_ld_g` vs `v_f32_ld_tnsr_partial_b` 12.1× HBM 标量 MSHR 陷阱 Pitfall #25）**：全部 Mod 2 实卡闭环（`72/72` 0-LUT ELF、`14/14` CTest PASS），已升格迁入 [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md)（Pitfall #24–#25）与 [docs/DESIGN.md](DESIGN.md)（Stage 2.5b **Done**）。
- **自研四层 `Gaudi2VliwAsm` 零 `tpc-clang` 直接 VLIW 汇编与 Codegen 后端（Layer 0 256b/128b 压缩与内联小常量编码、Layer 1a 精确硬件计分板与 `loop` 守卫、Layer 1b `VliwBlock` SSA DAG 4-slot 调度与 Belady-MIN VLM 溢出分配、Layer 2/3 单向量 SSA 0-LUT 数学原语与谓词化 `2×` 展开单循环、以及 `st_l_v` 提前 2 拍读 VRF / `ld_l_v` 5 拍硬件延迟 Pitfall #26）**：全部 Mod 2 实卡闭环（`GaudiRT` `14/14` CTest PASS、`FlashInferGaudi` `2/2` CTest + `24/24` pytest PASS 含真实 Layer 0 0 bit diff，ABBA 稳态快于 `tpc-clang -O2` **`1.36×–2.90×`**，冷 JIT 提速 **`71×–143×`**），已升格迁入 [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md)（Pitfall #26）与 [docs/DESIGN.md](DESIGN.md)。

---

## 1. 待探索候选线索 `[推断/待测]`

1. **大批量 MoE 下一步（Step 2 & Step 4）实卡基线拆账** `[已实测基线 + 待测]`:
   - Step 3 实卡 X-ray 揭示的核心硬件结论：`act_f32_to_fp8` 在大批量下为 VPU 计算受限（`1.04 ms` HBM vs `1.21 ms` SRAM），把 `B` 从 `64` 缩到 `8` 硬塞 `chunk_gu/dn` 进 SRAM 反而令 `scatter` 因 `out_acc` RMW 与标量加载暴涨至 `3.11 ms`（整块 `+1.06 ms` 变慢）；而保持 `B=64` 仅把 `w_slot0/1 + 元数据/scales` 留 SRAM（`~26.6 MiB`）即可吃掉并发 HBM 争用与每行 scale 重载，整块 `T=4096` 降至 `4.59 ms (67.88T)` 自然 / `5.29 ms (58.83T)` 偏斜。
   - 当前 `4.59 ms` 剩余关键路径拆账：Phase 2 约 `3.65 ms`（其中 `act` `~1.0 ms`、MME 230 tile `~1.28 ms`（含 102 空 tile 约 `0.55 ms`）、`scatter` `~1.0–1.2 ms`）+ Router/Phase 1 约 `0.9 ms`；下一步：① BF16 Virtual-Tile 路由统一；② 对 `act` / `scatter` / MME 关键路径做跨块 overlap（需先核准 TPC 与 MME 资源互斥，并以 ABBA 实测验收）。
2. **按需延后的线性注意力 / 槽位扩展** `[待真实负载驱动]`：PerKey KDA WY 分块 prefill（逐 K 衰减需保留在 K 维求和内）、通用槽池操作（如 `mamba_slot_op` / 批量搬槽，待真实 L3 调用方确定 `a←b, b←a` 与重复目标槽语义后定稿）。
3. **Stage 3 Scale-Up RDMA (`Comm`)**：裸金属 `libibverbs` / `libhbldv` + NIC ARC 队列 + EDMA 归约的零 `libhcl.so` 原型与小包延迟地板摸底。
