# 工程探索笔记（Notebook）

> 本文件是 `docs/DESIGN.md` 与 `docs/gaudi2-pitfalls.md` 之前的**探索缓冲区**（定位与纪律见 [AGENTS.md](../AGENTS.md) 第四节）。记录尚未定稿或待进一步验证的硬件摸底、ISA 线索、数值模拟与发散构想；每条明确区分 `[已实测]`、`[模拟]` 与 `[推断/待测]`，结论收敛后升格迁入正式文档并清理旧条目。

---

## 已升格归档记录

- **MXFP4 / FP8-MME / VPU 硬件摸底、MME 奇 `total_n_tiles` 双核均衡、`{N/2, K, E}` + `UNPCK_4_TO_8` 4D 视图、`shuffle.u8` 死 `income`、零 BF16 `FP8_143` MoE（MXFP4 & Block-FP8 统一）与 24-core Virtual-Tile 调度**：全部验证并落地，已升格迁入 [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md)（Pitfall #21–#22）与 [docs/DESIGN.md](DESIGN.md)（L1 MME / L2 MoE / Stage 2.5b 验收表）。
- **Gaudi2 MME `FP8_143` 23-bit IEEE FP32 EU 累加器实卡探针、同核 `st_tnsr` → `ld_g` 乱序陷阱、SOB 分级预扫 (`moe_mxfp4_scan_scales`) + 4-op/12-op IEEE-143 次正规数完整保留、Block-FP8 `2*smax` 溢出与 `rcp(2^127)` DAZ 防护及全线单次舍入 FP8 量化**：全部实卡闭环，已升格迁入 [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md)（Pitfall #23）与 [docs/DESIGN.md](DESIGN.md)。
- **Round 1 大批量 `tile_m / V_max` 解耦 + 24 核 `O(P/24)` 基数分桶路由 + 空块早退 (`T=4096` MXFP4 自然 `5.76 ms / 54.07T`、`1.00×` 反量化、偏斜 `6.60 ms / 47.19T`、`1.20×` 反量化，双路由零溢出)**：已落地并升格至 [docs/DESIGN.md](DESIGN.md)。

---

## 1. 待探索候选线索 `[推断/待测]`

1. **大批量 MoE 下一步（Step 2–4）实卡基线拆账** `[已实测基线 + 待测]`:
   - `T=4096` MXFP4 (`5.76 ms` 自然 / `6.60 ms` 偏斜，仍在全 HBM workspace) 中：`128E` FP8 MME 仅 `742 µs`（520T）、`deq` 仅 `609 µs`（SRAM `477 µs`），剩余时间主要落在 HBM 上的 `act_f32_to_fp8`（`~1.20 ms`）、`scatter_fp8`（`~1.1 ms`）、`gather_fp8`（`~0.52 ms`）以及 `102` 个尾部空 MME tile（`~606 µs`）。
   - 下一步顺序：① 独立拆分 `moe.cpp` 与 BF16 Virtual-Tile 路由统一；② 双域工作区（热 SRAM tile + 冷 HBM stream）并对 `mme_zero_overflow==true` 剪除 Phase 3 尾核与 `256 MiB pair_out` 预留；③ 对实卡关键路径定点做跨 chunk overlap。
2. **Stage 2.5b 剩余算子摸底**：`gdn_recurrent` / `kda_recurrent` / `gdn_wy_*`、原位 `causal_conv1d_fn/update`、`mamba_slot_op` 的 0-LUT VRF 布局与 SRAM 状态驻留。
3. **Stage 3 Scale-Up RDMA (`Comm`)**：裸金属 `libibverbs` / `libhbldv` + NIC ARC 队列 + EDMA 归约的零 `libhcl.so` 原型与小包延迟地板摸底。
