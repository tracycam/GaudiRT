# 工程探索笔记（Notebook）

> 本文件是 `docs/DESIGN.md` 与 `docs/gaudi2-pitfalls.md` 之前的**探索缓冲区**（定位与纪律见 [AGENTS.md](../AGENTS.md) 第四节）。记录尚未定稿或待进一步验证的硬件摸底、ISA 线索、数值模拟与发散构想；每条明确区分 `[已实测]`、`[模拟]` 与 `[推断/待测]`，结论收敛后升格迁入正式文档并清理旧条目。

---

## 已升格归档记录

- **MXFP4 / FP8-MME / VPU 硬件摸底、MME 奇 `total_n_tiles` 双核均衡、`{N/2, K, E}` + `UNPCK_4_TO_8` 4D 视图、`shuffle.u8` 死 `income`、零 BF16 `FP8_143` MoE（MXFP4 & Block-FP8 统一）与 24-core Virtual-Tile 调度**：全部验证并落地，已升格迁入 [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md)（Pitfall #21–#22）与 [docs/DESIGN.md](DESIGN.md)（L1 MME / L2 MoE / Stage 2.5b 验收表）。
- **Gaudi2 MME `FP8_143` 23-bit IEEE FP32 EU 累加器实卡探针、同核 `st_tnsr` → `ld_g` 乱序陷阱、SOB 分级预扫 (`moe_mxfp4_scan_scales`) + 4-op/12-op IEEE-143 次正规数完整保留、Block-FP8 `2*smax` 溢出与 `rcp(2^127)` DAZ 防护及全线单次舍入 FP8 量化**：全部实卡闭环，已升格迁入 [docs/gaudi2-pitfalls.md](gaudi2-pitfalls.md)（Pitfall #23）与 [docs/DESIGN.md](DESIGN.md)。

---

## 1. 待探索候选线索 `[推断/待测]`

1. **MoE `HybridMme` 进一步下探至 `< 950 µs`（`T=512`）的剩余拆账** `[已实测基线 + 待测]`:
   - 当前 `T=512` MXFP4 (`1,153 µs`) / Block-FP8 (`1,294 µs`) 中，Phase 1 Virtual-Tile 路由 (`~213 µs`) + `8× act_f32_to_fp8` (`~185 µs`) + `8× scatter_fp8` (`~200 µs`) 合计约 `~600 µs` 串行于 24×TPC，无法与 `deq || MME` 重叠；
   - 后续若需继续压榨：可评估将 `vtile_count + assign` 合并、在 `act_f32_to_fp8` / `scatter_fp8` 上消除每块 128E→16E 的 8 次 `out_acc` 全量读写（例如按 `B=8` 或在 `T <= 256` 下单块写 `out`），以及在 `T=1` 把 `up_act + down_acc + group_acc` 压缩 kernel 边界开销（当前 `T=1` 约 `63 µs` vs 纯算子理论地板 `~35–40 µs`）。
2. **Stage 2.5b 剩余算子摸底**：`gdn_recurrent` / `kda_recurrent` / `gdn_wy_*`、原位 `causal_conv1d_fn/update`、`mamba_slot_op` 的 0-LUT VRF 布局与 SRAM 状态驻留。
3. **Stage 3 Scale-Up RDMA (`Comm`)**：裸金属 `libibverbs` / `libhbldv` + NIC ARC 队列 + EDMA 归约的零 `libhcl.so` 原型与小包延迟地板摸底。
