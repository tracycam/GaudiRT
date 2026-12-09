<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gaudirt-logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gaudirt-logo-light.svg" />
    <img alt="GaudiRT — CUDA for Gaudi" src="assets/gaudirt-logo-light.svg" width="440" />
  </picture>
</p>

# GaudiRT v2.0

**Zero-Synapse, CUDA-grade bare-metal C++20 runtime for Intel Gaudi2 (HL-225) accelerators.**

`GaudiRT v2.0` replaces the legacy `libSynapse.so` / `libSynapseMme.so` / `libhcl.so` / PyTorch `PrivateUse1` / FX stack with a minimal, orthogonal C++20 runtime linking **only** `libhl-thunk.so` + `libscal.so` + `pthread` — with **zero** vendor or hardware headers leaked into `include/gaudirt/`.

- **Unified CUDA-like `Stream` (Eager + Stream Capture across All 3 Engines)**: Call `stream.gemm(...)` / `stream.tpc(...)` / `stream.edma_copy(...)` / `stream.edma_copy_2d(...)` directly for immediate Eager execution (`~4.3 µs` zero-PDMA for MME/TPC), or wrap the exact same code in `stream.begin_capture()` / `stream.end_capture()` for **`< 0.5 µs`** static graph replay. End-to-end RAII retains in-flight `GraphExec` & `TpcKernel` resources until completion, `~Stream()` drains (or quarantines on fault) before release, `Event` is move-safe, and `Device` enforces exclusive physical SCAL queue ownership.
- **Deterministic 3-Engine Automatic Virtual SOBs + Runtime Alias Guard**: Every op declares explicit memory access (`Read` / `Write` / `ReadWrite`). `Graph::compile()` runs `HazardEngine` (exact interval RAW/WAR/WAW + transitive reduction) to emit minimal delta-encoded hardware Virtual SOBs across **`5×EDMA ↔ 2×MME ↔ 24×TPC`**, while validating unordered cross-domain alias pairs once whenever bound `PatchSlot` addresses change.
- **Race-Free Zero-Recompile Hot Parameter Patching**: Bind dynamic tensor pointers (`param_addr`) and TPC scalar registers (`param_srf`) with per-graph identity at capture time. Immutable ops stay resident in static `base[0]` while only patched ops are snapshotted per `launch()` into the `Stream`'s ring (`host_shared` zero-PDMA ring for MME/TPC: `1.03 µs/run` `set_addr + launch` on a 256-activation graph copying only `1.47 KiB` of `375 KiB`; `hbm_shared` ring for EDMA graphs since Gaudi2 hardware blocks EDMA PCIe access), safe for back-to-back unsynced launches.
- **Full-Silicon Named Multi-Geometry MME Engine**: Table-driven pure C++20 Gaudi2 MME engine (`src/hw/mme_regs.hpp`) supporting all **3 native systolic geometries** (`4w1h` `128×512`, `2w2h` `256×256`, `1w4h` `512×128`) with a Roofline + SB-port auto-picker, symmetric **A-SB / B-SB reuse**, on-chip **K-chunked EU FP32 accumulation** (`K=5120+`), native **3D Batched GEMM** (`OUTER_LOOP`: contiguous, broadcast `stride=0`, arbitrary strided), and **hardware AXI RMW `accumulate=true`** (`BF16`/`FP16`/`FP32`/`FP8_152`, Split-K) — hitting **374.8 TFLOPS BF16 (86.8% peak)**, **784.9 TFLOPS FP8 (90.7% peak)**, and **1.78–2.03 TB/s** LLM decode bandwidth on Mod 2 silicon.
- **5×EDMA Compute Engine + Explicit 48 MiB On-Chip SRAM**: High-bandwidth 1D linear & 2D strided HBM↔SRAM transfers (**881–949 GB/s** across 5 compute EDMAs) combined with deterministic `SramArena` (fail-fast OOM, zero silent HBM spills) for zero-HBM-spill 3-engine SRAM ping-pong pipelines.

> Legacy v1.2 (Synapse / HCL / PyTorch `PrivateUse1` / FX) is archived at git tag `archive/v1.2-synapse`.

---

## Quick Taste

```cpp
#include "gaudirt/gaudirt.hpp"
using namespace gaudirt;

auto dev    = Device::open(2);
auto stream = dev->create_stream(StreamKind::Compute);
auto sram   = dev->sram_arena();
auto k_ep   = TpcKernel::load(*dev, "bf16_scale_bias.o");

SramSlice slot[2] = {sram.alloc(tile_bytes), sram.alloc(tile_bytes)};

stream.begin_capture();
auto x_ptr = stream.param_addr();
auto alpha = stream.param_srf_f32(1.5f);
for (uint32_t t = 0; t < 6; ++t) {
  auto dst = slot[t & 1u];
  stream.gemm({x_ptr + t * tile_a, d_b.dev_addr, dst, tile_m, N, K,
               DType::BF16, DType::BF16, /*trans_b=*/true});
  stream.tpc(k_ep,
             {TensorDesc::read(dst, DType::BF16, {N, tile_m}),
              TensorDesc::write(d_y.dev_addr + t * tile_y, DType::BF16, {N, tile_m})},
             {grid, box, {}, {alpha, SrfArg::f32(-2.25f)}});
}
auto exec = stream.end_capture();  // Auto-emits exact minimal hardware Virtual SOBs!

exec.set_addr(x_ptr, next_x.dev_addr);
exec.set_srf_f32(alpha, 2.25f);
stream.launch(exec);               // Race-free back-to-back launches, zero HBM spill!
stream.sync();
```

---

## Public Headers (`include/gaudirt/` — 100% Pure C++20)

| Header | Role |
| :--- | :--- |
| [gaudirt.hpp](include/gaudirt/gaudirt.hpp) | Umbrella header |
| [types.hpp](include/gaudirt/types.hpp) | `DType`, `Access`, `StreamKind`, `PatchSlot` (graph-scoped), `AddrRef`, `SrfArg` |
| [device.hpp](include/gaudirt/device.hpp) | `Device`, RAII `Buffer` / `HostBuffer`, explicit 48 MiB `SramArena` / `SramSlice` |
| [stream.hpp](include/gaudirt/stream.hpp) | Unified `Stream` (Eager + `begin_capture`/`end_capture` for MME/TPC/5×EDMA + Async PDMA, exclusive queues) & move-safe `Event` |
| [tpc_elf.hpp](include/gaudirt/tpc_elf.hpp) | `tpc-clang` ELF32/ELF64 `.text` + `.tpc_metadata` loader (`load` / `load_bytes`, shared code lifetime) |
| [mme_desc.hpp](include/gaudirt/mme_desc.hpp) | `MmeGeometry` (`Auto`/`4w1h`/`2w2h`/`1w4h`), `select_mme_geometry()`, `GemmParams` (3D BMM, RMW `accumulate`, BF16/FP16/FP8) |
| [graph.hpp](include/gaudirt/graph.hpp) | `TensorDesc`, `TpcLaunchParams`, `EdmaCopy2DParams`, `Graph` (3-engine auto RAW/WAR/WAW Virtual SOBs), `GraphExec` (race-free hot patching) |

Full 4-layer architecture & roadmap: [docs/DESIGN.md](docs/DESIGN.md). Verified hardware/firmware invariants: [docs/gaudi2-pitfalls.md](docs/gaudi2-pitfalls.md).

---

## Building & Running Tests

**Full Gaudi2 device build & silicon tests** (pass `-DGAUDIRT_TEST_MODULE_ID=<id>` to select module, default `2`):
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure -V
```

**Pure-host CI build** (zero Gaudi2 SDK / hardware required; runs header hygiene + numerical/hazard unit tests):
```bash
cmake -S . -B build-host -DGAUDIRT_BUILD_DEVICE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-host -j$(nproc)
ctest --test-dir build-host --output-on-failure -V
```

---

## Verified Silicon Results (HL-225 Mod 2, GCC 15.2 Release, 0 Warnings)

| Test | Scope | Measured Result |
| :--- | :--- | :--- |
| `test_00_clean_public_headers` | Public API hygiene guard (host CI) | Zero vendor/HW/SCAL/hlthunk/Synapse/Torch includes in `include/gaudirt/` |
| `test_00_host_unit` | Strict numerical verifier + `HazardEngine` / alias + atomic `set_addr` + drain quarantine + Stage 2 MME/EDMA unit tests (host CI) | Rejects NaN, off-sample NaN/Inf, near-zero error; verifies same/cross-slot alias, `barrier()`, atomic patch rollback, drain quarantine, all 3 MME geometries, EU 4-bank `roll_accum`, RMW, 3D BMM, 3-engine transitive SOB reduction |
| `test_00_ldd_zero_synapse` | Binary dependency guard | Links only `libhl-thunk.so` + `libscal.so` |
| `test_01_device_pdma` | Host ↔ HBM ↔ 48 MiB SRAM (16 KiB–16 MiB) + queue exclusivity + public/internal DMA interleave + move-safe `Event` + `~Stream()` drain + queue re-acquire | Bit-exact; CCB submit **`0.170 µs/launch`** |
| `test_02_tpc_kernel` | 24×TPC HBM Add + 24×TPC → 48 MiB SRAM → Auto Virtual SOB (1) → 24×TPC (strict full-buffer finite + exact check) | `max_diff = 0`; submit **`0.463 µs`**, HW e2e **`8.836 µs`** |
| `test_03_mme_sram_fused` | BF16 AB/ABT + IEEE FP8 + 6-tile 48 MiB SRAM ping-pong (exact **10** auto-SOBs), strict full-buffer `isfinite` + `atol + rtol*|ref|` | `max_abs = 0.0117`, `max_rel = 0.00375`, `non_finite = 0`; submit **`0.479 µs`**, HW e2e **`22.69 µs`** |
| `test_04_eager_capture_patch` | Zero-PDMA Eager + 3 unsynced hot-patch runs + 256-act mixed graph (`375 KiB` `base[0]` / `1.47 KiB` `base[1]`) + RAII dtor drain + alias/cross-graph/swap guards | Eager `max_abs = 0`, submit **`4.28 µs/op`**; small patched `set+launch` **`2.035 µs`** (`17.22 µs` e2e); 256-act `set+launch` **`1.293 µs`** (`550.0 µs` e2e); all RAII & alias guards PASS |
| `test_05_stage2_mme_edma` (Correctness) | 13/13 Multi-Geometry (`4w1h`/`2w2h`/`1w4h` × `AB`/`ABT` × `BF16`/`FP16`/`FP8_143`/`FP8_152`/`FP32`) + A/B-SB Reuse `K=5120` K-chunking + RMW Split-K + 3D BMM (contiguous/broadcast/strided) + 5×EDMA 1D (`128B..16MiB`) & 2D strided + hot patching + 6-tile **5×EDMA ↔ 2×MME ↔ 24×TPC** double-buffered SRAM ping-pong (26 auto-SOBs, 2.00 MiB SRAM) | All 100% PASS (`non_fin = 0`; 5×EDMA 1D & 2D bit-exact; 3-engine SRAM pipe `max_abs = 0.1445`, `max_rel = 0.00587`) |
| `test_05` MME Roofline (`N=K=5120`, `trans_b=true`) | Decode (`M=1..64`) + Mid (`M=128..512`) + Prefill (`M=1024..2048`) | **BF16**: Decode `4w1h` **`29.0–29.9 µs` (`1.78–1.81 TB/s`**, peak **`2.03 TB/s`**, `2.3×` faster than `1w4h`), Prefill `2w2h` **`374.8 TFLOPS`** (`286.5 µs`, **86.8%** peak); **FP8_143**: Decode `4w1h` **`14.6–15.2 µs` (`1.79–1.81 TB/s`)**, `M=128` **`427.0 TFLOPS`**, Prefill **`770.6–784.9 TFLOPS`** (`136.8–139.3 µs`, **90.7%** peak) |
| `test_05` 5×EDMA Bandwidth | 32 MiB HBM ↔ 48 MiB SRAM across 5 compute EDMAs | **`881.5–913.8 GB/s`** HBM→SRAM, **`876.5–949.4 GB/s`** SRAM→HBM |

---

## License

Apache 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
