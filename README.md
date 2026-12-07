# GaudiRT v2.0

**Zero-Synapse, CUDA-grade bare-metal C++20 runtime for Intel Gaudi2 (HL-225) accelerators.**

`GaudiRT v2.0` replaces the legacy `libSynapse.so` / `libSynapseMme.so` / `libhcl.so` / PyTorch `PrivateUse1` / FX stack with a minimal, orthogonal C++20 runtime linking **only** `libhl-thunk.so` + `libscal.so` + `pthread` — with **zero** vendor or hardware headers leaked into `include/gaudirt/`.

- **Unified CUDA-like `Stream` (Eager + Stream Capture)**: Call `stream.gemm(...)` / `stream.tpc(...)` directly for **`~4.3 µs`** zero-PDMA Eager execution, or wrap the exact same code in `stream.begin_capture()` / `stream.end_capture()` for **`< 0.5 µs`** static graph replay. End-to-end RAII retains in-flight `GraphExec` & `TpcKernel` resources until completion, `~Stream()` drains before release, `Event` is move-safe, and `Device` enforces exclusive physical SCAL queue ownership.
- **Deterministic Automatic Virtual SOBs + Runtime Alias Guard**: Every op declares explicit memory access (`Read` / `Write` / `ReadWrite`). `Graph::compile()` runs `HazardEngine` (exact interval RAW/WAR/WAW + transitive reduction) to emit minimal delta-encoded hardware Virtual SOBs, while validating unordered cross-domain alias pairs once whenever bound `PatchSlot` addresses change.
- **Race-Free Zero-Recompile Hot Parameter Patching**: Bind dynamic tensor pointers (`param_addr`) and TPC scalar registers (`param_srf`) with per-graph identity at capture time. Immutable ops stay resident in static `base[0]` while only patched ops are snapshotted per `launch()` into the `Stream`'s 8 MiB `host_shared` ring (`1.03 µs/run` `set_addr + launch` on a 256-activation graph copying only `1.47 KiB` of `375 KiB`, safe for back-to-back unsynced launches).
- **Direct MME & 24×TPC Control**: Pure C++20 Gaudi2 MME descriptor engine (`BF16`, `FP16`, native IEEE `FP8_143` / `FP8_152`, `AB` / `ABT`, 2×MME, A-SB reuse) hitting **738.0 TFLOPS FP8 / 326.1 TFLOPS BF16** on silicon, plus direct `tpc-clang` ELF loading.
- **Explicit 48 MiB On-Chip SRAM**: Deterministic `SramArena` (fail-fast OOM, zero silent HBM spills).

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
| [stream.hpp](include/gaudirt/stream.hpp) | Unified `Stream` (Eager + `begin_capture`/`end_capture` + Async DMA, exclusive queues) & move-safe `Event` |
| [tpc_elf.hpp](include/gaudirt/tpc_elf.hpp) | `tpc-clang` ELF32/ELF64 `.text` + `.tpc_metadata` loader (`load` / `load_bytes`, shared code lifetime) |
| [mme_desc.hpp](include/gaudirt/mme_desc.hpp) | `GemmParams` specification for HBM or SRAM BF16/FP16/FP8 GEMMs |
| [graph.hpp](include/gaudirt/graph.hpp) | `TensorDesc`, `TpcLaunchParams`, `Graph` (auto RAW/WAR/WAW Virtual SOBs), `GraphExec` (race-free hot patching) |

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
| `test_00_host_unit` | Strict numerical verifier + `HazardEngine` / alias unit tests (host CI) | Rejects NaN, off-sample NaN/Inf, near-zero error; verifies same-slot, cross-slot alias, slot-vs-fixed, hole preservation, `barrier()`, 10-SOB ping-pong |
| `test_00_ldd_zero_synapse` | Binary dependency guard | Links only `libhl-thunk.so` + `libscal.so` |
| `test_01_device_pdma` | Host ↔ HBM ↔ 48 MiB SRAM (16 KiB–16 MiB) + queue exclusivity + public/internal DMA interleave + move-safe `Event` + `~Stream()` drain + queue re-acquire | Bit-exact; CCB submit **`0.170 µs/launch`** |
| `test_02_tpc_kernel` | 24×TPC HBM Add + 24×TPC → 48 MiB SRAM → Auto Virtual SOB (1) → 24×TPC | `max_diff = 0`; submit **`0.463 µs`**, HW e2e **`8.836 µs`** |
| `test_03_mme_sram_fused` | BF16 AB/ABT + IEEE FP8 + 6-tile 48 MiB SRAM ping-pong (exact **10** auto-SOBs), strict full-buffer `isfinite` + `atol + rtol*|ref|` | `max_abs = 0.0117`, `max_rel = 0.00375`, `non_finite = 0`; submit **`0.479 µs`**, HW e2e **`22.69 µs`** |
| `test_03` Sustained TFLOPS | `2048³` BF16 ABT / `2048×4096×4096` FP8 ABT | **`326.1 TFLOPS`** (`52.69 µs`) / **`738.0 TFLOPS`** (`93.11 µs`, submit **`0.472 µs`**) |
| `test_04_eager_capture_patch` | Zero-PDMA Eager + 3 unsynced hot-patch runs + 256-act mixed graph (`375 KiB` `base[0]` / `1.47 KiB` `base[1]`) + RAII dtor drain + alias/cross-graph/swap guards | Eager `max_abs = 0`, submit **`4.26 µs/op`**; small patched `set+launch` **`1.643 µs`** (`10.01 µs` e2e); 256-act `set+launch` **`1.028 µs`** (`547.88 µs` e2e); all RAII & alias guards PASS |

---

## License

Apache 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
