# GaudiRT v2.0

**Zero-Synapse, CUDA-grade bare-metal C++20 runtime for Intel Gaudi2 (HL-225) accelerators.**

`GaudiRT v2.0` replaces the legacy `libSynapse.so` / `libSynapseMme.so` / `libhcl.so` / PyTorch `PrivateUse1` / FX stack with a minimal, orthogonal C++20 runtime linking **only** `libhl-thunk.so` + `libscal.so` + `pthread` — with **zero** vendor or hardware headers leaked into `include/gaudirt/`.

- **Unified CUDA-like `Stream` (Eager + Stream Capture)**: Call `stream.gemm(...)` / `stream.tpc(...)` directly for **`2.82 µs`** zero-PDMA Eager execution, or wrap the exact same code in `stream.begin_capture()` / `stream.end_capture()` for **`0.38 µs`** graph replay.
- **Deterministic Automatic Virtual SOBs**: Every op declares explicit memory access (`Read` / `Write` / `ReadWrite`). `Graph::compile()` runs an exact interval hazard + transitive-reduction engine to insert the minimal delta-encoded hardware Virtual SOBs — zero manual sync boilerplate, automatic overlap across disjoint 48 MiB SRAM slots.
- **Zero-Recompile Hot Parameter Patching**: Bind dynamic tensor pointers (`param_addr`) and TPC scalar registers (`param_srf`) at capture time, then update them in place via `exec.set_addr()` / `exec.set_srf_f32()` in **`~1.3 µs`** with zero recompilation and zero PDMA.
- **Direct MME & 24×TPC Control**: Pure C++20 Gaudi2 MME descriptor engine (`BF16`, `FP16`, native IEEE `FP8_143` / `FP8_152`, `AB` / `ABT`, 2×MME, A-SB reuse) hitting **737.2 TFLOPS FP8 / 324.0 TFLOPS BF16** on silicon, plus direct `tpc-clang` ELF loading.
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
stream.launch(exec);               // <0.5 us host submit, zero HBM spill!
stream.sync();
```

---

## Public Headers (`include/gaudirt/` — 100% Pure C++20)

| Header | Role |
| :--- | :--- |
| [gaudirt.hpp](include/gaudirt/gaudirt.hpp) | Umbrella header |
| [types.hpp](include/gaudirt/types.hpp) | `DType`, `Access`, `StreamKind`, `PatchSlot`, `AddrRef`, `SrfArg` |
| [device.hpp](include/gaudirt/device.hpp) | `Device`, RAII `Buffer` / `HostBuffer`, explicit 48 MiB `SramArena` / `SramSlice` |
| [stream.hpp](include/gaudirt/stream.hpp) | Unified `Stream` (Eager + `begin_capture`/`end_capture` + Async DMA) & `Event` |
| [tpc_elf.hpp](include/gaudirt/tpc_elf.hpp) | `tpc-clang` ELF32/ELF64 `.text` + `.tpc_metadata` loader (`load` / `load_bytes`) |
| [mme_desc.hpp](include/gaudirt/mme_desc.hpp) | `GemmParams` specification for HBM or SRAM BF16/FP16/FP8 GEMMs |
| [graph.hpp](include/gaudirt/graph.hpp) | `TensorDesc`, `TpcLaunchParams`, `Graph` (auto RAW/WAR/WAW Virtual SOBs), `GraphExec` (hot patching) |

Full 4-layer architecture & roadmap: [docs/DESIGN.md](docs/DESIGN.md). Verified hardware/firmware invariants: [docs/gaudi2-pitfalls.md](docs/gaudi2-pitfalls.md).

---

## Building & Running Tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure -V
```

Pass `-DGAUDIRT_TEST_MODULE_ID=<id>` to target a specific Gaudi2 module (default: `2`).

---

## Verified Silicon Results (HL-225, GCC 15.2 Release, 0 Warnings)

| Test | Scope | Measured Silicon Result |
| :--- | :--- | :--- |
| `test_00_ldd_zero_synapse` | Binary dependency guard | Links only `libhl-thunk.so` + `libscal.so` |
| `test_00_clean_public_headers` | Public API hygiene guard | Zero vendor/HW/SCAL/hlthunk/Synapse/Torch includes in `include/gaudirt/` |
| `test_01_device_pdma` | Host ↔ HBM ↔ 48 MiB SRAM roundtrip (16 KiB–16 MiB) + `Event` + CCB submit | Bit-exact; CCB submit **`0.158 µs/launch`** |
| `test_02_tpc_kernel` | 24×TPC HBM Add + 24×TPC → 48 MiB SRAM → Auto Virtual SOB (1) → 24×TPC | `max_diff = 0`; submit **`0.543 µs`**, HW e2e **`7.981 µs`** |
| `test_03_mme_sram_fused` | BF16 AB/ABT + IEEE FP8 + 6-tile 48 MiB SRAM ping-pong (zero manual sync, exact **10** auto-SOBs) | `max_rel = 0.00375`; submit **`0.381 µs`**, HW e2e **`21.69 µs`** |
| `test_03` Sustained TFLOPS | `2048³` BF16 ABT / `2048×4096×4096` FP8 ABT | **`324.0 TFLOPS`** (`53.03 µs`) / **`737.2 TFLOPS`** (`93.22 µs`, submit **`0.406 µs`**) |
| `test_04_eager_capture_patch` | Zero-PDMA Eager `MME → TPC` + 160-op Eager ring + 3-run hot-patch (`set_addr`/`set_srf_f32`) | Eager `max_abs = 0`, submit **`2.82 µs/op`**, HW **`10.67 µs/op`**; 4-param hot-patch **`~1.35 µs`**, 3/3 PASS |

---

## License

Apache 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
