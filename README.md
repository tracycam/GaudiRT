# GaudiRT v2.0

**Zero-Synapse, bare-metal C++20 runtime for Intel Gaudi2 (HL-225) accelerators.**

`GaudiRT v2.0` replaces the entire `libSynapse.so` / `libSynapseMme.so` / `libhcl.so` / PyTorch `PrivateUse1` stack with ~2,100 lines of clean, CUDA-like C++20 linking **only** `libhl-thunk.so` + `libscal.so` + `pthread`.

- **Zero closed-source graph compiler**: Direct ARC CCB / Engine ECB / QMAN command submission (`0.20–0.49 µs` host launch latency).
- **Direct MME hardware control**: Pure C++20 Gaudi2 MME descriptor generator (`0xB008..0xB2DC`) supporting BF16 (`AB` / `ABT`, FP32 / BF16 out) and native IEEE FP8 (`E4M3` / `E5M2`), dual-MME tiling, and hardware A-SB reuse — **735.9 TFLOPS FP8 / 323.9 TFLOPS BF16** measured on silicon.
- **Direct 24×TPC ELF execution**: Loads `tpc-clang` ELFs straight into device memory and dispatches across all 24 TPC cores via hardware `tpc_wd_ctxt_t` work distribution.
- **Explicit 48 MiB on-chip SRAM + Hardware Virtual SOBs**: Deterministic `SramArena` (fail-fast OOM, zero hidden HBM spills) with double-buffered `MME ↔ Virtual SOB ↔ 24×TPC` ping-pong entirely on chip.

> Legacy v1.2 (Synapse / PyTorch `PrivateUse1`) is archived at git tag `archive/v1.2-synapse`.

---

## Core Primitives (`include/gaudirt/`)

| Header | Role |
| :--- | :--- |
| [device.hpp](include/gaudirt/device.hpp) | `Device` (`hlthunk` + `scal_init` with `sync_scheme_mode=1`), RAII `HbmBuffer` / `HostBuffer`, explicit 48 MiB `SramArena` |
| [stream.hpp](include/gaudirt/stream.hpp) | Lock-free 256B-chunked ARC CCB ring buffer, PDMA copies, completion-group fences (`Stream::sync`) |
| [tpc_elf.hpp](include/gaudirt/tpc_elf.hpp) | Minimal ELF64 `.text` loader for `tpc-clang` binaries + `.tpc_metadata` `small_vlm` extraction |
| [mme_desc.hpp](include/gaudirt/mme_desc.hpp) | Bare-metal Gaudi2 MME descriptor builder (`BF16`, `FP16`, `FP8_143`, `FP8_152`, `AB` / `ABT`, 2×MME split, A-SB reuse) |
| [graph.hpp](include/gaudirt/graph.hpp) | `GraphBuilder` / `GraphExec` emitting static QMAN blobs + dynamic `WD_FENCE_AND_EXE` ECBs with delta-encoded Virtual SOBs |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the hardware execution model and [docs/gaudi2-pitfalls.md](docs/gaudi2-pitfalls.md) for verified silicon invariants.

---

## Building & Running Tests

### Requirements

- Linux x86_64 with Intel Gaudi2 driver (`libhl-thunk.so`, `libscal.so`) and `tpc-clang`
- CMake ≥ 3.18, C++20 compiler (GCC 11+ / Clang 14+)

### Build & Verify

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure -V
```

To target a specific Gaudi2 module ID, pass `-DGAUDIRT_TEST_MODULE=<id>` to CMake (default: `2`).

---

## Verified Silicon Results (HL-225)

All 4 CTests pass with zero warnings on Gaudi2 hardware:

| Test | Scope | Measured Result |
| :--- | :--- | :--- |
| `test_00_ldd_zero_synapse` | Shared library dependency guard | Links only `libhl-thunk.so` + `libscal.so` (`0` Synapse / HCL / PyTorch) |
| `test_01_device_pdma` | Host ↔ HBM ↔ 48 MiB SRAM roundtrip (16 KiB – 16 MiB) + CCB submit | Bit-exact; CCB submit **`0.196 µs/launch`** |
| `test_02_tpc_kernel` | 24×TPC HBM Add + 24×TPC → 48 MiB SRAM → Virtual SOB → 24×TPC Scale | `max_diff = 0` bit-exact; host submit **`0.313 µs`**, HW e2e **`6.873 µs`** |
| `test_03_mme_sram_fused` | BF16 AB/ABT + IEEE FP8 + 6-tile 48 MiB SRAM `MME ↔ TPC` ping-pong + 320× CG wrap | Ping-pong `max_rel = 0.00375`, submit **`0.454 µs`**, HW **`23.02 µs`** |
| `test_03` TFLOPS (`2048³` BF16 ABT) | Sustained dual-MME GEMM | Submit **`0.491 µs`**, HW **`53.03 µs`** → **`323.9 TFLOPS`** |
| `test_03` TFLOPS (`2048³` FP8 ABT) | Sustained dual-MME IEEE E4M3 GEMM | Submit **`0.516 µs`**, HW **`27.14 µs`** → **`633.1 TFLOPS`** |
| `test_03` TFLOPS (`2048×4096×4096` FP8 ABT) | Sustained dual-MME IEEE E4M3 GEMM | Submit **`0.482 µs`**, HW **`93.38 µs`** → **`735.9 TFLOPS`** |

---

## Roadmap

- **Phase 1 (Done)**: Bare-metal `Device`, `SramArena`, `Stream`, `TpcKernel`, `mme_desc` (BF16 + IEEE FP8), `GraphBuilder` / `GraphExec` with hardware Virtual SOBs and zero-HBM-spill SRAM ping-pong.
- **Phase 2 (Next)**: Bare-metal Scale-Up RDMA collective fabric over `libibverbs` / `libhbldv` + NIC ARC queues (zero `libhcl.so`).
- **Phase 3 (Planned)**: Pure-C++ fused Transformer / MoE inference primitives built directly on `GaudiRT v2.0` + `kernels/csrc/tpc/`.

---

## License

Apache 2.0. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
