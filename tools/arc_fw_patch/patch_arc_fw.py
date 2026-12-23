#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Gaudi2 Engine ARC firmware patcher for ARC-native conditional
Static-CQ dispatch (ECB_CMD_COND_DESC = 9, ECB_CMD_WAIT_SOB = 10).

Reads stock Gaudi2 Engine ARC firmware binaries (`eng_tpc_cmpt.bin`,
`eng_mme_cmpt.bin`) read-only, verifies exact stock instruction fingerprints at
the Static-ECB hook sites and zeroed free HBM code region [0x40005ff0..0x40006200),
and writes patched binaries + unmodified `sched_cmpt_media.bin` to an isolated
output directory suitable for `HABANA_SCAL_BIN_PATH`.

Never modifies `/opt/habanalabs/engines_fw/`.

Supports two build modes:
  1. `--as <path/to/arc-elf32-as>` (with matching `arc-elf32-ld` / `arc-elf32-objcopy`):
     assembles the ARCv2 handler directly from the embedded `.S` templates,
     verifies against embedded pre-assembled bytes (or prints updated bytes with
     `--dump-blobs`), and emits the patched `.bin` images.
  2. Default (no ARC toolchain required on target machines): uses the verified
     pre-assembled ARCv2 machine-code blobs checked into this script.
"""

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile

# Capability marker written at HBM offset 0x5FF0 (ARC VA 0x40005FF0, right before
# trampoline at 0x40006000). GaudiRT checks this exact 16-byte record in both
# eng_tpc_cmpt.bin and eng_mme_cmpt.bin inside HABANA_SCAL_BIN_PATH during
# Device::open() to confirm ARC conditional dispatch support.
CAP_MAGIC = b"GRT_ARC1"
CAP_VERSION = 2
CAP_FLAGS = 0x7  # bit 0: COND_DESC(9), bit 1: WAIT_SOB(10), bit 2: LOAD_PRED(11) + DCCM sob_exp
CAP_HBM_OFF = 0x5FF0
TRAMP_VMA = 0x40006000

# Verified stock Gaudi2 Engine ARC firmware targets (Synapse 1.24.x).
TARGETS = {
    "eng_tpc_cmpt.bin": {
        "hbm_off": 0x802C,
        "hook_vma": 0x40005C12,
        "orig_hook_bytes": bytes.fromhex("3475b0f4"),  # cmp_s r1,5; bne_s 0x40005d74
        "stock_desc_vma": 0x40005C16,
        "stock_fifo_full_vma": 0x40005C64,
        "stock_unexp_vma": 0x40005D74,
        "ctx_reg": "r22",
        "eng_ctxt_reg": "r17",
        "ci_reg": "r19",
        "dma_state_addr": "0x80002638",
        "load_cpu_idx": "ld_s r1, [sp, 0x5c]\n    ldb r1, [r1, -6]",
        "jmp_hex": "f1030000",
        "tramp_hex": (
            "34751604c1ff89e1140001008ae1e60001008be18c0101005d05cfff17c1fa11"
            "8180e8da2d2082001b098000d3720000fe0012000100a4b800a740240c133905"
            "cffff5425322c1020a23800f0000ff0f2909c0000a23800f0080003015234100"
            "001101004421410041284301442343000721c180760001002d208d0f00009001"
            "450d10106e4134160320314bc3b988e1d403c1ff4128410716214120d4110100"
            "ed437961c647001b6000d64500196003de45001921003416012024715321c100"
            "341e402027089601412a0103532181010a23800f0080007e1423430000130101"
            "412acd04b961001b440040240c138904cfff3f08570117c1fa118180e8da2d20"
            "82001d098000d3720000fe0010000100a4b800a740240c125d04cfff41280204"
            "53228103ed436908d7075500000033089601412801045321c1020a23800f0080"
            "00301523410000110100442141004128c301442343000721c180400001004128"
            "0102532181010a23800f0080007e142343000013010125091000ed4300130d08"
            "53258d13f90d44901100000000130d0853258d13f90d419040240c12d903cfff"
            "17c1fa118180e8da2d2082001b098000d3720000fe0012000100a4b800a74024"
            "0c12b503cfff2a23800f00803001bfe3180002002a23800f008034010a21800f"
            "0010ffff290b40004a23c00f2b23800f008030010a23800f0010ffff2b23800f"
            "008034012a23800f008034011f0856010a21800f0080007e0a22800f0080007f"
            "6c700419d000ff0984800a23800f0080382674412471c2b9081b40004c712b22"
            "800f0000010da1870a22800f001100005d652b25801f0000020d412882055322"
            "4201402a02020a25801f00800030ba622b22800f0000040d4128020453224201"
            "4471402a02022b22800f0000070d98494c71002a420064414b791e0002002a25"
            "801f0000200d4b7df607c1ff2b25801f0000400da5794679001b400040240c12"
            "b502cfff"
        ),
    },
    "eng_mme_cmpt.bin": {
        "hbm_off": 0x802C,
        "hook_vma": 0x4000588E,
        "orig_hook_bytes": bytes.fromhex("3475b2f4"),  # cmp_s r1,5; bne_s 0x400059f4
        "stock_desc_vma": 0x40005892,
        "stock_fifo_full_vma": 0x400058E4,
        "stock_unexp_vma": 0x400059F4,
        "ctx_reg": "r20",
        "eng_ctxt_reg": "r22",
        "ci_reg": "r17",
        "dma_state_addr": "0x800020a0",
        "load_cpu_idx": "ldb r1, [0x4003a005]",
        "jmp_hex": "75070000",
        "tramp_hex": (
            "34759200c1ff89e1140001008ae1e80001008be190010100dd01cfff00168170"
            "034005a0e8da2d2082001d098000d3720000fe0010000100a4b800a740240c13"
            "b501cffff5425322c1020a23800f0000ff0f2b09c0000a23800f008000301523"
            "4100001101004421410041284301442343000721c180780001002d208d0f0000"
            "9001470d10102e4134140320314bc3b988e15400c1ff4128410716264120d411"
            "0100ed4379618647001b60009645001960039e45001921003414012024715321"
            "c100341c402029089601412a0103532181010a23800f0080007e142343000013"
            "0101412acd04b961001b440040240c130501cfff3f08570100168170034005a0"
            "e8da2d2082001d098000d3720000fe0010000100a4b800a740240c12d900cfff"
            "4128020453228103ed436908d7075500000033089601412801045321c1020a23"
            "800f008000301523410000110100442141004128c301442343000721c1804000"
            "010041280102532181010a23800f0080007e142343000013010125091000ed43"
            "00130d0853258d13f90d44901100000000130d0853258d13f90d419040240c12"
            "5500cfff00168170034005a0e8da2d2082001d098000d3720000fe0010000100"
            "a4b800a740240c122d00cfff2a23800f00803001bfe31a0002002a23800f0080"
            "34010a21800f0010ffff2b0b40004a23c00f2b23800f008030010a23800f0010"
            "ffff2b23800f008034012a23800f00803401210856010a21800f0080007e0a22"
            "800f0080007f6c700419d000fd0984800a23800f0080a02074412471c2b9081b"
            "40004c712b22800f0000010da1870a22800f001100005d652b25801f0000020d"
            "4128820553224201402a02020a25801f00800030ba622b22800f0000040d4128"
            "0204532242014471402a02022b22800f0000070d98494c71002a420064414b79"
            "1c0002002a25801f0000200d4b7df807c1ff2b25801f0000400da5794679001b"
            "400040240c1231078fff"
        ),
    },
}


def make_handler_asm(cfg: dict) -> str:
    return f"""
.text
    /* Fast path: stock ECB_CMD_STATIC_DESC_V2 (cmd_type == 5) */
    cmp_s   r1, 5
    beq     stock_desc
    cmp_s   r1, 9
    beq     handle_cond_desc
    cmp_s   r1, 10
    beq     handle_wait_sob
    cmp_s   r1, 11
    beq     handle_load_pred
    b       stock_unexp

/* =========================================================================
 * Opcode 9: ECB_CMD_COND_DESC (12 bytes, 4B-aligned, never crosses 256B)
 *   word0: cmd_type:4 (=9), yield:1, invert:1, has_sob_inc:1, rsv:1,
 *          cpu_index:8, size:13 (0 = sob_exp-only update), addr_index:3
 *   word1: addr_offset (byte offset from recipe_base[addr_index])
 *   word2: pred_word_idx:12 (0..4095 in DCCM 0x80003000; 0xFFF = always true),
 *          sob_slot:7 (0..127 in DCCM 0x80007E00), sob_inc:13 (0..8191)
 * ========================================================================= */
handle_cond_desc:
    {cfg["load_cpu_idx"]}
    mov_s   r2, 0xe8                 /* xbfu: len=8, start=8 (cpu_index) */
    xbfu    r2, r0, r2
    breq    r1, r2, cond_match
    cmp_s   r2, 0xfe
    beq     cond_match
    bclr_s  r0, r0, 0x4
    st_s    r0, [r15, 0]
    add     r12, r12, 12
    b       stock_unexp

cond_match:
    ld_s    r2, [r15, 8]             /* r2 = word2 */
    bmsk    r1, r2, 11               /* pred_word_idx = word2[11:0] */
    mov     r3, 0xfff
    breq    r1, r3, cond_run         /* 0xFFF => unconditional */
    mov     r3, 0x80003000           /* DCCM pred_cache base (1-cycle load!) */
    add2    r1, r3, r1               /* 0x80003000 + pred_word_idx * 4 */
    ld      r1, [r1, 0]
    and     r1, r1, 1
    lsr     r3, r0, 5
    and     r3, r3, 1                /* invert = bit 5 */
    xor.f   r1, r1, r3               /* Z=1 => SKIP, Z=0 => RUN */
    beq     cond_done

cond_run:
    xbfu    r13, r0, 400             /* r13 = size (bits [28:16]) */
    breq    r13, 0, cond_sob_inc

    /* Check Static CQ FIFO depth (8 entries): yield WITHOUT advancing r12/sob_exp */
    ld_s    r1, [{cfg["ci_reg"]}, 4]
    ld      r3, [{cfg["ctx_reg"]}, 52]
    sub_s   r1, r3, r1
    bmsk_s  r1, r1, 0x3
    cmp_s   r1, 8
    beq     stock_fifo_full

    /* Push Static CQ descriptor */
    lsr     r1, r0, 29               /* addr_index = bits [31:29] */
    add3    r1, {cfg["eng_ctxt_reg"]}, r1
    ld      r1, [r1, 212]            /* recipe_base[addr_index].lo */
    ld_s    r3, [r15, 4]             /* addr_offset (word1) */
    add_s   r1, r1, r3
    ld_s    r3, [{cfg["ctx_reg"]}, 0x10]
    st.di   r1, [r3, 0]              /* CQ_PTR_LO */
    ld_s    r1, [{cfg["ctx_reg"]}, 0x18]
    st.di   r13, [r1, 0]             /* CQ_SIZE */
    ld_s    r1, [{cfg["ctx_reg"]}, 0x1c]
    st.di   0,  [r1, 0]              /* CQ_PUSH */
    ld      r1, [{cfg["ctx_reg"]}, 52]
    add_s   r1, r1, 1
    bmsk    r1, r1, 0x3
    st      r1, [{cfg["ctx_reg"]}, 52]

cond_sob_inc:
    /* If has_sob_inc (bit 6) == 1: sob_exp[sob_slot] += sob_inc in local DCCM */
    bbit0   r0, 6, cond_done
    lsr     r1, r2, 12
    bmsk    r1, r1, 6                /* sob_slot = word2[18:12] (0..127) */
    mov     r3, 0x80007e00
    add1    r3, r3, r1               /* 0x80007E00 + sob_slot * 2 */
    ldh     r1, [r3, 0]
    lsr     r13, r2, 19              /* sob_inc = word2[31:19] (0..8191) */
    add_s   r1, r1, r13
    sth     r1, [r3, 0]

cond_done:
    add     r12, r12, 12
    b       stock_unexp

/* =========================================================================
 * Opcode 10: ECB_CMD_WAIT_SOB (8 bytes, 4B-aligned, never crosses 256B)
 *   use_exp (bit 5) == 0 (static target):
 *     word0: cmd_type:4 (=10), yield:1, use_exp:1 (=0), rsv:2, cpu_index:8,
 *            target:15, mode_eq:1
 *     word1: sob_lbu_addr (0xFxxxxxxx)
 *   use_exp (bit 5) == 1 (dynamic DCCM sob_exp[sob_slot], optionally pred-gated):
 *     word0: cmd_type:4 (=10), yield:1, use_exp:1 (=1), cond_gate:1, invert:1,
 *            sob_slot:7 (0..127), rsv:1, pred_word_idx:12 (0..4095), rsv2:4
 *     word1: sob_lbu_addr (0xFxxxxxxx)
 * ========================================================================= */
handle_wait_sob:
    bbit1   r0, 5, wait_dyn

    {cfg["load_cpu_idx"]}
    mov_s   r2, 0xe8
    xbfu    r2, r0, r2
    breq    r1, r2, wait_static_match
    cmp_s   r2, 0xfe
    beq     wait_static_match
    bclr_s  r0, r0, 0x4
    st_s    r0, [r15, 0]
    add     r12, r12, 8
    b       stock_unexp

wait_static_match:
    lsr     r2, r0, 16
    bmsk    r1, r2, 14               /* target = bits [30:16] */
    ld_s    r3, [r15, 4]             /* sob_lbu_addr (word1) */
    bbit1   r0, 31, wait_eq_loop
    b       wait_ge_loop

wait_dyn:
    bbit0   r0, 6, wait_dyn_load_exp
    lsr     r1, r0, 16
    bmsk    r1, r1, 11               /* pred_word_idx = bits [27:16] */
    mov     r3, 0x80003000
    add2    r1, r3, r1
    ld      r1, [r1, 0]              /* 1-cycle local DCCM read */
    and     r1, r1, 1
    lsr     r3, r0, 7
    and     r3, r3, 1                /* invert = bit 7 */
    xor.f   r1, r1, r3               /* Z=1 => predicate false => SKIP wait! */
    beq     wait_done

wait_dyn_load_exp:
    lsr     r1, r0, 8
    bmsk    r1, r1, 6                /* sob_slot = bits [14:8] (0..127) */
    mov     r3, 0x80007e00
    add1    r3, r3, r1
    ldh     r1, [r3, 0]              /* target = sob_exp[sob_slot] */
    breq    r1, 0, wait_done         /* target == 0 => zero active producers => SKIP! */
    ld_s    r3, [r15, 4]             /* sob_lbu_addr */

wait_ge_loop:
    ld.di   r13, [r3, 0]
    bmsk    r13, r13, 14
    brlo    r13, r1, wait_ge_loop
    b       wait_done

wait_eq_loop:
    ld.di   r13, [r3, 0]
    bmsk    r13, r13, 14
    brne    r13, r1, wait_eq_loop

wait_done:
    add     r12, r12, 8
    b       stock_unexp

/* =========================================================================
 * Opcode 11: ECB_CMD_LOAD_PRED (8 bytes, 4B-aligned, never crosses 256B)
 *   word0: cmd_type:4 (=11), yield:1, reset_sobs:1, rsv:2, cpu_index:8,
 *          num_lines_m1:6 (0..63 => 1..64 lines), dst_line_slot:6 (0..63), rsv2:4
 *   word1: sram_byte_off (256B-aligned offset into 48 MiB SRAM)
 * ========================================================================= */
handle_load_pred:
    {cfg["load_cpu_idx"]}
    mov_s   r2, 0xe8
    xbfu    r2, r0, r2
    breq    r1, r2, lp_match
    cmp_s   r2, 0xfe
    beq     lp_match
    bclr_s  r0, r0, 0x4
    st_s    r0, [r15, 0]
    add     r12, r12, 8
    b       stock_unexp

lp_match:
    /* Ensure ARC_REGION1_SRAM (AUX_SRAM_LSB=0x3F, AUX_SRAM_MSB=0x1000FFFF) */
    lr      r3, [0x80000130]
    cmp_s   r3, 0x3f
    bne     lp_init_sram
    lr      r3, [0x80000134]
    mov     r1, 0x1000ffff
    breq    r3, r1, lp_sram_ok
lp_init_sram:
    mov     r3, 0x3f
    sr      r3, [0x80000130]
    mov     r3, 0x1000ffff
    sr      r3, [0x80000134]
    lr      r3, [0x80000134]

lp_sram_ok:
    /* Optional zeroing of sob_exp[0..127] (256 B at 0x80007E00) when bit 5 == 1 */
    bbit0   r0, 5, lp_do_dma
    mov     r1, 0x80007e00
    mov     r2, 0x80007f00
    mov_s   r3, 0
lp_zero_loop:
    st.ab   r3, [r1, 4]
    brlo    r1, r2, lp_zero_loop

lp_do_dma:
    /* Burst-DMA (num_lines_m1+1)*256 B from SRAM -> DCCM via ARC DMA Ch 1 */
    mov     r3, {cfg["dma_state_addr"]}
    ld_s    r1, [r3, 8]              /* ch1 handle (0..7) */
    add_s   r1, r1, 1
    bmsk_s  r1, r1, 2
    st      r1, [r3, 8]

    mov_s   r2, 1
    sr      r2, [0xd01]              /* DMA channel = 1 */
    ld_s    r13, [r15, 4]            /* sram_byte_off */
    mov     r2, 0x11000000
    add_s   r13, r13, r2             /* src = 0x11000000 + sram_byte_off */
    sr      r13, [0xd02]             /* DMA SRC_LO */

    lsr     r2, r0, 22
    bmsk    r2, r2, 5                /* dst_line_slot (0..63) */
    asl     r2, r2, 8
    mov     r13, 0x80003000
    add_s   r2, r2, r13              /* dst = 0x80003000 + dst_line_slot * 256 */
    sr      r2, [0xd04]              /* DMA DST_LO */

    lsr     r2, r0, 16
    bmsk    r2, r2, 5                /* num_lines_m1 (0..63) */
    add_s   r2, r2, 1
    asl     r2, r2, 8                /* size_bytes = num_lines * 256 */
    sr      r2, [0xd07]              /* DMA SIZE (starts Ch 1 DMA) */

    add_s   r1, r1, 8                /* Ch 1 completion bit = 8 + handle */
    mov_s   r2, 1
    asl     r2, r2, r1
    ld_s    r1, [r3, 0]
    tst_s   r1, r2
    bne     lp_dma_cached
lp_dma_wait:
    lr      r13, [0xd20]
    tst_s   r13, r2
    beq     lp_dma_wait
    sr      r13, [0xd40]
    or_s    r1, r1, r13
lp_dma_cached:
    bic_s   r1, r1, r2
    st      r1, [r3, 0]

    add     r12, r12, 8
    b       stock_unexp
"""


def assemble_at(as_bin: str, asm_src: str, base_vma: int, syms: dict) -> bytes:
    tool_dir = os.path.dirname(as_bin)
    ld_bin = os.path.join(tool_dir, "arc-elf32-ld")
    objcopy_bin = os.path.join(tool_dir, "arc-elf32-objcopy")
    with tempfile.TemporaryDirectory() as td:
        s_file = os.path.join(td, "p.s")
        o_file = os.path.join(td, "p.o")
        elf_file = os.path.join(td, "p.elf")
        bin_file = os.path.join(td, "p.bin")
        with open(s_file, "w") as f:
            f.write(asm_src)
        subprocess.check_call([as_bin, "-mcpu=archs", "-EL", s_file, "-o", o_file])
        defsyms = []
        for k, v in syms.items():
            defsyms += ["--defsym", f"{k}=0x{v:x}"]
        subprocess.check_call(
            [ld_bin, "-EL", f"-Ttext=0x{base_vma:x}"] + defsyms + [o_file, "-o", elf_file],
            stderr=subprocess.DEVNULL,
        )
        subprocess.check_call([objcopy_bin, "-O", "binary", elf_file, bin_file])
        with open(bin_file, "rb") as f:
            return f.read()


def build_blobs(name: str, cfg: dict, as_bin: str | None) -> tuple[bytes, bytes]:
    if as_bin:
        hook_vma = cfg["hook_vma"]
        align_base = hook_vma & ~3
        pad = hook_vma - align_base
        prefix = "nop_s\n" if pad == 2 else ""
        jmp_bytes = assemble_at(
            as_bin,
            f".text\n{prefix}b tramp_target\n",
            align_base,
            {"tramp_target": TRAMP_VMA},
        )[pad:]
        assert len(jmp_bytes) == 4, f"Expected 4B hook jump, got {len(jmp_bytes)}"
        tramp_bytes = assemble_at(
            as_bin,
            make_handler_asm(cfg),
            TRAMP_VMA,
            {
                "stock_desc": cfg["stock_desc_vma"],
                "stock_fifo_full": cfg["stock_fifo_full_vma"],
                "stock_unexp": cfg["stock_unexp_vma"],
            },
        )
        return jmp_bytes, tramp_bytes
    if not cfg["jmp_hex"] or not cfg["tramp_hex"]:
        raise RuntimeError(
            f"Pre-assembled blobs missing for {name}; pass --as /path/to/arc-elf32-as"
        )
    return bytes.fromhex(cfg["jmp_hex"]), bytes.fromhex(cfg["tramp_hex"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--in-dir",
        default="/opt/habanalabs/engines_fw",
        help="Input directory containing stock Gaudi2 ARC .bin files",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for patched firmware (use as HABANA_SCAL_BIN_PATH)",
    )
    ap.add_argument(
        "--as",
        dest="as_bin",
        default=None,
        help="Optional path to arc-elf32-as to assemble handlers from source",
    )
    ap.add_argument(
        "--dump-blobs",
        action="store_true",
        help="Print hex blobs & disassembly when --as is supplied",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cap_record = struct.pack("<8sII", CAP_MAGIC, CAP_VERSION, CAP_FLAGS)
    assert len(cap_record) == 16

    for name, cfg in TARGETS.items():
        in_path = os.path.join(args.in_dir, name)
        with open(in_path, "rb") as f:
            raw = bytearray(f.read())

        hbm_off = struct.unpack_from("<I", raw, 0x20)[0]
        if hbm_off != cfg["hbm_off"]:
            raise RuntimeError(
                f"{name}: unexpected HBM offset 0x{hbm_off:x} (expected 0x{cfg['hbm_off']:x})"
            )

        hook_off = hbm_off + (cfg["hook_vma"] - 0x40000000)
        actual_hook = bytes(raw[hook_off : hook_off + 4])
        if actual_hook != cfg["orig_hook_bytes"]:
            raise RuntimeError(
                f"{name}: stock hook mismatch at 0x{cfg['hook_vma']:x}: "
                f"got {actual_hook.hex()}, expected {cfg['orig_hook_bytes'].hex()}"
            )

        jmp_bytes, tramp_bytes = build_blobs(name, cfg, args.as_bin)
        if args.as_bin and cfg["jmp_hex"] and cfg["tramp_hex"] and not args.dump_blobs:
            assert jmp_bytes == bytes.fromhex(cfg["jmp_hex"]), f"{name}: jmp_hex drift"
            assert tramp_bytes == bytes.fromhex(cfg["tramp_hex"]), f"{name}: tramp_hex drift"

        cap_file_off = hbm_off + CAP_HBM_OFF
        tramp_file_off = hbm_off + (TRAMP_VMA - 0x40000000)
        if any(raw[cap_file_off : tramp_file_off + len(tramp_bytes)]):
            raise RuntimeError(f"{name}: target HBM region [0x5FF0..0x{0x6000+len(tramp_bytes):x}) is not zeroed")

        raw[hook_off : hook_off + 4] = jmp_bytes
        raw[cap_file_off : cap_file_off + 16] = cap_record
        raw[tramp_file_off : tramp_file_off + len(tramp_bytes)] = tramp_bytes

        out_path = os.path.join(args.out_dir, name)
        with open(out_path, "wb") as f:
            f.write(raw)
        sha = hashlib.sha256(raw).hexdigest()[:16]
        print(
            f"[OK] {name}: hook@0x{cfg['hook_vma']:x} -> 0x{TRAMP_VMA:x} "
            f"({len(tramp_bytes)} B), cap={CAP_MAGIC.decode()} v{CAP_VERSION}, sha256={sha}"
        )
        if args.dump_blobs:
            print(f'        "jmp_hex": "{jmp_bytes.hex()}",')
            print(f'        "tramp_hex": "{tramp_bytes.hex()}",')
            if args.as_bin:
                objdump = os.path.join(os.path.dirname(args.as_bin), "arc-elf32-objdump")
                with tempfile.NamedTemporaryFile(suffix=".hbm") as tf:
                    tf.write(raw[hbm_off : hbm_off + 0x40000])
                    tf.flush()
                    dis = subprocess.check_output(
                        [
                            objdump, "-D", "-b", "binary", "-m", "arc:ARCv2", "-EL",
                            "--adjust-vma=0x40000000",
                            f"--start-address=0x{TRAMP_VMA:x}",
                            f"--stop-address=0x{TRAMP_VMA + len(tramp_bytes):x}",
                            tf.name,
                        ],
                        text=True,
                    )
                    print("\n".join(dis.splitlines()[6:]))

    # Copy unmodified remaining Gaudi2 .bin files (sched_cmpt_media.bin, etc.) so
    # HABANA_SCAL_BIN_PATH is a complete self-contained firmware directory.
    copied = 0
    for fn in sorted(os.listdir(args.in_dir)):
        if fn.endswith(".bin") and fn not in TARGETS:
            shutil.copy2(os.path.join(args.in_dir, fn), os.path.join(args.out_dir, fn))
            copied += 1
    print(f"[OK] Copied {copied} unmodified .bin firmware images to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
