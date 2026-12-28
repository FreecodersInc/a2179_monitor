#!/usr/bin/env python3
"""Xtensa LX6 binary assembler and HOSX v2 packer for Handheld OS (ESP32).

Generates freestanding windowed-ABI Xtensa LX6 machine code with:
- Single program literal pool placed at IRAM offset 0 (all l32r offsets negative & in range)
- Direct PC-relative call8 for intra-program calls (4-byte aligned function entries)
- Automatic branch relaxation (beqz/bnez -> inverted short branch + 18-bit j)
- HOSX v2 header, IEEE CRC32, HOSX_FLAG_WINDOWED_ABI | HOSX_FLAG_SYSCALL_ONLY,
  and HOSX_RELOC_ABS32 relocation table
- Strict rejection of direct ESP32 MMIO literal constants (syscall-only boundary)
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import Callable

MAGIC = b"HOSX"
ABI_VERSION = 2
HEADER_SIZE = 64
RELOC_ENTRY_SIZE = 8
FLAG_WINDOWED = 0x0001
FLAG_SYSCALL_ONLY = 0x0002
RELOC_ABS32 = 1

SEG_IRAM = 0
SEG_RODATA = 1
SEG_DATA = 2
SEG_BSS = 3


class XtensaError(Exception):
    pass


def is_mmio_addr(val: int) -> bool:
    u = val & 0xFFFFFFFF
    return (0x3FF00000 <= u <= 0x3FF7FFFF) or (0x60000000 <= u <= 0x600FFFFF)


def pack24(word: int) -> bytes:
    return bytes((word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF))


def pack16(word: int) -> bytes:
    return bytes((word & 0xFF, (word >> 8) & 0xFF))


def align4(n: int) -> int:
    return (n + 3) & ~3


def align16(n: int) -> int:
    return (n + 15) & ~15


# ---------------- Exact Xtensa LX6 instruction encoders ----------------

def enc_entry(a_s: int, frame_bytes: int) -> bytes:
    if frame_bytes < 0 or (frame_bytes & 7) != 0 or frame_bytes > 32760:
        raise XtensaError(f"invalid entry frame size {frame_bytes}")
    imm12 = frame_bytes >> 3
    return pack24(0x000036 | (a_s << 8) | ((imm12 & 0xFFF) << 12))


def enc_retw_n() -> bytes:
    return pack16(0xF01D)


def enc_nop_n() -> bytes:
    return pack16(0xF03D)


def enc_mov_n(a_t: int, a_s: int) -> bytes:
    return pack16(0x000D | (a_t << 4) | (a_s << 8))


def enc_movi_n(a_s: int, imm7: int) -> bytes:
    if not (-32 <= imm7 <= 95):
        raise XtensaError(f"movi.n immediate out of range: {imm7}")
    u = imm7 & 0x7F
    return pack16(0x000C | (((u >> 4) & 7) << 4) | (a_s << 8) | ((u & 0xF) << 12))


def enc_movi(a_t: int, imm12: int) -> bytes:
    if not (-2048 <= imm12 <= 2047):
        raise XtensaError(f"movi immediate out of range: {imm12}")
    u = imm12 & 0xFFF
    return pack24(0x00A002 | (a_t << 4) | (((u >> 8) & 0xF) << 8) | ((u & 0xFF) << 16))


def enc_add_n(a_r: int, a_s: int, a_t: int) -> bytes:
    return pack16(0x000A | (a_t << 4) | (a_s << 8) | (a_r << 12))


def enc_addi_n(a_r: int, a_s: int, imm: int) -> bytes:
    if imm == -1:
        enc = 0
    elif 1 <= imm <= 15:
        enc = imm
    else:
        raise XtensaError(f"addi.n immediate out of range: {imm}")
    return pack16(0x000B | (enc << 4) | (a_s << 8) | (a_r << 12))


def enc_addi(a_t: int, a_s: int, imm8: int) -> bytes:
    if not (-128 <= imm8 <= 127):
        raise XtensaError(f"addi immediate out of range: {imm8}")
    return pack24(0x00C002 | (a_t << 4) | (a_s << 8) | ((imm8 & 0xFF) << 16))


def enc_addmi(a_t: int, a_s: int, imm: int) -> bytes:
    if (imm & 0xFF) != 0 or not (-32768 <= imm <= 32512):
        raise XtensaError(f"addmi immediate out of range: {imm}")
    return pack24(0x00D002 | (a_t << 4) | (a_s << 8) | (((imm >> 8) & 0xFF) << 16))


def _rrr(op2: int, op1: int, r: int, s: int, t: int) -> bytes:
    return pack24((t << 4) | (s << 8) | (r << 12) | (op1 << 16) | (op2 << 20))


def enc_sub(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0xC, 0, a_r, a_s, a_t)


def enc_neg(a_r: int, a_t: int) -> bytes:
    return _rrr(0x6, 0, a_r, 0, a_t)


def enc_mull(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0x8, 2, a_r, a_s, a_t)


def enc_quos(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0xD, 2, a_r, a_s, a_t)


def enc_rems(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0xF, 2, a_r, a_s, a_t)


def enc_and(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0x1, 0, a_r, a_s, a_t)


def enc_or(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0x2, 0, a_r, a_s, a_t)


def enc_xor(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0x3, 0, a_r, a_s, a_t)


def enc_addx2(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0x9, 0, a_r, a_s, a_t)


def enc_addx4(a_r: int, a_s: int, a_t: int) -> bytes:
    return _rrr(0xA, 0, a_r, a_s, a_t)


def enc_ssl(a_s: int) -> bytes:
    return _rrr(0x4, 0, 1, a_s, 0)


def enc_ssr(a_s: int) -> bytes:
    return _rrr(0x4, 0, 0, a_s, 0)


def enc_sll(a_r: int, a_s: int) -> bytes:
    return _rrr(0xA, 1, a_r, a_s, 0)


def enc_sra(a_r: int, a_t: int) -> bytes:
    return _rrr(0xB, 1, a_r, 0, a_t)


def enc_srl(a_r: int, a_t: int) -> bytes:
    return _rrr(0x9, 1, a_r, 0, a_t)


def enc_slli(a_r: int, a_s: int, sa: int) -> bytes:
    if not (1 <= sa <= 31):
        raise XtensaError(f"slli shift out of range: {sa}")
    enc = 32 - sa
    return _rrr((enc >> 4) & 1, 1, a_r, a_s, enc & 0xF)


def enc_srai(a_r: int, a_t: int, sa: int) -> bytes:
    if not (0 <= sa <= 31):
        raise XtensaError(f"srai shift out of range: {sa}")
    return _rrr(2 | ((sa >> 4) & 1), 1, a_r, sa & 0xF, a_t)


def enc_srli(a_r: int, a_t: int, sa: int) -> bytes:
    if not (0 <= sa <= 15):
        raise XtensaError(f"srli shift out of range: {sa}")
    return _rrr(4, 1, a_r, sa & 0xF, a_t)


def enc_sext(a_r: int, a_s: int, b: int) -> bytes:
    if not (7 <= b <= 22):
        raise XtensaError(f"sext bit out of range: {b}")
    return _rrr(2, 3, a_r, a_s, b - 7)


def enc_l32i_n(a_t: int, a_s: int, off: int) -> bytes:
    if (off & 3) != 0 or not (0 <= off <= 60):
        raise XtensaError(f"l32i.n offset out of range: {off}")
    return pack16(0x0008 | (a_t << 4) | (a_s << 8) | ((off >> 2) << 12))


def enc_s32i_n(a_t: int, a_s: int, off: int) -> bytes:
    if (off & 3) != 0 or not (0 <= off <= 60):
        raise XtensaError(f"s32i.n offset out of range: {off}")
    return pack16(0x0009 | (a_t << 4) | (a_s << 8) | ((off >> 2) << 12))


def enc_l32i(a_t: int, a_s: int, off: int) -> bytes:
    if (off & 3) != 0 or not (0 <= off <= 1020):
        raise XtensaError(f"l32i offset out of range: {off}")
    if off <= 60:
        return enc_l32i_n(a_t, a_s, off)
    return pack24(0x002002 | (a_t << 4) | (a_s << 8) | ((off >> 2) << 16))


def enc_s32i(a_t: int, a_s: int, off: int) -> bytes:
    if (off & 3) != 0 or not (0 <= off <= 1020):
        raise XtensaError(f"s32i offset out of range: {off}")
    if off <= 60:
        return enc_s32i_n(a_t, a_s, off)
    return pack24(0x006002 | (a_t << 4) | (a_s << 8) | ((off >> 2) << 16))


def enc_l8ui(a_t: int, a_s: int, off: int) -> bytes:
    if not (0 <= off <= 255):
        raise XtensaError(f"l8ui offset out of range: {off}")
    return pack24(0x000002 | (a_t << 4) | (a_s << 8) | (off << 16))


def enc_s8i(a_t: int, a_s: int, off: int) -> bytes:
    if not (0 <= off <= 255):
        raise XtensaError(f"s8i offset out of range: {off}")
    return pack24(0x004002 | (a_t << 4) | (a_s << 8) | (off << 16))


def enc_l16si(a_t: int, a_s: int, off: int) -> bytes:
    if (off & 1) != 0 or not (0 <= off <= 510):
        raise XtensaError(f"l16si offset out of range: {off}")
    return pack24(0x009002 | (a_t << 4) | (a_s << 8) | ((off >> 1) << 16))


def enc_s16i(a_t: int, a_s: int, off: int) -> bytes:
    if (off & 1) != 0 or not (0 <= off <= 510):
        raise XtensaError(f"s16i offset out of range: {off}")
    return pack24(0x005002 | (a_t << 4) | (a_s << 8) | ((off >> 1) << 16))


def enc_l32r(a_t: int, target_addr: int, pc: int) -> bytes:
    base = (pc + 3) & ~3
    diff = target_addr - base
    if diff >= 0 or (diff & 3) != 0 or diff < -262144:
        raise XtensaError(f"l32r target 0x{target_addr:x} out of range from pc 0x{pc:x}")
    imm16 = (diff >> 2) & 0xFFFF
    return pack24(0x000001 | (a_t << 4) | (imm16 << 8))


def enc_j(target_addr: int, pc: int) -> bytes:
    off = target_addr - (pc + 4)
    if not (-131072 <= off <= 131071):
        raise XtensaError(f"j target out of range: {off}")
    return pack24(0x000006 | ((off & 0x3FFFF) << 6))


def enc_jx(a_s: int) -> bytes:
    return pack24(0x0000A0 | (a_s << 8))


def enc_call8(target_addr: int, pc: int) -> bytes:
    if (target_addr & 3) != 0:
        raise XtensaError(f"call8 target 0x{target_addr:x} must be 4-byte aligned")
    off = (target_addr - ((pc & ~3) + 4)) >> 2
    if not (-131072 <= off <= 131071):
        raise XtensaError(f"call8 target out of range: {off}")
    return pack24(0x000025 | ((off & 0x3FFFF) << 6))


def enc_callx8(a_s: int) -> bytes:
    return pack24(0x0000E0 | (a_s << 8))


_BZ_R = {"beqz": 1, "bnez": 5, "bltz": 9, "bgez": 0xD}
_BZ_INV = {"beqz": "bnez", "bnez": "beqz", "bltz": "bgez", "bgez": "bltz"}


def enc_bz(op: str, a_s: int, off: int) -> bytes:
    if not (-2048 <= off <= 2047):
        raise XtensaError(f"{op} offset out of range: {off}")
    r = _BZ_R[op]
    return pack24(0x000006 | (r << 4) | (a_s << 8) | ((off & 0xFFF) << 12))


_BCC_R = {"beq": 1, "bne": 9, "blt": 2, "bge": 0xA, "bltu": 3, "bgeu": 0xB}


def enc_bcc(op: str, a_s: int, a_t: int, off: int) -> bytes:
    if not (-128 <= off <= 127):
        raise XtensaError(f"{op} offset out of range: {off}")
    r = _BCC_R[op]
    return pack24(0x000007 | (a_t << 4) | (a_s << 8) | (r << 12) | ((off & 0xFF) << 16))


# ---------------- Assembler IR & HOSX v2 Builder ----------------

@dataclass
class _Item:
    kind: str  # "bytes", "label", "align4", "l32r", "j", "call8", "bz", "bcc"
    data: bytes = b""
    label: str = ""
    reg: int = 0
    reg2: int = 0
    op: str = ""
    relaxed: bool = False  # for bz: True => 6 bytes (inv_bz +3; j lbl)


class XtensaAssembler:
    """Two-pass Xtensa LX6 assembler emitting directly to HOSX v2 format."""

    def __init__(self) -> None:
        self.items: list[_Item] = []
        self.literals: list[tuple[str, int | None, tuple[int, int] | None]] = []
        # literals: (lit_label, const_u32_or_None, (target_seg, offset_in_seg)_or_None)
        self._const_lits: dict[int, str] = {}
        self._sym_lits: dict[tuple[int, int], str] = {}
        self._label_seq = 0

        self.rodata = bytearray()
        self._ro_strings: dict[bytes, int] = {}
        self.data = bytearray()
        self.bss_size = 0

    def new_label(self, prefix: str = "L") -> str:
        self._label_seq += 1
        return f".{prefix}_{self._label_seq}"

    # ---- Segment allocation ----

    def add_rodata_string(self, raw: bytes) -> int:
        raw_nul = raw + b"\x00"
        if raw_nul in self._ro_strings:
            return self._ro_strings[raw_nul]
        off = len(self.rodata)
        self.rodata.extend(raw_nul)
        self._ro_strings[raw_nul] = off
        return off

    def alloc_bss(self, size: int, align: int = 4) -> int:
        if align > 1:
            self.bss_size = (self.bss_size + align - 1) & ~(align - 1)
        off = self.bss_size
        self.bss_size += size
        return off

    def alloc_data(self, init_bytes: bytes, align: int = 4) -> int:
        if align > 1:
            while len(self.data) % align != 0:
                self.data.append(0)
        off = len(self.data)
        self.data.extend(init_bytes)
        return off

    # ---- Literal pool (placed at IRAM offset 0) ----

    def lit_const(self, val: int) -> str:
        u = val & 0xFFFFFFFF
        if is_mmio_addr(u):
            raise XtensaError(
                f"direct hardware address 0x{u:08x} is not allowed; use hos_api OS calls"
            )
        if u not in self._const_lits:
            lbl = self.new_label("litc")
            self._const_lits[u] = lbl
            self.literals.append((lbl, u, None))
        return self._const_lits[u]

    def lit_addr(self, seg: int, seg_off: int) -> str:
        key = (seg, seg_off)
        if key not in self._sym_lits:
            lbl = self.new_label("lita")
            self._sym_lits[key] = lbl
            self.literals.append((lbl, None, key))
        return self._sym_lits[key]

    # ---- Emission helpers ----

    def emit(self, raw: bytes) -> None:
        self.items.append(_Item("bytes", data=raw))

    def label(self, name: str) -> None:
        self.items.append(_Item("label", label=name))

    def align4(self) -> None:
        self.items.append(_Item("align4"))

    def l32r(self, reg: int, lit_label: str) -> None:
        self.items.append(_Item("l32r", reg=reg, label=lit_label))

    def j(self, target_label: str) -> None:
        self.items.append(_Item("j", label=target_label))

    def call8(self, target_label: str) -> None:
        self.items.append(_Item("call8", label=target_label))

    def bz(self, op: str, reg: int, target_label: str) -> None:
        self.items.append(_Item("bz", op=op, reg=reg, label=target_label))

    def bcc(self, op: str, reg1: int, reg2: int, target_label: str) -> None:
        self.items.append(_Item("bcc", op=op, reg=reg1, reg2=reg2, label=target_label))

    def load_imm(self, reg: int, val: int) -> None:
        # Normalize to signed 32-bit
        sval = ((val + 0x80000000) & 0xFFFFFFFF) - 0x80000000
        if -32 <= sval <= 95:
            self.emit(enc_movi_n(reg, sval))
        elif -2048 <= sval <= 2047:
            self.emit(enc_movi(reg, sval))
        else:
            lbl = self.lit_const(sval & 0xFFFFFFFF)
            self.l32r(reg, lbl)

    def load_addr(self, reg: int, seg: int, seg_off: int) -> None:
        lbl = self.lit_addr(seg, seg_off)
        self.l32r(reg, lbl)

    def add_imm(self, dst: int, src: int, imm: int) -> None:
        if imm == 0:
            if dst != src:
                self.emit(enc_mov_n(dst, src))
            return
        if imm == -1 or (1 <= imm <= 15):
            self.emit(enc_addi_n(dst, src, imm))
        elif -128 <= imm <= 127:
            self.emit(enc_addi(dst, src, imm))
        elif (imm & 0xFF) == 0 and -32768 <= imm <= 32512:
            self.emit(enc_addmi(dst, src, imm))
        else:
            # Split into addmi + addi if within 16-bit signed range
            hi = (imm + 128) & ~0xFF
            lo = imm - hi
            if -32768 <= hi <= 32512 and -128 <= lo <= 127:
                self.emit(enc_addmi(dst, src, hi))
                if lo != 0:
                    self.emit(enc_addi(dst, dst, lo))
            else:
                raise XtensaError(f"add_imm out of range: {imm}")

    def load_sp_word(self, reg: int, sp_off: int, scratch: int = 11) -> None:
        if 0 <= sp_off <= 1020 and (sp_off & 3) == 0:
            self.emit(enc_l32i(reg, 1, sp_off))
        else:
            self.add_imm(scratch, 1, sp_off)
            self.emit(enc_l32i_n(reg, scratch, 0))

    def store_sp_word(self, reg: int, sp_off: int, scratch: int = 11) -> None:
        if 0 <= sp_off <= 1020 and (sp_off & 3) == 0:
            self.emit(enc_s32i(reg, 1, sp_off))
        else:
            self.add_imm(scratch, 1, sp_off)
            self.emit(enc_s32i_n(reg, scratch, 0))

    # ---- Assemble & Pack to HOSX v2 ----

    def _item_size(self, it: _Item, pc: int) -> int:
        if it.kind == "bytes":
            return len(it.data)
        if it.kind == "label":
            return 0
        if it.kind == "align4":
            return (-pc) & 3
        if it.kind in ("l32r", "j", "call8", "bcc"):
            return 3
        if it.kind == "bz":
            return 6 if it.relaxed else 3
        raise XtensaError(f"unknown item kind {it.kind}")

    def assemble_hosx(self, name: str, entry_label: str = "entry") -> tuple[bytes, dict]:
        # Literal pool sits at IRAM offset 0..lit_pool_size-1
        lit_offsets: dict[str, int] = {}
        lit_pool_size = len(self.literals) * 4
        for idx, (lbl, _, _) in enumerate(self.literals):
            lit_offsets[lbl] = idx * 4

        # Iteratively relax out-of-range bz branches until fixed point
        while True:
            labels = dict(lit_offsets)
            pc = lit_pool_size
            for it in self.items:
                if it.kind == "label":
                    labels[it.label] = pc
                else:
                    pc += self._item_size(it, pc)

            changed = False
            pc = lit_pool_size
            for it in self.items:
                if it.kind == "bz" and not it.relaxed:
                    if it.label not in labels:
                        raise XtensaError(f"undefined label {it.label}")
                    off = labels[it.label] - (pc + 4)
                    if not (-2048 <= off <= 2047):
                        it.relaxed = True
                        changed = True
                pc += self._item_size(it, pc)
            if not changed:
                break

        # Emit code bytes
        code = bytearray()
        pc = lit_pool_size
        for it in self.items:
            if it.kind == "label":
                continue
            elif it.kind == "bytes":
                code.extend(it.data)
                pc += len(it.data)
            elif it.kind == "align4":
                pad = (-pc) & 3
                if pad == 1:
                    code.append(0)
                elif pad == 2:
                    code.extend(enc_nop_n())
                elif pad == 3:
                    code.extend(b"\x00\x00\x00")
                pc += pad
            elif it.kind == "l32r":
                code.extend(enc_l32r(it.reg, labels[it.label], pc))
                pc += 3
            elif it.kind == "j":
                code.extend(enc_j(labels[it.label], pc))
                pc += 3
            elif it.kind == "call8":
                code.extend(enc_call8(labels[it.label], pc))
                pc += 3
            elif it.kind == "bz":
                tgt = labels[it.label]
                if not it.relaxed:
                    code.extend(enc_bz(it.op, it.reg, tgt - (pc + 4)))
                    pc += 3
                else:
                    # inverted branch skips the 3-byte j (pc + 6 is after j -> off = (pc+6)-(pc+4) = 2)
                    code.extend(enc_bz(_BZ_INV[it.op], it.reg, 2))
                    pc += 3
                    code.extend(enc_j(tgt, pc))
                    pc += 3
            elif it.kind == "bcc":
                tgt = labels[it.label]
                code.extend(enc_bcc(it.op, it.reg, it.reg2, tgt - (pc + 4)))
                pc += 3

        # Pad code to 4-byte boundary
        while len(code) % 4 != 0:
            code.append(0)

        iram_size = lit_pool_size + len(code)
        ro_bytes = bytes(self.rodata)
        if len(ro_bytes) % 4 != 0:
            ro_bytes += b"\x00" * (4 - (len(ro_bytes) % 4))
        data_bytes = bytes(self.data)
        if len(data_bytes) % 4 != 0:
            data_bytes += b"\x00" * (4 - (len(data_bytes) % 4))
        bss_size = align4(self.bss_size)

        # Link-time segment base addresses (same convention as hosx_pack.py / native_prog.c)
        seg_base = {
            SEG_IRAM: 0,
            SEG_RODATA: iram_size,
            SEG_DATA: iram_size + len(ro_bytes),
            SEG_BSS: iram_size + len(ro_bytes) + len(data_bytes),
        }

        # Build literal pool bytes + relocation table
        lit_bytes = bytearray()
        relocs: list[tuple[int, int, int]] = []
        for idx, (lbl, const_val, sym_ref) in enumerate(self.literals):
            off = idx * 4
            if sym_ref is not None:
                tseg, toff = sym_ref
                link_addr = seg_base[tseg] + toff
                lit_bytes.extend(struct.pack("<I", link_addr))
                relocs.append((off, SEG_IRAM, tseg))
            else:
                assert const_val is not None
                if is_mmio_addr(const_val):
                    raise XtensaError(
                        f"direct hardware address 0x{const_val:08x} is not allowed; use hos_api OS calls"
                    )
                lit_bytes.extend(struct.pack("<I", const_val & 0xFFFFFFFF))

        if entry_label not in labels:
            raise XtensaError(f"entry label '{entry_label}' not found")
        entry_offset = labels[entry_label]
        if (entry_offset & 3) != 0:
            raise XtensaError(f"entry offset 0x{entry_offset:x} is not 4-byte aligned")

        iram = bytes(lit_bytes) + bytes(code)
        body = iram + ro_bytes + data_bytes
        reloc_offset = HEADER_SIZE + len(body)
        reloc_blob = b"".join(
            struct.pack("<IBBBB", off, ps, ts, RELOC_ABS32, 0) for off, ps, ts in relocs
        )
        image_size = reloc_offset + len(reloc_blob)
        nm = name.encode("ascii")[:15]
        header = struct.pack(
            "<4sHHHHIIIIIIIII16s",
            MAGIC,
            ABI_VERSION,
            FLAG_WINDOWED | FLAG_SYSCALL_ONLY,
            HEADER_SIZE,
            RELOC_ENTRY_SIZE,
            entry_offset,
            len(iram),
            len(ro_bytes),
            len(data_bytes),
            bss_size,
            reloc_offset,
            len(relocs),
            image_size,
            0,
            nm + b"\x00" * (16 - len(nm)),
        )
        image = bytearray(header + body + reloc_blob)
        crc = zlib.crc32(bytes(image)) & 0xFFFFFFFF
        struct.pack_into("<I", image, 44, crc)
        stats = {
            "entry_offset": entry_offset,
            "lit_pool_bytes": lit_pool_size,
            "code_bytes": len(code),
            "iram_size": len(iram),
            "rodata_size": len(ro_bytes),
            "data_size": len(data_bytes),
            "bss_size": bss_size,
            "reloc_count": len(relocs),
            "image_size": image_size,
            "crc32": crc,
        }
        return bytes(image), stats
