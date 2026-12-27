#!/usr/bin/env python3
"""Pack a linked Xtensa ELF (linked at 0 with hosx.ld, --emit-relocs) into a
HOSX v1 binary that the Handheld OS native loader can place into IRAM/DRAM.

Only R_XTENSA_32_ABS relocations need runtime fixups: l32r literal loads,
branches, jumps and call0/call8 are PC relative and stay valid when the
segments move together. Any other relocation type is rejected.
"""
from __future__ import annotations

import argparse
import struct
import sys
import zlib
from pathlib import Path

MAGIC = b"HOSX"
ABI_VERSION = 2
HEADER_SIZE = 64
FLAG_WINDOWED = 0x0001
FLAG_SYSCALL_ONLY = 0x0002
R_XTENSA_32_ABS = 64
R_XTENSA_SLOT0_OP = 20
SEGMENTS = {".iram": 0, ".dram_ro": 1, ".dram_data": 2, ".dram_bss": 3}


class ElfError(Exception):
    pass


def parse_elf(data: bytes) -> dict:
    if data[:4] != b"\x7fELF" or data[4] != 1 or data[5] != 1:
        raise ElfError("not a little-endian ELF32 file")
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if e_machine != 94:
        raise ElfError(f"not an Xtensa ELF (e_machine={e_machine})")
    shoff, = struct.unpack_from("<I", data, 32)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 46)
    sections = []
    for i in range(shnum):
        off = shoff + i * shentsize
        name, typ, flags, addr, offset, size, link, info, align, entsize = struct.unpack_from("<10I", data, off)
        sections.append(dict(name_off=name, type=typ, flags=flags, addr=addr, offset=offset,
                             size=size, link=link, info=info, entsize=entsize))
    shstr = sections[shstrndx]

    def sname(s: dict) -> str:
        start = shstr["offset"] + s["name_off"]
        end = data.index(b"\0", start)
        return data[start:end].decode()

    for s in sections:
        s["name"] = sname(s)
    return {"sections": sections}


def pack(elf: bytes, name: str) -> bytes:
    secs = parse_elf(elf)["sections"]
    by_name = {s["name"]: s for s in secs}
    symbols = _symbols(elf, secs)
    if "entry" not in symbols:
        raise ElfError("symbol 'entry' not found")
    entry_addr = symbols["entry"]
    undef = _undefined_symbols(elf, secs)
    if undef:
        raise ElfError("external symbol " + undef[0] + " is not allowed; programs call the OS only through hos_api")

    seg_bytes: dict[str, bytes] = {}
    seg_addr: dict[str, int] = {}
    for nm in SEGMENTS:
        s = by_name.get(nm)
        if s is None:
            seg_bytes[nm] = b""
            seg_addr[nm] = None  # type: ignore[assignment]
            continue
        seg_addr[nm] = s["addr"]
        if s["type"] == 8:  # NOBITS
            seg_bytes[nm] = b"\0" * s["size"]
        else:
            seg_bytes[nm] = elf[s["offset"]: s["offset"] + s["size"]]

    # Verify segment order and pad each segment up to the next segment address so
    # that offsets inside the stored image equal link-time addresses.
    order = list(SEGMENTS)
    known = [(nm, seg_addr[nm]) for nm in order if seg_addr[nm] is not None]
    if not known or known[0][1] != 0:
        raise ElfError("first segment is not linked at 0; link with hosx.ld")
    for (a, aa), (b, ba) in zip(known, known[1:]):
        if ba < aa + len(seg_bytes[a]):
            raise ElfError(f"segment {b} overlaps {a}; link with hosx.ld")
        if ba - (aa + len(seg_bytes[a])) > 3:
            raise ElfError(f"unexpected gap before {b}; link with hosx.ld")
    end_addr = known[-1][1] + len(seg_bytes[known[-1][0]])
    for i, nm in enumerate(order):
        if seg_addr[nm] is None:
            prev = [seg_addr[o] + len(seg_bytes[o]) for o in order[:i] if seg_addr[o] is not None]
            seg_addr[nm] = (max(prev) + 3) & ~3 if prev else 0
    for i, nm in enumerate(order[:3]):
        nxt = seg_addr[order[i + 1]]
        pad = nxt - (seg_addr[nm] + len(seg_bytes[nm]))
        if pad < 0:
            raise ElfError(f"segment {nm} overlaps next segment")
        seg_bytes[nm] = seg_bytes[nm] + b"\0" * pad
    if seg_addr[".iram"] != 0:
        raise ElfError("IRAM segment is not linked at 0")
    _ = end_addr

    for s in secs:
        if s["flags"] & 0x2 and s["size"] and s["name"] not in SEGMENTS:
            raise ElfError(f"unexpected allocated section {s['name']}")

    ranges = []
    for nm, sid in SEGMENTS.items():
        ranges.append((seg_addr[nm], seg_addr[nm] + len(seg_bytes[nm]), sid))

    def locate(addr: int) -> tuple[int, int]:
        for start, end, sid in ranges:
            if start <= addr < end or (start == end == addr and sid == 3):
                return sid, addr - start
        # allow pointer exactly at end of bss
        bstart, bend, _ = ranges[3]
        if addr == bend:
            return 3, addr - bstart
        raise ElfError(f"address 0x{addr:x} is outside the program segments")

    relocs: list[tuple[int, int, int]] = []
    for s in secs:
        if s["type"] != 4:  # SHT_RELA
            continue
        target = secs[s["info"]]
        if target["name"] not in SEGMENTS:
            continue
        patch_seg = SEGMENTS[target["name"]]
        for i in range(s["size"] // 12):
            r_off, r_info, _r_add = struct.unpack_from("<IIi", elf, s["offset"] + i * 12)
            rtype = r_info & 0xFF
            if rtype == R_XTENSA_SLOT0_OP:
                continue  # PC-relative, already resolved by the linker
            if rtype != R_XTENSA_32_ABS:
                raise ElfError(f"unsupported relocation type {rtype} in {s['name']}")
            if r_off % 4 != 0:
                raise ElfError(f"unaligned 32-bit relocation at 0x{r_off:x}")
            patch_off = r_off - seg_addr[target["name"]]
            blob = seg_bytes[target["name"]]
            value, = struct.unpack_from("<I", blob, patch_off)
            target_seg, _ = locate(value)
            relocs.append((patch_off, patch_seg, target_seg))

    reloc_sites = set()
    # reloc patch offsets are relative to the patched segment; rebuild absolute file offsets below after body layout is known
    iram = seg_bytes[".iram"]
    ro = seg_bytes[".dram_ro"]
    data = seg_bytes[".dram_data"]
    bss_size = len(seg_bytes[".dram_bss"])
    if not (0 <= entry_addr < len(iram)):
        raise ElfError("entry is not inside the IRAM segment")

    body = iram + ro + data
    patch_abs = set()
    seg_base = {0: 0, 1: len(iram), 2: len(iram) + len(ro)}
    for off, ps, _ts in relocs:
        if ps in seg_base:
            patch_abs.add(seg_base[ps] + off)
    literals_end = max(_symbols(elf, secs).get("_hos_literals_end", 0), entry_addr)
    if literals_end > len(iram):
        literals_end = len(iram)
    scan_ranges = [(0, literals_end), (len(iram), len(body))]
    for start, end in scan_ranges:
        for off in range(start, end - 3, 4):
            if off in patch_abs:
                continue
            value = struct.unpack_from("<I", body, off)[0]
            if _mmio(value):
                raise ElfError(f"direct hardware address 0x{value:08x} is not allowed; use hos_api calls")
    reloc_offset = HEADER_SIZE + len(body)
    reloc_blob = b"".join(struct.pack("<IBBBB", off, ps, ts, 1, 0) for off, ps, ts in relocs)
    image_size = reloc_offset + len(reloc_blob)
    nm = name.encode("ascii")[:15]
    header = struct.pack(
        "<4sHHHHIIIIIIIII16s",
        MAGIC, ABI_VERSION, FLAG_WINDOWED | FLAG_SYSCALL_ONLY, HEADER_SIZE, 8,
        entry_addr, len(iram), len(ro), len(data), bss_size,
        reloc_offset, len(relocs), image_size, 0, nm + b"\0" * (16 - len(nm)),
    )
    assert len(header) == HEADER_SIZE
    image = bytearray(header + body + reloc_blob)
    crc = zlib.crc32(bytes(image)) & 0xFFFFFFFF
    struct.pack_into("<I", image, 44, crc)
    return bytes(image)



def _undefined_symbols(elf: bytes, secs: list[dict]) -> list[str]:
    out: list[str] = []
    for s in secs:
        if s["type"] != 2:
            continue
        strtab = secs[s["link"]]
        for i in range(s["size"] // 16):
            st_name, _st_value, _sz, st_info, _o, st_shndx = struct.unpack_from("<IIIBBH", elf, s["offset"] + i * 16)
            if st_shndx != 0 or st_name == 0:
                continue
            bind = st_info >> 4
            if bind == 0 and False:
                continue
            start = strtab["offset"] + st_name
            end = elf.index(b"\0", start)
            nm = elf[start:end].decode()
            if nm:
                out.append(nm)
    return out


def _mmio(v: int) -> bool:
    return (0x3FF00000 <= v < 0x40000000) or (0x60000000 <= v < 0x60040000)

def _symbols(elf: bytes, secs: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in secs:
        if s["type"] != 2:
            continue
        strtab = secs[s["link"]]
        for i in range(s["size"] // 16):
            st_name, st_value, _sz, _info, _o, st_shndx = struct.unpack_from("<IIIBBH", elf, s["offset"] + i * 16)
            start = strtab["offset"] + st_name
            end = elf.index(b"\0", start)
            nm = elf[start:end].decode()
            if nm and st_shndx != 0:
                out[nm] = st_value
    return out


def describe(image: bytes) -> str:
    f = struct.unpack_from("<4sHHHHIIIIIIIII16s", image, 0)
    return (f"{f[14].split(bytes(1))[0].decode()}: {len(image)} bytes, entry=0x{f[5]:x}, "
            f"iram={f[6]} rodata={f[7]} data={f[8]} bss={f[9]} relocs={f[11]} crc32={f[13]:08x}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("elf")
    ap.add_argument("out")
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    name = a.name or Path(a.out).stem
    try:
        image = pack(Path(a.elf).read_bytes(), name)
    except ElfError as exc:
        print(f"hosx_pack: {exc}", file=sys.stderr)
        return 1
    Path(a.out).write_bytes(image)
    print("HOSX " + describe(image))
    return 0


if __name__ == "__main__":
    sys.exit(main())
