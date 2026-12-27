# Native Xtensa programs in Handheld OS

Handheld OS can run our own native Xtensa machine-code programs on the ESP32.
A program is compiled C (inline Xtensa assembler allowed) built on the host with
`xtensa-esp32-elf-gcc`, packed into a relocatable `.hos` binary, stored in the
external W25Q128 flash, loaded into internal instruction RAM (IRAM), relocated,
and called by the OS. Programs reach hardware, memory, files, and inter-program
streams strictly through the `hos_api_t` call table.

## Binary format: HOSX v2

All fields are little endian. The 64-byte header is defined in
`esp32/apps/include/hos_abi.h` (`hosx_header_t`).

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `HOSX` |
| 4 | 2 | abi_version = 2 |
| 6 | 2 | flags (bit 0 = `HOSX_FLAG_WINDOWED_ABI`, bit 1 = `HOSX_FLAG_SYSCALL_ONLY`) |
| 8 | 2 | header_size = 64 |
| 10 | 2 | reloc_entry_size = 8 |
| 12 | 4 | entry_offset, byte offset of `entry` in the IRAM segment |
| 16 | 4 | iram_size (code + literal pools, 4-byte padded) |
| 20 | 4 | rodata_size (4-byte padded) |
| 24 | 4 | data_size (4-byte padded) |
| 28 | 4 | bss_size |
| 32 | 4 | reloc_offset |
| 36 | 4 | reloc_count |
| 40 | 4 | image_size (whole file) |
| 44 | 4 | crc32 (IEEE) over the file with this field zeroed |
| 48 | 16 | name, NUL padded |

After the header: IRAM segment, rodata, data, relocation table. BSS is not stored.

Link-time addresses are contiguous from 0:
`[0, iram) [iram, iram+rodata) [.. +data) [.. +bss)`.

Relocation record (8 bytes): `u32 offset`, `u8 patch_seg`, `u8 target_seg`,
`u8 kind` (1 = ABS32), `u8 reserved`. `offset` is relative to `patch_seg`.
Segments: 0 IRAM, 1 rodata, 2 data, 3 bss.

Only 32-bit absolute addresses need fixups. `l32r` literal loads, branches,
jumps and `call0`/`call8` are PC relative, so they stay valid when a segment
moves as a whole (`R_XTENSA_SLOT0_OP` relocations are resolved by the linker and
dropped by the packager). Any other relocation type is rejected at build time.

## Syscall-only boundary enforcement

Native programs cannot link against OS/ESP-IDF/ROM symbols or access peripheral
MMIO registers directly:
1. **Link time (`hosx.ld`, `build_apps.py`)**: freestanding compile (`-ffreestanding -fno-pic -fno-builtin`), no stdlib, unresolved symbols fail linking.
2. **Pack time (`hosx_pack.py`)**: rejects any undefined ELF symbol, rejects any non-relocated 32-bit literal pool / rodata / data word in ESP32 MMIO ranges (`0x3FF00000..0x3FFFFFFF`, `0x60000000..0x6003FFFF`), and sets `HOSX_FLAG_SYSCALL_ONLY`.
3. **Load time (`native_validate`)**: requires `abi_version == 2`, `HOSX_FLAG_SYSCALL_ONLY`, valid CRC32, and strictly in-segment relocation records.

## OS call table (`hos_api_t`)

`int entry(const hos_api_t *api, void *ctx)` receives the OS call table. Programs
link against no OS symbols, so the binary stays independent of the OS build.

| Call | Purpose |
|---|---|
| `screen_clear/pixel/rect/text/flush` | draw on the 296x128 mini e-ink |
| `button_pressed/button_presses` | BACK, ACTION, encoder switch |
| `encoder_position` | rotary encoder step counter |
| `sensors_read` | snapshot: pressure, accel, gyro, heading, humidity, RTC, GPS |
| `haptic_pulse/haptic_triggers` | DRV2605L effect pulse |
| `log/log_int` | output captured by the OS and shown by the web monitor |
| `millis/sleep_ms/yield` | time |
| `exit(code)` | clean exit back to Handheld OS, never returns |
| `mem_alloc/mem_realloc/mem_free/mem_stats` | per-program controlled heap (16 KB quota, 64 blocks, auto-reclaimed on exit/kill) |
| `fs_open/fs_read/fs_write/fs_seek/fs_close/fs_list/fs_delete/fs_stat` | files on external W25Q128 flash (32 files x 3968 B, open FDs auto-closed on exit/kill) |
| `stdin_read/stdin_avail/stdout_write` | Unix-style inter-program streams (2 KB bounded pipe buffer) |

## W25Q128 External Flash Layout (80 x 4 KB = 320 KB emulated window)

- Sectors `0..15` (64 KB): installed app slots (`EXT_FLASH_APP_SECTORS`).
- Sectors `16..47` (128 KB): native Xtensa program slots (`NATIVE_MAX_PROGRAMS = 16`, 8 KB each).
- Sectors `48..79` (128 KB): `ext_fs` filesystem (32 sectors; 128-byte `HOSF` header + up to 3968 B payload per file).
- Emulated W25Q128 sectors in `bus.c` are lazily allocated on write and freed on erase so untouched sectors consume zero DRAM.

## Inter-program pipes

`native pipe <first> <second> [timeout_ms]` runs `first`, captures its `stdout_write`
bytes into the bounded 2 KB pipe buffer, reclaims `first`'s memory and FDs, and
launches `second` from `native_poll()` with `first`'s stdout as `second`'s `stdin`.

## Control channel commands

- `native begin/chunk/commit/list/start/pipe/stop/status/debug/release/delete`
- `fs list`, `fs read <path>`, `fs delete <path>`, `fs format`

## Tests & QEMU checks

- Host C tests: `esp32/tests/test_native_prog.c` (header/CRC/reloc, allocator + quota, W25Q128 files + `fs` commands, streams).
- Python tests: `esp32/tests/test_native_prog.py` (all 12 check apps build, HOSX v2 validation, `HOSX_FLAG_SYSCALL_ONLY`, MMIO & external-symbol rejection, web bridge).
- QEMU scenario (`esp32/tools/scenario_check.py`): 12 native check apps (`01_draw_screen` .. `12_pipe_dst`) covering screen, inputs, sensors, haptic, inline asm, `exit()`, hang recovery by button and watchdog, web monitor, controlled memory, external flash files + `fs list/read`, and inter-program pipes.
