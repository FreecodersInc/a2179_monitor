# Native Xtensa programs in Handheld OS

Handheld OS can run our own native Xtensa machine-code programs on the ESP32.
A program is compiled C (inline Xtensa assembler allowed) built on the host with
`xtensa-esp32-elf-gcc`, packed into a relocatable `.hos` binary, stored in the
external W25Q128 flash, loaded into internal instruction RAM (IRAM), relocated,
and called by the OS. Text scripts (`PRINT`/`SENSOR`/`HAPTIC` lines) and foreign
ESP32 firmware images are out of scope.

## Binary format: HOSX v1

All fields are little endian. The 64-byte header is defined in
`esp32/apps/include/hos_abi.h` (`hosx_header_t`).

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `HOSX` |
| 4 | 2 | abi_version = 1 |
| 6 | 2 | flags (bit 0 = windowed ABI entry) |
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

## OS call table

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

## Host build

```
cd esp32/apps
make            # or: python3 build_apps.py --out-dir build
```

`build_apps.py` compiles each `checks/*.c` with
`-Os -ffreestanding -fno-pic -mtext-section-literals -mlongcalls -mabi=windowed`,
links it at address 0 with `hosx.ld` and `--emit-relocs`, and packs it with
`hosx_pack.py` into `build/<name>.hos`.

## Loader

1. Upload: `native begin <id> <size>`, `native chunk <b64>`..., `native commit`.
   The OS validates magic, ABI, sizes, entry, relocation records and CRC32.
2. Store: the image is written to the external W25Q128 flash native area,
   sectors 16..31 (8 slots of 8 KB). The emulated W25Q128 window grew from
   16 to 32 sectors (64 KB to 128 KB). The backing buffer is heap allocated so
   static DRAM stays within limits. Installed apps keep sectors 0..15.
   The stored bytes are read back and compared.
3. Load: `native start <id> [timeout_ms]` reads the image from external flash,
   allocates the IRAM segment with `heap_caps_aligned_alloc(4, ..., MALLOC_CAP_EXEC | MALLOC_CAP_32BIT | MALLOC_CAP_INTERNAL)`
   (not PSRAM), allocates rodata + data + bss in DRAM, copies with 32-bit
   accesses (IRAM only allows 32-bit access), applies relocations, then
   `memw` + `isync`.
4. Run: the program runs in its own FreeRTOS task at the same priority as the
   control loop, so the OS keeps answering commands while a program runs.
   `exit(code)` uses `longjmp` back to the task wrapper. A normal return from
   `entry` is also a clean exit with the returned code.
5. Recovery: a supervisor task checks every 50 ms and aborts a program that
   runs longer than its timeout (default 3000 ms, reason `watchdog`). Any
   button press while a native program runs aborts it (reason `button`).
   `native stop` aborts on request (reason `stop`). Abort deletes the program
   task, releases its memory and returns the screen to the OS. The session
   stays alive.

Status and debug: `native status`, `native debug`, `native list`,
`native delete <id>`, `native release` (give the mini e-ink back to the OS UI).
Debug reports state, exit code, reason, captured output, IRAM/DRAM/entry
addresses, `iram_exec`, relocation count, flash address, elapsed time and aborts.

## Web monitor

`esp32/tools/web_screen.py` exposes `/api/native` (list),
`POST /api/native/load`, `POST /api/native/start`, `GET /api/native/status`,
`GET /api/native/debug`, `POST /api/native/stop`. The browser only forwards
these requests and shows device output. It never executes native code.
The web UI has a "Native Xtensa" tab.

## Check programs

| Program | Check |
|---|---|
| `01_draw_screen` | draw on mini e-ink and return 0 |
| `02_buttons_encoder` | read button press counts and encoder position |
| `03_sensors` | read sensor snapshot |
| `04_haptic` | DRV2605L pulse, trigger count increases |
| `05_asm_compute` | C + inline asm (`mull`, `slli`, `add`, `xor`, `rsr.ccount`), result 813, exit 0 |
| `06_self_exit` | `exit(42)` from a nested call |
| `07_hang` | infinite loop, recovered by button, then by watchdog |
| `08_web_hello` | loaded and started through the web monitor HTTP API, returns 8 |

Tests: `esp32/tests/test_native_prog.c` (host C) and
`esp32/tests/test_native_prog.py` (packager + web bridge). The QEMU scenario in
`esp32/tools/scenario_check.py` builds the eight programs and runs them on the
virtual device.
