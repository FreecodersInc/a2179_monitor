/* Handheld OS native Xtensa program ABI (HOSX v2).
 *
 * Shared by the OS loader (esp32/main/native_prog.c) and by native programs
 * built on the host with xtensa-esp32-elf-gcc (esp32/apps). Keep this header
 * freestanding: it must compile both inside ESP-IDF and with the bare
 * cross compiler.
 */
#ifndef HOS_ABI_H
#define HOS_ABI_H

#include <stdint.h>

#define HOSX_MAGIC0 'H'
#define HOSX_MAGIC1 'O'
#define HOSX_MAGIC2 'S'
#define HOSX_MAGIC3 'X'
#define HOSX_ABI_VERSION 2u
#define HOSX_HEADER_SIZE 64u
#define HOSX_RELOC_SIZE 8u
#define HOSX_NAME_LEN 16u

/* Header flags */
#define HOSX_FLAG_WINDOWED_ABI 0x0001u /* entry is a windowed-ABI (entry/retw) function */
#define HOSX_FLAG_SYSCALL_ONLY 0x0002u /* verified zero external symbols & zero direct MMIO */

/* Relocation record kinds */
#define HOSX_RELOC_ABS32 1u /* 32-bit absolute address stored in the image */

/* Segment ids used in relocation records */
#define HOSX_SEG_IRAM 0u   /* code + literal pools, loaded into internal IRAM */
#define HOSX_SEG_RODATA 1u /* loaded into DRAM */
#define HOSX_SEG_DATA 2u   /* loaded into DRAM */
#define HOSX_SEG_BSS 3u    /* zeroed in DRAM */

/* Per-program controlled heap limits */
#define HOS_MEM_QUOTA_BYTES 16384u
#define HOS_MEM_MAX_BLOCKS  64u

/* External W25Q128 flash filesystem constants */
#define HOS_O_RDONLY  0x01u
#define HOS_O_WRONLY  0x02u
#define HOS_O_RDWR    0x03u
#define HOS_O_CREAT   0x04u
#define HOS_O_TRUNC   0x08u
#define HOS_O_APPEND  0x10u

#define HOS_SEEK_SET  0
#define HOS_SEEK_CUR  1
#define HOS_SEEK_END  2

#define HOS_FS_NAME_MAX      64u
#define HOS_FS_MAX_FDS       8u
#define HOS_FS_MAX_FILE_SIZE 3968u

/* Inter-program pipe / stream buffer limit */
#define HOS_PIPE_BUF_SIZE 2048u

/* All multi-byte fields are little endian. Offsets are from the file start.
 *
 *  off size field
 *   0   4   magic "HOSX"
 *   4   2   abi_version (2)
 *   6   2   flags (WINDOWED_ABI | SYSCALL_ONLY)
 *   8   2   header_size (64)
 *  10   2   reloc_entry_size (8)
 *  12   4   entry_offset (byte offset of entry inside the IRAM segment)
 *  16   4   iram_size
 *  20   4   rodata_size
 *  24   4   data_size
 *  28   4   bss_size
 *  32   4   reloc_offset
 *  36   4   reloc_count
 *  40   4   image_size (total file size)
 *  44   4   crc32 (IEEE, over the whole file with this field zeroed)
 *  48  16   name (NUL padded)
 *
 * Layout after the header: IRAM segment, rodata, data, relocation table.
 * Link-time addresses are laid out as
 *   [0, iram) [iram, iram+rodata) [.. +data) [.. +bss)
 * so a stored absolute address identifies its target segment by range.
 *
 * Relocation record (8 bytes): u32 offset, u8 patch_seg, u8 target_seg,
 * u8 kind (HOSX_RELOC_ABS32), u8 reserved. offset is relative to patch_seg.
 */
typedef struct __attribute__((packed)) {
    uint8_t magic[4];
    uint16_t abi_version;
    uint16_t flags;
    uint16_t header_size;
    uint16_t reloc_entry_size;
    uint32_t entry_offset;
    uint32_t iram_size;
    uint32_t rodata_size;
    uint32_t data_size;
    uint32_t bss_size;
    uint32_t reloc_offset;
    uint32_t reloc_count;
    uint32_t image_size;
    uint32_t crc32;
    char name[HOSX_NAME_LEN];
} hosx_header_t;

typedef struct __attribute__((packed)) {
    uint32_t offset;
    uint8_t patch_seg;
    uint8_t target_seg;
    uint8_t kind;
    uint8_t reserved;
} hosx_reloc_t;

/* Button ids, same numbering as the OS button_id_t */
#define HOS_BTN_BACK 0
#define HOS_BTN_ACTION 1
#define HOS_BTN_ENC_SW 2

/* Sensor snapshot filled by hos_api_t.sensors_read */
typedef struct {
    int32_t pressure_pa;
    int32_t baro_temp_centi_c;
    int16_t ax_mg;
    int16_t ay_mg;
    int16_t az_mg;
    int16_t gx_dps;
    int16_t gy_dps;
    int16_t gz_dps;
    uint16_t heading_deg;
    int32_t humidity_temp_centi_c;
    uint16_t rh_centi_pct;
    uint16_t rtc_year;
    uint8_t rtc_month;
    uint8_t rtc_day;
    uint8_t rtc_hour;
    uint8_t rtc_min;
    uint8_t rtc_sec;
    uint8_t gps_fix;
    uint8_t gps_sats;
    int32_t gps_lat_e6;
    int32_t gps_lon_e6;
} hos_sensors_t;

/* Controlled per-program memory statistics filled by hos_api_t.mem_stats */
typedef struct {
    uint32_t quota_bytes;
    uint32_t used_bytes;
    uint32_t peak_bytes;
    uint32_t live_blocks;
    uint32_t total_allocs;
    uint32_t total_frees;
} hos_mem_stats_t;

/* File metadata returned by hos_api_t.fs_list / fs_stat */
typedef struct {
    char name[HOS_FS_NAME_MAX];
    uint32_t size;
    uint32_t crc32;
} hos_fs_entry_t;

/* OS call table (HOSX v2). The OS passes a pointer to a const table to entry().
 * Programs never link against OS symbols and never touch hardware MMIO directly;
 * every hardware, memory, file, and stream operation goes strictly through this table. */
typedef struct hos_api {
    uint32_t abi_version;
    uint32_t struct_size;
    /* mini e-ink screen, 296x128, 1 = black */
    void (*screen_clear)(int black);
    void (*screen_pixel)(int x, int y, int black);
    void (*screen_rect)(int x, int y, int w, int h, int fill);
    void (*screen_text)(int x, int y, const char *text);
    void (*screen_flush)(void);
    /* buttons and rotary encoder */
    int (*button_pressed)(int button_id);
    uint32_t (*button_presses)(int button_id);
    int32_t (*encoder_position)(void);
    /* sensors */
    int (*sensors_read)(hos_sensors_t *out);
    /* haptic driver DRV2605L, returns 1 on success */
    int (*haptic_pulse)(uint32_t effect_id);
    uint32_t (*haptic_triggers)(void);
    /* log, captured by the OS and shown in the web monitor */
    void (*log)(const char *text);
    void (*log_int)(const char *label, int32_t value);
    /* time */
    uint32_t (*millis)(void);
    void (*sleep_ms)(uint32_t ms);
    void (*yield)(void);
    /* clean exit back to Handheld OS, never returns */
    void (*exit)(int code);
    /* controlled per-program memory allocator (auto-reclaimed on exit/kill) */
    void *(*mem_alloc)(uint32_t size);
    void *(*mem_realloc)(void *ptr, uint32_t new_size);
    void (*mem_free)(void *ptr);
    void (*mem_stats)(hos_mem_stats_t *out);
    /* files on external W25Q128 flash (open FDs auto-closed on exit/kill) */
    int (*fs_open)(const char *path, uint32_t flags);
    int (*fs_read)(int fd, void *buf, uint32_t len);
    int (*fs_write)(int fd, const void *buf, uint32_t len);
    int (*fs_seek)(int fd, int32_t offset, int whence);
    int (*fs_close)(int fd);
    int (*fs_list)(uint32_t index, hos_fs_entry_t *out);
    int (*fs_delete)(const char *path);
    int (*fs_stat)(const char *path, hos_fs_entry_t *out);
    /* inter-program Unix-style standard streams */
    int (*stdin_read)(void *buf, uint32_t len);
    int (*stdin_avail)(void);
    int (*stdout_write)(const void *buf, uint32_t len);
} hos_api_t;

typedef int (*hos_entry_fn)(const hos_api_t *api, void *ctx);

#endif
