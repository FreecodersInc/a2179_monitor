#include "native_prog.h"
#include "ext_fs.h"

#include "epd_ui.h"
#include "periph_mgr.h"
#include "sensors.h"
#include "trace.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include <setjmp.h>
#endif

#define NATIVE_FIRST_ADDR (NATIVE_FLASH_FIRST_SECTOR * EXT_FLASH_SECTOR_SIZE)
#define NATIVE_TASK_STACK 6144
#define NATIVE_TASK_PRIO 1 /* same as the control loop task, time sliced */

static native_slot_t s_slots[NATIVE_MAX_PROGRAMS];
static native_status_t s_status;
static const char *s_error = "";
static int32_t s_encoder_pos = 0;
static bool s_inited = false;

/* Loaded image memory */
static uint8_t *s_iram = NULL;
static uint8_t *s_dram = NULL;
static volatile bool s_task_alive = false;
static volatile bool s_abort_requested = false;
static const char *s_abort_reason = "";
static uint32_t s_started_ms = 0;
static uint32_t s_heartbeat_ms = 0;

static uint32_t now_ms(void)
{
#ifdef ESP_PLATFORM
    return (uint32_t)(esp_timer_get_time() / 1000);
#else
    static uint32_t fake = 0;
    return fake++;
#endif
}

uint32_t native_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(crc & 1u)));
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static uint32_t rd32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t rd16(const uint8_t *p)
{
    return (uint16_t)(p[0] | (p[1] << 8));
}

static void parse_header(const uint8_t *img, hosx_header_t *h)
{
    memcpy(h->magic, img, 4);
    h->abi_version = rd16(img + 4);
    h->flags = rd16(img + 6);
    h->header_size = rd16(img + 8);
    h->reloc_entry_size = rd16(img + 10);
    h->entry_offset = rd32(img + 12);
    h->iram_size = rd32(img + 16);
    h->rodata_size = rd32(img + 20);
    h->data_size = rd32(img + 24);
    h->bss_size = rd32(img + 28);
    h->reloc_offset = rd32(img + 32);
    h->reloc_count = rd32(img + 36);
    h->image_size = rd32(img + 40);
    h->crc32 = rd32(img + 44);
    memcpy(h->name, img + 48, HOSX_NAME_LEN);
    h->name[HOSX_NAME_LEN - 1] = '\0';
}


static bool is_reloc_patch(const uint8_t *img, const hosx_header_t *h, uint32_t file_off)
{
    for (uint32_t i = 0; i < h->reloc_count; ++i) {
        const uint8_t *r = img + h->reloc_offset + i * HOSX_RELOC_SIZE;
        uint32_t off = rd32(r);
        uint8_t patch = r[4];
        uint32_t base = HOSX_HEADER_SIZE;
        if (patch == HOSX_SEG_RODATA) base += h->iram_size;
        else if (patch == HOSX_SEG_DATA) base += h->iram_size + h->rodata_size;
        else if (patch == HOSX_SEG_BSS) continue;
        if (base + off == file_off) return true;
    }
    return false;
}

static bool mmio_addr(uint32_t v)
{
    if (v >= 0x3FF00000u && v < 0x40000000u) return true;
    if (v >= 0x60000000u && v < 0x60040000u) return true;
    return false;
}

static const char *scan_direct_mmio(const uint8_t *img, const hosx_header_t *h)
{
    uint32_t body = h->iram_size + h->rodata_size + h->data_size;
    for (uint32_t off = 0; off + 4u <= body; off += 4u) {
        uint32_t file_off = HOSX_HEADER_SIZE + off;
        if (is_reloc_patch(img, h, file_off)) continue;
        uint32_t v = rd32(img + file_off);
        if (mmio_addr(v)) return "direct_mmio";
    }
    return NULL;
}

const char *native_validate(const uint8_t *img, size_t len, hosx_header_t *out_hdr)
{
    if (!img || len < HOSX_HEADER_SIZE) return "too_short";
    if (len > NATIVE_MAX_IMAGE) return "too_large";
    hosx_header_t h;
    parse_header(img, &h);
    if (out_hdr) *out_hdr = h;
    if (h.magic[0] != 'H' || h.magic[1] != 'O' || h.magic[2] != 'S' || h.magic[3] != 'X') return "bad_magic";
    if (h.abi_version != 1u && h.abi_version != HOSX_ABI_VERSION) return "bad_abi";
    if (h.abi_version == HOSX_ABI_VERSION && (h.flags & HOSX_FLAG_SYSCALL_ONLY) == 0) return "not_syscall_only";
    if (h.header_size != HOSX_HEADER_SIZE || h.reloc_entry_size != HOSX_RELOC_SIZE) return "bad_header";
    if (h.image_size != len) return "size_mismatch";
    if ((h.iram_size & 3u) || (h.rodata_size & 3u) || (h.data_size & 3u)) return "unaligned_segment";
    if (h.iram_size == 0 || h.iram_size > 48u * 1024u) return "bad_iram_size";
    uint32_t body = h.iram_size + h.rodata_size + h.data_size;
    if (h.reloc_offset != HOSX_HEADER_SIZE + body) return "bad_reloc_offset";
    if (h.reloc_count > 4096u) return "too_many_relocs";
    if (h.reloc_offset + h.reloc_count * HOSX_RELOC_SIZE != len) return "bad_reloc_table";
    if (h.entry_offset >= h.iram_size || (h.entry_offset & 3u)) return "bad_entry";
    if (h.bss_size > 32u * 1024u) return "bad_bss_size";
    if (h.rodata_size + h.data_size + h.bss_size > 48u * 1024u) return "dram_too_large";

    uint8_t *tmp = (uint8_t *)malloc(len);
    if (!tmp) return "no_memory";
    memcpy(tmp, img, len);
    memset(tmp + 44, 0, 4);
    uint32_t crc = native_crc32(tmp, len);
    free(tmp);
    if (crc != h.crc32) return "crc_mismatch";

    uint32_t seg_sizes[4] = { h.iram_size, h.rodata_size, h.data_size, h.bss_size ? h.bss_size : 0u };
    for (uint32_t i = 0; i < h.reloc_count; ++i) {
        const uint8_t *r = img + h.reloc_offset + i * HOSX_RELOC_SIZE;
        uint32_t off = rd32(r);
        uint8_t patch = r[4];
        uint8_t target = r[5];
        uint8_t kind = r[6];
        if (kind != HOSX_RELOC_ABS32) return "bad_reloc_kind";
        if (patch > HOSX_SEG_DATA || target > HOSX_SEG_BSS) return "bad_reloc_segment";
        if ((off & 3u) || off + 4u > seg_sizes[patch]) return "bad_reloc_offset";
    }
    if (h.abi_version == HOSX_ABI_VERSION) {
        const char *mmio = scan_direct_mmio(img, &h);
        if (mmio) return mmio;
    }
    return NULL;
}

void native_init(void)
{
    memset(s_slots, 0, sizeof(s_slots));
    memset(&s_status, 0, sizeof(s_status));
    s_status.state = NATIVE_IDLE;
    s_status.reason = "none";
    s_error = "";
    s_inited = true;
    ext_fs_init();
}

static void set_error(const char *e)
{
    s_error = e ? e : "";
}

const char *native_last_error(void)
{
    return s_error;
}

const char *native_state_name(native_state_t s)
{
    switch (s) {
        case NATIVE_RUNNING: return "running";
        case NATIVE_EXITED:  return "exited";
        case NATIVE_ABORTED: return "aborted";
        case NATIVE_FAULTED: return "faulted";
        case NATIVE_IDLE:
        default:             return "idle";
    }
}

int native_find(const char *id)
{
    if (!id) return -1;
    for (int i = 0; i < NATIVE_MAX_PROGRAMS; ++i) {
        if (s_slots[i].valid && strcmp(s_slots[i].id, id) == 0) return i;
    }
    return -1;
}

int native_count(void)
{
    int n = 0;
    for (int i = 0; i < NATIVE_MAX_PROGRAMS; ++i) n += s_slots[i].valid ? 1 : 0;
    return n;
}

const native_slot_t *native_slot(int idx)
{
    if (idx < 0 || idx >= NATIVE_MAX_PROGRAMS) return NULL;
    return &s_slots[idx];
}

bool native_store(const char *id, const uint8_t *img, size_t len)
{
    if (!s_inited) native_init();
    if (!id || !id[0] || strlen(id) >= sizeof(s_slots[0].id)) {
        set_error("bad_id");
        return false;
    }
    hosx_header_t h;
    const char *bad = native_validate(img, len, &h);
    if (bad) {
        set_error(bad);
        return false;
    }
    if (!periph_is_enabled(PERIPH_EXT_FLASH)) {
        set_error("ext_flash_disabled");
        return false;
    }
    int idx = native_find(id);
    if (idx < 0) {
        for (int i = 0; i < NATIVE_MAX_PROGRAMS; ++i) {
            if (!s_slots[i].valid) { idx = i; break; }
        }
    }
    if (idx < 0) {
        set_error("slots_full");
        return false;
    }
    uint32_t addr = NATIVE_FIRST_ADDR + (uint32_t)idx * NATIVE_SLOT_SIZE;
    uint32_t first_sector = addr / EXT_FLASH_SECTOR_SIZE;
    for (uint32_t s = 0; s < NATIVE_SLOT_SIZE / EXT_FLASH_SECTOR_SIZE; ++s) {
        if (!ext_flash_erase_sector(first_sector + s)) {
            set_error("erase_failed");
            return false;
        }
    }
    if (!ext_flash_write(addr, img, len)) {
        set_error("write_failed");
        return false;
    }
    /* Read back through the W25Q128 driver and verify. */
    uint8_t *rb = (uint8_t *)malloc(len);
    if (!rb) {
        set_error("no_memory");
        return false;
    }
    bool ok = ext_flash_read(addr, rb, len) && memcmp(rb, img, len) == 0;
    if (!ok) {
        free(rb);
        set_error("readback_mismatch");
        return false;
    }
    free(rb);
    native_slot_t *slot = &s_slots[idx];
    slot->valid = true;
    snprintf(slot->id, sizeof(slot->id), "%s", id);
    slot->flash_addr = addr;
    slot->size = (uint32_t)len;
    slot->crc32 = h.crc32;
    memcpy(slot->name, h.name, HOSX_NAME_LEN);
    set_error("");
    char buf[160];
    snprintf(buf, sizeof(buf), "\"id\":\"%s\",\"slot\":%d,\"flash_addr\":%lu,\"bytes\":%lu,\"crc32\":\"%08lx\"",
             slot->id, idx, (unsigned long)addr, (unsigned long)len, (unsigned long)h.crc32);
    trace_event("native_store", buf);
    return true;
}

bool native_delete(const char *id)
{
    int idx = native_find(id);
    if (idx < 0) {
        set_error("not_found");
        return false;
    }
    if (s_status.state == NATIVE_RUNNING && strcmp(s_status.id, id) == 0) {
        set_error("program_running");
        return false;
    }
    memset(&s_slots[idx], 0, sizeof(s_slots[idx]));
    set_error("");
    return true;
}

/* ---------------- output capture ---------------- */

static void out_append(const char *s)
{
    if (!s) return;
    size_t cur = strlen(s_status.output);
    if (cur && cur + 1 < sizeof(s_status.output)) {
        s_status.output[cur++] = '|';
        s_status.output[cur] = '\0';
    }
    for (const char *p = s; *p && cur + 1 < sizeof(s_status.output); ++p) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\' || c == '|' || c < 0x20) c = ' ';
        s_status.output[cur++] = (char)c;
    }
    s_status.output[cur] = '\0';
    s_status.output_len = (uint32_t)cur;
}


/* ---------------- per-program memory ---------------- */

typedef struct {
    void *ptr;
    uint32_t size;
    bool live;
} hos_block_t;

static hos_block_t s_blocks[HOS_MEM_MAX_BLOCKS];
static uint32_t s_mem_used = 0;
static uint32_t s_mem_peak = 0;
static uint32_t s_mem_allocs = 0;
static uint32_t s_mem_frees = 0;

static void mem_reset(void)
{
    for (uint32_t i = 0; i < HOS_MEM_MAX_BLOCKS; ++i) {
        if (s_blocks[i].live && s_blocks[i].ptr) free(s_blocks[i].ptr);
    }
    memset(s_blocks, 0, sizeof(s_blocks));
    s_mem_used = 0;
    s_mem_peak = 0;
    s_mem_allocs = 0;
    s_mem_frees = 0;
}

static int mem_find(void *ptr)
{
    if (!ptr) return -1;
    for (uint32_t i = 0; i < HOS_MEM_MAX_BLOCKS; ++i) {
        if (s_blocks[i].live && s_blocks[i].ptr == ptr) return (int)i;
    }
    return -1;
}

static void *api_mem_alloc(uint32_t size)
{
    if (size == 0 || size > HOS_MEM_QUOTA_BYTES) return NULL;
    size = (size + 3u) & ~3u;
    if (s_mem_used + size > HOS_MEM_QUOTA_BYTES) return NULL;
    int slot = -1;
    for (uint32_t i = 0; i < HOS_MEM_MAX_BLOCKS; ++i) {
        if (!s_blocks[i].live) { slot = (int)i; break; }
    }
    if (slot < 0) return NULL;
    void *ptr = calloc(1, size);
    if (!ptr) return NULL;
    s_blocks[slot].ptr = ptr;
    s_blocks[slot].size = size;
    s_blocks[slot].live = true;
    s_mem_used += size;
    if (s_mem_used > s_mem_peak) s_mem_peak = s_mem_used;
    s_mem_allocs++;
    return ptr;
}

static void api_mem_free(void *ptr)
{
    int i = mem_find(ptr);
    if (i < 0) return;
    free(s_blocks[i].ptr);
    s_mem_used -= s_blocks[i].size;
    s_blocks[i].ptr = NULL;
    s_blocks[i].size = 0;
    s_blocks[i].live = false;
    s_mem_frees++;
}

static void *api_mem_realloc(void *ptr, uint32_t new_size)
{
    if (!ptr) return api_mem_alloc(new_size);
    if (new_size == 0) {
        api_mem_free(ptr);
        return NULL;
    }
    int i = mem_find(ptr);
    if (i < 0) return NULL;
    new_size = (new_size + 3u) & ~3u;
    uint32_t old = s_blocks[i].size;
    if (s_mem_used - old + new_size > HOS_MEM_QUOTA_BYTES) return NULL;
    void *np = realloc(ptr, new_size);
    if (!np) return NULL;
    if (new_size > old) memset((uint8_t *)np + old, 0, new_size - old);
    s_blocks[i].ptr = np;
    s_blocks[i].size = new_size;
    s_mem_used = s_mem_used - old + new_size;
    if (s_mem_used > s_mem_peak) s_mem_peak = s_mem_used;
    return np;
}

static void api_mem_stats(hos_mem_stats_t *out)
{
    if (!out) return;
    uint32_t live = 0;
    for (uint32_t i = 0; i < HOS_MEM_MAX_BLOCKS; ++i) live += s_blocks[i].live ? 1u : 0u;
    out->quota_bytes = HOS_MEM_QUOTA_BYTES;
    out->used_bytes = s_mem_used;
    out->peak_bytes = s_mem_peak;
    out->live_blocks = live;
    out->total_allocs = s_mem_allocs;
    out->total_frees = s_mem_frees;
}

/* ---------------- streams between programs ---------------- */

static uint8_t s_stdout_buf[HOS_PIPE_BUF_SIZE];
static uint32_t s_stdout_len = 0;
static uint8_t s_stdin_buf[HOS_PIPE_BUF_SIZE];
static uint32_t s_stdin_len = 0;
static uint32_t s_stdin_pos = 0;
static bool s_pipe_active = false;
static char s_pipe_next[24];
static uint32_t s_pipe_timeout = 0;

static int api_stdout_write(const void *buf, uint32_t len)
{
    if (!buf && len) return -1;
    if (len == 0) return 0;
    if (s_stdout_len >= HOS_PIPE_BUF_SIZE) return 0;
    uint32_t room = HOS_PIPE_BUF_SIZE - s_stdout_len;
    if (len > room) len = room;
    memcpy(s_stdout_buf + s_stdout_len, buf, len);
    s_stdout_len += len;
    char tmp[97];
    uint32_t n = len < 96u ? len : 96u;
    memcpy(tmp, buf, n);
    tmp[n] = '\0';
    out_append(tmp);
    return (int)len;
}

static int api_stdin_read(void *buf, uint32_t len)
{
    if (!buf && len) return -1;
    if (s_stdin_pos >= s_stdin_len) return 0;
    uint32_t avail = s_stdin_len - s_stdin_pos;
    if (len > avail) len = avail;
    memcpy(buf, s_stdin_buf + s_stdin_pos, len);
    s_stdin_pos += len;
    return (int)len;
}

static int api_stdin_avail(void)
{
    return (int)(s_stdin_len - s_stdin_pos);
}

static int api_fs_open(const char *path, uint32_t flags) { return ext_fs_open(path, flags); }
static int api_fs_read(int fd, void *buf, uint32_t len) { return ext_fs_read(fd, buf, len); }
static int api_fs_write(int fd, const void *buf, uint32_t len) { return ext_fs_write(fd, buf, len); }
static int api_fs_seek(int fd, int32_t offset, int whence) { return ext_fs_seek(fd, offset, whence); }
static int api_fs_close(int fd) { return ext_fs_close(fd); }
static int api_fs_list(uint32_t index, hos_fs_entry_t *out) { return ext_fs_list(index, out); }
static int api_fs_delete(const char *path) { return ext_fs_delete(path); }
static int api_fs_stat(const char *path, hos_fs_entry_t *out) { return ext_fs_stat(path, out); }

static void release_program_resources(void)
{
    mem_reset();
    ext_fs_close_all(true);
}

/* ---------------- OS call table ---------------- */

static void api_screen_clear(int black) { epd_ui_native_acquire(); epd_ui_native_clear(black); }
static void api_screen_pixel(int x, int y, int black) { epd_ui_native_acquire(); epd_ui_native_pixel(x, y, black); }
static void api_screen_rect(int x, int y, int w, int h, int fill) { epd_ui_native_acquire(); epd_ui_native_rect(x, y, w, h, fill); }
static void api_screen_text(int x, int y, const char *t) { epd_ui_native_acquire(); epd_ui_native_text(x, y, t); }
static void api_screen_flush(void) { epd_ui_native_flush(); }

static int api_button_pressed(int id)
{
    if (id < 0 || id >= BTN_ID_COUNT) return 0;
    return button_is_pressed((button_id_t)id) ? 1 : 0;
}

static uint32_t api_button_presses(int id)
{
    if (id < 0 || id >= BTN_ID_COUNT) return 0;
    return button_press_count((button_id_t)id);
}

static int32_t api_encoder_position(void) { return s_encoder_pos; }

static int api_sensors_read(hos_sensors_t *out)
{
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    pressure_data_t p;
    if (sensor_read_pressure(&p)) {
        out->pressure_pa = p.pressure_pa;
        out->baro_temp_centi_c = p.temp_centi_c;
    }
    accel_data_t a;
    if (sensor_read_accel(&a)) {
        out->ax_mg = a.ax_mg;
        out->ay_mg = a.ay_mg;
        out->az_mg = a.az_mg;
    }
    gyro_data_t g;
    if (sensor_read_gyro(&g)) {
        out->gx_dps = g.gx_dps;
        out->gy_dps = g.gy_dps;
        out->gz_dps = g.gz_dps;
    }
    mag_data_t m;
    if (sensor_read_mag(&m)) out->heading_deg = m.heading_deg;
    humidity_data_t h;
    if (sensor_read_humidity(&h)) {
        out->humidity_temp_centi_c = h.temp_centi_c;
        out->rh_centi_pct = h.rh_centi_pct;
    }
    rtc_data_t r;
    if (sensor_read_rtc(&r)) {
        out->rtc_year = r.year;
        out->rtc_month = r.month;
        out->rtc_day = r.day;
        out->rtc_hour = r.hour;
        out->rtc_min = r.min;
        out->rtc_sec = r.sec;
    }
    gps_data_t gp;
    if (sensor_read_gps(&gp)) {
        out->gps_fix = gp.fix_valid ? 1 : 0;
        out->gps_sats = gp.satellites;
        out->gps_lat_e6 = gp.lat_e6;
        out->gps_lon_e6 = gp.lon_e6;
    }
    return 1;
}

static int api_haptic_pulse(uint32_t effect) { return haptic_vibrate((uint8_t)effect) ? 1 : 0; }

static uint32_t api_haptic_triggers(void)
{
    haptic_data_t h;
    if (!haptic_get_status(&h)) return 0;
    return h.trigger_count;
}

static void api_log(const char *t) { out_append(t); }

static void api_log_int(const char *label, int32_t v)
{
    char buf[64];
    snprintf(buf, sizeof(buf), "%s=%ld", label ? label : "", (long)v);
    out_append(buf);
}

static uint32_t api_millis(void) { return now_ms(); }

static void api_sleep_ms(uint32_t ms)
{
#ifdef ESP_PLATFORM
    if (ms == 0) ms = 1;
    vTaskDelay(pdMS_TO_TICKS(ms));
#else
    (void)ms;
#endif
    s_heartbeat_ms = now_ms();
}

static void api_yield(void)
{
#ifdef ESP_PLATFORM
    taskYIELD();
#endif
    s_heartbeat_ms = now_ms();
}

#ifdef ESP_PLATFORM
static jmp_buf s_exit_jmp;
static int s_exit_code;
#endif

static void api_exit(int code)
{
#ifdef ESP_PLATFORM
    s_exit_code = code;
    longjmp(s_exit_jmp, 1);
#else
    (void)code;
#endif
}

static const hos_api_t s_api = {
    HOSX_ABI_VERSION,
    sizeof(hos_api_t),
    api_screen_clear,
    api_screen_pixel,
    api_screen_rect,
    api_screen_text,
    api_screen_flush,
    api_button_pressed,
    api_button_presses,
    api_encoder_position,
    api_sensors_read,
    api_haptic_pulse,
    api_haptic_triggers,
    api_log,
    api_log_int,
    api_millis,
    api_sleep_ms,
    api_yield,
    api_exit,
    api_mem_alloc,
    api_mem_realloc,
    api_mem_free,
    api_mem_stats,
    api_fs_open,
    api_fs_read,
    api_fs_write,
    api_fs_seek,
    api_fs_close,
    api_fs_list,
    api_fs_delete,
    api_fs_stat,
    api_stdin_read,
    api_stdin_avail,
    api_stdout_write,
};

const hos_api_t *native_api_table(void) { return &s_api; }

/* ---------------- loader ---------------- */

static void copy32(uint8_t *dst, const uint8_t *src, size_t len)
{
    /* IRAM only allows 32-bit access on ESP32. len is a multiple of 4. */
    volatile uint32_t *d = (volatile uint32_t *)(void *)dst;
    for (size_t i = 0; i < len / 4; ++i) {
        uint32_t w;
        memcpy(&w, src + i * 4, 4);
        d[i] = w;
    }
}

static uint32_t load32(const uint8_t *p)
{
    uint32_t w;
    if (((uintptr_t)p & 3u) == 0 && (uintptr_t)p >= 0x40000000u && (uintptr_t)p < 0x40100000u) {
        w = *(const volatile uint32_t *)(const void *)p;
    } else {
        memcpy(&w, p, 4);
    }
    return w;
}

static void store32(uint8_t *p, uint32_t w)
{
    if (((uintptr_t)p & 3u) == 0 && (uintptr_t)p >= 0x40000000u && (uintptr_t)p < 0x40100000u) {
        *(volatile uint32_t *)(void *)p = w;
    } else {
        memcpy(p, &w, 4);
    }
}

static void free_image(void)
{
    if (s_iram) {
#ifdef ESP_PLATFORM
        heap_caps_free(s_iram);
#else
        free(s_iram);
#endif
        s_iram = NULL;
    }
    if (s_dram) {
        free(s_dram);
        s_dram = NULL;
    }
}

/* Load image bytes (already validated) into IRAM + DRAM and apply relocations. */
static const char *load_image(const uint8_t *img, const hosx_header_t *h)
{
    free_image();
    size_t dram_size = h->rodata_size + h->data_size + h->bss_size;
    dram_size = (dram_size + 3u) & ~3u;
#ifdef ESP_PLATFORM
    s_iram = (uint8_t *)heap_caps_aligned_alloc(4, h->iram_size, MALLOC_CAP_EXEC | MALLOC_CAP_32BIT | MALLOC_CAP_INTERNAL);
#else
    s_iram = (uint8_t *)malloc(h->iram_size);
#endif
    s_dram = (uint8_t *)calloc(1, dram_size ? dram_size : 4u);
    if (!s_iram || !s_dram) {
        free_image();
        return "no_exec_memory";
    }
    const uint8_t *src_iram = img + HOSX_HEADER_SIZE;
    const uint8_t *src_dram = src_iram + h->iram_size;
    copy32(s_iram, src_iram, h->iram_size);
    memcpy(s_dram, src_dram, h->rodata_size + h->data_size);
    memset(s_dram + h->rodata_size + h->data_size, 0, dram_size - h->rodata_size - h->data_size);

    uint32_t link_base[4] = {
        0u,
        h->iram_size,
        h->iram_size + h->rodata_size,
        h->iram_size + h->rodata_size + h->data_size,
    };
    uint8_t *seg[4] = { s_iram, s_dram, s_dram + h->rodata_size, s_dram + h->rodata_size + h->data_size };
    uint32_t sizes[4] = { h->iram_size, h->rodata_size, h->data_size, h->bss_size };

    for (uint32_t i = 0; i < h->reloc_count; ++i) {
        const uint8_t *r = img + h->reloc_offset + i * HOSX_RELOC_SIZE;
        uint32_t off = rd32(r);
        uint8_t patch = r[4];
        uint8_t *loc = seg[patch] + off;
        uint32_t v = load32(loc);
        int target = -1;
        for (int t = 0; t < 4; ++t) {
            uint32_t end = link_base[t] + sizes[t];
            if (v >= link_base[t] && (v < end || (v == end && t == 3))) {
                target = t;
                break;
            }
        }
        if (target < 0) {
            /* address may point into alignment padding at the end of a segment */
            for (int t = 0; t < 3; ++t) {
                if (v >= link_base[t] && v < link_base[t + 1]) { target = t; break; }
            }
        }
        if (target < 0) {
            free_image();
            return "reloc_out_of_range";
        }
        uint32_t nv = (uint32_t)(uintptr_t)seg[target] + (v - link_base[target]);
        store32(loc, nv);
    }
#ifdef ESP_PLATFORM
    __asm__ __volatile__("memw" ::: "memory");
    __asm__ __volatile__("isync" ::: "memory");
#endif
    s_status.relocs_applied = h->reloc_count;
    s_status.iram_addr = (uintptr_t)s_iram;
    s_status.dram_addr = (uintptr_t)s_dram;
    s_status.entry_addr = (uintptr_t)(s_iram + h->entry_offset);
    s_status.iram_size = h->iram_size;
    s_status.dram_size = (uint32_t)dram_size;
#ifdef ESP_PLATFORM
    s_status.iram_exec = ((uintptr_t)s_iram >= 0x40080000u && (uintptr_t)s_iram < 0x400A0000u);
#else
    s_status.iram_exec = false;
#endif
    return NULL;
}

static void pipe_after_finish(native_state_t st);

static void finish_run(native_state_t st, int code, const char *reason)
{
    release_program_resources();
    s_status.state = st;
    s_status.exit_code = code;
    s_status.reason = reason;
    s_status.elapsed_ms = now_ms() - s_started_ms;
    char buf[200];
    snprintf(buf, sizeof(buf), "\"id\":\"%s\",\"state\":\"%s\",\"exit_code\":%d,\"reason\":\"%s\",\"elapsed_ms\":%lu",
             s_status.id, native_state_name(st), code, reason, (unsigned long)s_status.elapsed_ms);
    trace_event("native_finished", buf);
    pipe_after_finish(st);
}

#ifdef ESP_PLATFORM
static TaskHandle_t s_task = NULL;

static void native_task(void *arg)
{
    hos_entry_fn fn = (hos_entry_fn)arg;
    int rc;
    if (setjmp(s_exit_jmp) == 0) {
        rc = fn(&s_api, NULL);
        finish_run(NATIVE_EXITED, rc, "return");
    } else {
        rc = s_exit_code;
        finish_run(NATIVE_EXITED, rc, "exit");
    }
    s_task_alive = false;
    s_task = NULL;
    vTaskDelete(NULL);
}

static void supervisor_task(void *arg)
{
    (void)arg;
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(50));
        native_poll();
    }
}
#endif

static bool read_slot_image(int idx, uint8_t **out, size_t *out_len)
{
    const native_slot_t *slot = &s_slots[idx];
    uint8_t *buf = (uint8_t *)malloc(slot->size);
    if (!buf) return false;
    if (!ext_flash_read(slot->flash_addr, buf, slot->size)) {
        free(buf);
        return false;
    }
    *out = buf;
    *out_len = slot->size;
    return true;
}

bool native_start(const char *id, uint32_t timeout_ms)
{
    if (!s_inited) native_init();
    native_poll();
    if (s_status.state == NATIVE_RUNNING) {
        set_error("already_running");
        return false;
    }
    int idx = native_find(id);
    if (idx < 0) {
        set_error("not_found");
        return false;
    }
    if (!periph_is_enabled(PERIPH_EXT_FLASH)) {
        set_error("ext_flash_disabled");
        return false;
    }
    uint8_t *img = NULL;
    size_t len = 0;
    if (!read_slot_image(idx, &img, &len)) {
        set_error("flash_read_failed");
        return false;
    }
    hosx_header_t h;
    const char *bad = native_validate(img, len, &h);
    if (bad) {
        free(img);
        set_error(bad);
        return false;
    }
    bad = load_image(img, &h);
    free(img);
    if (bad) {
        set_error(bad);
        return false;
    }

    snprintf(s_status.id, sizeof(s_status.id), "%s", s_slots[idx].id);
    s_status.output[0] = '\0';
    s_status.output_len = 0;
    s_stdout_len = 0;
    release_program_resources();
    s_status.exit_code = 0;
    s_status.reason = "none";
    s_status.flash_addr = s_slots[idx].flash_addr;
    s_status.image_size = s_slots[idx].size;
    s_status.timeout_ms = timeout_ms ? timeout_ms : NATIVE_DEFAULT_TIMEOUT_MS;
    s_status.elapsed_ms = 0;
    s_status.runs++;
    s_started_ms = now_ms();
    s_heartbeat_ms = s_started_ms;
    s_abort_requested = false;
    s_status.state = NATIVE_RUNNING;
    set_error("");

    char buf[220];
    snprintf(buf, sizeof(buf),
             "\"id\":\"%s\",\"flash_addr\":%lu,\"iram_addr\":\"0x%08lx\",\"dram_addr\":\"0x%08lx\",\"entry\":\"0x%08lx\",\"iram_exec\":%s,\"relocs\":%lu",
             s_status.id, (unsigned long)s_status.flash_addr, (unsigned long)s_status.iram_addr,
             (unsigned long)s_status.dram_addr, (unsigned long)s_status.entry_addr,
             s_status.iram_exec ? "true" : "false", (unsigned long)s_status.relocs_applied);
    trace_event("native_start", buf);

#ifdef ESP_PLATFORM
    static bool supervisor_started = false;
    if (!supervisor_started) {
        supervisor_started = true;
        xTaskCreate(supervisor_task, "native_sup", 3072, NULL, 6, NULL);
    }
    s_task_alive = true;
    BaseType_t ok = xTaskCreate(native_task, "native_prog", NATIVE_TASK_STACK,
                                (void *)(uintptr_t)s_status.entry_addr, NATIVE_TASK_PRIO, &s_task);
    if (ok != pdPASS) {
        s_task_alive = false;
        finish_run(NATIVE_FAULTED, -1, "task_create_failed");
        set_error("task_create_failed");
        return false;
    }
#else
    /* Host harness: the loader path is exercised, Xtensa code is not executed. */
    finish_run(NATIVE_EXITED, 0, "host_loaded");
#endif
    return true;
}

static void abort_running(const char *reason)
{
    if (s_status.state != NATIVE_RUNNING) return;
    s_abort_requested = true;
    s_abort_reason = reason;
#ifdef ESP_PLATFORM
    if (s_task) {
        vTaskDelete(s_task);
        s_task = NULL;
    }
    /* Let the idle task reclaim the deleted task before its memory is reused. */
    vTaskDelay(pdMS_TO_TICKS(20));
#endif
    s_task_alive = false;
    s_status.aborts++;
    finish_run(NATIVE_ABORTED, -1, reason);
    epd_ui_native_release();
    free_image();
}

void native_poll(void)
{
    if (s_status.state != NATIVE_RUNNING) return;
    uint32_t t = now_ms();
    s_status.elapsed_ms = t - s_started_ms;
    if (s_status.elapsed_ms > s_status.timeout_ms) {
        abort_running("watchdog");
        return;
    }
    if (!s_task_alive) {
        /* Task finished on its own; release code memory lazily. */
    }
}

bool native_stop(void)
{
    native_poll();
    if (s_status.state != NATIVE_RUNNING) {
        set_error("not_running");
        return false;
    }
    abort_running("stop");
    set_error("");
    return true;
}

bool native_on_button(int button_id)
{
    (void)button_id;
    native_poll();
    if (s_status.state != NATIVE_RUNNING) return false;
    abort_running("button");
    return true;
}

const native_status_t *native_status(void)
{
    native_poll();
    if (s_pipe_active && s_status.state != NATIVE_RUNNING) {
        static native_status_t snap;
        snap = s_status;
        snap.state = NATIVE_RUNNING;
        return &snap;
    }
    if (s_status.state != NATIVE_RUNNING && s_status.state != NATIVE_IDLE && s_iram && !s_task_alive) {
        /* keep memory until next start so debug can report addresses */
    }
    return &s_status;
}


static void pipe_after_finish(native_state_t st)
{
    if (!s_pipe_active) return;
    if (st != NATIVE_EXITED) {
        s_pipe_active = false;
        s_pipe_next[0] = '\0';
        return;
    }
    char next[24];
    snprintf(next, sizeof(next), "%s", s_pipe_next);
    uint32_t n = s_stdout_len;
    if (n > HOS_PIPE_BUF_SIZE) n = HOS_PIPE_BUF_SIZE;
    memcpy(s_stdin_buf, s_stdout_buf, n);
    s_stdin_len = n;
    s_stdin_pos = 0;
    native_start(next, s_pipe_timeout);
    s_pipe_active = false;
    s_pipe_next[0] = '\0';
}

bool native_pipe(const char *first, const char *second, uint32_t timeout_ms)
{
    if (!first || !second || !first[0] || !second[0]) {
        set_error("bad_id");
        return false;
    }
    native_poll();
    if (s_status.state == NATIVE_RUNNING || s_pipe_active) {
        set_error("already_running");
        return false;
    }
    if (native_find(first) < 0 || native_find(second) < 0) {
        set_error("not_found");
        return false;
    }
    s_stdin_len = 0;
    s_stdin_pos = 0;
    s_stdout_len = 0;
    snprintf(s_pipe_next, sizeof(s_pipe_next), "%s", second);
    s_pipe_timeout = timeout_ms;
    s_pipe_active = true;
    if (!native_start(first, timeout_ms)) {
        s_pipe_active = false;
        return false;
    }
    return true;
}

void native_set_encoder_position(int32_t pos)
{
    s_encoder_pos = pos;
}
