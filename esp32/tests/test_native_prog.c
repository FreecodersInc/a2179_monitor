/* Host unit tests for the Handheld OS native Xtensa program loader:
 * HOSX header validation, CRC32, relocation bookkeeping, storage in the
 * external flash native area, and control channel commands. */
#include "native_prog.h"
#include "ctrl_chan.h"
#include "sensors.h"
#include "periph_mgr.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int s_pass = 0;

static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24);
}

/* Build a minimal valid HOSX image: 16 bytes IRAM, 8 bytes rodata, one reloc. */
static size_t make_image(uint8_t *out)
{
    uint32_t iram = 16, ro = 8, data = 0, bss = 0, relocs = 1;
    size_t body = iram + ro + data;
    size_t reloc_off = HOSX_HEADER_SIZE + body;
    size_t total = reloc_off + relocs * HOSX_RELOC_SIZE;
    memset(out, 0, total);
    memcpy(out, "HOSX", 4);
    put16(out + 4, HOSX_ABI_VERSION);
    put16(out + 6, HOSX_FLAG_WINDOWED_ABI | HOSX_FLAG_SYSCALL_ONLY);
    put16(out + 8, HOSX_HEADER_SIZE);
    put16(out + 10, HOSX_RELOC_SIZE);
    put32(out + 12, 0);          /* entry */
    put32(out + 16, iram);
    put32(out + 20, ro);
    put32(out + 24, data);
    put32(out + 28, bss);
    put32(out + 32, (uint32_t)reloc_off);
    put32(out + 36, relocs);
    put32(out + 40, (uint32_t)total);
    memcpy(out + 48, "unit", 4);
    /* literal at IRAM offset 0 points to rodata (link address 16) */
    put32(out + HOSX_HEADER_SIZE, 16);
    memcpy(out + HOSX_HEADER_SIZE + iram, "hello", 6);
    uint8_t *r = out + reloc_off;
    put32(r, 0);
    r[4] = HOSX_SEG_IRAM;
    r[5] = HOSX_SEG_RODATA;
    r[6] = HOSX_RELOC_ABS32;
    uint32_t crc = native_crc32(out, total);
    put32(out + 44, crc);
    return total;
}

static void fix_crc(uint8_t *img, size_t len)
{
    put32(img + 44, 0);
    put32(img + 44, native_crc32(img, len));
}

static void test_crc(void)
{
    assert(native_crc32((const uint8_t *)"123456789", 9) == 0xCBF43926u);
    s_pass++;
    printf("[PASS] native_crc32_ieee\n");
}

static void test_validate(void)
{
    uint8_t img[256];
    size_t len = make_image(img);
    hosx_header_t h;
    assert(native_validate(img, len, &h) == NULL);
    assert(h.iram_size == 16 && h.rodata_size == 8 && h.reloc_count == 1);
    assert(strcmp(h.name, "unit") == 0);

    uint8_t bad[256];
    memcpy(bad, img, len);
    bad[0] = 'X';
    assert(strcmp(native_validate(bad, len, NULL), "bad_magic") == 0);

    memcpy(bad, img, len);
    put16(bad + 4, 99);
    fix_crc(bad, len);
    assert(strcmp(native_validate(bad, len, NULL), "bad_abi") == 0);

    memcpy(bad, img, len);
    bad[HOSX_HEADER_SIZE + 20] ^= 0xFF;
    assert(strcmp(native_validate(bad, len, NULL), "crc_mismatch") == 0);

    memcpy(bad, img, len);
    put32(bad + 12, 64); /* entry outside IRAM */
    fix_crc(bad, len);
    assert(strcmp(native_validate(bad, len, NULL), "bad_entry") == 0);

    memcpy(bad, img, len);
    bad[len - 8 + 6] = 7; /* unknown reloc kind */
    fix_crc(bad, len);
    assert(strcmp(native_validate(bad, len, NULL), "bad_reloc_kind") == 0);

    memcpy(bad, img, len);
    put32(bad + len - 8, 2); /* unaligned reloc offset */
    fix_crc(bad, len);
    assert(strcmp(native_validate(bad, len, NULL), "bad_reloc_offset") == 0);

    assert(strcmp(native_validate(img, 10, NULL), "too_short") == 0);
    s_pass++;
    printf("[PASS] native_header_validation\n");
}

static void test_store_and_commands(void)
{
    sensors_init();
    periph_mgr_init();
    ctrl_chan_init();
    native_init();
    uint8_t img[256];
    size_t len = make_image(img);
    assert(native_store("unit_prog", img, len));
    assert(native_count() == 1);
    int idx = native_find("unit_prog");
    assert(idx == 0);
    const native_slot_t *slot = native_slot(idx);
    assert(slot->flash_addr == NATIVE_FLASH_FIRST_SECTOR * EXT_FLASH_SECTOR_SIZE);
    assert(slot->flash_addr >= 16u * 4096u);

    /* stored bytes read back from the external flash model */
    uint8_t rb[256];
    assert(ext_flash_read(slot->flash_addr, rb, len));
    assert(memcmp(rb, img, len) == 0);

    assert(native_start("unit_prog", 0));
    const native_status_t *st = native_status();
    assert(st->relocs_applied == 1);
    assert(st->iram_addr != 0 && st->dram_addr != 0);
    assert(native_start("missing", 0) == false);

    assert(ctrl_chan_handle_line("native list") == CTRL_OK);
    assert(ctrl_chan_handle_line("native status") == CTRL_OK);
    assert(ctrl_chan_handle_line("native debug") == CTRL_OK);
    assert(ctrl_chan_handle_line("native start nope") == CTRL_ERR);
    s_pass++;
    printf("[PASS] native_store_load_relocate_and_commands\n");
}

static void test_abi_table(void)
{
    const hos_api_t *api = native_api_table();
    assert(api->abi_version == HOSX_ABI_VERSION);
    assert(api->struct_size == sizeof(hos_api_t));
    assert(api->screen_clear && api->screen_text && api->screen_rect && api->screen_flush);
    assert(api->button_presses && api->encoder_position && api->sensors_read);
    assert(api->haptic_pulse && api->log && api->log_int && api->exit && api->sleep_ms);
    assert(api->mem_alloc && api->mem_free && api->fs_open && api->stdout_write && api->stdin_read);
    assert(sizeof(hosx_header_t) == HOSX_HEADER_SIZE);
    assert(sizeof(hosx_reloc_t) == HOSX_RELOC_SIZE);
    s_pass++;
    printf("[PASS] native_abi_table_and_layout\n");
}



static void test_foundation_services(void)
{
    sensors_init();
    periph_mgr_init();
    native_init();
    const hos_api_t *api = native_api_table();
    void *a = api->mem_alloc(128);
    assert(a != NULL);
    memset(a, 0x3C, 128);
    void *b = api->mem_realloc(a, 256);
    assert(b != NULL);
    assert(((unsigned char *)b)[0] == 0x3C);
    hos_mem_stats_t st;
    api->mem_stats(&st);
    assert(st.used_bytes >= 256);
    assert(st.live_blocks == 1);
    api->mem_free(b);
    api->mem_stats(&st);
    assert(st.live_blocks == 0);
    assert(api->mem_alloc(HOS_MEM_QUOTA_BYTES + 1) == NULL);

    int fd = api->fs_open("note.txt", HOS_O_WRONLY | HOS_O_CREAT | HOS_O_TRUNC);
    assert(fd >= 0);
    assert(api->fs_write(fd, "foundation-file", 15) == 15);
    assert(api->fs_close(fd) == 0);
    fd = api->fs_open("note.txt", HOS_O_RDONLY);
    assert(fd >= 0);
    char buf[32];
    memset(buf, 0, sizeof(buf));
    assert(api->fs_read(fd, buf, sizeof(buf)) == 15);
    assert(memcmp(buf, "foundation-file", 15) == 0);
    assert(api->fs_close(fd) == 0);
    hos_fs_entry_t ent;
    assert(api->fs_stat("note.txt", &ent) == 0);
    assert(ent.size == 15);
    assert(api->fs_open("../x", HOS_O_RDONLY) < 0);

    assert(api->stdout_write("hello-pipe", 10) == 10);
    assert(ctrl_chan_handle_line("fs list") == CTRL_OK);
    assert(ctrl_chan_handle_line("fs read note.txt") == CTRL_OK);
    assert(ctrl_chan_handle_line("fs delete note.txt") == CTRL_OK);
    assert(api->fs_stat("note.txt", &ent) < 0);
    s_pass++;
    printf("[PASS] native_memory_files_and_streams\n");
}

int main(void)
{
    test_crc();
    test_validate();
    test_abi_table();
    test_store_and_commands();
    test_foundation_services();
    printf("ALL NATIVE LOADER C TESTS PASSED (%d/%d)\n", s_pass, s_pass);
    return 0;
}
