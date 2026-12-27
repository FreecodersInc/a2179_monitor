#include "app_dl.h"
#include "periph_mgr.h"
#include "sensors.h"
#include "sha256_util.h"
#include "trace.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static installed_app_t s_apps[MAX_INSTALLED_APPS];
static int s_app_count = 0;
static int s_running = -1;
static const char *s_last_error = "";

static void set_error(const char *reason)
{
    s_last_error = reason ? reason : "";
}

static bool ieq(const char *a, const char *b)
{
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

const char *app_kind_name(app_kind_t kind)
{
    switch (kind) {
        case APP_KIND_GAME:   return "game";
        case APP_KIND_SCRIPT: return "script";
        case APP_KIND_APP:
        default:              return "app";
    }
}

bool app_kind_parse(const char *str, app_kind_t *out)
{
    if (!str || !out) return false;
    if (ieq(str, "app"))    { *out = APP_KIND_APP; return true; }
    if (ieq(str, "game"))   { *out = APP_KIND_GAME; return true; }
    if (ieq(str, "script")) { *out = APP_KIND_SCRIPT; return true; }
    return false;
}

void app_dl_init(void)
{
    memset(s_apps, 0, sizeof(s_apps));
    s_app_count = 0;
    s_running = -1;
    s_last_error = "";
}

static const char *transport_name(app_transport_t t)
{
    return (t == APP_TRANSPORT_WIFI) ? "wifi" : "ble";
}

int app_dl_find(const char *app_id)
{
    if (!app_id || !app_id[0]) return -1;
    for (int i = 0; i < s_app_count; ++i) {
        if (s_apps[i].valid && strcmp(s_apps[i].app_id, app_id) == 0) {
            return i;
        }
    }
    return -1;
}

static bool write_slot(int slot_idx, const app_manifest_t *manifest,
                       const uint8_t *payload, size_t payload_len, bool is_update)
{
    if (!manifest || !payload || payload_len == 0 || payload_len != manifest->size || !manifest->app_id[0]) {
        set_error("invalid_args");
        trace_event("app_dl_error", "\"reason\":\"invalid_args\"");
        return false;
    }
    periph_id_t radio = (manifest->transport == APP_TRANSPORT_WIFI) ? PERIPH_WIFI : PERIPH_BLE;
    if (!periph_is_enabled(radio)) {
        char buf[96];
        snprintf(buf, sizeof(buf), "\"reason\":\"radio_disabled\",\"transport\":\"%s\"",
                 transport_name(manifest->transport));
        set_error("radio_disabled");
        trace_event("app_dl_error", buf);
        return false;
    }
    if (!periph_is_enabled(PERIPH_EXT_FLASH)) {
        set_error("ext_flash_disabled");
        trace_event("app_dl_error", "\"reason\":\"ext_flash_disabled\"");
        return false;
    }

    char computed[65];
    sha256_hex(payload, payload_len, computed);
    if (strcmp(computed, manifest->sha256_hex) != 0) {
        char buf[128];
        snprintf(buf, sizeof(buf), "\"reason\":\"sha256_mismatch\",\"app_id\":\"%s\"", manifest->app_id);
        set_error("sha256_mismatch");
        trace_event("app_dl_error", buf);
        return false;
    }

    if (payload_len > EXT_FLASH_SECTOR_SIZE) {
        set_error("too_large");
        trace_event("app_dl_error", "\"reason\":\"too_large\"");
        return false;
    }

    uint32_t sector = is_update ? (s_apps[slot_idx].flash_addr / EXT_FLASH_SECTOR_SIZE) : (uint32_t)slot_idx;
    if (sector >= EXT_FLASH_SIM_SECTORS) {
        set_error("slots_full");
        trace_event("app_dl_error", "\"reason\":\"slots_full\"");
        return false;
    }
    if (!ext_flash_erase_sector(sector)) {
        set_error("erase_failed");
        trace_event("app_dl_error", "\"reason\":\"erase_failed\"");
        return false;
    }
    uint32_t addr = sector * EXT_FLASH_SECTOR_SIZE;
    if (!ext_flash_write(addr, payload, payload_len)) {
        set_error("write_failed");
        trace_event("app_dl_error", "\"reason\":\"write_failed\"");
        return false;
    }

    installed_app_t *slot = &s_apps[slot_idx];
    slot->valid = true;
    snprintf(slot->app_id, sizeof(slot->app_id), "%s", manifest->app_id);
    snprintf(slot->version, sizeof(slot->version), "%s", manifest->version);
    slot->flash_addr = addr;
    slot->size = (uint32_t)payload_len;
    snprintf(slot->sha256_hex, sizeof(slot->sha256_hex), "%s", computed);
    slot->transport = manifest->transport;
    slot->kind = manifest->kind;

    if (!is_update) {
        s_app_count++;
    }

    char buf[220];
    snprintf(buf, sizeof(buf),
             "\"app_id\":\"%s\",\"version\":\"%s\",\"kind\":\"%s\",\"transport\":\"%s\",\"bytes\":%lu,\"updated\":%s,\"verified\":true",
             slot->app_id, slot->version, app_kind_name(slot->kind),
             transport_name(slot->transport), (unsigned long)slot->size,
             is_update ? "true" : "false");
    set_error("");
    trace_event("app_dl_complete", buf);
    return true;
}

bool app_dl_install(const app_manifest_t *manifest, const uint8_t *payload, size_t payload_len)
{
    if (!manifest || !payload || payload_len == 0 || payload_len != manifest->size) {
        set_error("invalid_args");
        trace_event("app_dl_error", "\"reason\":\"invalid_args\"");
        return false;
    }
    if (s_app_count >= MAX_INSTALLED_APPS) {
        set_error("slots_full");
        trace_event("app_dl_error", "\"reason\":\"slots_full\"");
        return false;
    }
    return write_slot(s_app_count, manifest, payload, payload_len, false);
}

bool app_dl_upsert(const app_manifest_t *manifest, const uint8_t *payload, size_t payload_len, int *out_index)
{
    if (!manifest || !payload || payload_len == 0 || payload_len != manifest->size || !manifest->app_id[0]) {
        set_error("invalid_args");
        trace_event("app_dl_error", "\"reason\":\"invalid_args\"");
        return false;
    }
    int existing = app_dl_find(manifest->app_id);
    if (existing >= 0) {
        if (!write_slot(existing, manifest, payload, payload_len, true)) return false;
        if (out_index) *out_index = existing;
        return true;
    }
    if (s_app_count >= MAX_INSTALLED_APPS) {
        set_error("slots_full");
        trace_event("app_dl_error", "\"reason\":\"slots_full\"");
        return false;
    }
    int idx = s_app_count;
    if (!write_slot(idx, manifest, payload, payload_len, false)) return false;
    if (out_index) *out_index = idx;
    return true;
}

int app_dl_count(void)
{
    return s_app_count;
}

const installed_app_t *app_dl_get(int idx)
{
    if (idx < 0 || idx >= s_app_count) return NULL;
    return &s_apps[idx];
}

bool app_dl_verify_stored(int idx)
{
    const installed_app_t *slot = app_dl_get(idx);
    if (!slot || !slot->valid || slot->size > EXT_FLASH_SECTOR_SIZE) return false;
    uint8_t buf[EXT_FLASH_SECTOR_SIZE];
    if (!ext_flash_read(slot->flash_addr, buf, slot->size)) return false;
    char digest[65];
    sha256_hex(buf, slot->size, digest);
    return strcmp(digest, slot->sha256_hex) == 0;
}

bool app_dl_read_payload(int idx, uint8_t *out_buf, size_t buf_cap, size_t *out_len)
{
    const installed_app_t *slot = app_dl_get(idx);
    if (!slot || !slot->valid || !out_buf) {
        set_error("bad_index");
        return false;
    }
    if (!periph_is_enabled(PERIPH_EXT_FLASH)) {
        set_error("ext_flash_disabled");
        return false;
    }
    if (slot->size > buf_cap || slot->size > EXT_FLASH_SECTOR_SIZE) {
        set_error("buffer_too_small");
        return false;
    }
    if (!ext_flash_read(slot->flash_addr, out_buf, slot->size)) {
        set_error("read_failed");
        return false;
    }
    char digest[65];
    sha256_hex(out_buf, slot->size, digest);
    if (strcmp(digest, slot->sha256_hex) != 0) {
        set_error("sha256_mismatch");
        return false;
    }
    if (out_len) *out_len = slot->size;
    set_error("");
    return true;
}

bool app_dl_remove(int idx)
{
    const installed_app_t *slot = app_dl_get(idx);
    if (!slot || !slot->valid) {
        set_error("bad_index");
        return false;
    }
    if (idx == s_running) {
        set_error("app_running_on_epd");
        return false;
    }
    char removed_id[24];
    snprintf(removed_id, sizeof(removed_id), "%s", slot->app_id);

    for (int i = idx; i < s_app_count - 1; ++i) {
        s_apps[i] = s_apps[i + 1];
    }
    memset(&s_apps[s_app_count - 1], 0, sizeof(installed_app_t));
    s_app_count--;
    if (s_running > idx) {
        s_running--;
    }
    set_error("");
    char buf[96];
    snprintf(buf, sizeof(buf), "\"app_id\":\"%s\",\"apps\":%d", removed_id, s_app_count);
    trace_event("app_removed", buf);
    return true;
}

int app_dl_running(void)
{
    return s_running;
}

void app_dl_stop(void)
{
    s_running = -1;
}

const char *app_dl_last_error(void)
{
    return s_last_error;
}

bool app_dl_launch(int idx)
{
    const installed_app_t *slot = app_dl_get(idx);
    if (!slot || !slot->valid) {
        set_error("bad_index");
        trace_event("app_launch_error", "\"reason\":\"bad_index\"");
        return false;
    }
    if (!periph_is_enabled(PERIPH_EXT_FLASH)) {
        set_error("ext_flash_disabled");
        trace_event("app_launch_error", "\"reason\":\"ext_flash_disabled\"");
        return false;
    }
    if (!app_dl_verify_stored(idx)) {
        set_error("sha256_mismatch");
        trace_event("app_launch_error", "\"reason\":\"sha256_mismatch\"");
        return false;
    }
    s_running = idx;
    set_error("");
    char buf[160];
    snprintf(buf, sizeof(buf),
             "\"app_id\":\"%s\",\"version\":\"%s\",\"index\":%d,\"verified\":true",
             slot->app_id, slot->version, idx);
    trace_event("app_launch", buf);
    return true;
}
