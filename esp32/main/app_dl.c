#include "app_dl.h"
#include "periph_mgr.h"
#include "sensors.h"
#include "sha256_util.h"
#include "trace.h"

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

    /* Each app occupies 1 sector (4KB) in simulated external flash */
    uint32_t sector = (uint32_t)s_app_count;
    if (payload_len > EXT_FLASH_SECTOR_SIZE) {
        set_error("too_large");
        trace_event("app_dl_error", "\"reason\":\"too_large\"");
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

    installed_app_t *slot = &s_apps[s_app_count++];
    slot->valid = true;
    snprintf(slot->app_id, sizeof(slot->app_id), "%s", manifest->app_id);
    snprintf(slot->version, sizeof(slot->version), "%s", manifest->version);
    slot->flash_addr = addr;
    slot->size = (uint32_t)payload_len;
    snprintf(slot->sha256_hex, sizeof(slot->sha256_hex), "%s", computed);
    slot->transport = manifest->transport;

    char buf[192];
    snprintf(buf, sizeof(buf),
             "\"app_id\":\"%s\",\"version\":\"%s\",\"transport\":\"%s\",\"bytes\":%lu,\"verified\":true",
             slot->app_id, slot->version, transport_name(slot->transport), (unsigned long)slot->size);
    set_error("");
    trace_event("app_dl_complete", buf);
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

int app_dl_running(void)
{
    return s_running;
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
