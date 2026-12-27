#include "ota_mgr.h"
#include "periph_mgr.h"
#include "sha256_util.h"
#include "trace.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "esp_app_format.h"
#include "esp_ota_ops.h"
#include "esp_partition.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#endif

static ota_status_t s_ota;
static char s_last_error[32];
static sha256_ctx_t s_stream_sha;
static char s_stream_expected_sha[65];
static bool s_stream_has_expected_sha = false;
static bool s_reboot_pending = false;
static bool s_hw_pending_verify = false;

#ifdef ESP_PLATFORM
static esp_ota_handle_t s_ota_handle = 0;
static const esp_partition_t *s_update_part = NULL;
static bool s_ota_handle_open = false;
#endif

static void set_error(const char *err)
{
    snprintf(s_last_error, sizeof(s_last_error), "%s", err ? err : "");
}

static void sha256_bytes_to_hex(const uint8_t hash[32], char out_hex[65])
{
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2]     = hex[(hash[i] >> 4) & 0x0F];
        out_hex[i * 2 + 1] = hex[hash[i] & 0x0F];
    }
    out_hex[64] = '\0';
}

const char *ota_mgr_last_error(void)
{
    return s_last_error;
}

const char *ota_state_name(ota_state_t st)
{
    switch (st) {
        case OTA_STATE_IDLE:           return "IDLE";
        case OTA_STATE_STAGED:         return "STAGED";
        case OTA_STATE_PENDING_VERIFY: return "PENDING_VERIFY";
        case OTA_STATE_CONFIRMED:      return "CONFIRMED";
        case OTA_STATE_ROLLED_BACK:    return "ROLLED_BACK";
        case OTA_STATE_RECEIVING:      return "RECEIVING";
        default:                       return "UNKNOWN";
    }
}

static int parse_semver(const char *v, int *maj, int *min, int *pat)
{
    *maj = *min = *pat = 0;
    return v && sscanf(v, "%d.%d.%d", maj, min, pat) == 3;
}

static bool is_newer_version(const char *curr, const char *cand)
{
    int c1, c2, c3, n1, n2, n3;
    if (!parse_semver(curr, &c1, &c2, &c3) || !parse_semver(cand, &n1, &n2, &n3)) {
        return false;
    }
    if (n1 != c1) return n1 > c1;
    if (n2 != c2) return n2 > c2;
    return n3 > c3;
}

void ota_mgr_init(const char *current_version)
{
    memset(&s_ota, 0, sizeof(s_ota));
    memset(&s_stream_sha, 0, sizeof(s_stream_sha));
    s_stream_expected_sha[0] = '\0';
    s_stream_has_expected_sha = false;
    s_reboot_pending = false;
    s_hw_pending_verify = false;

#ifdef ESP_PLATFORM
    if (s_ota_handle_open) {
        (void)esp_ota_abort(s_ota_handle);
        s_ota_handle = 0;
        s_ota_handle_open = false;
    }
    s_update_part = NULL;

    const esp_partition_t *running = esp_ota_get_running_partition();
    const esp_partition_t *next = esp_ota_get_next_update_partition(NULL);
    const esp_app_desc_t *desc = esp_app_get_description();

    s_ota.real_flash = true;
    s_ota.active_slot = (running && running->subtype == ESP_PARTITION_SUBTYPE_APP_OTA_1) ? 1u : 0u;
    s_ota.staged_slot = (next && next->subtype == ESP_PARTITION_SUBTYPE_APP_OTA_1) ? 1u : (uint8_t)(1u - s_ota.active_slot);

    const char *ver = (current_version && current_version[0]) ? current_version : (desc ? desc->version : "1.0.0");
    snprintf(s_ota.running_version, sizeof(s_ota.running_version), "%s", ver);
    snprintf(s_ota.prev_version, sizeof(s_ota.prev_version), "%s", s_ota.running_version);

    if (next) {
        esp_app_desc_t other_desc;
        if (esp_ota_get_partition_description(next, &other_desc) == ESP_OK && other_desc.version[0]) {
            snprintf(s_ota.prev_version, sizeof(s_ota.prev_version), "%s", other_desc.version);
        }
    }

    s_ota.state = OTA_STATE_IDLE;
    if (running) {
        esp_ota_img_states_t img_state = ESP_OTA_IMG_UNDEFINED;
        esp_err_t err = esp_ota_get_state_partition(running, &img_state);
        if (err == ESP_ERR_NOT_FOUND) {
            /* Fresh otadata (first boot of ota_0): record running slot as VALID
             * in otadata so future updates into ota_1 always have a valid
             * rollback target in otadata[0]. */
            if (esp_ota_set_boot_partition(running) == ESP_OK) {
                (void)esp_ota_mark_app_valid_cancel_rollback();
                s_ota.state = OTA_STATE_CONFIRMED;
            } else {
                s_ota.state = OTA_STATE_IDLE;
            }
        } else if (err == ESP_OK) {
            if (img_state == ESP_OTA_IMG_PENDING_VERIFY) {
                s_ota.state = OTA_STATE_PENDING_VERIFY;
                s_hw_pending_verify = true;
            } else if (img_state == ESP_OTA_IMG_VALID) {
                esp_ota_img_states_t other_state = ESP_OTA_IMG_UNDEFINED;
                if (next && esp_ota_get_state_partition(next, &other_state) == ESP_OK &&
                    (other_state == ESP_OTA_IMG_ABORTED || other_state == ESP_OTA_IMG_INVALID)) {
                    s_ota.state = OTA_STATE_ROLLED_BACK;
                    s_ota.rollback_count = 1;
                } else {
                    s_ota.state = OTA_STATE_CONFIRMED;
                }
            }
        }
    }
    set_error("");

    char buf[160];
    snprintf(buf, sizeof(buf),
             "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"state\":\"%s\",\"real_flash\":true",
             (unsigned)s_ota.active_slot, s_ota.running_version, ota_state_name(s_ota.state));
    trace_event("ota_boot", buf);
#else
    snprintf(s_ota.running_version, sizeof(s_ota.running_version), "%s",
             current_version ? current_version : "0.1.0");
    snprintf(s_ota.prev_version, sizeof(s_ota.prev_version), "%s", s_ota.running_version);
    s_ota.active_slot = 0;
    s_ota.staged_slot = 1;
    s_ota.state = OTA_STATE_IDLE;
    s_ota.rollback_count = 0;
    s_ota.update_count = 0;
    s_ota.real_flash = false;
    s_ota.flash_boot_pending = false;
    set_error("");
#endif
}

const ota_status_t *ota_mgr_status(void)
{
    return &s_ota;
}

static bool stage_common(const char *new_version, const uint8_t *image, size_t len, const char *expected_sha256_hex)
{
    if (!new_version || !image || len == 0 || !expected_sha256_hex) {
        set_error("invalid_args");
        trace_event("ota_error", "\"reason\":\"invalid_args\"");
        return false;
    }
    if (s_ota.state == OTA_STATE_PENDING_VERIFY) {
        set_error("pending_verify");
        trace_event("ota_error", "\"reason\":\"pending_verify\"");
        return false;
    }
    if (s_ota.state == OTA_STATE_RECEIVING) {
        set_error("ota_in_progress");
        trace_event("ota_error", "\"reason\":\"ota_in_progress\"");
        return false;
    }
    if (!is_newer_version(s_ota.running_version, new_version)) {
        set_error("version_not_newer");
        trace_event("ota_error", "\"reason\":\"version_not_newer\"");
        return false;
    }

    char digest[65];
    sha256_hex(image, len, digest);
    if (strcmp(digest, expected_sha256_hex) != 0) {
        set_error("sha256_mismatch");
        trace_event("ota_error", "\"reason\":\"sha256_mismatch\"");
        return false;
    }

    s_ota.staged_slot = (uint8_t)(1u - s_ota.active_slot);
    snprintf(s_ota.staged_version, sizeof(s_ota.staged_version), "%s", new_version);
    snprintf(s_ota.staged_sha256, sizeof(s_ota.staged_sha256), "%s", digest);
    s_ota.staged_bytes = (uint32_t)len;
    s_ota.expected_bytes = (uint32_t)len;
    s_ota.received_bytes = (uint32_t)len;
    s_ota.flash_boot_pending = false;
    s_ota.state = OTA_STATE_STAGED;
    set_error("");

    char buf[192];
    snprintf(buf, sizeof(buf),
             "\"version\":\"%s\",\"slot\":\"ota_%u\",\"bytes\":%lu,\"verified\":true,\"real_flash\":false",
             s_ota.staged_version, (unsigned)s_ota.staged_slot, (unsigned long)len);
    trace_event("ota_staged", buf);
    return true;
}

bool ota_stage_update(const char *new_version, const uint8_t *image, size_t len, const char *expected_sha256_hex)
{
    if (!periph_is_enabled(PERIPH_WIFI) && !periph_is_enabled(PERIPH_BLE)) {
        set_error("no_radio_enabled");
        trace_event("ota_error", "\"reason\":\"no_radio_enabled\"");
        return false;
    }
    return stage_common(new_version, image, len, expected_sha256_hex);
}

bool ota_stage_update_for_radio(periph_id_t radio, const char *new_version, const uint8_t *image, size_t len, const char *expected_sha256_hex)
{
    if (radio != PERIPH_WIFI && radio != PERIPH_BLE) {
        set_error("bad_transport");
        trace_event("ota_error", "\"reason\":\"bad_transport\"");
        return false;
    }
    if (!periph_is_enabled(radio)) {
        set_error("radio_disabled");
        trace_event("ota_error", "\"reason\":\"radio_disabled\"");
        return false;
    }
    return stage_common(new_version, image, len, expected_sha256_hex);
}

bool ota_stream_begin(periph_id_t radio, bool check_radio, const char *new_version,
                      uint32_t total_bytes, const char *expected_sha256_hex)
{
    if (check_radio) {
        if (radio != PERIPH_WIFI && radio != PERIPH_BLE) {
            set_error("bad_transport");
            trace_event("ota_error", "\"reason\":\"bad_transport\"");
            return false;
        }
        if (!periph_is_enabled(radio)) {
            set_error("radio_disabled");
            trace_event("ota_error", "\"reason\":\"radio_disabled\"");
            return false;
        }
    } else if (!periph_is_enabled(PERIPH_WIFI) && !periph_is_enabled(PERIPH_BLE)) {
        set_error("no_radio_enabled");
        trace_event("ota_error", "\"reason\":\"no_radio_enabled\"");
        return false;
    }

    if (!new_version || !new_version[0] || total_bytes == 0) {
        set_error("invalid_args");
        trace_event("ota_error", "\"reason\":\"invalid_args\"");
        return false;
    }
    if (s_ota.state == OTA_STATE_PENDING_VERIFY) {
        set_error("pending_verify");
        trace_event("ota_error", "\"reason\":\"pending_verify\"");
        return false;
    }
    if (s_ota.state == OTA_STATE_RECEIVING) {
        set_error("ota_in_progress");
        trace_event("ota_error", "\"reason\":\"ota_in_progress\"");
        return false;
    }
    if (!is_newer_version(s_ota.running_version, new_version)) {
        set_error("version_not_newer");
        trace_event("ota_error", "\"reason\":\"version_not_newer\"");
        return false;
    }

#ifdef ESP_PLATFORM
    const esp_partition_t *update = esp_ota_get_next_update_partition(NULL);
    if (!update) {
        set_error("no_update_partition");
        trace_event("ota_error", "\"reason\":\"no_update_partition\"");
        return false;
    }
    if (total_bytes > update->size) {
        set_error("image_too_large");
        trace_event("ota_error", "\"reason\":\"image_too_large\"");
        return false;
    }
    esp_err_t err = esp_ota_begin(update, total_bytes, &s_ota_handle);
    if (err != ESP_OK) {
        set_error("ota_begin_failed");
        trace_event("ota_error", "\"reason\":\"ota_begin_failed\"");
        return false;
    }
    s_update_part = update;
    s_ota_handle_open = true;
    s_ota.staged_slot = (update->subtype == ESP_PARTITION_SUBTYPE_APP_OTA_1) ? 1u : 0u;
#else
    if (total_bytes > 0x180000u) {
        set_error("image_too_large");
        trace_event("ota_error", "\"reason\":\"image_too_large\"");
        return false;
    }
    s_ota.staged_slot = (uint8_t)(1u - s_ota.active_slot);
#endif

    sha256_init(&s_stream_sha);
    if (expected_sha256_hex && expected_sha256_hex[0]) {
        snprintf(s_stream_expected_sha, sizeof(s_stream_expected_sha), "%s", expected_sha256_hex);
        s_stream_has_expected_sha = true;
    } else {
        s_stream_expected_sha[0] = '\0';
        s_stream_has_expected_sha = false;
    }

    snprintf(s_ota.staged_version, sizeof(s_ota.staged_version), "%s", new_version);
    s_ota.staged_sha256[0] = '\0';
    s_ota.staged_bytes = 0;
    s_ota.expected_bytes = total_bytes;
    s_ota.received_bytes = 0;
    s_ota.flash_boot_pending = false;
    s_ota.state = OTA_STATE_RECEIVING;
    set_error("");

    char buf[160];
    snprintf(buf, sizeof(buf),
             "\"version\":\"%s\",\"slot\":\"ota_%u\",\"expected_bytes\":%lu,\"real_flash\":%s",
             s_ota.staged_version, (unsigned)s_ota.staged_slot,
             (unsigned long)total_bytes, s_ota.real_flash ? "true" : "false");
    trace_event("ota_begin", buf);
    return true;
}

bool ota_stream_write(const uint8_t *chunk, size_t len)
{
    if (s_ota.state != OTA_STATE_RECEIVING) {
        set_error("not_receiving");
        return false;
    }
    if (!chunk || len == 0) {
        set_error("invalid_args");
        return false;
    }
    if (s_ota.received_bytes + (uint32_t)len > s_ota.expected_bytes) {
        set_error("size_overflow");
        return false;
    }

#ifdef ESP_PLATFORM
    if (!s_ota_handle_open) {
        set_error("handle_closed");
        return false;
    }
    esp_err_t err = esp_ota_write(s_ota_handle, chunk, len);
    if (err != ESP_OK) {
        (void)ota_stream_abort();
        set_error("ota_write_failed");
        trace_event("ota_error", "\"reason\":\"ota_write_failed\"");
        return false;
    }
#endif

    sha256_update(&s_stream_sha, chunk, len);
    s_ota.received_bytes += (uint32_t)len;
    set_error("");
    return true;
}

bool ota_stream_abort(void)
{
    if (s_ota.state != OTA_STATE_RECEIVING) {
        set_error("not_receiving");
        return false;
    }
#ifdef ESP_PLATFORM
    if (s_ota_handle_open) {
        (void)esp_ota_abort(s_ota_handle);
        s_ota_handle = 0;
        s_ota_handle_open = false;
    }
    s_update_part = NULL;
#endif
    s_ota.staged_version[0] = '\0';
    s_ota.staged_sha256[0] = '\0';
    s_ota.staged_bytes = 0;
    s_ota.expected_bytes = 0;
    s_ota.received_bytes = 0;
    s_ota.flash_boot_pending = false;
    s_ota.state = OTA_STATE_IDLE;
    s_stream_expected_sha[0] = '\0';
    s_stream_has_expected_sha = false;
    set_error("");
    trace_event("ota_aborted", "\"state\":\"IDLE\"");
    return true;
}

bool ota_stream_end(const char *override_sha256_hex)
{
    if (s_ota.state != OTA_STATE_RECEIVING) {
        set_error("not_receiving");
        trace_event("ota_error", "\"reason\":\"not_receiving\"");
        return false;
    }

    if (s_ota.received_bytes != s_ota.expected_bytes) {
        (void)ota_stream_abort();
        set_error("size_mismatch");
        trace_event("ota_error", "\"reason\":\"size_mismatch\"");
        return false;
    }

    uint8_t digest_raw[32];
    char digest_hex[65];
    sha256_final(&s_stream_sha, digest_raw);
    sha256_bytes_to_hex(digest_raw, digest_hex);

    const char *want_sha = NULL;
    if (override_sha256_hex && override_sha256_hex[0]) {
        want_sha = override_sha256_hex;
    } else if (s_stream_has_expected_sha) {
        want_sha = s_stream_expected_sha;
    }
    if (want_sha && strcmp(digest_hex, want_sha) != 0) {
        (void)ota_stream_abort();
        set_error("sha256_mismatch");
        trace_event("ota_error", "\"reason\":\"sha256_mismatch\"");
        return false;
    }

#ifdef ESP_PLATFORM
    if (!s_ota_handle_open || !s_update_part) {
        set_error("handle_closed");
        return false;
    }
    esp_err_t err = esp_ota_end(s_ota_handle);
    s_ota_handle = 0;
    s_ota_handle_open = false;
    if (err != ESP_OK) {
        s_update_part = NULL;
        s_ota.staged_version[0] = '\0';
        s_ota.staged_bytes = 0;
        s_ota.expected_bytes = 0;
        s_ota.received_bytes = 0;
        s_ota.state = OTA_STATE_IDLE;
        set_error("image_invalid");
        trace_event("ota_error", "\"reason\":\"image_invalid\"");
        return false;
    }
    err = esp_ota_set_boot_partition(s_update_part);
    if (err != ESP_OK) {
        s_update_part = NULL;
        s_ota.staged_version[0] = '\0';
        s_ota.staged_bytes = 0;
        s_ota.expected_bytes = 0;
        s_ota.received_bytes = 0;
        s_ota.state = OTA_STATE_IDLE;
        set_error("set_boot_failed");
        trace_event("ota_error", "\"reason\":\"set_boot_failed\"");
        return false;
    }
    s_ota.flash_boot_pending = true;
#else
    s_ota.flash_boot_pending = false;
#endif

    snprintf(s_ota.staged_sha256, sizeof(s_ota.staged_sha256), "%s", digest_hex);
    s_ota.staged_bytes = s_ota.received_bytes;
    s_ota.state = OTA_STATE_STAGED;
    set_error("");

    char buf[192];
    snprintf(buf, sizeof(buf),
             "\"version\":\"%s\",\"slot\":\"ota_%u\",\"bytes\":%lu,\"verified\":true,\"real_flash\":%s",
             s_ota.staged_version, (unsigned)s_ota.staged_slot,
             (unsigned long)s_ota.staged_bytes, s_ota.real_flash ? "true" : "false");
    trace_event("ota_staged", buf);
    return true;
}

bool ota_cancel_staged(void)
{
    if (s_ota.state == OTA_STATE_RECEIVING) {
        return ota_stream_abort();
    }
    if (s_ota.state != OTA_STATE_STAGED) {
        set_error("not_staged");
        return false;
    }
#ifdef ESP_PLATFORM
    if (s_ota.flash_boot_pending) {
        const esp_partition_t *running = esp_ota_get_running_partition();
        if (running) {
            (void)esp_ota_set_boot_partition(running);
            (void)esp_ota_mark_app_valid_cancel_rollback();
        }
        s_update_part = NULL;
        s_ota.flash_boot_pending = false;
    }
#endif
    s_ota.staged_version[0] = '\0';
    s_ota.staged_sha256[0] = '\0';
    s_ota.staged_bytes = 0;
    s_ota.expected_bytes = 0;
    s_ota.received_bytes = 0;
    s_ota.state = OTA_STATE_IDLE;
    set_error("");
    trace_event("ota_canceled", "\"state\":\"IDLE\"");
    return true;
}

bool ota_is_real_flash_reboot_ready(void)
{
    return s_ota.real_flash && s_ota.state == OTA_STATE_STAGED && s_ota.flash_boot_pending;
}

bool ota_take_reboot_pending(void)
{
    bool v = s_reboot_pending;
    s_reboot_pending = false;
    return v;
}

void ota_trigger_hardware_reboot(void)
{
#ifdef ESP_PLATFORM
    fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(80));
    esp_restart();
#endif
}

bool ota_simulate_reboot_to_staged(void)
{
    if (s_ota.state != OTA_STATE_STAGED) {
        set_error("not_staged");
        return false;
    }
#ifdef ESP_PLATFORM
    if (s_ota.flash_boot_pending) {
        s_reboot_pending = true;
        set_error("");
        char buf[160];
        snprintf(buf, sizeof(buf),
                 "\"target_slot\":\"ota_%u\",\"version\":\"%s\",\"rebooting\":true,\"real_flash\":true",
                 (unsigned)s_ota.staged_slot, s_ota.staged_version);
        trace_event("ota_reboot", buf);
        return true;
    }
#endif
    snprintf(s_ota.prev_version, sizeof(s_ota.prev_version), "%s", s_ota.running_version);
    snprintf(s_ota.running_version, sizeof(s_ota.running_version), "%s", s_ota.staged_version);
    s_ota.active_slot = s_ota.staged_slot;
    s_ota.state = OTA_STATE_PENDING_VERIFY;
    set_error("");

    char buf[128];
    snprintf(buf, sizeof(buf), "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"state\":\"PENDING_VERIFY\"",
             (unsigned)s_ota.active_slot, s_ota.running_version);
    trace_event("ota_boot", buf);
    return true;
}

bool ota_confirm_boot(bool health_ok)
{
    if (s_ota.state != OTA_STATE_PENDING_VERIFY) {
        set_error("not_pending_verify");
        return false;
    }
    s_ota.staged_version[0] = '\0';
    s_ota.staged_sha256[0] = '\0';
    s_ota.staged_bytes = 0;
    s_ota.expected_bytes = 0;
    s_ota.received_bytes = 0;
    set_error("");

#ifdef ESP_PLATFORM
    if (s_hw_pending_verify) {
        if (health_ok) {
            esp_err_t err = esp_ota_mark_app_valid_cancel_rollback();
            if (err != ESP_OK) {
                set_error("confirm_failed");
                trace_event("ota_error", "\"reason\":\"confirm_failed\"");
                return false;
            }
            s_hw_pending_verify = false;
            s_ota.state = OTA_STATE_CONFIRMED;
            s_ota.update_count++;
            char buf[160];
            snprintf(buf, sizeof(buf),
                     "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"confirmed\":true,\"real_flash\":true",
                     (unsigned)s_ota.active_slot, s_ota.running_version);
            trace_event("ota_confirm", buf);
            return true;
        } else {
            esp_err_t err = esp_ota_mark_app_invalid_rollback();
            if (err != ESP_OK) {
                set_error("rollback_failed");
                trace_event("ota_error", "\"reason\":\"rollback_failed\"");
                return false;
            }
            s_hw_pending_verify = false;
            s_ota.state = OTA_STATE_ROLLED_BACK;
            s_ota.rollback_count++;
            s_reboot_pending = true;
            char buf[160];
            snprintf(buf, sizeof(buf),
                     "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"rolled_back\":true,\"rebooting\":true,\"real_flash\":true",
                     (unsigned)s_ota.active_slot, s_ota.running_version);
            trace_event("ota_rollback", buf);
            return true;
        }
    }
#endif

    if (health_ok) {
        s_ota.state = OTA_STATE_CONFIRMED;
        s_ota.update_count++;
        char buf[128];
        snprintf(buf, sizeof(buf), "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"confirmed\":true",
                 (unsigned)s_ota.active_slot, s_ota.running_version);
        trace_event("ota_confirm", buf);
        return true;
    }
    /* Rollback to previous slot and version (host / simulated) */
    s_ota.active_slot = (uint8_t)(1u - s_ota.active_slot);
    snprintf(s_ota.running_version, sizeof(s_ota.running_version), "%s", s_ota.prev_version);
    s_ota.state = OTA_STATE_ROLLED_BACK;
    s_ota.rollback_count++;
    char buf[128];
    snprintf(buf, sizeof(buf), "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"rolled_back\":true",
             (unsigned)s_ota.active_slot, s_ota.running_version);
    trace_event("ota_rollback", buf);
    return true;
}
