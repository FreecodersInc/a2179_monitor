#include "ota_mgr.h"
#include "periph_mgr.h"
#include "sha256_util.h"
#include "trace.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ota_status_t s_ota;
static char s_last_error[32];

static void set_error(const char *err)
{
    snprintf(s_last_error, sizeof(s_last_error), "%s", err ? err : "");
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
        default:                       return "UNKNOWN";
    }
}

static int parse_semver(const char *v, int *maj, int *min, int *pat)
{
    *maj = *min = *pat = 0;
    return sscanf(v, "%d.%d.%d", maj, min, pat) == 3;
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
    snprintf(s_ota.running_version, sizeof(s_ota.running_version), "%s",
             current_version ? current_version : "0.1.0");
    snprintf(s_ota.prev_version, sizeof(s_ota.prev_version), "%s", s_ota.running_version);
    s_ota.active_slot = 0;
    s_ota.staged_slot = 1;
    s_ota.state = OTA_STATE_IDLE;
    s_ota.rollback_count = 0;
    s_ota.update_count = 0;
    set_error("");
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
    s_ota.state = OTA_STATE_STAGED;
    set_error("");

    char buf[192];
    snprintf(buf, sizeof(buf),
             "\"from\":\"%s\",\"to\":\"%s\",\"target_slot\":\"ota_%u\",\"bytes\":%lu",
             s_ota.running_version, s_ota.staged_version, (unsigned)s_ota.staged_slot, (unsigned long)len);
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

bool ota_cancel_staged(void)
{
    if (s_ota.state != OTA_STATE_STAGED) {
        set_error("not_staged");
        return false;
    }
    char cancelled[16];
    snprintf(cancelled, sizeof(cancelled), "%s", s_ota.staged_version);
    s_ota.staged_version[0] = '\0';
    s_ota.staged_sha256[0] = '\0';
    s_ota.staged_bytes = 0;
    s_ota.state = OTA_STATE_IDLE;
    set_error("");

    char buf[96];
    snprintf(buf, sizeof(buf), "\"cancelled\":\"%s\",\"active_slot\":\"ota_%u\"",
             cancelled, (unsigned)s_ota.active_slot);
    trace_event("ota_cancel", buf);
    return true;
}

bool ota_simulate_reboot_to_staged(void)
{
    if (s_ota.state != OTA_STATE_STAGED) {
        set_error("not_staged");
        return false;
    }
    snprintf(s_ota.prev_version, sizeof(s_ota.prev_version), "%s", s_ota.running_version);
    s_ota.active_slot = s_ota.staged_slot;
    snprintf(s_ota.running_version, sizeof(s_ota.running_version), "%s", s_ota.staged_version);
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
    set_error("");

    if (health_ok) {
        s_ota.state = OTA_STATE_CONFIRMED;
        s_ota.update_count++;
        char buf[128];
        snprintf(buf, sizeof(buf), "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"confirmed\":true",
                 (unsigned)s_ota.active_slot, s_ota.running_version);
        trace_event("ota_confirm", buf);
        return true;
    }
    /* Rollback to previous slot and version */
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
