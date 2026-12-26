#include "ota_mgr.h"
#include "periph_mgr.h"
#include "sha256_util.h"
#include "trace.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ota_status_t s_ota;
static char s_prev_version[16];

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
    snprintf(s_prev_version, sizeof(s_prev_version), "%s", s_ota.running_version);
    s_ota.active_slot = 0;
    s_ota.staged_slot = 1;
    s_ota.state = OTA_STATE_IDLE;
    s_ota.rollback_count = 0;
}

const ota_status_t *ota_mgr_status(void)
{
    return &s_ota;
}

bool ota_stage_update(const char *new_version, const uint8_t *image, size_t len, const char *expected_sha256_hex)
{
    if (!new_version || !image || len == 0 || !expected_sha256_hex) {
        trace_event("ota_error", "\"reason\":\"invalid_args\"");
        return false;
    }
    if (!periph_is_enabled(PERIPH_WIFI) && !periph_is_enabled(PERIPH_BLE)) {
        trace_event("ota_error", "\"reason\":\"no_radio_enabled\"");
        return false;
    }
    if (!is_newer_version(s_ota.running_version, new_version)) {
        trace_event("ota_error", "\"reason\":\"version_not_newer\"");
        return false;
    }

    char digest[65];
    sha256_hex(image, len, digest);
    if (strcmp(digest, expected_sha256_hex) != 0) {
        trace_event("ota_error", "\"reason\":\"sha256_mismatch\"");
        return false;
    }

    s_ota.staged_slot = (uint8_t)(1u - s_ota.active_slot);
    snprintf(s_ota.staged_version, sizeof(s_ota.staged_version), "%s", new_version);
    s_ota.state = OTA_STATE_STAGED;

    char buf[160];
    snprintf(buf, sizeof(buf),
             "\"from\":\"%s\",\"to\":\"%s\",\"target_slot\":\"ota_%u\",\"bytes\":%lu",
             s_ota.running_version, s_ota.staged_version, (unsigned)s_ota.staged_slot, (unsigned long)len);
    trace_event("ota_staged", buf);
    return true;
}

bool ota_simulate_reboot_to_staged(void)
{
    if (s_ota.state != OTA_STATE_STAGED) return false;
    snprintf(s_prev_version, sizeof(s_prev_version), "%s", s_ota.running_version);
    s_ota.active_slot = s_ota.staged_slot;
    snprintf(s_ota.running_version, sizeof(s_ota.running_version), "%s", s_ota.staged_version);
    s_ota.state = OTA_STATE_PENDING_VERIFY;

    char buf[128];
    snprintf(buf, sizeof(buf), "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"state\":\"PENDING_VERIFY\"",
             (unsigned)s_ota.active_slot, s_ota.running_version);
    trace_event("ota_boot", buf);
    return true;
}

bool ota_confirm_boot(bool health_ok)
{
    if (s_ota.state != OTA_STATE_PENDING_VERIFY) return false;
    if (health_ok) {
        s_ota.state = OTA_STATE_CONFIRMED;
        char buf[128];
        snprintf(buf, sizeof(buf), "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"confirmed\":true",
                 (unsigned)s_ota.active_slot, s_ota.running_version);
        trace_event("ota_confirm", buf);
        return true;
    }
    /* Rollback to previous slot and version */
    s_ota.active_slot = (uint8_t)(1u - s_ota.active_slot);
    snprintf(s_ota.running_version, sizeof(s_ota.running_version), "%s", s_prev_version);
    s_ota.state = OTA_STATE_ROLLED_BACK;
    s_ota.rollback_count++;
    char buf[128];
    snprintf(buf, sizeof(buf), "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"rolled_back\":true",
             (unsigned)s_ota.active_slot, s_ota.running_version);
    trace_event("ota_rollback", buf);
    return true;
}
