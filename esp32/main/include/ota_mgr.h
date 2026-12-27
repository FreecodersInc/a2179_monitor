#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "periph_mgr.h"

typedef enum {
    OTA_STATE_IDLE = 0,
    OTA_STATE_STAGED,
    OTA_STATE_PENDING_VERIFY,
    OTA_STATE_CONFIRMED,
    OTA_STATE_ROLLED_BACK
} ota_state_t;

typedef struct {
    char running_version[16];
    char staged_version[16];
    char prev_version[16];
    char staged_sha256[65];
    uint32_t staged_bytes;
    uint8_t active_slot;   /* 0 = ota_0, 1 = ota_1 */
    uint8_t staged_slot;
    ota_state_t state;
    uint32_t rollback_count;
    uint32_t update_count;
} ota_status_t;

void ota_mgr_init(const char *current_version);
const ota_status_t *ota_mgr_status(void);
const char *ota_state_name(ota_state_t st);
const char *ota_mgr_last_error(void);
bool ota_stage_update(const char *new_version, const uint8_t *image, size_t len, const char *expected_sha256_hex);
bool ota_stage_update_for_radio(periph_id_t radio, const char *new_version, const uint8_t *image, size_t len, const char *expected_sha256_hex);
bool ota_cancel_staged(void);
bool ota_simulate_reboot_to_staged(void);
bool ota_confirm_boot(bool health_ok);
