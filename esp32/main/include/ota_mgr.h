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
    OTA_STATE_ROLLED_BACK,
    OTA_STATE_RECEIVING
} ota_state_t;

typedef struct {
    char running_version[32];
    char staged_version[32];
    char prev_version[32];
    char staged_sha256[65];
    uint32_t staged_bytes;
    uint32_t expected_bytes;
    uint32_t received_bytes;
    uint8_t active_slot;   /* 0 = ota_0, 1 = ota_1 */
    uint8_t staged_slot;
    ota_state_t state;
    uint32_t rollback_count;
    uint32_t update_count;
    bool real_flash;
    bool flash_boot_pending;
} ota_status_t;

void ota_mgr_init(const char *current_version);
const ota_status_t *ota_mgr_status(void);
const char *ota_state_name(ota_state_t st);
const char *ota_mgr_last_error(void);

/* In-memory / single-call OTA staging (also used by host unit tests) */
bool ota_stage_update(const char *new_version, const uint8_t *image, size_t len, const char *expected_sha256_hex);
bool ota_stage_update_for_radio(periph_id_t radio, const char *new_version, const uint8_t *image, size_t len, const char *expected_sha256_hex);
bool ota_cancel_staged(void);
bool ota_simulate_reboot_to_staged(void);
bool ota_confirm_boot(bool health_ok);

/* Streaming flash-slot OTA (writes real firmware .bin to inactive ota_0/ota_1 on ESP32) */
bool ota_stream_begin(periph_id_t radio, bool check_radio, const char *new_version,
                      uint32_t total_bytes, const char *expected_sha256_hex);
bool ota_stream_write(const uint8_t *chunk, size_t len);
bool ota_stream_end(const char *override_sha256_hex);
bool ota_stream_abort(void);

/* Hardware reboot coordination for ESP32 real flash-slot OTA */
bool ota_is_real_flash_reboot_ready(void);
bool ota_take_reboot_pending(void);
void ota_trigger_hardware_reboot(void);
