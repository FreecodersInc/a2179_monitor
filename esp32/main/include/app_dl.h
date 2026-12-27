#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    APP_TRANSPORT_WIFI = 0,
    APP_TRANSPORT_BLE
} app_transport_t;

typedef struct {
    char app_id[24];
    char version[16];
    uint32_t size;
    char sha256_hex[65];
    app_transport_t transport;
} app_manifest_t;

typedef struct {
    bool valid;
    char app_id[24];
    char version[16];
    uint32_t flash_addr;
    uint32_t size;
    char sha256_hex[65];
    app_transport_t transport;
} installed_app_t;

#define MAX_INSTALLED_APPS 8

void app_dl_init(void);
bool app_dl_install(const app_manifest_t *manifest, const uint8_t *payload, size_t payload_len);
int app_dl_count(void);
const installed_app_t *app_dl_get(int idx);
bool app_dl_verify_stored(int idx);
bool app_dl_launch(int idx);
int app_dl_running(void);
const char *app_dl_last_error(void);
