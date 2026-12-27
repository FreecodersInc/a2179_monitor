#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef enum {
    APP_TRANSPORT_WIFI = 0,
    APP_TRANSPORT_BLE
} app_transport_t;

typedef enum {
    APP_KIND_APP = 0,
    APP_KIND_GAME = 1,
    APP_KIND_SCRIPT = 2
} app_kind_t;

typedef struct {
    char app_id[24];
    char version[16];
    uint32_t size;
    char sha256_hex[65];
    app_transport_t transport;
    app_kind_t kind;
} app_manifest_t;

typedef struct {
    bool valid;
    char app_id[24];
    char version[16];
    uint32_t flash_addr;
    uint32_t size;
    char sha256_hex[65];
    app_transport_t transport;
    app_kind_t kind;
} installed_app_t;

#define MAX_INSTALLED_APPS 12

void app_dl_init(void);
const char *app_kind_name(app_kind_t kind);
bool app_kind_parse(const char *str, app_kind_t *out);

bool app_dl_install(const app_manifest_t *manifest, const uint8_t *payload, size_t payload_len);
bool app_dl_upsert(const app_manifest_t *manifest, const uint8_t *payload, size_t payload_len, int *out_index);
int app_dl_count(void);
int app_dl_find(const char *app_id);
const installed_app_t *app_dl_get(int idx);
bool app_dl_verify_stored(int idx);
bool app_dl_read_payload(int idx, uint8_t *out_buf, size_t buf_cap, size_t *out_len);
bool app_dl_remove(int idx);
bool app_dl_launch(int idx);
void app_dl_stop(void);
int app_dl_running(void);
const char *app_dl_last_error(void);
