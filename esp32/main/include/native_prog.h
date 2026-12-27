#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../../apps/include/hos_abi.h"

#define NATIVE_MAX_PROGRAMS 16
#define NATIVE_SLOT_SIZE 8192u
#define NATIVE_MAX_IMAGE NATIVE_SLOT_SIZE
#define NATIVE_DEFAULT_TIMEOUT_MS 3000u

typedef enum {
    NATIVE_IDLE = 0,
    NATIVE_RUNNING,
    NATIVE_EXITED,
    NATIVE_ABORTED,
    NATIVE_FAULTED
} native_state_t;

typedef struct {
    bool valid;
    char id[24];
    uint32_t flash_addr;
    uint32_t size;
    uint32_t crc32;
    char name[HOSX_NAME_LEN];
} native_slot_t;

typedef struct {
    native_state_t state;
    char id[24];
    int exit_code;
    const char *reason;       /* exit, return, button, watchdog, stop, fault */
    char output[384];
    uint32_t output_len;
    uintptr_t iram_addr;
    uintptr_t dram_addr;
    uintptr_t entry_addr;
    bool iram_exec;           /* code memory is internal executable IRAM */
    uint32_t iram_size;
    uint32_t dram_size;
    uint32_t relocs_applied;
    uint32_t flash_addr;
    uint32_t image_size;
    uint32_t elapsed_ms;
    uint32_t timeout_ms;
    uint32_t runs;
    uint32_t aborts;
} native_status_t;

void native_init(void);

/* Validate a HOSX image without loading it. Returns NULL when valid, else a reason. */
const char *native_validate(const uint8_t *img, size_t len, hosx_header_t *out_hdr);

/* Store a program into the external W25Q128 flash native area (sectors 16..31). */
bool native_store(const char *id, const uint8_t *img, size_t len);
int native_count(void);
const native_slot_t *native_slot(int idx);
int native_find(const char *id);
bool native_delete(const char *id);

/* Load from external flash into IRAM/DRAM, relocate, and run in its own task. */
bool native_start(const char *id, uint32_t timeout_ms);
/* Run first, then feed its stdout to the stdin of second. */
bool native_pipe(const char *first, const char *second, uint32_t timeout_ms);
/* Stop a running program from the web monitor / control channel. */
bool native_stop(void);
/* Button hook: returns true when the press aborted a running native program. */
bool native_on_button(int button_id);
/* Periodic supervisor check (watchdog). */
void native_poll(void);

const native_status_t *native_status(void);
const char *native_state_name(native_state_t s);
const char *native_last_error(void);
uint32_t native_crc32(const uint8_t *data, size_t len);

/* Encoder position as seen by the OS control channel. */
void native_set_encoder_position(int32_t pos);
const hos_api_t *native_api_table(void);
