#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int32_t pressure_pa;      /* e.g. 101325 Pa */
    int32_t temp_centi_c;     /* e.g. 2245 -> 22.45 C */
    int32_t altitude_dm;      /* decimeters above sea level */
} pressure_data_t;

typedef struct {
    int16_t ax_mg;
    int16_t ay_mg;
    int16_t az_mg;
} accel_data_t;

typedef struct {
    int16_t mx_mgauss;
    int16_t my_mgauss;
    int16_t mz_mgauss;
    uint16_t heading_deg;     /* 0..359 */
} mag_data_t;

typedef struct {
    bool tag_present;
    uint8_t uid[7];
    uint8_t uid_len;
    char ndef_text[64];
} nfc_data_t;

typedef struct {
    bool fix_valid;
    int32_t lat_e6;           /* microdegrees */
    int32_t lon_e6;           /* microdegrees */
    uint8_t satellites;
    int32_t altitude_dm;
} gps_data_t;

typedef struct {
    int16_t gx_dps;
    int16_t gy_dps;
    int16_t gz_dps;
} gyro_data_t;

typedef struct {
    uint16_t year;
    uint8_t month;
    uint8_t day;
    uint8_t hour;
    uint8_t min;
    uint8_t sec;
    bool vbat_ok;
} rtc_data_t;

typedef struct {
    int32_t temp_centi_c;
    uint16_t rh_centi_pct; /* 0..10000 -> 0.00..100.00 %RH */
} humidity_data_t;

typedef struct {
    uint8_t last_effect;
    uint32_t trigger_count;
} haptic_data_t;

typedef enum {
    BTN_ID_BACK = 0,
    BTN_ID_ACTION,
    BTN_ID_ENC_SW,
    BTN_ID_COUNT
} button_id_t;

typedef struct {
    uint8_t prev_ab;
    int8_t quarter_accum;
    int32_t position;         /* unbounded infinite-rotation step counter */
    uint32_t total_transitions;
} rotary_encoder_t;

void sensors_init(void);

bool sensor_read_pressure(pressure_data_t *out);
bool sensor_read_accel(accel_data_t *out);
bool sensor_read_mag(mag_data_t *out);
bool sensor_read_nfc(nfc_data_t *out);
bool sensor_read_gps(gps_data_t *out);
bool sensor_read_gyro(gyro_data_t *out);
bool sensor_read_rtc(rtc_data_t *out);
bool sensor_set_rtc(const rtc_data_t *in);
bool sensor_read_humidity(humidity_data_t *out);
bool haptic_vibrate(uint8_t effect_id);
bool haptic_get_status(haptic_data_t *out);

/* Real NMEA-0183 $GPGGA parser with XOR checksum verification */
bool gps_parse_nmea_gga(const char *sentence, gps_data_t *out);

/* External 16MB SPI Flash (W25Q128JV) simulated/HAL block interface */
#define EXT_FLASH_SECTOR_SIZE 4096
#define EXT_FLASH_SIM_SECTORS 80
/* W25Q128 sector map: 0..15 installed apps, 16..47 native programs (16x8KB), 48..79 ext_fs (32x4KB). */
#define EXT_FLASH_APP_SECTORS 16
#define NATIVE_FLASH_FIRST_SECTOR 16
bool ext_flash_erase_sector(uint32_t sector_idx);
bool ext_flash_write(uint32_t addr, const uint8_t *data, size_t len);
bool ext_flash_read(uint32_t addr, uint8_t *out, size_t len);

/* PSRAM expansion check */
bool psram_self_test(size_t *out_bytes, bool *out_hardware);

/* Infinite-rotation quadrature rotary encoder */
void encoder_init(rotary_encoder_t *enc, uint8_t initial_ab);
int32_t encoder_feed_ab(rotary_encoder_t *enc, uint8_t ab);
int32_t encoder_step_cw(rotary_encoder_t *enc, int steps);
int32_t encoder_step_ccw(rotary_encoder_t *enc, int steps);

/* Debounced control buttons */
void buttons_init(void);
bool button_feed_sample(button_id_t id, bool pressed_raw);
bool button_is_pressed(button_id_t id);
uint32_t button_press_count(button_id_t id);
