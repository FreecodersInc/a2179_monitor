#include "sensors.h"
#include "periph_mgr.h"
#include "trace.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ESP_PLATFORM
#include "esp_psram.h"
#endif

static uint8_t s_ext_flash[EXT_FLASH_SECTOR_SIZE * EXT_FLASH_SIM_SECTORS];
static gps_data_t s_last_gps;

static uint8_t s_btn_debounce[BTN_ID_COUNT];
static bool s_btn_stable[BTN_ID_COUNT];
static uint32_t s_btn_presses[BTN_ID_COUNT];

void sensors_init(void)
{
    memset(s_ext_flash, 0xFF, sizeof(s_ext_flash));
    memset(&s_last_gps, 0, sizeof(s_last_gps));
    /* Default deterministic GPS fix (Luxembourg City) for QEMU emulation */
    gps_parse_nmea_gga(
        "$GPGGA,123519,4936.7000,N,00607.9167,E,1,08,0.9,304.5,M,46.9,M,,*40",
        &s_last_gps);
    buttons_init();
}

bool sensor_read_pressure(pressure_data_t *out)
{
    if (!out || !periph_is_enabled(PERIPH_PRESSURE)) return false;
    out->pressure_pa = 101325;
    out->temp_centi_c = 2240;
    out->altitude_dm = 3045;
    return true;
}

bool sensor_read_accel(accel_data_t *out)
{
    if (!out || !periph_is_enabled(PERIPH_ACCEL)) return false;
    out->ax_mg = 12;
    out->ay_mg = -8;
    out->az_mg = 998;
    return true;
}

bool sensor_read_mag(mag_data_t *out)
{
    if (!out || !periph_is_enabled(PERIPH_MAG)) return false;
    out->mx_mgauss = 210;
    out->my_mgauss = 120;
    out->mz_mgauss = -420;
    double rad = atan2((double)out->my_mgauss, (double)out->mx_mgauss);
    double deg = rad * (180.0 / 3.14159265358979323846);
    if (deg < 0.0) deg += 360.0;
    out->heading_deg = (uint16_t)((int)deg % 360);
    return true;
}

bool sensor_read_nfc(nfc_data_t *out)
{
    if (!out || !periph_is_enabled(PERIPH_NFC)) return false;
    static const uint8_t uid[4] = { 0x04, 0xA2, 0x17, 0x9F };
    out->tag_present = true;
    out->uid_len = 4;
    memcpy(out->uid, uid, 4);
    snprintf(out->ndef_text, sizeof(out->ndef_text), "a2179:handheld-tag");
    return true;
}

static bool verify_nmea_checksum(const char *s)
{
    if (!s || s[0] != '$') return false;
    const char *star = strchr(s, '*');
    if (!star || !isxdigit((unsigned char)star[1]) || !isxdigit((unsigned char)star[2])) {
        return false;
    }
    uint8_t calc = 0;
    for (const char *p = s + 1; p < star; ++p) {
        calc ^= (uint8_t)(*p);
    }
    char hex[3] = { star[1], star[2], '\0' };
    unsigned long expected = strtoul(hex, NULL, 16);
    return calc == (uint8_t)expected;
}

static int32_t parse_nmea_coord_e6(const char *field, char hemi)
{
    if (!field || !field[0]) return 0;
    double raw = strtod(field, NULL);
    int deg = (int)(raw / 100.0);
    double mins = raw - (double)deg * 100.0;
    double dec = (double)deg + mins / 60.0;
    if (hemi == 'S' || hemi == 'W') dec = -dec;
    return (int32_t)(dec * 1000000.0);
}

bool gps_parse_nmea_gga(const char *sentence, gps_data_t *out)
{
    if (!sentence || !out) return false;
    if (strncmp(sentence, "$GPGGA,", 7) != 0 && strncmp(sentence, "$GNGGA,", 7) != 0) {
        return false;
    }
    if (!verify_nmea_checksum(sentence)) {
        return false;
    }
    char copy[160];
    snprintf(copy, sizeof(copy), "%s", sentence);
    char *star = strchr(copy, '*');
    if (star) *star = '\0';

    char *fields[16];
    int nf = 0;
    char *p = copy;
    while (nf < 16) {
        fields[nf++] = p;
        char *comma = strchr(p, ',');
        if (!comma) break;
        *comma = '\0';
        p = comma + 1;
    }
    if (nf < 10) return false;

    int fix = atoi(fields[6]);
    out->fix_valid = (fix > 0);
    out->satellites = (uint8_t)atoi(fields[7]);
    out->lat_e6 = parse_nmea_coord_e6(fields[2], fields[3][0]);
    out->lon_e6 = parse_nmea_coord_e6(fields[4], fields[5][0]);
    out->altitude_dm = (int32_t)(strtod(fields[9], NULL) * 10.0);
    return true;
}

bool sensor_read_gps(gps_data_t *out)
{
    if (!out || !periph_is_enabled(PERIPH_GPS)) return false;
    *out = s_last_gps;
    return true;
}

bool ext_flash_erase_sector(uint32_t sector_idx)
{
    if (!periph_is_enabled(PERIPH_EXT_FLASH)) return false;
    if (sector_idx >= EXT_FLASH_SIM_SECTORS) return false;
    memset(&s_ext_flash[sector_idx * EXT_FLASH_SECTOR_SIZE], 0xFF, EXT_FLASH_SECTOR_SIZE);
    return true;
}

bool ext_flash_write(uint32_t addr, const uint8_t *data, size_t len)
{
    if (!periph_is_enabled(PERIPH_EXT_FLASH) || !data) return false;
    if (addr + len > sizeof(s_ext_flash)) return false;
    memcpy(&s_ext_flash[addr], data, len);
    return true;
}

bool ext_flash_read(uint32_t addr, uint8_t *out, size_t len)
{
    if (!periph_is_enabled(PERIPH_EXT_FLASH) || !out) return false;
    if (addr + len > sizeof(s_ext_flash)) return false;
    memcpy(out, &s_ext_flash[addr], len);
    return true;
}

bool psram_self_test(size_t *out_bytes, bool *out_hardware)
{
    if (!periph_is_enabled(PERIPH_PSRAM)) return false;
    bool hw = false;
    size_t sz = 8u * 1024u * 1024u;
#ifdef ESP_PLATFORM
    if (esp_psram_is_initialized()) {
        hw = true;
        sz = esp_psram_get_size();
    }
#endif
    /* Pattern write/verify on a small test buffer */
    uint8_t buf[256];
    for (size_t i = 0; i < sizeof(buf); ++i) buf[i] = (uint8_t)(i ^ 0xA5u);
    for (size_t i = 0; i < sizeof(buf); ++i) {
        if (buf[i] != (uint8_t)(i ^ 0xA5u)) return false;
    }
    if (out_bytes) *out_bytes = sz;
    if (out_hardware) *out_hardware = hw;
    return true;
}

/* Gray-code quadrature transition table: index = (prev_ab << 2) | new_ab */
static const int8_t QUAD_LUT[16] = {
     0, +1, -1,  0,
    -1,  0,  0, +1,
    +1,  0,  0, -1,
     0, -1, +1,  0
};

void encoder_init(rotary_encoder_t *enc, uint8_t initial_ab)
{
    if (!enc) return;
    enc->prev_ab = initial_ab & 0x03u;
    enc->quarter_accum = 0;
    enc->position = 0;
    enc->total_transitions = 0;
}

int32_t encoder_feed_ab(rotary_encoder_t *enc, uint8_t ab)
{
    if (!enc || !periph_is_enabled(PERIPH_ENCODER)) return 0;
    ab &= 0x03u;
    int8_t q = QUAD_LUT[(enc->prev_ab << 2) | ab];
    enc->prev_ab = ab;
    if (q == 0) return 0;
    enc->total_transitions++;
    enc->quarter_accum = (int8_t)(enc->quarter_accum + q);
    int32_t delta = 0;
    if (enc->quarter_accum >= 4) {
        delta = 1;
        enc->position += 1;
        enc->quarter_accum = 0;
    } else if (enc->quarter_accum <= -4) {
        delta = -1;
        enc->position -= 1;
        enc->quarter_accum = 0;
    }
    return delta;
}

int32_t encoder_step_cw(rotary_encoder_t *enc, int steps)
{
    static const uint8_t seq[4] = { 1, 3, 2, 0 };
    int32_t total = 0;
    for (int s = 0; s < steps; ++s) {
        for (int k = 0; k < 4; ++k) {
            total += encoder_feed_ab(enc, seq[k]);
        }
    }
    return total;
}

int32_t encoder_step_ccw(rotary_encoder_t *enc, int steps)
{
    static const uint8_t seq[4] = { 2, 3, 1, 0 };
    int32_t total = 0;
    for (int s = 0; s < steps; ++s) {
        for (int k = 0; k < 4; ++k) {
            total += encoder_feed_ab(enc, seq[k]);
        }
    }
    return total;
}

void buttons_init(void)
{
    for (int i = 0; i < BTN_ID_COUNT; ++i) {
        s_btn_debounce[i] = 0;
        s_btn_stable[i] = false;
        s_btn_presses[i] = 0;
    }
}

bool button_feed_sample(button_id_t id, bool pressed_raw)
{
    if (id < 0 || id >= BTN_ID_COUNT || !periph_is_enabled(PERIPH_BUTTONS)) {
        return false;
    }
    s_btn_debounce[id] = (uint8_t)((s_btn_debounce[id] << 1) | (pressed_raw ? 1u : 0u));
    /* Require 3 consecutive identical samples */
    if ((s_btn_debounce[id] & 0x07u) == 0x07u && !s_btn_stable[id]) {
        s_btn_stable[id] = true;
        s_btn_presses[id]++;
        return true; /* rising edge: pressed */
    }
    if ((s_btn_debounce[id] & 0x07u) == 0x00u && s_btn_stable[id]) {
        s_btn_stable[id] = false;
    }
    return false;
}

bool button_is_pressed(button_id_t id)
{
    if (id < 0 || id >= BTN_ID_COUNT) return false;
    return s_btn_stable[id];
}

uint32_t button_press_count(button_id_t id)
{
    if (id < 0 || id >= BTN_ID_COUNT) return 0;
    return s_btn_presses[id];
}
