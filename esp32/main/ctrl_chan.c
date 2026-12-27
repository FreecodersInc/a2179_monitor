#include "ctrl_chan.h"
#include "app_dl.h"
#include "sha256_util.h"
#include "board_pins.h"
#include "bus.h"
#include "epd_ui.h"
#include "ext_fs.h"
#include "native_prog.h"
#include "ota_mgr.h"
#include "periph_drv.h"
#include "periph_mgr.h"
#include "power_mgr.h"
#include "sensors.h"
#include "trace.h"
#include "web_screen.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static rotary_encoder_t s_enc;
static int32_t s_last_temp_centi_c = 2508;
static int32_t s_last_sht_temp_cc = 2250;
static char s_ack_buf[3072];
static char s_extra_buf[2600];
static char s_b64_buf[2450];
static uint8_t s_io_buf[1800];

static int b64_val(int c)
{
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static int base64_decode(const char *in, uint8_t *out, size_t max_out)
{
    size_t len = strlen(in);
    if (len == 0 || (len % 4) != 0) return -1;
    size_t o = 0;
    for (size_t i = 0; i < len; i += 4) {
        int a = b64_val((unsigned char)in[i]);
        int b = b64_val((unsigned char)in[i + 1]);
        int c = (in[i + 2] == '=') ? -2 : b64_val((unsigned char)in[i + 2]);
        int d = (in[i + 3] == '=') ? -2 : b64_val((unsigned char)in[i + 3]);
        if (a < 0 || b < 0 || c == -1 || d == -1) return -1;
        if (o >= max_out) return -1;
        out[o++] = (uint8_t)((a << 2) | (b >> 4));
        if (c != -2) {
            if (o >= max_out) return -1;
            out[o++] = (uint8_t)(((b & 0x0F) << 4) | (c >> 2));
            if (d != -2) {
                if (o >= max_out) return -1;
                out[o++] = (uint8_t)(((c & 0x03) << 6) | d);
            }
        }
    }
    return (int)o;
}

static size_t base64_encode(const uint8_t *in, size_t len, char *out, size_t out_cap)
{
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t o = 0;
    for (size_t i = 0; i < len; i += 3) {
        if (o + 5 > out_cap) break;
        uint32_t v = ((uint32_t)in[i]) << 16;
        if (i + 1 < len) v |= ((uint32_t)in[i + 1]) << 8;
        if (i + 2 < len) v |= (uint32_t)in[i + 2];
        out[o++] = tbl[(v >> 18) & 0x3Fu];
        out[o++] = tbl[(v >> 12) & 0x3Fu];
        out[o++] = (i + 1 < len) ? tbl[(v >> 6) & 0x3Fu] : '=';
        out[o++] = (i + 2 < len) ? tbl[v & 0x3Fu] : '=';
    }
    if (out_cap > 0) out[o < out_cap ? o : out_cap - 1] = '\0';
    return o;
}

static void json_escape_str(const char *src, char *dst, size_t dst_cap)
{
    if (!dst || dst_cap == 0) return;
    size_t o = 0;
    for (const char *p = src ? src : ""; *p && o + 2 < dst_cap; ++p) {
        unsigned char c = (unsigned char)*p;
        if (c == '"' || c == '\\') {
            dst[o++] = '\\';
            dst[o++] = (char)c;
        } else if (c == '\n') {
            dst[o++] = '\\';
            dst[o++] = 'n';
        } else if (c == '\r') {
            dst[o++] = '\\';
            dst[o++] = 'r';
        } else if (c == '\t') {
            dst[o++] = '\\';
            dst[o++] = 't';
        } else if (c >= 0x20) {
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
}

static uint8_t s_native_up_buf[NATIVE_MAX_IMAGE];
static size_t s_native_up_len = 0;
static size_t s_native_up_expect = 0;
static bool s_native_up_active = false;
static char s_native_up_id[24];

static void format_native_status_json(char *out, size_t cap, const char *subcmd)
{
    const native_status_t *ns = native_status();
    char esc[400];
    json_escape_str(ns->output, esc, sizeof(esc));
    snprintf(out, cap,
             "\"subcmd\":\"%s\",\"native_state\":\"%s\",\"native_id\":\"%s\",\"native_exit\":%d,"
             "\"native_reason\":\"%s\",\"native_output\":\"%s\",\"native_count\":%d,"
             "\"iram_addr\":\"0x%08lx\",\"dram_addr\":\"0x%08lx\",\"entry_addr\":\"0x%08lx\",\"iram_exec\":%s,"
             "\"iram_size\":%lu,\"dram_size\":%lu,\"relocs\":%lu,\"flash_addr\":%lu,\"image_size\":%lu,"
             "\"elapsed_ms\":%lu,\"timeout_ms\":%lu,\"runs\":%lu,\"aborts\":%lu,"
             "\"epd_pixels\":%lu,\"native_screen\":%s,\"executed_in_browser\":false",
             subcmd, native_state_name(ns->state), ns->id, ns->exit_code,
             ns->reason, esc, native_count(),
             (unsigned long)ns->iram_addr, (unsigned long)ns->dram_addr, (unsigned long)ns->entry_addr,
             ns->iram_exec ? "true" : "false",
             (unsigned long)ns->iram_size, (unsigned long)ns->dram_size, (unsigned long)ns->relocs_applied,
             (unsigned long)ns->flash_addr, (unsigned long)ns->image_size,
             (unsigned long)ns->elapsed_ms, (unsigned long)ns->timeout_ms,
             (unsigned long)ns->runs, (unsigned long)ns->aborts,
             (unsigned long)epd_ui_pixel_count(), epd_ui_native_owns_screen() ? "true" : "false");
}

static int resolve_prog_idx(const char *arg)
{
    if (!arg || !arg[0]) return -1;
    int by_id = app_dl_find(arg);
    if (by_id >= 0) return by_id;
    char *end = NULL;
    long idx = strtol(arg, &end, 10);
    if (end && *end == '\0' && idx >= 0 && idx < app_dl_count()) {
        return (int)idx;
    }
    return -1;
}

static void format_ws_status_json(char *out, size_t cap, const char *subcmd)
{
    const web_screen_state_t *ws = web_screen_status();
    int epd_run = app_dl_running();
    const installed_app_t *epd_app = (epd_run >= 0) ? app_dl_get(epd_run) : NULL;
    char esc_out[256];
    json_escape_str(ws->last_output, esc_out, sizeof(esc_out));
    snprintf(out, cap,
             "\"subcmd\":\"%s\",\"ws_connected\":%s,\"ws_client\":\"%s\","
             "\"ws_transport\":\"%s\",\"ws_view\":\"%s\","
             "\"ws_running_idx\":%d,\"ws_running_app\":\"%s\","
             "\"ws_game_active\":%s,\"ws_game_id\":\"%s\","
             "\"ws_game_score\":%ld,\"ws_game_level\":%lu,\"ws_game_tick\":%lu,"
             "\"ws_last_input\":\"%s\",\"ws_output\":\"%s\",\"ws_syncs\":%lu,"
             "\"epd_screen\":\"%s\",\"epd_running_idx\":%d,\"epd_running_app\":\"%s\","
             "\"apps_count\":%d,\"wifi_on\":%s",
             subcmd ? subcmd : "status",
             ws->connected ? "true" : "false",
             ws->client_id, ws->transport, ws->view,
             ws->running_app_idx, ws->running_app_id,
             ws->game_active ? "true" : "false", ws->game_id,
             (long)ws->game_score, (unsigned long)ws->game_level, (unsigned long)ws->game_tick,
             ws->last_input, esc_out, (unsigned long)ws->sync_count,
             epd_ui_screen_name(epd_ui_get_screen()),
             epd_run, epd_app ? epd_app->app_id : "",
             app_dl_count(),
             periph_is_enabled(PERIPH_WIFI) ? "true" : "false");
}

static bool ascii_ieq(const char *a, const char *b)
{
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

static void refresh_display(void)
{
    if (periph_is_enabled(PERIPH_EPD)) {
        epd_ui_render();
        (void)epd_hw_display(epd_ui_framebuffer(), EPD_FB_SIZE, NULL);
        epd_ui_emit_trace_frame();
    }
}

static void emit_ack(const char *cmd, bool ok, const char *extra_json)
{
    if (extra_json && extra_json[0]) {
        snprintf(s_ack_buf, sizeof(s_ack_buf),
                 "\"cmd\":\"%s\",\"ok\":%s,\"screen\":\"%s\",\"cursor\":%d,\"frame\":%lu,%s",
                 cmd, ok ? "true" : "false",
                 epd_ui_screen_name(epd_ui_get_screen()),
                 epd_ui_get_cursor(),
                 (unsigned long)epd_ui_frame_count(),
                 extra_json);
    } else {
        snprintf(s_ack_buf, sizeof(s_ack_buf),
                 "\"cmd\":\"%s\",\"ok\":%s,\"screen\":\"%s\",\"cursor\":%d,\"frame\":%lu",
                 cmd, ok ? "true" : "false",
                 epd_ui_screen_name(epd_ui_get_screen()),
                 epd_ui_get_cursor(),
                 (unsigned long)epd_ui_frame_count());
    }
    trace_event("ctrl_ack", s_ack_buf);
}

static void emit_err(const char *cmd, const char *msg)
{
    char extra[128];
    snprintf(extra, sizeof(extra), "\"error\":\"%s\"", msg);
    emit_ack(cmd, false, extra);
}

void ctrl_chan_init(void)
{
    native_init();
    inputs_gpio_init();
    buttons_init();
    encoder_init(&s_enc, inputs_read_encoder_ab());
    s_last_temp_centi_c = 2508;
    s_last_sht_temp_cc = 2250;
}

static ctrl_result_t handle_button(button_id_t btn, const char *name)
{
    static const int pins[BTN_ID_COUNT] = { PIN_BTN_BACK, PIN_BTN_ACTION, PIN_ENC_SW };
    int pin = pins[btn];

    bus_emu_set_pin(pin, 0);
    bool rising = false;
    for (int i = 0; i < 3; ++i) {
        if (button_feed_sample(btn, inputs_read_button((int)btn) != 0)) {
            rising = true;
        }
    }
    bool native_aborted = false;
    if (rising) {
        /* A press that stops a running native program returns to the OS screen
         * and must not also move the OS menu. */
        native_aborted = native_on_button((int)btn);
        if (!native_aborted) {
            epd_ui_on_button(btn);
        }
    }
    bus_emu_set_pin(pin, 1);
    for (int i = 0; i < 3; ++i) {
        (void)button_feed_sample(btn, inputs_read_button((int)btn) != 0);
    }

    bool rebooting = ota_take_reboot_pending();
    if (!rebooting) {
        refresh_display();
    }
    const ota_status_t *ost = ota_mgr_status();
    char extra[280];
    snprintf(extra, sizeof(extra),
             "\"button\":\"%s\",\"presses\":%lu,\"running\":%d,\"apps\":%d,"
             "\"ota_version\":\"%s\",\"ota_slot\":%u,\"ota_state\":\"%s\",\"rebooting\":%s",
             name, (unsigned long)button_press_count(btn), app_dl_running(), app_dl_count(),
             ost->running_version, (unsigned)ost->active_slot, ota_state_name(ost->state),
             rebooting ? "true" : "false");
    if (native_aborted || native_status()->state != NATIVE_IDLE) {
        const native_status_t *ns = native_status();
        size_t used = strlen(extra);
        snprintf(extra + used, sizeof(extra) - used,
                 ",\"native_aborted\":%s,\"native_state\":\"%s\",\"native_reason\":\"%s\"",
                 native_aborted ? "true" : "false", native_state_name(ns->state), ns->reason);
    }
    emit_ack("btn", true, extra);
    if (rebooting) {
        ota_trigger_hardware_reboot();
    }
    return CTRL_OK;
}

static ctrl_result_t handle_encoder(int delta)
{
    static const uint8_t gray[4] = { 0, 1, 3, 2 };
    int idx = 0;
    for (int k = 0; k < 4; ++k) {
        if (gray[k] == (s_enc.prev_ab & 0x03u)) { idx = k; break; }
    }
    int steps = delta < 0 ? -delta : delta;
    if (steps > 64) steps = 64;
    int dir = delta >= 0 ? 1 : 3;
    int32_t total = 0;
    for (int s = 0; s < steps; ++s) {
        for (int q = 0; q < 4; ++q) {
            idx = (idx + dir) & 3;
            uint8_t next_ab = gray[idx];
            bus_emu_set_pin(PIN_ENC_A, (next_ab >> 1) & 1);
            bus_emu_set_pin(PIN_ENC_B, next_ab & 1);
            uint8_t read_ab = inputs_read_encoder_ab();
            total += encoder_feed_ab(&s_enc, read_ab);
        }
    }
    epd_ui_on_encoder(total);
    native_set_encoder_position(s_enc.position);
    refresh_display();

    char extra[96];
    snprintf(extra, sizeof(extra), "\"delta\":%ld,\"pos\":%ld",
             (long)total, (long)s_enc.position);
    emit_ack("enc", true, extra);
    return CTRL_OK;
}

static void format_nmea_gga(double lat_deg, double lon_deg, double alt_m, int sats,
                            int fix_q, char *out, size_t out_sz)
{
    char ns = lat_deg >= 0.0 ? 'N' : 'S';
    char ew = lon_deg >= 0.0 ? 'E' : 'W';
    double alat = fabs(lat_deg);
    double alon = fabs(lon_deg);
    int lat_d = (int)alat;
    double lat_m = (alat - (double)lat_d) * 60.0;
    int lon_d = (int)alon;
    double lon_m = (alon - (double)lon_d) * 60.0;

    char body[112];
    snprintf(body, sizeof(body),
             "GPGGA,120000,%02d%07.4f,%c,%03d%07.4f,%c,%d,%02d,0.9,%.1f,M,46.9,M,,",
             lat_d, lat_m, ns, lon_d, lon_m, ew, fix_q, sats, alt_m);
    uint8_t cksum = 0;
    for (const char *p = body; *p; ++p) cksum ^= (uint8_t)(*p);
    snprintf(out, out_sz, "$%s*%02X\r\n", body, (unsigned)cksum);
}

static int parse_hex_uid(const char *hex, uint8_t *out, size_t max_bytes)
{
    size_t len = strlen(hex);
    if (len == 0 || (len % 2) != 0) return -1;
    size_t n = len / 2;
    if (n > max_bytes) return -1;
    for (size_t i = 0; i < n; ++i) {
        if (!isxdigit((unsigned char)hex[2 * i]) || !isxdigit((unsigned char)hex[2 * i + 1])) {
            return -1;
        }
        char pair[3] = { hex[2 * i], hex[2 * i + 1], '\0' };
        out[i] = (uint8_t)strtoul(pair, NULL, 16);
    }
    return (int)n;
}

static void emit_snapshot(void)
{
    power_telemetry_t pwr;
    power_mgr_sample(&pwr);
    pressure_data_t baro; memset(&baro, 0, sizeof(baro));
    accel_data_t acc; memset(&acc, 0, sizeof(acc));
    mag_data_t mag; memset(&mag, 0, sizeof(mag));
    gyro_data_t gy; memset(&gy, 0, sizeof(gy));
    rtc_data_t rt; memset(&rt, 0, sizeof(rt));
    humidity_data_t hm; memset(&hm, 0, sizeof(hm));
    haptic_data_t hp; memset(&hp, 0, sizeof(hp));
    nfc_data_t nfc; memset(&nfc, 0, sizeof(nfc));
    gps_data_t gps; memset(&gps, 0, sizeof(gps));

    bool ok_baro = sensor_read_pressure(&baro);
    bool ok_acc  = sensor_read_accel(&acc);
    bool ok_mag  = sensor_read_mag(&mag);
    bool ok_gyro = sensor_read_gyro(&gy);
    bool ok_rtc  = sensor_read_rtc(&rt);
    bool ok_hum  = sensor_read_humidity(&hm);
    bool ok_nfc  = sensor_read_nfc(&nfc);
    bool ok_gps  = sensor_read_gps(&gps);
    (void)haptic_get_status(&hp);

    char uid_hex[16] = "";
    if (ok_nfc && nfc.tag_present) {
        size_t pos = 0;
        for (uint8_t i = 0; i < nfc.uid_len && i < 7; ++i) {
            pos += (size_t)snprintf(uid_hex + pos, sizeof(uid_hex) - pos, "%02X", nfc.uid[i]);
        }
    }

    char rtc_iso[32] = "";
    if (ok_rtc) {
        snprintf(rtc_iso, sizeof(rtc_iso), "%04u-%02u-%02uT%02u:%02u:%02u",
                 (unsigned)rt.year, (unsigned)rt.month, (unsigned)rt.day,
                 (unsigned)rt.hour, (unsigned)rt.min, (unsigned)rt.sec);
    }

    const ota_status_t *ost = ota_mgr_status();
    char buf[640];
    snprintf(buf, sizeof(buf),
             "\"vbat_mv\":%u,\"ma\":%d,\"soc_pct\":%u,\"baro_pa\":%ld,\"temp_cc\":%ld,"
             "\"ax\":%d,\"ay\":%d,\"az\":%d,\"hdg\":%u,\"gx\":%d,\"gy\":%d,\"gz\":%d,"
             "\"rh_cc\":%u,\"sht_temp_cc\":%ld,\"rtc\":\"%s\",\"rtc_vbat_ok\":%s,"
             "\"haptic_effect\":%u,\"haptic_triggers\":%lu,"
             "\"gps_fix\":%s,\"sats\":%u,\"lat_e6\":%ld,\"lon_e6\":%ld,"
             "\"nfc_tag\":%s,\"nfc_uid\":\"%s\","
             "\"ota_version\":\"%s\",\"ota_slot\":%u,\"ota_state\":\"%s\","
             "\"ota_rollbacks\":%lu,\"ota_updates\":%lu",
             (unsigned)pwr.voltage_mv, (int)pwr.current_ma, (unsigned)pwr.soc_pct,
             ok_baro ? (long)baro.pressure_pa : 0L,
             ok_baro ? (long)baro.temp_centi_c : 0L,
             ok_acc ? (int)acc.ax_mg : 0, ok_acc ? (int)acc.ay_mg : 0, ok_acc ? (int)acc.az_mg : 0,
             ok_mag ? (unsigned)mag.heading_deg : 0u,
             ok_gyro ? (int)gy.gx_dps : 0, ok_gyro ? (int)gy.gy_dps : 0, ok_gyro ? (int)gy.gz_dps : 0,
             ok_hum ? (unsigned)hm.rh_centi_pct : 0u,
             ok_hum ? (long)hm.temp_centi_c : 0L,
             rtc_iso, (ok_rtc && rt.vbat_ok) ? "true" : "false",
             (unsigned)hp.last_effect, (unsigned long)hp.trigger_count,
             (ok_gps && gps.fix_valid) ? "true" : "false",
             ok_gps ? (unsigned)gps.satellites : 0u,
             ok_gps ? (long)gps.lat_e6 : 0L,
             ok_gps ? (long)gps.lon_e6 : 0L,
             (ok_nfc && nfc.tag_present) ? "true" : "false",
             uid_hex,
             ost->running_version, (unsigned)ost->active_slot, ota_state_name(ost->state),
             (unsigned long)ost->rollback_count, (unsigned long)ost->update_count);
    trace_event("sensors_snapshot", buf);
}

ctrl_result_t ctrl_chan_handle_line(const char *line)
{
    if (!line) return CTRL_ERR;
    while (*line && isspace((unsigned char)*line)) line++;
    if (*line == '\0' || *line == '#') return CTRL_OK;

    static char copy[2400];
    snprintf(copy, sizeof(copy), "%s", line);
    size_t clen = strlen(copy);
    while (clen > 0 && isspace((unsigned char)copy[clen - 1])) {
        copy[--clen] = '\0';
    }

    char *tok[8];
    int nt = 0;
    char *p = copy;
    while (nt < 8) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        tok[nt++] = p;
        while (*p && !isspace((unsigned char)*p)) p++;
        if (*p) *p++ = '\0';
    }
    if (nt == 0) return CTRL_OK;

    const char *verb = tok[0];

    if (ascii_ieq(verb, "ping")) {
        emit_ack("ping", true, "\"pong\":true");
        return CTRL_OK;
    }
    if (ascii_ieq(verb, "quit") || ascii_ieq(verb, "shutdown")) {
        emit_ack("quit", true, NULL);
        return CTRL_QUIT;
    }
    if (ascii_ieq(verb, "reboot")) {
        const ota_status_t *ost = ota_mgr_status();
        char extra[160];
        snprintf(extra, sizeof(extra),
                 "\"rebooting\":true,\"real_flash\":%s,\"active_slot\":%u,\"running_version\":\"%s\"",
                 ost->real_flash ? "true" : "false",
                 (unsigned)ost->active_slot, ost->running_version);
        emit_ack("reboot", true, extra);
        ota_trigger_hardware_reboot();
        return CTRL_OK;
    }
    if (ascii_ieq(verb, "back")) return handle_button(BTN_ID_BACK, "back");
    if (ascii_ieq(verb, "action")) return handle_button(BTN_ID_ACTION, "action");
    if (ascii_ieq(verb, "enc_sw")) return handle_button(BTN_ID_ENC_SW, "enc_sw");
    if (ascii_ieq(verb, "btn")) {
        if (nt < 2) { emit_err("btn", "missing_button"); return CTRL_ERR; }
        if (ascii_ieq(tok[1], "back")) return handle_button(BTN_ID_BACK, "back");
        if (ascii_ieq(tok[1], "action")) return handle_button(BTN_ID_ACTION, "action");
        if (ascii_ieq(tok[1], "enc_sw")) return handle_button(BTN_ID_ENC_SW, "enc_sw");
        emit_err("btn", "unknown_button");
        return CTRL_ERR;
    }
    if (ascii_ieq(verb, "enc") || ascii_ieq(verb, "encoder")) {
        if (nt < 2) { emit_err("enc", "missing_delta"); return CTRL_ERR; }
        int delta = (int)strtol(tok[1], NULL, 10);
        return handle_encoder(delta);
    }
    if (ascii_ieq(verb, "pressure")) {
        if (nt < 2) { emit_err("pressure", "missing_pa"); return CTRL_ERR; }
        int32_t pa = (int32_t)strtol(tok[1], NULL, 10);
        int32_t tcc = (nt >= 3) ? (int32_t)strtol(tok[2], NULL, 10) : s_last_temp_centi_c;
        s_last_temp_centi_c = tcc;
        bus_emu_set_bmp280(pa, tcc);
        pressure_data_t out; memset(&out, 0, sizeof(out));
        bool ok = sensor_read_pressure(&out);
        refresh_display();
        char extra[96];
        snprintf(extra, sizeof(extra), "\"pressure_pa\":%ld,\"temp_cc\":%ld,\"alt_dm\":%ld",
                 (long)out.pressure_pa, (long)out.temp_centi_c, (long)out.altitude_dm);
        emit_ack("pressure", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "accel")) {
        if (nt < 4) { emit_err("accel", "need_x_y_z"); return CTRL_ERR; }
        int16_t x = (int16_t)strtol(tok[1], NULL, 10);
        int16_t y = (int16_t)strtol(tok[2], NULL, 10);
        int16_t z = (int16_t)strtol(tok[3], NULL, 10);
        bus_emu_set_accel(x, y, z);
        accel_data_t out; memset(&out, 0, sizeof(out));
        bool ok = sensor_read_accel(&out);
        refresh_display();
        char extra[96];
        snprintf(extra, sizeof(extra), "\"ax\":%d,\"ay\":%d,\"az\":%d",
                 (int)out.ax_mg, (int)out.ay_mg, (int)out.az_mg);
        emit_ack("accel", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "mag")) {
        if (nt < 4) { emit_err("mag", "need_x_y_z"); return CTRL_ERR; }
        int16_t x = (int16_t)strtol(tok[1], NULL, 10);
        int16_t y = (int16_t)strtol(tok[2], NULL, 10);
        int16_t z = (int16_t)strtol(tok[3], NULL, 10);
        bus_emu_set_mag(x, y, z);
        mag_data_t out; memset(&out, 0, sizeof(out));
        bool ok = sensor_read_mag(&out);
        refresh_display();
        char extra[112];
        snprintf(extra, sizeof(extra), "\"mx\":%d,\"my\":%d,\"mz\":%d,\"hdg\":%u",
                 (int)out.mx_mgauss, (int)out.my_mgauss, (int)out.mz_mgauss,
                 (unsigned)out.heading_deg);
        emit_ack("mag", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "gyro")) {
        if (nt < 4) { emit_err("gyro", "need_x_y_z"); return CTRL_ERR; }
        int16_t x = (int16_t)strtol(tok[1], NULL, 10);
        int16_t y = (int16_t)strtol(tok[2], NULL, 10);
        int16_t z = (int16_t)strtol(tok[3], NULL, 10);
        bus_emu_set_gyro(x, y, z);
        gyro_data_t out; memset(&out, 0, sizeof(out));
        bool ok = sensor_read_gyro(&out);
        refresh_display();
        char extra[96];
        snprintf(extra, sizeof(extra), "\"gx\":%d,\"gy\":%d,\"gz\":%d",
                 (int)out.gx_dps, (int)out.gy_dps, (int)out.gz_dps);
        emit_ack("gyro", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "rtc")) {
        if (nt < 3) { emit_err("rtc", "need_date_time"); return CTRL_ERR; }
        unsigned yr = 0, mo = 0, dy = 0, hr = 0, mn = 0, sc = 0;
        if (sscanf(tok[1], "%u-%u-%u", &yr, &mo, &dy) != 3 ||
            sscanf(tok[2], "%u:%u:%u", &hr, &mn, &sc) != 3) {
            emit_err("rtc", "bad_date_time");
            return CTRL_ERR;
        }
        bool vbat_ok = (nt >= 4) ? (strtol(tok[3], NULL, 10) != 0) : true;
        bus_emu_set_rtc((uint16_t)yr, (uint8_t)mo, (uint8_t)dy,
                        (uint8_t)hr, (uint8_t)mn, (uint8_t)sc, vbat_ok);
        rtc_data_t out; memset(&out, 0, sizeof(out));
        bool ok = sensor_read_rtc(&out);
        refresh_display();
        char extra[128];
        snprintf(extra, sizeof(extra),
                 "\"time\":\"%04u-%02u-%02uT%02u:%02u:%02u\",\"vbat_ok\":%s",
                 (unsigned)out.year, (unsigned)out.month, (unsigned)out.day,
                 (unsigned)out.hour, (unsigned)out.min, (unsigned)out.sec,
                 out.vbat_ok ? "true" : "false");
        emit_ack("rtc", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "humidity") || ascii_ieq(verb, "sht40")) {
        if (nt < 2) { emit_err("humidity", "missing_rh_cc"); return CTRL_ERR; }
        uint16_t rh = (uint16_t)strtoul(tok[1], NULL, 10);
        int32_t tcc = (nt >= 3) ? (int32_t)strtol(tok[2], NULL, 10) : s_last_sht_temp_cc;
        s_last_sht_temp_cc = tcc;
        bus_emu_set_sht40(tcc, rh);
        humidity_data_t out; memset(&out, 0, sizeof(out));
        bool ok = sensor_read_humidity(&out);
        refresh_display();
        char extra[96];
        snprintf(extra, sizeof(extra), "\"rh_cc\":%u,\"temp_cc\":%ld",
                 (unsigned)out.rh_centi_pct, (long)out.temp_centi_c);
        emit_ack("humidity", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "vibrate") || ascii_ieq(verb, "haptic")) {
        uint8_t eff = (nt >= 2) ? (uint8_t)strtoul(tok[1], NULL, 10) : 1u;
        if (eff == 0) eff = 1;
        bool ok = haptic_vibrate(eff);
        haptic_data_t hp; memset(&hp, 0, sizeof(hp));
        (void)haptic_get_status(&hp);
        refresh_display();
        char extra[96];
        snprintf(extra, sizeof(extra), "\"effect\":%u,\"triggers\":%lu",
                 (unsigned)hp.last_effect, (unsigned long)hp.trigger_count);
        emit_ack("vibrate", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "battery")) {
        if (nt < 2) { emit_err("battery", "missing_mv"); return CTRL_ERR; }
        uint16_t mv = (uint16_t)strtoul(tok[1], NULL, 10);
        bool has_ma = (nt >= 3);
        int16_t ma = has_ma ? (int16_t)strtol(tok[2], NULL, 10) : 0;
        bool charging = (nt >= 4) ? (strtol(tok[3], NULL, 10) != 0) : (has_ma && ma < 0);
        power_mgr_set_sim_battery(mv, charging);
        power_mgr_set_external_current(has_ma, ma);
        power_telemetry_t tel;
        power_mgr_sample(&tel);
        bus_emu_set_ina219(tel.voltage_mv, tel.current_ma);
        uint16_t ina_mv = 0; int16_t ina_ma = 0;
        (void)ina219_init();
        bool ok = (ina219_read(&ina_mv, &ina_ma, NULL) == BUS_OK);
        refresh_display();
        char extra[128];
        snprintf(extra, sizeof(extra),
                 "\"vbat_mv\":%u,\"ma\":%d,\"ina_mv\":%u,\"ina_ma\":%d,\"soc_pct\":%u,\"charging\":%s",
                 (unsigned)tel.voltage_mv, (int)tel.current_ma,
                 (unsigned)ina_mv, (int)ina_ma, (unsigned)tel.soc_pct,
                 tel.charging ? "true" : "false");
        emit_ack("battery", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "gps")) {
        if (nt < 2) { emit_err("gps", "missing_arg"); return CTRL_ERR; }
        char nmea[160];
        if (tok[1][0] == '$') {
            snprintf(nmea, sizeof(nmea), "%s\r\n", tok[1]);
        } else if (ascii_ieq(tok[1], "nofix")) {
            format_nmea_gga(0.0, 0.0, 0.0, 0, 0, nmea, sizeof(nmea));
        } else if (ascii_ieq(tok[1], "fix")) {
            if (nt < 6) { emit_err("gps", "need_lat_lon_alt_sats"); return CTRL_ERR; }
            double lat = strtod(tok[2], NULL);
            double lon = strtod(tok[3], NULL);
            double alt = strtod(tok[4], NULL);
            int sats = (int)strtol(tok[5], NULL, 10);
            format_nmea_gga(lat, lon, alt, sats, sats > 0 ? 1 : 0, nmea, sizeof(nmea));
        } else {
            emit_err("gps", "bad_gps_arg");
            return CTRL_ERR;
        }
        bus_emu_gps_clear();
        bus_emu_gps_feed(nmea);
        gps_data_t g; memset(&g, 0, sizeof(g));
        bool ok = sensor_read_gps(&g);
        refresh_display();
        char extra[128];
        snprintf(extra, sizeof(extra),
                 "\"fix_valid\":%s,\"sats\":%u,\"lat_e6\":%ld,\"lon_e6\":%ld,\"alt_dm\":%ld",
                 g.fix_valid ? "true" : "false", (unsigned)g.satellites,
                 (long)g.lat_e6, (long)g.lon_e6, (long)g.altitude_dm);
        emit_ack("gps", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "nfc")) {
        if (nt < 2) { emit_err("nfc", "missing_uid"); return CTRL_ERR; }
        if (ascii_ieq(tok[1], "none") || ascii_ieq(tok[1], "clear")) {
            bus_emu_set_nfc(false, NULL, 0);
        } else {
            uint8_t uid[7];
            int n = parse_hex_uid(tok[1], uid, sizeof(uid));
            if (n <= 0) { emit_err("nfc", "bad_uid_hex"); return CTRL_ERR; }
            bus_emu_set_nfc(true, uid, (uint8_t)n);
        }
        nfc_data_t nf; memset(&nf, 0, sizeof(nf));
        bool ok = sensor_read_nfc(&nf);
        refresh_display();
        char uid_hex[16] = "";
        if (nf.tag_present) {
            size_t pos = 0;
            for (uint8_t i = 0; i < nf.uid_len && i < 7; ++i) {
                pos += (size_t)snprintf(uid_hex + pos, sizeof(uid_hex) - pos, "%02X", nf.uid[i]);
            }
        }
        char extra[96];
        snprintf(extra, sizeof(extra), "\"tag_present\":%s,\"uid\":\"%s\"",
                 nf.tag_present ? "true" : "false", uid_hex);
        emit_ack("nfc", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "periph")) {
        if (nt < 3) { emit_err("periph", "need_name_state"); return CTRL_ERR; }
        periph_id_t pid;
        if (!periph_find_by_name(tok[1], &pid)) {
            emit_err("periph", "unknown_periph");
            return CTRL_ERR;
        }
        bool en = ascii_ieq(tok[2], "on") || ascii_ieq(tok[2], "1") || ascii_ieq(tok[2], "true");
        bool ok = periph_set_enabled(pid, en);
        refresh_display();
        char extra[96];
        snprintf(extra, sizeof(extra), "\"periph\":\"%s\",\"enabled\":%s",
                 tok[1], periph_is_enabled(pid) ? "true" : "false");
        emit_ack("periph", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "power")) {
        if (nt < 2) { emit_err("power", "missing_mode"); return CTRL_ERR; }
        power_mode_t m = PWR_MODE_ACTIVE;
        if (ascii_ieq(tok[1], "active")) m = PWR_MODE_ACTIVE;
        else if (ascii_ieq(tok[1], "low") || ascii_ieq(tok[1], "low_power")) m = PWR_MODE_LOW_POWER;
        else if (ascii_ieq(tok[1], "sleep") || ascii_ieq(tok[1], "deep_sleep")) m = PWR_MODE_DEEP_SLEEP;
        else { emit_err("power", "unknown_mode"); return CTRL_ERR; }
        bool ok = power_mgr_set_mode(m);
        refresh_display();
        char extra[64];
        snprintf(extra, sizeof(extra), "\"mode\":\"%s\"", power_mode_name(power_mgr_get_mode()));
        emit_ack("power", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "appdl")) {
        if (nt < 5) { emit_err("appdl", "need_transport_id_version_payload"); return CTRL_ERR; }
        app_transport_t tr;
        if (ascii_ieq(tok[1], "wifi")) tr = APP_TRANSPORT_WIFI;
        else if (ascii_ieq(tok[1], "ble")) tr = APP_TRANSPORT_BLE;
        else { emit_err("appdl", "bad_transport"); return CTRL_ERR; }
        const uint8_t *payload = (const uint8_t *)tok[4];
        size_t payload_len = strlen(tok[4]);
        app_manifest_t m;
        memset(&m, 0, sizeof(m));
        snprintf(m.app_id, sizeof(m.app_id), "%s", tok[2]);
        snprintf(m.version, sizeof(m.version), "%s", tok[3]);
        m.size = (uint32_t)payload_len;
        m.transport = tr;
        if (nt >= 6) {
            snprintf(m.sha256_hex, sizeof(m.sha256_hex), "%s", tok[5]);
        } else {
            sha256_hex(payload, payload_len, m.sha256_hex);
        }
        bool ok = app_dl_install(&m, payload, payload_len);
        refresh_display();
        char extra[220];
        if (ok) {
            snprintf(extra, sizeof(extra),
                     "\"app_id\":\"%s\",\"version\":\"%s\",\"transport\":\"%s\",\"apps\":%d,\"verified\":true,\"sha256\":\"%s\"",
                     m.app_id, m.version, (tr == APP_TRANSPORT_WIFI) ? "wifi" : "ble",
                     app_dl_count(), m.sha256_hex);
        } else {
            snprintf(extra, sizeof(extra), "\"error\":\"%s\",\"apps\":%d",
                     app_dl_last_error(), app_dl_count());
        }
        emit_ack("appdl", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }
    if (ascii_ieq(verb, "applaunch")) {
        if (nt < 2) { emit_err("applaunch", "need_index"); return CTRL_ERR; }
        int idx = atoi(tok[1]);
        bool ok = app_dl_launch(idx);
        refresh_display();
        char extra[180];
        if (ok) {
            const installed_app_t *a = app_dl_get(idx);
            snprintf(extra, sizeof(extra),
                     "\"index\":%d,\"app_id\":\"%s\",\"running\":%d,\"verified\":true",
                     idx, a ? a->app_id : "", app_dl_running());
        } else {
            snprintf(extra, sizeof(extra), "\"error\":\"%s\",\"index\":%d",
                     app_dl_last_error(), idx);
        }
        emit_ack("applaunch", ok, extra);
        return ok ? CTRL_OK : CTRL_ERR;
    }

    if (ascii_ieq(verb, "ota")) {
        if (nt < 2) { emit_err("ota", "missing_subcmd"); return CTRL_ERR; }
        const char *sub = tok[1];
        if (ascii_ieq(sub, "status")) {
            const ota_status_t *st = ota_mgr_status();
            char extra[360];
            snprintf(extra, sizeof(extra),
                     "\"subcmd\":\"status\",\"running_version\":\"%s\",\"active_slot\":%u,"
                     "\"staged_version\":\"%s\",\"staged_slot\":%u,\"state\":\"%s\","
                     "\"rollbacks\":%lu,\"updates\":%lu,\"staged_bytes\":%lu,"
                     "\"received_bytes\":%lu,\"expected_bytes\":%lu,"
                     "\"real_flash\":%s,\"flash_boot_pending\":%s",
                     st->running_version, (unsigned)st->active_slot,
                     st->staged_version, (unsigned)st->staged_slot,
                     ota_state_name(st->state),
                     (unsigned long)st->rollback_count, (unsigned long)st->update_count,
                     (unsigned long)st->staged_bytes,
                     (unsigned long)st->received_bytes, (unsigned long)st->expected_bytes,
                     st->real_flash ? "true" : "false",
                     st->flash_boot_pending ? "true" : "false");
            emit_ack("ota", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "begin")) {
            bool has_radio = false;
            periph_id_t radio = PERIPH_WIFI;
            int arg_idx = 2;
            if (nt >= 5 && (ascii_ieq(tok[2], "wifi") || ascii_ieq(tok[2], "ble"))) {
                has_radio = true;
                radio = ascii_ieq(tok[2], "wifi") ? PERIPH_WIFI : PERIPH_BLE;
                arg_idx = 3;
            }
            if (nt < arg_idx + 2) {
                emit_err("ota", "need_version_size");
                return CTRL_ERR;
            }
            const char *ver = tok[arg_idx];
            uint32_t total_bytes = (uint32_t)strtoul(tok[arg_idx + 1], NULL, 10);
            const char *sha = (nt >= arg_idx + 3) ? tok[arg_idx + 2] : NULL;
            bool ok = ota_stream_begin(radio, has_radio, ver, total_bytes, sha);
            refresh_display();
            const ota_status_t *st = ota_mgr_status();
            char extra[300];
            if (ok) {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"begin\",\"running_version\":\"%s\",\"staged_version\":\"%s\","
                         "\"active_slot\":%u,\"staged_slot\":%u,\"state\":\"%s\","
                         "\"expected_bytes\":%lu,\"real_flash\":%s",
                         st->running_version, st->staged_version,
                         (unsigned)st->active_slot, (unsigned)st->staged_slot,
                         ota_state_name(st->state),
                         (unsigned long)st->expected_bytes,
                         st->real_flash ? "true" : "false");
            } else {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"begin\",\"error\":\"%s\",\"running_version\":\"%s\",\"state\":\"%s\"",
                         ota_mgr_last_error(), st->running_version, ota_state_name(st->state));
            }
            emit_ack("ota", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "write")) {
            if (nt < 3) { emit_err("ota", "need_b64_chunk"); return CTRL_ERR; }
            int decoded = base64_decode(tok[2], s_io_buf, sizeof(s_io_buf));
            if (decoded <= 0) {
                emit_err("ota", "bad_base64");
                return CTRL_ERR;
            }
            bool ok = ota_stream_write(s_io_buf, (size_t)decoded);
            const ota_status_t *st = ota_mgr_status();
            char extra[200];
            if (ok) {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"write\",\"chunk\":%d,\"received\":%lu,\"expected\":%lu,\"state\":\"%s\"",
                         decoded, (unsigned long)st->received_bytes,
                         (unsigned long)st->expected_bytes, ota_state_name(st->state));
            } else {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"write\",\"error\":\"%s\",\"received\":%lu,\"state\":\"%s\"",
                         ota_mgr_last_error(), (unsigned long)st->received_bytes, ota_state_name(st->state));
            }
            emit_ack("ota", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "end")) {
            const char *sha = (nt >= 3) ? tok[2] : NULL;
            bool ok = ota_stream_end(sha);
            refresh_display();
            const ota_status_t *st = ota_mgr_status();
            char extra[340];
            if (ok) {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"end\",\"running_version\":\"%s\",\"staged_version\":\"%s\","
                         "\"active_slot\":%u,\"staged_slot\":%u,\"state\":\"%s\","
                         "\"bytes\":%lu,\"verified\":true,\"real_flash\":%s,\"flash_boot_pending\":%s,"
                         "\"sha256\":\"%s\"",
                         st->running_version, st->staged_version,
                         (unsigned)st->active_slot, (unsigned)st->staged_slot,
                         ota_state_name(st->state),
                         (unsigned long)st->staged_bytes,
                         st->real_flash ? "true" : "false",
                         st->flash_boot_pending ? "true" : "false",
                         st->staged_sha256);
            } else {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"end\",\"error\":\"%s\",\"running_version\":\"%s\",\"state\":\"%s\"",
                         ota_mgr_last_error(), st->running_version, ota_state_name(st->state));
            }
            emit_ack("ota", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "stage")) {
            bool has_radio = false;
            periph_id_t radio = PERIPH_WIFI;
            int arg_idx = 2;
            if (nt >= 5 && (ascii_ieq(tok[2], "wifi") || ascii_ieq(tok[2], "ble"))) {
                has_radio = true;
                radio = ascii_ieq(tok[2], "wifi") ? PERIPH_WIFI : PERIPH_BLE;
                arg_idx = 3;
            }
            if (nt < arg_idx + 2) {
                emit_err("ota", "need_version_payload");
                return CTRL_ERR;
            }
            const char *ver = tok[arg_idx];
            const uint8_t *payload = (const uint8_t *)tok[arg_idx + 1];
            size_t payload_len = strlen(tok[arg_idx + 1]);
            char sha_buf[65];
            const char *sha = NULL;
            if (nt >= arg_idx + 3) {
                sha = tok[arg_idx + 2];
            } else {
                sha256_hex(payload, payload_len, sha_buf);
                sha = sha_buf;
            }
            bool ok = has_radio
                ? ota_stage_update_for_radio(radio, ver, payload, payload_len, sha)
                : ota_stage_update(ver, payload, payload_len, sha);
            refresh_display();
            const ota_status_t *st = ota_mgr_status();
            char extra[320];
            if (ok) {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"stage\",\"running_version\":\"%s\",\"staged_version\":\"%s\","
                         "\"active_slot\":%u,\"staged_slot\":%u,\"state\":\"%s\","
                         "\"bytes\":%lu,\"verified\":true,\"sha256\":\"%s\"",
                         st->running_version, st->staged_version,
                         (unsigned)st->active_slot, (unsigned)st->staged_slot,
                         ota_state_name(st->state),
                         (unsigned long)st->staged_bytes, st->staged_sha256);
            } else {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"stage\",\"error\":\"%s\",\"running_version\":\"%s\",\"state\":\"%s\"",
                         ota_mgr_last_error(), st->running_version, ota_state_name(st->state));
            }
            emit_ack("ota", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "reboot") || ascii_ieq(sub, "apply")) {
            bool ok = ota_simulate_reboot_to_staged();
            bool rebooting = ota_take_reboot_pending();
            if (!rebooting) {
                refresh_display();
            }
            const ota_status_t *st = ota_mgr_status();
            char extra[280];
            if (ok) {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"reboot\",\"running_version\":\"%s\",\"active_slot\":%u,"
                         "\"staged_version\":\"%s\",\"staged_slot\":%u,\"state\":\"%s\","
                         "\"rebooting\":%s,\"real_flash\":%s",
                         st->running_version, (unsigned)st->active_slot,
                         st->staged_version, (unsigned)st->staged_slot,
                         ota_state_name(st->state),
                         rebooting ? "true" : "false",
                         st->real_flash ? "true" : "false");
            } else {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"reboot\",\"error\":\"%s\",\"state\":\"%s\"",
                         ota_mgr_last_error(), ota_state_name(st->state));
            }
            emit_ack("ota", ok, extra);
            if (ok && rebooting) {
                ota_trigger_hardware_reboot();
            }
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "confirm")) {
            bool ok = ota_confirm_boot(true);
            refresh_display();
            const ota_status_t *st = ota_mgr_status();
            char extra[260];
            if (ok) {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"confirm\",\"running_version\":\"%s\",\"active_slot\":%u,"
                         "\"state\":\"%s\",\"updates\":%lu,\"rollbacks\":%lu,\"real_flash\":%s",
                         st->running_version, (unsigned)st->active_slot,
                         ota_state_name(st->state),
                         (unsigned long)st->update_count, (unsigned long)st->rollback_count,
                         st->real_flash ? "true" : "false");
            } else {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"confirm\",\"error\":\"%s\",\"state\":\"%s\"",
                         ota_mgr_last_error(), ota_state_name(st->state));
            }
            emit_ack("ota", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "rollback")) {
            bool ok = ota_confirm_boot(false);
            bool rebooting = ota_take_reboot_pending();
            if (!rebooting) {
                refresh_display();
            }
            const ota_status_t *st = ota_mgr_status();
            char extra[280];
            if (ok) {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"rollback\",\"running_version\":\"%s\",\"active_slot\":%u,"
                         "\"state\":\"%s\",\"updates\":%lu,\"rollbacks\":%lu,"
                         "\"rebooting\":%s,\"real_flash\":%s",
                         st->running_version, (unsigned)st->active_slot,
                         ota_state_name(st->state),
                         (unsigned long)st->update_count, (unsigned long)st->rollback_count,
                         rebooting ? "true" : "false",
                         st->real_flash ? "true" : "false");
            } else {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"rollback\",\"error\":\"%s\",\"state\":\"%s\"",
                         ota_mgr_last_error(), ota_state_name(st->state));
            }
            emit_ack("ota", ok, extra);
            if (ok && rebooting) {
                ota_trigger_hardware_reboot();
            }
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "cancel") || ascii_ieq(sub, "abort")) {
            bool ok = ota_cancel_staged();
            refresh_display();
            const ota_status_t *st = ota_mgr_status();
            char extra[200];
            if (ok) {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"cancel\",\"running_version\":\"%s\",\"active_slot\":%u,\"state\":\"%s\"",
                         st->running_version, (unsigned)st->active_slot, ota_state_name(st->state));
            } else {
                snprintf(extra, sizeof(extra),
                         "\"subcmd\":\"cancel\",\"error\":\"%s\",\"state\":\"%s\"",
                         ota_mgr_last_error(), ota_state_name(st->state));
            }
            emit_ack("ota", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        emit_err("ota", "unknown_subcmd");
        return CTRL_ERR;
    }

    if (ascii_ieq(verb, "ws")) {
        if (nt < 2) { emit_err("ws", "missing_subcmd"); return CTRL_ERR; }
        const char *sub = tok[1];
        if (ascii_ieq(sub, "status")) {
            char *extra = s_extra_buf;
            format_ws_status_json(extra, sizeof(s_extra_buf), "status");
            emit_ack("ws", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "connect")) {
            const char *cid = (nt >= 3) ? tok[2] : "browser";
            const char *tr = (nt >= 4) ? tok[3] : "wifi";
            bool ok = web_screen_connect(cid, tr);
            char *extra = s_extra_buf;
            if (ok) {
                format_ws_status_json(extra, sizeof(s_extra_buf), "connect");
            } else {
                snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"connect\",\"error\":\"%s\"",
                         web_screen_last_error());
            }
            emit_ack("ws", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "disconnect")) {
            web_screen_disconnect();
            char *extra = s_extra_buf;
            format_ws_status_json(extra, sizeof(s_extra_buf), "disconnect");
            emit_ack("ws", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "view")) {
            if (nt < 3) { emit_err("ws", "missing_view"); return CTRL_ERR; }
            bool ok = web_screen_set_view(tok[2]);
            char *extra = s_extra_buf;
            if (ok) {
                format_ws_status_json(extra, sizeof(s_extra_buf), "view");
            } else {
                snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"view\",\"error\":\"%s\"",
                         web_screen_last_error());
            }
            emit_ack("ws", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "game")) {
            if (nt < 3) { emit_err("ws", "missing_game_action"); return CTRL_ERR; }
            const char *gact = tok[2];
            if (ascii_ieq(gact, "start")) {
                if (nt < 4) { emit_err("ws", "missing_game_id"); return CTRL_ERR; }
                bool ok = web_screen_game_start(tok[3]);
                char *extra = s_extra_buf;
                if (ok) {
                    format_ws_status_json(extra, sizeof(s_extra_buf), "game_start");
                } else {
                    snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"game_start\",\"error\":\"%s\"",
                             web_screen_last_error());
                }
                emit_ack("ws", ok, extra);
                return ok ? CTRL_OK : CTRL_ERR;
            }
            if (ascii_ieq(gact, "input")) {
                if (nt < 4) { emit_err("ws", "missing_input"); return CTRL_ERR; }
                int32_t delta = (nt >= 5) ? (int32_t)strtol(tok[4], NULL, 10) : 0;
                bool ok = web_screen_game_input(tok[3], delta);
                char *extra = s_extra_buf;
                if (ok) {
                    format_ws_status_json(extra, sizeof(s_extra_buf), "game_input");
                } else {
                    snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"game_input\",\"error\":\"%s\"",
                             web_screen_last_error());
                }
                emit_ack("ws", ok, extra);
                return ok ? CTRL_OK : CTRL_ERR;
            }
            if (ascii_ieq(gact, "stop")) {
                web_screen_game_stop();
                char *extra = s_extra_buf;
                format_ws_status_json(extra, sizeof(s_extra_buf), "game_stop");
                emit_ack("ws", true, extra);
                return CTRL_OK;
            }
            emit_err("ws", "unknown_game_action");
            return CTRL_ERR;
        }
        emit_err("ws", "unknown_subcmd");
        return CTRL_ERR;
    }

    if (ascii_ieq(verb, "prog")) {
        if (nt < 2) { emit_err("prog", "missing_subcmd"); return CTRL_ERR; }
        const char *sub = tok[1];
        if (ascii_ieq(sub, "list")) {
            char *extra = s_extra_buf;
            const web_screen_state_t *ws = web_screen_status();
            int epd_run = app_dl_running();
            size_t pos = (size_t)snprintf(extra, sizeof(s_extra_buf),
                "\"subcmd\":\"list\",\"count\":%d,\"epd_running_idx\":%d,\"ws_running_idx\":%d,\"programs\":[",
                app_dl_count(), epd_run, ws->running_app_idx);
            for (int i = 0; i < app_dl_count(); ++i) {
                const installed_app_t *a = app_dl_get(i);
                if (!a || !a->valid) continue;
                pos += (size_t)snprintf(extra + pos, sizeof(s_extra_buf) - pos,
                    "%s{\"index\":%d,\"app_id\":\"%s\",\"version\":\"%s\",\"kind\":\"%s\","
                    "\"size\":%lu,\"transport\":\"%s\",\"sha256\":\"%.16s\","
                    "\"epd_running\":%s,\"ws_running\":%s}",
                    (i > 0) ? "," : "",
                    i, a->app_id, a->version, app_kind_name(a->kind),
                    (unsigned long)a->size,
                    (a->transport == APP_TRANSPORT_WIFI) ? "wifi" : "ble",
                    a->sha256_hex,
                    (i == epd_run) ? "true" : "false",
                    (i == ws->running_app_idx) ? "true" : "false");
                if (pos + 160 >= sizeof(s_extra_buf)) break;
            }
            snprintf(extra + pos, sizeof(s_extra_buf) - pos, "]");
            emit_ack("prog", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "save")) {
            if (nt < 6) { emit_err("prog", "need_id_version_kind_b64"); return CTRL_ERR; }
            app_kind_t kind = APP_KIND_APP;
            if (!app_kind_parse(tok[4], &kind)) {
                emit_err("prog", "bad_kind");
                return CTRL_ERR;
            }
            app_transport_t tr = APP_TRANSPORT_WIFI;
            if (nt >= 7 && ascii_ieq(tok[6], "ble")) tr = APP_TRANSPORT_BLE;
            uint8_t *payload = s_io_buf;
            int decoded = base64_decode(tok[5], payload, sizeof(s_io_buf));
            if (decoded <= 0) {
                emit_err("prog", "bad_base64");
                return CTRL_ERR;
            }
            app_manifest_t m;
            memset(&m, 0, sizeof(m));
            snprintf(m.app_id, sizeof(m.app_id), "%s", tok[2]);
            snprintf(m.version, sizeof(m.version), "%s", tok[3]);
            m.size = (uint32_t)decoded;
            m.transport = tr;
            m.kind = kind;
            sha256_hex(payload, (size_t)decoded, m.sha256_hex);
            int idx = -1;
            bool ok = app_dl_upsert(&m, payload, (size_t)decoded, &idx);
            char *extra = s_extra_buf;
            if (ok) {
                snprintf(extra, sizeof(s_extra_buf),
                         "\"subcmd\":\"save\",\"index\":%d,\"app_id\":\"%s\","
                         "\"version\":\"%s\",\"kind\":\"%s\",\"size\":%d,"
                         "\"apps\":%d,\"sha256\":\"%s\"",
                         idx, m.app_id, m.version, app_kind_name(kind),
                         decoded, app_dl_count(), m.sha256_hex);
            } else {
                snprintf(extra, sizeof(s_extra_buf),
                         "\"subcmd\":\"save\",\"error\":\"%s\",\"apps\":%d",
                         app_dl_last_error(), app_dl_count());
            }
            emit_ack("prog", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "read")) {
            if (nt < 3) { emit_err("prog", "need_id_or_index"); return CTRL_ERR; }
            int idx = resolve_prog_idx(tok[2]);
            if (idx < 0) { emit_err("prog", "not_found"); return CTRL_ERR; }
            uint8_t *payload = s_io_buf;
            size_t plen = 0;
            bool ok = app_dl_read_payload(idx, payload, sizeof(s_io_buf), &plen);
            char *b64 = s_b64_buf;
            char *extra = s_extra_buf;
            if (ok) {
                const installed_app_t *a = app_dl_get(idx);
                base64_encode(payload, plen, b64, sizeof(s_b64_buf));
                snprintf(extra, sizeof(s_extra_buf),
                         "\"subcmd\":\"read\",\"index\":%d,\"app_id\":\"%s\","
                         "\"version\":\"%s\",\"kind\":\"%s\",\"size\":%lu,"
                         "\"payload_b64\":\"%s\"",
                         idx, a->app_id, a->version, app_kind_name(a->kind),
                         (unsigned long)plen, b64);
            } else {
                snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"read\",\"error\":\"%s\"",
                         app_dl_last_error());
            }
            emit_ack("prog", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "run")) {
            if (nt < 3) { emit_err("prog", "need_id_or_index"); return CTRL_ERR; }
            int idx = resolve_prog_idx(tok[2]);
            if (idx < 0) { emit_err("prog", "not_found"); return CTRL_ERR; }
            bool ok = web_screen_run_program(idx);
            char *extra = s_extra_buf;
            if (ok) {
                format_ws_status_json(extra, sizeof(s_extra_buf), "run");
            } else {
                snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"run\",\"error\":\"%s\"",
                         web_screen_last_error());
            }
            emit_ack("prog", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "stop")) {
            web_screen_stop_program();
            char *extra = s_extra_buf;
            format_ws_status_json(extra, sizeof(s_extra_buf), "stop");
            emit_ack("prog", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "delete") || ascii_ieq(sub, "rm")) {
            if (nt < 3) { emit_err("prog", "need_id_or_index"); return CTRL_ERR; }
            int idx = resolve_prog_idx(tok[2]);
            if (idx < 0) { emit_err("prog", "not_found"); return CTRL_ERR; }
            char del_id[24] = "";
            const installed_app_t *a = app_dl_get(idx);
            if (a) snprintf(del_id, sizeof(del_id), "%s", a->app_id);
            bool ok = app_dl_remove(idx);
            if (ok) {
                web_screen_on_program_removed(idx);
            }
            char *extra = s_extra_buf;
            if (ok) {
                snprintf(extra, sizeof(s_extra_buf),
                         "\"subcmd\":\"delete\",\"app_id\":\"%s\",\"apps\":%d",
                         del_id, app_dl_count());
            } else {
                snprintf(extra, sizeof(s_extra_buf),
                         "\"subcmd\":\"delete\",\"error\":\"%s\",\"apps\":%d",
                         app_dl_last_error(), app_dl_count());
            }
            emit_ack("prog", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "epd_launch")) {
            if (nt < 3) { emit_err("prog", "need_id_or_index"); return CTRL_ERR; }
            int idx = resolve_prog_idx(tok[2]);
            if (idx < 0) { emit_err("prog", "not_found"); return CTRL_ERR; }
            bool ok = app_dl_launch(idx);
            refresh_display();
            char *extra = s_extra_buf;
            if (ok) {
                const installed_app_t *a = app_dl_get(idx);
                snprintf(extra, sizeof(s_extra_buf),
                         "\"subcmd\":\"epd_launch\",\"index\":%d,\"app_id\":\"%s\",\"epd_running_idx\":%d",
                         idx, a ? a->app_id : "", app_dl_running());
            } else {
                snprintf(extra, sizeof(s_extra_buf),
                         "\"subcmd\":\"epd_launch\",\"error\":\"%s\"",
                         app_dl_last_error());
            }
            emit_ack("prog", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "epd_stop")) {
            app_dl_stop();
            refresh_display();
            emit_ack("prog", true, "\"subcmd\":\"epd_stop\",\"epd_running_idx\":-1");
            return CTRL_OK;
        }
        emit_err("prog", "unknown_subcmd");
        return CTRL_ERR;
    }

    if (ascii_ieq(verb, "native")) {
        if (nt < 2) { emit_err("native", "missing_subcmd"); return CTRL_ERR; }
        const char *sub = tok[1];
        if (ascii_ieq(sub, "begin")) {
            if (nt < 4) { emit_err("native", "need_id_size"); return CTRL_ERR; }
            long sz = strtol(tok[3], NULL, 10);
            if (sz <= 0 || sz > (long)NATIVE_MAX_IMAGE) { emit_err("native", "bad_size"); return CTRL_ERR; }
            snprintf(s_native_up_id, sizeof(s_native_up_id), "%s", tok[2]);
            s_native_up_expect = (size_t)sz;
            s_native_up_len = 0;
            s_native_up_active = true;
            char extra[120];
            snprintf(extra, sizeof(extra), "\"subcmd\":\"begin\",\"id\":\"%s\",\"size\":%ld", s_native_up_id, sz);
            emit_ack("native", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "chunk")) {
            if (nt < 3) { emit_err("native", "need_b64_chunk"); return CTRL_ERR; }
            if (!s_native_up_active) { emit_err("native", "no_upload"); return CTRL_ERR; }
            int decoded = base64_decode(tok[2], s_io_buf, sizeof(s_io_buf));
            if (decoded <= 0) { emit_err("native", "bad_base64"); return CTRL_ERR; }
            if (s_native_up_len + (size_t)decoded > sizeof(s_native_up_buf)) {
                s_native_up_active = false;
                emit_err("native", "too_large");
                return CTRL_ERR;
            }
            memcpy(s_native_up_buf + s_native_up_len, s_io_buf, (size_t)decoded);
            s_native_up_len += (size_t)decoded;
            char extra[96];
            snprintf(extra, sizeof(extra), "\"subcmd\":\"chunk\",\"received\":%lu", (unsigned long)s_native_up_len);
            emit_ack("native", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "commit")) {
            if (!s_native_up_active) { emit_err("native", "no_upload"); return CTRL_ERR; }
            s_native_up_active = false;
            char *extra = s_extra_buf;
            if (s_native_up_len != s_native_up_expect) {
                snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"commit\",\"error\":\"size_mismatch\",\"received\":%lu,\"expected\":%lu",
                         (unsigned long)s_native_up_len, (unsigned long)s_native_up_expect);
                emit_ack("native", false, extra);
                return CTRL_ERR;
            }
            bool ok = native_store(s_native_up_id, s_native_up_buf, s_native_up_len);
            int idx = native_find(s_native_up_id);
            const native_slot_t *slot = ok ? native_slot(idx) : NULL;
            if (ok && slot) {
                snprintf(extra, sizeof(s_extra_buf),
                         "\"subcmd\":\"commit\",\"id\":\"%s\",\"slot\":%d,\"flash_addr\":%lu,\"size\":%lu,\"crc32\":\"%08lx\",\"native_count\":%d",
                         slot->id, idx, (unsigned long)slot->flash_addr, (unsigned long)slot->size,
                         (unsigned long)slot->crc32, native_count());
            } else {
                snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"commit\",\"error\":\"%s\"", native_last_error());
            }
            emit_ack("native", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "list")) {
            char *extra = s_extra_buf;
            size_t pos = (size_t)snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"list\",\"native_count\":%d,\"programs\":[", native_count());
            bool first = true;
            for (int i = 0; i < NATIVE_MAX_PROGRAMS; ++i) {
                const native_slot_t *sl = native_slot(i);
                if (!sl || !sl->valid) continue;
                pos += (size_t)snprintf(extra + pos, sizeof(s_extra_buf) - pos,
                    "%s{\"slot\":%d,\"id\":\"%s\",\"flash_addr\":%lu,\"size\":%lu,\"crc32\":\"%08lx\"}",
                    first ? "" : ",", i, sl->id, (unsigned long)sl->flash_addr, (unsigned long)sl->size, (unsigned long)sl->crc32);
                first = false;
            }
            snprintf(extra + pos, sizeof(s_extra_buf) - pos, "]");
            emit_ack("native", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "start") || ascii_ieq(sub, "run")) {
            if (nt < 3) { emit_err("native", "need_id"); return CTRL_ERR; }
            uint32_t timeout_ms = (nt >= 4) ? (uint32_t)strtoul(tok[3], NULL, 10) : 0u;
            bool ok = native_start(tok[2], timeout_ms);
            char *extra = s_extra_buf;
            if (ok) {
                format_native_status_json(extra, sizeof(s_extra_buf), "start");
            } else {
                snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"start\",\"error\":\"%s\"", native_last_error());
            }
            emit_ack("native", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "pipe")) {
            if (nt < 4) { emit_err("native", "need_two_ids"); return CTRL_ERR; }
            uint32_t timeout_ms = (nt >= 5) ? (uint32_t)strtoul(tok[4], NULL, 10) : 0u;
            bool ok = native_pipe(tok[2], tok[3], timeout_ms);
            char *extra = s_extra_buf;
            if (ok) {
                format_native_status_json(extra, sizeof(s_extra_buf), "pipe");
            } else {
                snprintf(extra, sizeof(s_extra_buf), "\"subcmd\":\"pipe\",\"error\":\"%s\"", native_last_error());
            }
            emit_ack("native", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "stop")) {
            bool ok = native_stop();
            char *extra = s_extra_buf;
            format_native_status_json(extra, sizeof(s_extra_buf), "stop");
            if (!ok) {
                size_t used = strlen(extra);
                snprintf(extra + used, sizeof(s_extra_buf) - used, ",\"error\":\"%s\"", native_last_error());
            }
            emit_ack("native", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "status") || ascii_ieq(sub, "debug")) {
            char *extra = s_extra_buf;
            format_native_status_json(extra, sizeof(s_extra_buf), sub);
            emit_ack("native", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "release")) {
            epd_ui_native_release();
            refresh_display();
            emit_ack("native", true, "\"subcmd\":\"release\"");
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "delete") || ascii_ieq(sub, "rm")) {
            if (nt < 3) { emit_err("native", "need_id"); return CTRL_ERR; }
            bool ok = native_delete(tok[2]);
            char extra[120];
            snprintf(extra, sizeof(extra), "\"subcmd\":\"delete\",\"deleted\":%s,\"native_count\":%d", ok ? "true" : "false", native_count());
            emit_ack("native", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        emit_err("native", "unknown_subcmd");
        return CTRL_ERR;
    }

    if (ascii_ieq(verb, "fs")) {
        if (nt < 2) { emit_err("fs", "missing_subcmd"); return CTRL_ERR; }
        const char *sub = tok[1];
        if (ascii_ieq(sub, "list")) {
            char *extra = s_extra_buf;
            size_t pos = (size_t)snprintf(extra, sizeof(s_extra_buf),
                "\"subcmd\":\"list\",\"count\":%d,\"open_fds\":%d,\"files\":[",
                ext_fs_file_count(), ext_fs_open_fd_count());
            hos_fs_entry_t ent;
            for (uint32_t i = 0; ext_fs_list(i, &ent) == 1; ++i) {
                char esc[128];
                json_escape_str(ent.name, esc, sizeof(esc));
                pos += (size_t)snprintf(extra + pos, sizeof(s_extra_buf) - pos,
                    "%s{\"name\":\"%s\",\"size\":%lu,\"crc32\":\"%08lx\"}",
                    i == 0 ? "" : ",", esc, (unsigned long)ent.size, (unsigned long)ent.crc32);
            }
            snprintf(extra + pos, sizeof(s_extra_buf) - pos, "]");
            emit_ack("fs", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "read")) {
            if (nt < 3) { emit_err("fs", "need_path"); return CTRL_ERR; }
            int fd = ext_fs_open(tok[2], HOS_O_RDONLY);
            if (fd < 0) { emit_err("fs", ext_fs_last_error()); return CTRL_ERR; }
            int got = ext_fs_read(fd, s_io_buf, sizeof(s_io_buf) - 1);
            ext_fs_close(fd);
            if (got < 0) { emit_err("fs", ext_fs_last_error()); return CTRL_ERR; }
            s_io_buf[got] = 0;
            base64_encode(s_io_buf, (size_t)got, s_b64_buf, sizeof(s_b64_buf));
            char esc[256];
            size_t plen = (size_t)got < 180 ? (size_t)got : 180;
            char preview[184];
            memcpy(preview, s_io_buf, plen);
            preview[plen] = '\0';
            json_escape_str(preview, esc, sizeof(esc));
            char *extra = s_extra_buf;
            snprintf(extra, sizeof(s_extra_buf),
                     "\"subcmd\":\"read\",\"name\":\"%.63s\",\"size\":%d,\"text\":\"%.180s\",\"data_b64\":\"%.2000s\"",
                     tok[2], got, esc, s_b64_buf);
            emit_ack("fs", true, extra);
            return CTRL_OK;
        }
        if (ascii_ieq(sub, "delete") || ascii_ieq(sub, "rm")) {
            if (nt < 3) { emit_err("fs", "need_path"); return CTRL_ERR; }
            bool ok = (ext_fs_delete(tok[2]) == 0);
            char extra[128];
            if (ok) {
                snprintf(extra, sizeof(extra), "\"subcmd\":\"delete\",\"deleted\":true,\"count\":%d", ext_fs_file_count());
            } else {
                snprintf(extra, sizeof(extra), "\"subcmd\":\"delete\",\"deleted\":false,\"error\":\"%s\"", ext_fs_last_error());
            }
            emit_ack("fs", ok, extra);
            return ok ? CTRL_OK : CTRL_ERR;
        }
        if (ascii_ieq(sub, "format")) {
            bool ok = ext_fs_format();
            emit_ack("fs", ok, "\"subcmd\":\"format\"");
            return ok ? CTRL_OK : CTRL_ERR;
        }
        emit_err("fs", "unknown_subcmd");
        return CTRL_ERR;
    }

    if (ascii_ieq(verb, "state") || ascii_ieq(verb, "snapshot")) {
        emit_snapshot();
        refresh_display();
        emit_ack("state", true, NULL);
        return CTRL_OK;
    }
    if (ascii_ieq(verb, "render")) {
        refresh_display();
        emit_ack("render", true, NULL);
        return CTRL_OK;
    }

    emit_err(verb, "unknown_cmd");
    return CTRL_ERR;
}
