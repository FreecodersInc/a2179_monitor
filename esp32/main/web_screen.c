#include "web_screen.h"
#include "app_dl.h"
#include "periph_mgr.h"
#include "sensors.h"
#include "trace.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static web_screen_state_t s_ws;
static const char *s_last_error = "";

static void set_err(const char *e)
{
    s_last_error = e ? e : "";
}

static bool ieq(const char *a, const char *b)
{
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

void web_screen_init(void)
{
    memset(&s_ws, 0, sizeof(s_ws));
    snprintf(s_ws.view, sizeof(s_ws.view), "ide");
    s_ws.running_app_idx = -1;
    s_last_error = "";
}

const web_screen_state_t *web_screen_status(void)
{
    return &s_ws;
}

const char *web_screen_last_error(void)
{
    return s_last_error;
}

bool web_screen_connect(const char *client_id, const char *transport)
{
    if (!periph_is_enabled(PERIPH_WIFI)) {
        set_err("wifi_disabled");
        trace_event("web_screen_error", "\"reason\":\"wifi_disabled\"");
        return false;
    }
    s_ws.connected = true;
    snprintf(s_ws.client_id, sizeof(s_ws.client_id), "%s",
             (client_id && client_id[0]) ? client_id : "browser");
    snprintf(s_ws.transport, sizeof(s_ws.transport), "%s",
             (transport && transport[0]) ? transport : "wifi");
    s_ws.session_count++;
    s_ws.sync_count++;
    set_err("");

    char buf[160];
    snprintf(buf, sizeof(buf),
             "\"connected\":true,\"client_id\":\"%s\",\"transport\":\"%s\",\"view\":\"%s\"",
             s_ws.client_id, s_ws.transport, s_ws.view);
    trace_event("web_screen_connect", buf);
    return true;
}

void web_screen_disconnect(void)
{
    s_ws.connected = false;
    s_ws.game_active = false;
    s_ws.running_app_idx = -1;
    s_ws.running_app_id[0] = '\0';
    set_err("");
    trace_event("web_screen_disconnect", "\"connected\":false");
}

bool web_screen_set_view(const char *view)
{
    if (!view || (!ieq(view, "ide") && !ieq(view, "programs") &&
                  !ieq(view, "games") && !ieq(view, "telemetry"))) {
        set_err("unknown_view");
        return false;
    }
    snprintf(s_ws.view, sizeof(s_ws.view), "%s", view);
    for (char *p = s_ws.view; *p; ++p) *p = (char)tolower((unsigned char)*p);
    s_ws.sync_count++;
    set_err("");
    return true;
}

/* Evaluate lightweight Handheld OS script lines (PRINT / HAPTIC / SENSOR)
 * into s_ws.last_output so user-authored programs produce real firmware output
 * on the browser second screen without disturbing the mini e-ink screen. */
static void eval_program_payload(const installed_app_t *slot, const uint8_t *payload, size_t len)
{
    char text[512];
    size_t n = len < sizeof(text) - 1 ? len : sizeof(text) - 1;
    memcpy(text, payload, n);
    text[n] = '\0';

    s_ws.last_output[0] = '\0';
    size_t out_pos = 0;

    char *p = text;
    while (*p && out_pos + 8 < sizeof(s_ws.last_output)) {
        while (*p == '\r' || *p == '\n') p++;
        if (!*p) break;
        char *line = p;
        while (*p && *p != '\r' && *p != '\n') p++;
        if (*p) *p++ = '\0';

        while (*line == ' ' || *line == '\t') line++;
        if (strncmp(line, "PRINT ", 6) == 0 || strncmp(line, "print ", 6) == 0) {
            const char *msg = line + 6;
            out_pos += (size_t)snprintf(s_ws.last_output + out_pos,
                                        sizeof(s_ws.last_output) - out_pos,
                                        "%s%s", out_pos > 0 ? " | " : "", msg);
        } else if (strncmp(line, "SENSOR", 6) == 0 || strncmp(line, "sensor", 6) == 0) {
            pressure_data_t pr;
            memset(&pr, 0, sizeof(pr));
            if (sensor_read_pressure(&pr)) {
                out_pos += (size_t)snprintf(s_ws.last_output + out_pos,
                                            sizeof(s_ws.last_output) - out_pos,
                                            "%sP=%ldPa T=%.1fC",
                                            out_pos > 0 ? " | " : "",
                                            (long)pr.pressure_pa, pr.temp_centi_c / 100.0);
            }
        } else if (strncmp(line, "HAPTIC ", 7) == 0 || strncmp(line, "haptic ", 7) == 0) {
            uint8_t eff = (uint8_t)strtoul(line + 7, NULL, 10);
            if (eff >= 1 && eff <= 123) {
                (void)haptic_vibrate(eff);
                out_pos += (size_t)snprintf(s_ws.last_output + out_pos,
                                            sizeof(s_ws.last_output) - out_pos,
                                            "%sHAPTIC#%u", out_pos > 0 ? " | " : "", (unsigned)eff);
            }
        }
    }

    if (out_pos == 0) {
        snprintf(s_ws.last_output, sizeof(s_ws.last_output),
                 "Started %s v%s (%s, %luB) on second screen",
                 slot->app_id, slot->version, app_kind_name(slot->kind),
                 (unsigned long)slot->size);
    }
}

bool web_screen_run_program(int idx)
{
    const installed_app_t *slot = app_dl_get(idx);
    if (!slot || !slot->valid) {
        set_err("bad_index");
        return false;
    }
    if (!periph_is_enabled(PERIPH_EXT_FLASH)) {
        set_err("ext_flash_disabled");
        return false;
    }
    uint8_t *payload = (uint8_t *)malloc(EXT_FLASH_SECTOR_SIZE);
    if (!payload) {
        set_err("oom");
        return false;
    }
    size_t plen = 0;
    if (!app_dl_read_payload(idx, payload, EXT_FLASH_SECTOR_SIZE, &plen)) {
        free(payload);
        set_err(app_dl_last_error());
        return false;
    }

    s_ws.running_app_idx = idx;
    snprintf(s_ws.running_app_id, sizeof(s_ws.running_app_id), "%s", slot->app_id);
    if (slot->kind == APP_KIND_GAME) {
        s_ws.game_active = true;
        snprintf(s_ws.game_id, sizeof(s_ws.game_id), "%s", slot->app_id);
        s_ws.game_score = 0;
        s_ws.game_level = 1;
        s_ws.game_tick = 0;
        snprintf(s_ws.view, sizeof(s_ws.view), "games");
    }
    eval_program_payload(slot, payload, plen);
    free(payload);
    s_ws.sync_count++;
    set_err("");

    char buf[180];
    snprintf(buf, sizeof(buf),
             "\"app_id\":\"%s\",\"kind\":\"%s\",\"index\":%d,\"epd_running\":%d",
             slot->app_id, app_kind_name(slot->kind), idx, app_dl_running());
    trace_event("web_screen_run", buf);
    return true;
}

void web_screen_stop_program(void)
{
    s_ws.running_app_idx = -1;
    s_ws.running_app_id[0] = '\0';
    s_ws.game_active = false;
    s_ws.sync_count++;
    set_err("");
    trace_event("web_screen_stop", "\"running\":false");
}

bool web_screen_game_start(const char *game_id)
{
    if (!game_id || !game_id[0]) {
        set_err("missing_game_id");
        return false;
    }
    if (!s_ws.connected && periph_is_enabled(PERIPH_WIFI)) {
        (void)web_screen_connect("browser", "wifi");
    }
    s_ws.game_active = true;
    snprintf(s_ws.game_id, sizeof(s_ws.game_id), "%s", game_id);
    s_ws.game_score = 0;
    s_ws.game_level = 1;
    s_ws.game_tick = 0;
    s_ws.last_input[0] = '\0';
    snprintf(s_ws.view, sizeof(s_ws.view), "games");
    int idx = app_dl_find(game_id);
    s_ws.running_app_idx = idx;
    snprintf(s_ws.running_app_id, sizeof(s_ws.running_app_id), "%s", game_id);
    snprintf(s_ws.last_output, sizeof(s_ws.last_output),
             "Game '%s' launched on browser second screen", game_id);
    s_ws.sync_count++;
    set_err("");

    char buf[160];
    snprintf(buf, sizeof(buf),
             "\"game_id\":\"%s\",\"active\":true,\"score\":0,\"level\":1,\"epd_running\":%d",
             s_ws.game_id, app_dl_running());
    trace_event("web_screen_game", buf);
    return true;
}

bool web_screen_game_input(const char *action, int32_t score_delta)
{
    if (!s_ws.game_active) {
        set_err("no_active_game");
        return false;
    }
    if (!action || !action[0]) {
        set_err("missing_action");
        return false;
    }
    snprintf(s_ws.last_input, sizeof(s_ws.last_input), "%s", action);
    s_ws.game_tick++;
    s_ws.game_score += score_delta;
    if (s_ws.game_score < 0) s_ws.game_score = 0;
    s_ws.game_level = 1u + (uint32_t)(s_ws.game_score / 50);
    s_ws.sync_count++;
    set_err("");

    char buf[160];
    snprintf(buf, sizeof(buf),
             "\"game_id\":\"%s\",\"input\":\"%s\",\"score\":%ld,\"level\":%lu,\"tick\":%lu",
             s_ws.game_id, s_ws.last_input, (long)s_ws.game_score,
             (unsigned long)s_ws.game_level, (unsigned long)s_ws.game_tick);
    trace_event("web_screen_game", buf);
    return true;
}

void web_screen_game_stop(void)
{
    s_ws.game_active = false;
    s_ws.sync_count++;
    set_err("");
    char buf[96];
    snprintf(buf, sizeof(buf),
             "\"game_id\":\"%s\",\"active\":false,\"score\":%ld",
             s_ws.game_id, (long)s_ws.game_score);
    trace_event("web_screen_game", buf);
}

void web_screen_on_program_removed(int removed_idx)
{
    if (s_ws.running_app_idx == removed_idx) {
        s_ws.running_app_idx = -1;
        s_ws.running_app_id[0] = '\0';
    } else if (s_ws.running_app_idx > removed_idx) {
        s_ws.running_app_idx--;
    }
}
