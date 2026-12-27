#include "epd_ui.h"
#include "app_dl.h"
#include "ota_mgr.h"
#include "periph_drv.h"
#include "periph_mgr.h"
#include "power_mgr.h"
#include "trace.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static uint8_t s_fb[EPD_FB_SIZE];
static ui_screen_t s_screen = UI_SCREEN_HOME;
static int s_cursor = 0;
static uint32_t s_frame_num = 0;
static bool s_native_owns = false;

/* Compact 5x7 font for ASCII 32..95 (lowercase folded to uppercase) */
static const uint8_t FONT5X7[64][5] = {
    {0x00,0x00,0x00,0x00,0x00}, /* ' ' */
    {0x00,0x00,0x5F,0x00,0x00}, /* '!' */
    {0x00,0x07,0x00,0x07,0x00}, /* '"' */
    {0x14,0x7F,0x14,0x7F,0x14}, /* '#' */
    {0x24,0x2A,0x7F,0x2A,0x12}, /* '$' */
    {0x23,0x13,0x08,0x64,0x62}, /* '%' */
    {0x36,0x49,0x55,0x22,0x50}, /* '&' */
    {0x00,0x05,0x03,0x00,0x00}, /* ''' */
    {0x00,0x1C,0x22,0x41,0x00}, /* '(' */
    {0x00,0x41,0x22,0x1C,0x00}, /* ')' */
    {0x14,0x08,0x3E,0x08,0x14}, /* '*' */
    {0x08,0x08,0x3E,0x08,0x08}, /* '+' */
    {0x00,0x50,0x30,0x00,0x00}, /* ',' */
    {0x08,0x08,0x08,0x08,0x08}, /* '-' */
    {0x00,0x60,0x60,0x00,0x00}, /* '.' */
    {0x20,0x10,0x08,0x04,0x02}, /* '/' */
    {0x3E,0x51,0x49,0x45,0x3E}, /* '0' */
    {0x00,0x42,0x7F,0x40,0x00}, /* '1' */
    {0x42,0x61,0x51,0x49,0x46}, /* '2' */
    {0x21,0x41,0x45,0x4B,0x31}, /* '3' */
    {0x18,0x14,0x12,0x7F,0x10}, /* '4' */
    {0x27,0x45,0x45,0x45,0x39}, /* '5' */
    {0x3C,0x4A,0x49,0x49,0x30}, /* '6' */
    {0x01,0x71,0x09,0x05,0x03}, /* '7' */
    {0x36,0x49,0x49,0x49,0x36}, /* '8' */
    {0x06,0x49,0x49,0x29,0x1E}, /* '9' */
    {0x00,0x36,0x36,0x00,0x00}, /* ':' */
    {0x00,0x56,0x36,0x00,0x00}, /* ';' */
    {0x08,0x14,0x22,0x41,0x00}, /* '<' */
    {0x14,0x14,0x14,0x14,0x14}, /* '=' */
    {0x00,0x41,0x22,0x14,0x08}, /* '>' */
    {0x02,0x01,0x51,0x09,0x06}, /* '?' */
    {0x32,0x49,0x79,0x41,0x3E}, /* '@' */
    {0x7E,0x11,0x11,0x11,0x7E}, /* 'A' */
    {0x7F,0x49,0x49,0x49,0x36}, /* 'B' */
    {0x3E,0x41,0x41,0x41,0x22}, /* 'C' */
    {0x7F,0x41,0x41,0x22,0x1C}, /* 'D' */
    {0x7F,0x49,0x49,0x49,0x41}, /* 'E' */
    {0x7F,0x09,0x09,0x09,0x01}, /* 'F' */
    {0x3E,0x41,0x49,0x49,0x7A}, /* 'G' */
    {0x7F,0x08,0x08,0x08,0x7F}, /* 'H' */
    {0x00,0x41,0x7F,0x41,0x00}, /* 'I' */
    {0x20,0x40,0x41,0x3F,0x01}, /* 'J' */
    {0x7F,0x08,0x14,0x22,0x41}, /* 'K' */
    {0x7F,0x40,0x40,0x40,0x40}, /* 'L' */
    {0x7F,0x02,0x0C,0x02,0x7F}, /* 'M' */
    {0x7F,0x04,0x08,0x10,0x7F}, /* 'N' */
    {0x3E,0x41,0x41,0x41,0x3E}, /* 'O' */
    {0x7F,0x09,0x09,0x09,0x06}, /* 'P' */
    {0x3E,0x41,0x51,0x21,0x5E}, /* 'Q' */
    {0x7F,0x09,0x19,0x29,0x46}, /* 'R' */
    {0x46,0x49,0x49,0x49,0x31}, /* 'S' */
    {0x01,0x01,0x7F,0x01,0x01}, /* 'T' */
    {0x3F,0x40,0x40,0x40,0x3F}, /* 'U' */
    {0x1F,0x20,0x40,0x20,0x1F}, /* 'V' */
    {0x3F,0x40,0x38,0x40,0x3F}, /* 'W' */
    {0x63,0x14,0x08,0x14,0x63}, /* 'X' */
    {0x07,0x08,0x70,0x08,0x07}, /* 'Y' */
    {0x61,0x51,0x49,0x45,0x43}, /* 'Z' */
    {0x00,0x7F,0x41,0x41,0x00}, /* '[' */
    {0x02,0x04,0x08,0x10,0x20}, /* '\' */
    {0x00,0x41,0x41,0x7F,0x00}, /* ']' */
    {0x04,0x02,0x01,0x02,0x04}, /* '^' */
    {0x40,0x40,0x40,0x40,0x40}, /* '_' */
};

static void fb_clear(bool black)
{
    memset(s_fb, black ? 0xFF : 0x00, sizeof(s_fb));
}

static void fb_set_pixel(int x, int y, bool black)
{
    if (x < 0 || x >= EPD_WIDTH || y < 0 || y >= EPD_HEIGHT) return;
    int idx = (y * EPD_WIDTH + x) / 8;
    int bit = 7 - (x & 7);
    if (black) s_fb[idx] |= (uint8_t)(1u << bit);
    else       s_fb[idx] &= (uint8_t)~(1u << bit);
}

bool epd_ui_get_pixel(int x, int y)
{
    if (x < 0 || x >= EPD_WIDTH || y < 0 || y >= EPD_HEIGHT) return false;
    int idx = (y * EPD_WIDTH + x) / 8;
    int bit = 7 - (x & 7);
    return (s_fb[idx] & (uint8_t)(1u << bit)) != 0;
}

static void fb_fill_rect(int x, int y, int w, int h, bool black)
{
    for (int j = y; j < y + h; ++j) {
        for (int i = x; i < x + w; ++i) {
            fb_set_pixel(i, j, black);
        }
    }
}

static void fb_draw_char(int x, int y, char c, bool black)
{
    unsigned char uc = (unsigned char)c;
    if (uc >= 'a' && uc <= 'z') uc = (unsigned char)(uc - 'a' + 'A');
    if (uc < 32 || uc > 95) uc = ' ';
    const uint8_t *col = FONT5X7[uc - 32];
    for (int cx = 0; cx < 5; ++cx) {
        uint8_t bits = col[cx];
        for (int cy = 0; cy < 7; ++cy) {
            if (bits & (1u << cy)) {
                fb_set_pixel(x + cx, y + cy, black);
            }
        }
    }
}

static void fb_draw_text(int x, int y, const char *s, bool black)
{
    if (!s) return;
    int cx = x;
    while (*s && cx + 6 <= EPD_WIDTH) {
        fb_draw_char(cx, y, *s++, black);
        cx += 6;
    }
}

static void fb_draw_text_right(int right_x, int y, const char *s, bool black)
{
    if (!s) return;
    int len = (int)strlen(s);
    int x = right_x - len * 6;
    if (x < 0) x = 0;
    fb_draw_text(x, y, s, black);
}

static void fb_draw_hline(int x, int y, int w, bool black)
{
    fb_fill_rect(x, y, w, 1, black);
}

static void fb_draw_rect(int x, int y, int w, int h, bool black)
{
    fb_fill_rect(x, y, w, 1, black);
    fb_fill_rect(x, y + h - 1, w, 1, black);
    fb_fill_rect(x, y, 1, h, black);
    fb_fill_rect(x + w - 1, y, 1, h, black);
}

const char *epd_ui_screen_name(ui_screen_t screen)
{
    switch (screen) {
        case UI_SCREEN_HOME:        return "HOME";
        case UI_SCREEN_SENSORS:     return "SENSORS";
        case UI_SCREEN_PERIPHERALS: return "PERIPHERALS";
        case UI_SCREEN_APPS:        return "APPS";
        case UI_SCREEN_OTA:         return "OTA";
        default:                    return "UNKNOWN";
    }
}

void epd_ui_init(void)
{
    s_screen = UI_SCREEN_HOME;
    s_cursor = 0;
    s_frame_num = 0;
    fb_clear(false);
}

void epd_ui_set_screen(ui_screen_t screen)
{
    if (screen >= UI_SCREEN_COUNT) return;
    s_screen = screen;
    s_cursor = 0;
}

ui_screen_t epd_ui_get_screen(void)
{
    return s_screen;
}

int epd_ui_get_cursor(void)
{
    return s_cursor;
}

static int menu_item_count(ui_screen_t scr)
{
    switch (scr) {
        case UI_SCREEN_HOME:        return 5;
        case UI_SCREEN_PERIPHERALS: return PERIPH_COUNT;
        case UI_SCREEN_APPS: {
            int n = app_dl_count();
            return n > 0 ? n : 1;
        }
        case UI_SCREEN_OTA: {
            const ota_status_t *st = ota_mgr_status();
            if (st->state == OTA_STATE_STAGED || st->state == OTA_STATE_PENDING_VERIFY) {
                return 2;
            }
            return 1;
        }
        default:                    return 1;
    }
}

static void clamp_cursor(void)
{
    int count = menu_item_count(s_screen);
    if (count <= 0) {
        s_cursor = 0;
    } else if (s_cursor >= count) {
        s_cursor = count - 1;
    } else if (s_cursor < 0) {
        s_cursor = 0;
    }
}

void epd_ui_on_encoder(int32_t delta)
{
    if (delta == 0) return;
    clamp_cursor();
    int count = menu_item_count(s_screen);
    if (count <= 1) return;
    int next = (s_cursor + (int)(delta % count) + count) % count;
    s_cursor = next;
}

void epd_ui_on_button(button_id_t btn)
{
    if (btn == BTN_ID_BACK) {
        s_screen = UI_SCREEN_HOME;
        s_cursor = 0;
        return;
    }
    if (btn == BTN_ID_ACTION || btn == BTN_ID_ENC_SW) {
        clamp_cursor();
        if (s_screen == UI_SCREEN_HOME) {
            if (s_cursor == 0)      s_screen = UI_SCREEN_SENSORS;
            else if (s_cursor == 1) s_screen = UI_SCREEN_PERIPHERALS;
            else if (s_cursor == 2) s_screen = UI_SCREEN_APPS;
            else if (s_cursor == 3) s_screen = UI_SCREEN_OTA;
            else if (s_cursor == 4) {
                power_mode_t cur = power_mgr_get_mode();
                power_mgr_set_mode(cur == PWR_MODE_ACTIVE ? PWR_MODE_LOW_POWER : PWR_MODE_ACTIVE);
            }
            s_cursor = 0;
        } else if (s_screen == UI_SCREEN_PERIPHERALS) {
            if (s_cursor >= 0 && s_cursor < PERIPH_COUNT) {
                periph_id_t pid = (periph_id_t)s_cursor;
                periph_set_enabled(pid, !periph_is_enabled(pid));
            }
        } else if (s_screen == UI_SCREEN_APPS) {
            if (s_cursor >= 0 && s_cursor < app_dl_count()) {
                (void)app_dl_launch(s_cursor);
            }
        } else if (s_screen == UI_SCREEN_OTA) {
            const ota_status_t *st = ota_mgr_status();
                if (st->state == OTA_STATE_STAGED) {
                if (s_cursor == 0) {
                    (void)ota_simulate_reboot_to_staged();
                } else {
                    (void)ota_cancel_staged();
                }
                s_cursor = 0;
            } else if (st->state == OTA_STATE_PENDING_VERIFY) {
                if (s_cursor == 0) {
                    (void)ota_confirm_boot(true);
                } else {
                    (void)ota_confirm_boot(false);
                }
                s_cursor = 0;
            }
        }
    }
}

static void draw_status_bar(void)
{
    power_telemetry_t pwr;
    power_mgr_sample(&pwr);
    fb_fill_rect(0, 0, EPD_WIDTH, 14, true);

    char left[32];
    snprintf(left, sizeof(left), "A2179 %s", epd_ui_screen_name(s_screen));
    fb_draw_text(5, 4, left, false);

    char right[40];
    snprintf(right, sizeof(right), "%c%c%c %s %u%%%s %dmA",
             periph_is_enabled(PERIPH_WIFI) ? 'W' : '-',
             periph_is_enabled(PERIPH_BLE)  ? 'B' : '-',
             periph_is_enabled(PERIPH_GPS)  ? 'G' : '-',
             power_mode_name(pwr.mode)[0] == 'A' ? "ACT" :
               (power_mode_name(pwr.mode)[0] == 'L' ? "LOW" : "SLP"),
             (unsigned)pwr.soc_pct,
             pwr.charging ? "+" : "",
             (int)pwr.current_ma);
    fb_draw_text_right(EPD_WIDTH - 4, 4, right, false);
}

static void draw_footer(const char *left_hint, const char *right_hint)
{
    fb_draw_hline(4, 112, EPD_WIDTH - 8, true);
    if (left_hint && left_hint[0]) {
        fb_draw_text(6, 116, left_hint, true);
    }
    if (right_hint && right_hint[0]) {
        fb_draw_text_right(EPD_WIDTH - 6, 116, right_hint, true);
    }
}

static const char *ota_badge_name(ota_state_t st)
{
    switch (st) {
        case OTA_STATE_IDLE:           return "IDLE";
        case OTA_STATE_STAGED:         return "STAGED";
        case OTA_STATE_PENDING_VERIFY: return "VERIFY";
        case OTA_STATE_CONFIRMED:      return "OK";
        case OTA_STATE_ROLLED_BACK:    return "ROLLBACK";
        case OTA_STATE_RECEIVING:      return "RX";
        default:                       return "?";
    }
}

uint32_t epd_ui_render(void)
{
    if (s_native_owns) {
        /* A native program drew on the mini e-ink; keep its pixels. */
        return epd_ui_pixel_count();
    }
    fb_clear(false);
    if (!periph_is_enabled(PERIPH_EPD)) {
        return 0;
    }

    clamp_cursor();
    draw_status_bar();

    if (s_screen == UI_SCREEN_HOME) {
        static const char *items[5] = {
            "1. SENSORS & TELEMETRY",
            "2. PERIPHERALS",
            "3. APPS (WIFI / BLE)",
            "4. OS SELF-UPDATE (OTA)",
            "5. POWER MODE"
        };
        const ota_status_t *ota = ota_mgr_status();
        int on_cnt = 0;
        for (int p = 0; p < PERIPH_COUNT; ++p) {
            if (periph_is_enabled((periph_id_t)p)) on_cnt++;
        }
        char badges[5][20];
        snprintf(badges[0], sizeof(badges[0]), "LIVE");
        snprintf(badges[1], sizeof(badges[1]), "%d/%d ON", on_cnt, (int)PERIPH_COUNT);
        snprintf(badges[2], sizeof(badges[2]), "%d APPS", app_dl_count());
        snprintf(badges[3], sizeof(badges[3]), "v%.15s", ota->running_version);
        snprintf(badges[4], sizeof(badges[4]), "%s",
                 power_mgr_get_mode() == PWR_MODE_ACTIVE ? "ACTIVE" :
                 (power_mgr_get_mode() == PWR_MODE_LOW_POWER ? "LOW PWR" : "SLEEP"));

        for (int i = 0; i < 5; ++i) {
            int y = 20 + i * 18;
            bool sel = (i == s_cursor);
            if (sel) {
                fb_fill_rect(4, y - 2, EPD_WIDTH - 8, 14, true);
            }
            fb_draw_text(10, y + 1, sel ? ">" : " ", !sel);
            fb_draw_text(18, y + 1, items[i], !sel);
            fb_draw_text_right(EPD_WIDTH - 10, y + 1, badges[i], !sel);
        }
        draw_footer("ENC:SCROLL  ACT:OPEN", "BACK:HOME");
    } else if (s_screen == UI_SCREEN_SENSORS) {
        pressure_data_t pr; accel_data_t ac; mag_data_t mg; nfc_data_t nf; gps_data_t gp;
        gyro_data_t gy; rtc_data_t rt; humidity_data_t hm; haptic_data_t hp;
        power_telemetry_t pw;
        power_mgr_sample(&pw);
        char line[96];

        snprintf(line, sizeof(line), "BAT:%umV %dmA SOC:%u%% %s",
                 (unsigned)pw.voltage_mv, (int)pw.current_ma, (unsigned)pw.soc_pct,
                 pw.charging ? "CHG" : "DIS");
        fb_draw_text(6, 18, line, true);

        if (sensor_read_rtc(&rt))
            snprintf(line, sizeof(line), "RTC:%04u-%02u-%02u %02u:%02u:%02u %s",
                     (unsigned)rt.year, (unsigned)rt.month, (unsigned)rt.day,
                     (unsigned)rt.hour, (unsigned)rt.min, (unsigned)rt.sec,
                     rt.vbat_ok ? "VBAT" : "OSF!");
        else
            snprintf(line, sizeof(line), "RTC:[DISABLED]");
        fb_draw_text(6, 31, line, true);

        if (sensor_read_pressure(&pr) && sensor_read_humidity(&hm)) {
            long t_abs = pr.temp_centi_c < 0 ? -(long)pr.temp_centi_c : (long)pr.temp_centi_c;
            snprintf(line, sizeof(line), "ENV:%ldhPa %s%ld.%01ldC RH:%u.%01u%%",
                     (long)(pr.pressure_pa / 100), pr.temp_centi_c < 0 ? "-" : "",
                     t_abs / 100, (t_abs % 100) / 10,
                     (unsigned)(hm.rh_centi_pct / 100u), (unsigned)((hm.rh_centi_pct % 100u) / 10u));
        } else if (sensor_read_pressure(&pr)) {
            snprintf(line, sizeof(line), "BARO:%ldhPa ALT:%ldm",
                     (long)(pr.pressure_pa / 100), (long)(pr.altitude_dm / 10));
        } else {
            snprintf(line, sizeof(line), "ENV:[DISABLED]");
        }
        fb_draw_text(6, 44, line, true);

        if (sensor_read_accel(&ac) && sensor_read_mag(&mg))
            snprintf(line, sizeof(line), "ACC:(%d,%d,%d) HDG:%u DEG",
                     ac.ax_mg, ac.ay_mg, ac.az_mg, (unsigned)mg.heading_deg);
        else
            snprintf(line, sizeof(line), "ACC/MAG:[DISABLED]");
        fb_draw_text(6, 57, line, true);

        if (sensor_read_gyro(&gy)) {
            haptic_get_status(&hp);
            snprintf(line, sizeof(line), "GYR:(%d,%d,%d) VIB:#%u(%lu)",
                     gy.gx_dps, gy.gy_dps, gy.gz_dps,
                     (unsigned)hp.last_effect, (unsigned long)hp.trigger_count);
        } else {
            snprintf(line, sizeof(line), "GYR:[DISABLED]");
        }
        fb_draw_text(6, 70, line, true);

        if (sensor_read_gps(&gp)) {
            if (gp.fix_valid) {
                long la = gp.lat_e6 < 0 ? -(long)gp.lat_e6 : (long)gp.lat_e6;
                long lo = gp.lon_e6 < 0 ? -(long)gp.lon_e6 : (long)gp.lon_e6;
                snprintf(line, sizeof(line), "GPS:FIX S:%u %s%ld.%02ld,%s%ld.%02ld",
                         (unsigned)gp.satellites,
                         gp.lat_e6 < 0 ? "-" : "", la / 1000000L, (la % 1000000L) / 10000L,
                         gp.lon_e6 < 0 ? "-" : "", lo / 1000000L, (lo % 1000000L) / 10000L);
            } else {
                snprintf(line, sizeof(line), "GPS:NOFIX S:%u", (unsigned)gp.satellites);
            }
        } else {
            snprintf(line, sizeof(line), "GPS:[DISABLED]");
        }
        fb_draw_text(6, 83, line, true);

        if (sensor_read_nfc(&nf)) {
            if (nf.tag_present) {
                char uid[16] = "";
                size_t pos = 0;
                for (uint8_t k = 0; k < nf.uid_len && k < 7; ++k) {
                    pos += (size_t)snprintf(uid + pos, sizeof(uid) - pos, "%02X", nf.uid[k]);
                }
                snprintf(line, sizeof(line), "NFC:TAG UID:%s", uid);
            } else {
                snprintf(line, sizeof(line), "NFC:NO TAG PRESENT");
            }
        } else {
            snprintf(line, sizeof(line), "NFC:[DISABLED]");
        }
        fb_draw_text(6, 96, line, true);
        draw_footer("17-BUS LIVE TELEMETRY", "BACK:HOME");
    } else if (s_screen == UI_SCREEN_PERIPHERALS) {
        int page = s_cursor / 6;
        int pages = (PERIPH_COUNT + 5) / 6;
        int start = page * 6;
        for (int row = 0; row < 6 && (start + row) < PERIPH_COUNT; ++row) {
            int idx = start + row;
            const periph_info_t *p = periph_get_info((periph_id_t)idx);
            int y = 20 + row * 15;
            bool sel = (idx == s_cursor);
            if (sel) fb_fill_rect(4, y - 2, EPD_WIDTH - 14, 12, true);
            char left_txt[48];
            snprintf(left_txt, sizeof(left_txt), "%c %2d. %-10s",
                     sel ? '>' : ' ', idx + 1, p->name);
            fb_draw_text(8, y, left_txt, !sel);
            char right_txt[24];
            snprintf(right_txt, sizeof(right_txt), "[%s] %3umA",
                     p->enabled ? "ON " : "OFF", (unsigned)p->active_ma);
            fb_draw_text_right(EPD_WIDTH - 14, y, right_txt, !sel);
        }
        /* Scrollbar track & thumb on right edge */
        int track_y = 18;
        int track_h = 90;
        fb_draw_rect(EPD_WIDTH - 8, track_y, 4, track_h, true);
        int thumb_h = track_h / pages;
        int thumb_y = track_y + page * thumb_h;
        fb_fill_rect(EPD_WIDTH - 7, thumb_y + 1, 2, thumb_h - 2, true);

        char r_hint[24];
        snprintf(r_hint, sizeof(r_hint), "P%d/%d BACK:HOME", page + 1, pages);
        draw_footer("ENC:SEL  ACT:TOGGLE", r_hint);
    } else if (s_screen == UI_SCREEN_APPS) {
        char line[96];
        int running = app_dl_running();
        snprintf(line, sizeof(line), "INSTALLED: %d", app_dl_count());
        fb_draw_text(6, 18, line, true);
        if (running >= 0 && app_dl_get(running)) {
            snprintf(line, sizeof(line), "RUN:%s", app_dl_get(running)->app_id);
            fb_draw_text_right(EPD_WIDTH - 6, 18, line, true);
        } else {
            fb_draw_text_right(EPD_WIDTH - 6, 18, "IDLE", true);
        }
        fb_draw_hline(4, 28, EPD_WIDTH - 8, true);

        if (app_dl_count() == 0) {
            fb_draw_text(10, 56, "NO APPS INSTALLED YET", true);
        } else {
            int start = 0;
            if (s_cursor >= 4) start = s_cursor - 3;
            for (int row = 0; row < 4 && (start + row) < app_dl_count(); ++row) {
                int i = start + row;
                const installed_app_t *a = app_dl_get(i);
                int y = 34 + row * 18;
                bool sel = (i == s_cursor);
                if (sel) fb_fill_rect(4, y - 2, EPD_WIDTH - 8, 14, true);
                snprintf(line, sizeof(line), "%c %d. %s v%s",
                         sel ? '>' : ' ', i + 1, a->app_id, a->version);
                fb_draw_text(8, y + 1, line, !sel);
                snprintf(line, sizeof(line), "%s%s",
                         a->transport == APP_TRANSPORT_WIFI ? "WIFI" : "BLE",
                         (i == running) ? " [RUN]" : "");
                fb_draw_text_right(EPD_WIDTH - 10, y + 1, line, !sel);
            }
        }
        draw_footer("ENC:SEL  ACT:LAUNCH", "BACK:HOME");
    } else if (s_screen == UI_SCREEN_OTA) {
        const ota_status_t *st = ota_mgr_status();
        char line[96];

        snprintf(line, sizeof(line), "OS: v%s (OTA_%u)",
                 st->running_version, (unsigned)st->active_slot);
        fb_draw_text(6, 18, line, true);

        char badge[20];
        snprintf(badge, sizeof(badge), "[%s]", ota_badge_name(st->state));
        fb_draw_text_right(EPD_WIDTH - 6, 18, badge, true);

        if (st->state == OTA_STATE_RECEIVING) {
            snprintf(line, sizeof(line), "RX: v%s -> OTA_%u", st->staged_version, (unsigned)st->staged_slot);
            fb_draw_text(6, 31, line, true);
            snprintf(line, sizeof(line), "FLASH: %lu / %lu B", (unsigned long)st->received_bytes, (unsigned long)st->expected_bytes);
            fb_draw_text(6, 43, line, true);
        } else if (st->state == OTA_STATE_STAGED) {
            snprintf(line, sizeof(line), "NEW: v%s -> OTA_%u (%luB)",
                     st->staged_version, (unsigned)st->staged_slot,
                     (unsigned long)st->staged_bytes);
            fb_draw_text(6, 31, line, true);
            snprintf(line, sizeof(line), "SHA256: %.16s...", st->staged_sha256);
            fb_draw_text(6, 43, line, true);
        } else if (st->state == OTA_STATE_PENDING_VERIFY) {
            snprintf(line, sizeof(line), "BOOTED v%s FROM v%s",
                     st->running_version, st->prev_version);
            fb_draw_text(6, 31, line, true);
            snprintf(line, sizeof(line), "AWAITING HEALTH CHECK (OTA_%u)",
                     (unsigned)st->active_slot);
            fb_draw_text(6, 43, line, true);
        } else {
            snprintf(line, sizeof(line), "PREV: v%s  UPD:%lu  RB:%lu",
                     st->prev_version,
                     (unsigned long)st->update_count,
                     (unsigned long)st->rollback_count);
            fb_draw_text(6, 31, line, true);
            snprintf(line, sizeof(line), "RADIO: WIFI:%s  BLE:%s",
                     periph_is_enabled(PERIPH_WIFI) ? "ON" : "OFF",
                     periph_is_enabled(PERIPH_BLE) ? "ON" : "OFF");
            fb_draw_text(6, 43, line, true);
        }

        fb_draw_hline(4, 54, EPD_WIDTH - 8, true);

        if (st->state == OTA_STATE_STAGED) {
            char opt0[64];
            snprintf(opt0, sizeof(opt0), "1. APPLY & REBOOT TO v%.15s", st->staged_version);
            const char *opts[2] = { opt0, "2. CANCEL STAGED UPDATE" };
            for (int i = 0; i < 2; ++i) {
                int y = 63 + i * 20;
                bool sel = (i == s_cursor);
                if (sel) fb_fill_rect(4, y - 2, EPD_WIDTH - 8, 14, true);
                fb_draw_text(10, y + 1, sel ? ">" : " ", !sel);
                fb_draw_text(18, y + 1, opts[i], !sel);
            }
            draw_footer("ENC:CHOOSE  ACT:EXEC", "BACK:HOME");
        } else if (st->state == OTA_STATE_PENDING_VERIFY) {
            char opt1[64];
            snprintf(opt1, sizeof(opt1), "2. ROLLBACK TO v%.15s", st->prev_version);
            const char *opts[2] = { "1. CONFIRM BOOT (HEALTH OK)", opt1 };
            for (int i = 0; i < 2; ++i) {
                int y = 63 + i * 20;
                bool sel = (i == s_cursor);
                if (sel) fb_fill_rect(4, y - 2, EPD_WIDTH - 8, 14, true);
                fb_draw_text(10, y + 1, sel ? ">" : " ", !sel);
                fb_draw_text(18, y + 1, opts[i], !sel);
            }
            draw_footer("ENC:CHOOSE  ACT:EXEC", "BACK:HOME");
        } else {
            fb_draw_rect(6, 61, EPD_WIDTH - 12, 42, true);
            if (st->state == OTA_STATE_CONFIRMED) {
                snprintf(line, sizeof(line), "UPDATE v%s CONFIRMED", st->running_version);
            } else if (st->state == OTA_STATE_ROLLED_BACK) {
                snprintf(line, sizeof(line), "ROLLED BACK TO v%s", st->running_version);
            } else {
                snprintf(line, sizeof(line), "A/B DUAL-SLOT OTA READY");
            }
            fb_draw_text(14, 70, line, true);
            fb_draw_text(14, 86, "LIVE UPDATE VIA WIFI/BLE READY", true);
            draw_footer("A/B OTA SAFE", "BACK:HOME");
        }
    }

    s_frame_num++;
    uint32_t pixels = 0;
    for (size_t i = 0; i < EPD_FB_SIZE; ++i) {
        uint8_t b = s_fb[i];
        while (b) { pixels += (b & 1u); b >>= 1; }
    }
    return pixels;
}

bool epd_ui_emit_trace_frame(void)
{
    if (!periph_is_enabled(PERIPH_EPD)) return false;
    /* Emit compact byte-RLE hex (CCVV per run) inside an A2179TRACE JSON line */
    uint32_t seq = trace_get_seq() + 1;
    printf("A2179TRACE {\"v\":1,\"seq\":%lu,\"t_us\":%lu,\"src\":\"fw\",\"event\":\"epd_frame\",\"frame\":%lu,\"screen\":\"%s\",\"w\":%d,\"h\":%d,\"rle\":\"",
           (unsigned long)seq,
           (unsigned long)(seq * 1000ul),
           (unsigned long)s_frame_num,
           epd_ui_screen_name(s_screen),
           EPD_WIDTH,
           EPD_HEIGHT);

    size_t i = 0;
    while (i < EPD_FB_SIZE) {
        uint8_t val = s_fb[i];
        uint32_t run = 1;
        while (i + run < EPD_FB_SIZE && s_fb[i + run] == val && run < 255) {
            run++;
        }
        printf("%02x%02x", (unsigned)run, (unsigned)val);
        i += run;
    }
    printf("\"}\n");
    fflush(stdout);
    return true;
}

const uint8_t *epd_ui_framebuffer(void)
{
    return s_fb;
}

uint32_t epd_ui_frame_count(void)
{
    return s_frame_num;
}

/* ------------------------------------------------------------------ */
/* Native Xtensa program drawing surface                               */
/* ------------------------------------------------------------------ */


void epd_ui_native_acquire(void)
{
    s_native_owns = true;
}

void epd_ui_native_release(void)
{
    s_native_owns = false;
}

bool epd_ui_native_owns_screen(void)
{
    return s_native_owns;
}

void epd_ui_native_clear(int black)
{
    fb_clear(black != 0);
}

void epd_ui_native_pixel(int x, int y, int black)
{
    fb_set_pixel(x, y, black != 0);
}

void epd_ui_native_rect(int x, int y, int w, int h, int fill)
{
    if (w <= 0 || h <= 0) return;
    if (fill) {
        fb_fill_rect(x, y, w, h, true);
    } else {
        fb_draw_rect(x, y, w, h, true);
    }
}

void epd_ui_native_text(int x, int y, const char *s)
{
    fb_draw_text(x, y, s, true);
}

void epd_ui_native_flush(void)
{
    s_frame_num++;
    epd_hw_display(s_fb, EPD_FB_SIZE, NULL);
    epd_ui_emit_trace_frame();
}

uint32_t epd_ui_pixel_count(void)
{
    uint32_t pixels = 0;
    for (size_t i = 0; i < EPD_FB_SIZE; ++i) {
        uint8_t b = s_fb[i];
        while (b) {
            pixels += (b & 1u);
            b >>= 1;
        }
    }
    return pixels;
}
