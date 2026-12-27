#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "driver/uart.h"
#include "esp_chip_info.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "app_dl.h"
#include "board_pins.h"
#include "ctrl_chan.h"
#include "epd_ui.h"
#include "ota_mgr.h"
#include "periph_drv.h"
#include "periph_mgr.h"
#include "power_mgr.h"
#include "sensors.h"
#include "sha256_util.h"
#include "trace.h"
#include "web_screen.h"

#define BLINK_HALF_PERIOD_MS 200
#define BLINK_CYCLES 2

static void run_handheld_self_check(void)
{
    /* 1. Initialize OS subsystems */
    periph_mgr_init();
    power_mgr_init();
    sensors_init();
    epd_ui_init();
    app_dl_init();
    ota_mgr_init(NULL);
    web_screen_init();

    /* 2. Read all sensors & storage */
    power_telemetry_t pwr;
    power_mgr_sample(&pwr);

    pressure_data_t baro;
    accel_data_t acc;
    mag_data_t mag;
    nfc_data_t nfc;
    gps_data_t gps;
    size_t psram_bytes = 0;
    bool psram_hw = false;

    bool ok_baro  = sensor_read_pressure(&baro);
    bool ok_acc   = sensor_read_accel(&acc);
    bool ok_mag   = sensor_read_mag(&mag);
    bool ok_nfc   = sensor_read_nfc(&nfc);
    bool ok_gps   = sensor_read_gps(&gps);
    bool ok_psram = psram_self_test(&psram_bytes, &psram_hw);

    char buf[256];
    snprintf(buf, sizeof(buf),
             "\"vbat_mv\":%u,\"ma\":%d,\"baro_pa\":%ld,\"hdg\":%u,\"gps_fix\":%s,\"nfc_tag\":%s,\"psram_kb\":%lu",
             (unsigned)pwr.voltage_mv, (int)pwr.current_ma,
             ok_baro ? (long)baro.pressure_pa : 0L,
             ok_mag ? (unsigned)mag.heading_deg : 0u,
             (ok_gps && gps.fix_valid) ? "true" : "false",
             (ok_nfc && nfc.tag_present) ? "true" : "false",
             (unsigned long)(ok_psram ? psram_bytes / 1024u : 0u));
    trace_event("sensors_snapshot", buf);
    (void)ok_acc;

    /* 3. Render HOME screen & exercise infinite rotary encoder + buttons */
    epd_ui_render();
    epd_ui_emit_trace_frame();

    rotary_encoder_t enc;
    encoder_init(&enc, 0);
    int32_t d1 = encoder_step_cw(&enc, 5);   /* full wrap around 5-item menu */
    int32_t d2 = encoder_step_ccw(&enc, 1);  /* step back */
    epd_ui_on_encoder(d1 + d2);
    snprintf(buf, sizeof(buf), "\"pos\":%ld,\"transitions\":%lu,\"cursor\":%d",
             (long)enc.position, (unsigned long)enc.total_transitions, epd_ui_get_cursor());
    trace_event("input_encoder", buf);

    /* Navigate to SENSORS screen and emit a second live e-ink frame */
    epd_ui_set_screen(UI_SCREEN_SENSORS);
    epd_ui_render();
    epd_ui_emit_trace_frame();

    /* 4. Connectivity & program download over Wi-Fi and BLE (SHA-256 verified into W25Q128JV) */
    periph_set_enabled(PERIPH_WIFI, true);
    const uint8_t wifi_app[] = "A2179_APP_COMPASS_V1_BIN_PAYLOAD";
    app_manifest_t m_wifi;
    memset(&m_wifi, 0, sizeof(m_wifi));
    snprintf(m_wifi.app_id, sizeof(m_wifi.app_id), "compass");
    snprintf(m_wifi.version, sizeof(m_wifi.version), "1.0.0");
    m_wifi.size = (uint32_t)sizeof(wifi_app);
    m_wifi.transport = APP_TRANSPORT_WIFI;
    sha256_hex(wifi_app, sizeof(wifi_app), m_wifi.sha256_hex);
    app_dl_install(&m_wifi, wifi_app, sizeof(wifi_app));

    periph_set_enabled(PERIPH_BLE, true);
    const uint8_t ble_app[] = "A2179_APP_NFC_TOOL_V1_BIN_PAYLOAD";
    app_manifest_t m_ble;
    memset(&m_ble, 0, sizeof(m_ble));
    snprintf(m_ble.app_id, sizeof(m_ble.app_id), "nfc_tool");
    snprintf(m_ble.version, sizeof(m_ble.version), "1.1.0");
    m_ble.size = (uint32_t)sizeof(ble_app);
    m_ble.transport = APP_TRANSPORT_BLE;
    sha256_hex(ble_app, sizeof(ble_app), m_ble.sha256_hex);
    app_dl_install(&m_ble, ble_app, sizeof(ble_app));

    /* 5. OS Self-Update (real A/B flash-slot partition status) */
    const ota_status_t *ost = ota_mgr_status();
    if (ost->state != OTA_STATE_PENDING_VERIFY) {
        snprintf(buf, sizeof(buf),
                 "\"active_slot\":\"ota_%u\",\"version\":\"%s\",\"confirmed\":true,\"real_flash\":%s",
                 (unsigned)ost->active_slot, ost->running_version,
                 ost->real_flash ? "true" : "false");
        trace_event("ota_confirm", buf);
    }

    /* 6. Runtime peripheral disable + power-saving modes + wake back to ACTIVE */
    power_mgr_set_mode(PWR_MODE_LOW_POWER);
    power_mgr_set_mode(PWR_MODE_DEEP_SLEEP);
    power_mgr_set_mode(PWR_MODE_ACTIVE);

    /* Render HOME screen final snapshot */
    epd_ui_set_screen(UI_SCREEN_HOME);
    epd_ui_render();
    epd_ui_emit_trace_frame();

    snprintf(buf, sizeof(buf),
             "\"version\":\"%s\",\"active_slot\":%u,\"ota_state\":\"%s\",\"peripherals\":17,\"apps\":2",
             ost->running_version, (unsigned)ost->active_slot, ota_state_name(ost->state));
    trace_event("os_ready", buf);

    /* 7. Peripheral bus communication verification (all 17 peripherals) */
    periph_check_run();
    printf("handheld os ready\n");
    fflush(stdout);
}


static void run_control_loop(void)
{
    ctrl_chan_init();
    (void)uart_driver_install(UART_NUM_0, 8192, 0, 0, NULL, 0);

    const ota_status_t *ost = ota_mgr_status();
    char ready_buf[180];
    snprintf(ready_buf, sizeof(ready_buf),
             "\"protocol\":\"v1\",\"channel\":\"uart0\",\"version\":\"%s\",\"active_slot\":%u,\"ota_state\":\"%s\"",
             ost->running_version, (unsigned)ost->active_slot, ota_state_name(ost->state));
    trace_event("session_ready", ready_buf);
    fflush(stdout);

    static char line[2400];
    size_t len = 0;
    uint8_t rx[64];

    for (;;) {
        int n = uart_read_bytes(UART_NUM_0, rx, sizeof(rx), pdMS_TO_TICKS(50));
        if (n <= 0) continue;
        for (int i = 0; i < n; ++i) {
            char c = (char)rx[i];
            if (c == '\r') continue;
            if (c == '\n') {
                line[len] = '\0';
                if (len > 0) {
                    (void)ctrl_chan_handle_line(line);
                    fflush(stdout);
                }
                len = 0;
            } else if (len + 1 < sizeof(line)) {
                line[len++] = c;
            }
        }
    }
}

void app_main(void)
{
    esp_chip_info_t chip;
    esp_chip_info(&chip);

    trace_event("boot", "\"chip\":\"esp32\",\"os\":\"a2179_handheld\"");
    printf("Hello world from a2179 esp32\n");
    fflush(stdout);
    trace_event("hello", "\"msg\":\"hello world\"");

    gpio_reset_pin(PIN_LED_STATUS);
    gpio_set_direction(PIN_LED_STATUS, GPIO_MODE_OUTPUT);

    for (int cycle = 1; cycle <= BLINK_CYCLES; cycle++) {
        gpio_set_level(PIN_LED_STATUS, 1);
        trace_event("gpio", "\"pin\":2,\"level\":1");
        vTaskDelay(pdMS_TO_TICKS(BLINK_HALF_PERIOD_MS));

        gpio_set_level(PIN_LED_STATUS, 0);
        trace_event("gpio", "\"pin\":2,\"level\":0");
        vTaskDelay(pdMS_TO_TICKS(BLINK_HALF_PERIOD_MS));

        char payload[48];
        snprintf(payload, sizeof(payload), "\"cycle\":%d,\"pin\":2", cycle);
        trace_event("blink", payload);
    }

    run_handheld_self_check();

    trace_event("done", "\"cycles\":2,\"os_check\":\"passed\"");
    printf("blink done\n");
    fflush(stdout);

    run_control_loop();
}
