#pragma once

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    bool connected;
    char client_id[24];
    char transport[16];
    char view[16];
    int running_app_idx;
    char running_app_id[24];
    bool game_active;
    char game_id[24];
    int32_t game_score;
    uint32_t game_level;
    uint32_t game_tick;
    char last_input[16];
    char last_output[192];
    uint32_t session_count;
    uint32_t sync_count;
} web_screen_state_t;

void web_screen_init(void);
const web_screen_state_t *web_screen_status(void);
const char *web_screen_last_error(void);

/* Connect/disconnect the virtual browser second screen over Wi-Fi / QEMU host bridge.
 * Never alters epd_ui screen or the program running on the mini e-ink screen. */
bool web_screen_connect(const char *client_id, const char *transport);
void web_screen_disconnect(void);

/* Switch the active view on the browser second screen: ide | programs | games | telemetry */
bool web_screen_set_view(const char *view);

/* Run/stop a stored program on the browser second screen (independent of e-ink app_dl_running). */
bool web_screen_run_program(int idx);
void web_screen_stop_program(void);

/* Launch/drive/stop a game on the browser second screen (independent of e-ink). */
bool web_screen_game_start(const char *game_id);
bool web_screen_game_input(const char *action, int32_t score_delta);
void web_screen_game_stop(void);

/* Keep running_app_idx coherent if a program slot is removed. */
void web_screen_on_program_removed(int removed_idx);
