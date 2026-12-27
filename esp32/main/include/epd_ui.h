#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "sensors.h"

#define EPD_WIDTH   296
#define EPD_HEIGHT  128
#define EPD_FB_SIZE ((EPD_WIDTH * EPD_HEIGHT) / 8) /* 4736 bytes */

typedef enum {
    UI_SCREEN_HOME = 0,
    UI_SCREEN_SENSORS,
    UI_SCREEN_PERIPHERALS,
    UI_SCREEN_APPS,
    UI_SCREEN_OTA,
    UI_SCREEN_COUNT
} ui_screen_t;

void epd_ui_init(void);
void epd_ui_set_screen(ui_screen_t screen);
ui_screen_t epd_ui_get_screen(void);
const char *epd_ui_screen_name(ui_screen_t screen);
int epd_ui_get_cursor(void);

void epd_ui_on_encoder(int32_t delta);
void epd_ui_on_button(button_id_t btn);

/* Renders the active screen into the 296x128 1-bit framebuffer and returns pixel count set */
uint32_t epd_ui_render(void);
/* Emits the current framebuffer as a compact A2179TRACE epd_frame event */
bool epd_ui_emit_trace_frame(void);

const uint8_t *epd_ui_framebuffer(void);
bool epd_ui_get_pixel(int x, int y);
uint32_t epd_ui_frame_count(void);

/* Native program drawing surface on the mini e-ink framebuffer.
 * While a native program owns the screen, OS redraws leave its pixels alone. */
void epd_ui_native_acquire(void);
void epd_ui_native_release(void);
bool epd_ui_native_owns_screen(void);
void epd_ui_native_clear(int black);
void epd_ui_native_pixel(int x, int y, int black);
void epd_ui_native_rect(int x, int y, int w, int h, int fill);
void epd_ui_native_text(int x, int y, const char *s);
/* Push the framebuffer to the panel and emit an epd_frame trace. */
void epd_ui_native_flush(void);
uint32_t epd_ui_pixel_count(void);
