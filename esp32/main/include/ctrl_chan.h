#pragma once

#include <stdbool.h>

typedef enum {
    CTRL_OK = 0,
    CTRL_ERR,
    CTRL_QUIT,
} ctrl_result_t;

/* Initialise the external control channel (resets virtual input state). */
void ctrl_chan_init(void);

/* Parse and execute one newline-stripped command line.
 * Updates virtual bus responders / inputs, exercises the real OS drivers,
 * re-renders the EPD framebuffer, and emits A2179TRACE ctrl_ack + epd_frame. */
ctrl_result_t ctrl_chan_handle_line(const char *line);
