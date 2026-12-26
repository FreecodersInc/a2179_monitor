#pragma once

#include <stdint.h>

void trace_event(const char *event, const char *payload_json);
uint32_t trace_get_seq(void);
void trace_reset_for_test(void);
