#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One UART line: A2179TRACE {json}
 * payload_json is a JSON object body without the surrounding braces, or NULL.
 * Example: trace_event("gpio", "\"pin\":2,\"level\":1");
 */
void trace_event(const char *event, const char *payload_json);

#ifdef __cplusplus
}
#endif
