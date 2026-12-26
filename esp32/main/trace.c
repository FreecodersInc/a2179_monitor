#include "trace.h"

#include <stdio.h>

#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

static uint32_t s_seq = 0;
static SemaphoreHandle_t s_lock;

void trace_event(const char *event, const char *payload_json)
{
    if (s_lock == NULL) {
        s_lock = xSemaphoreCreateMutex();
    }
    if (s_lock != NULL) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    s_seq++;
    int64_t t_us = esp_timer_get_time();
    if (payload_json != NULL && payload_json[0] != '\0') {
        printf("A2179TRACE {\"v\":1,\"seq\":%lu,\"t_us\":%lld,\"src\":\"fw\",\"event\":\"%s\",%s}\n",
               (unsigned long)s_seq, (long long)t_us, event, payload_json);
    } else {
        printf("A2179TRACE {\"v\":1,\"seq\":%lu,\"t_us\":%lld,\"src\":\"fw\",\"event\":\"%s\"}\n",
               (unsigned long)s_seq, (long long)t_us, event);
    }
    fflush(stdout);
    if (s_lock != NULL) {
        xSemaphoreGive(s_lock);
    }
}
