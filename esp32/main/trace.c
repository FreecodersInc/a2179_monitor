#include "trace.h"

#include <stdio.h>

#ifdef ESP_PLATFORM
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
static SemaphoreHandle_t s_lock;
#endif

static uint32_t s_seq = 0;

uint32_t trace_get_seq(void)
{
    return s_seq;
}

void trace_reset_for_test(void)
{
    s_seq = 0;
}

void trace_event(const char *event, const char *payload_json)
{
#ifdef ESP_PLATFORM
    if (s_lock == NULL) {
        s_lock = xSemaphoreCreateMutex();
    }
    if (s_lock != NULL) {
        xSemaphoreTake(s_lock, portMAX_DELAY);
    }
    int64_t t_us = esp_timer_get_time();
#else
    int64_t t_us = (int64_t)(s_seq + 1) * 1000LL;
#endif
    s_seq++;
    if (payload_json != NULL && payload_json[0] != '\0') {
        printf("A2179TRACE {\"v\":1,\"seq\":%lu,\"t_us\":%lld,\"src\":\"fw\",\"event\":\"%s\",%s}\n",
               (unsigned long)s_seq, (long long)t_us, event, payload_json);
    } else {
        printf("A2179TRACE {\"v\":1,\"seq\":%lu,\"t_us\":%lld,\"src\":\"fw\",\"event\":\"%s\"}\n",
               (unsigned long)s_seq, (long long)t_us, event);
    }
    fflush(stdout);
#ifdef ESP_PLATFORM
    if (s_lock != NULL) {
        xSemaphoreGive(s_lock);
    }
#endif
}
