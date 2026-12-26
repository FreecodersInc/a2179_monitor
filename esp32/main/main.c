#include <stdio.h>

#include "driver/gpio.h"
#include "esp_chip_info.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "trace.h"

#define BLINK_GPIO GPIO_NUM_2
#define BLINK_HALF_PERIOD_MS 500
#define BLINK_CYCLES 4

void app_main(void)
{
    esp_chip_info_t chip;
    esp_chip_info(&chip);

    trace_event("boot", "\"chip\":\"esp32\"");
    printf("Hello world from a2179 esp32\n");
    fflush(stdout);
    trace_event("hello", "\"msg\":\"hello world\"");

    gpio_reset_pin(BLINK_GPIO);
    gpio_set_direction(BLINK_GPIO, GPIO_MODE_OUTPUT);

    for (int cycle = 1; cycle <= BLINK_CYCLES; cycle++) {
        gpio_set_level(BLINK_GPIO, 1);
        trace_event("gpio", "\"pin\":2,\"level\":1");
        vTaskDelay(pdMS_TO_TICKS(BLINK_HALF_PERIOD_MS));

        gpio_set_level(BLINK_GPIO, 0);
        trace_event("gpio", "\"pin\":2,\"level\":0");
        vTaskDelay(pdMS_TO_TICKS(BLINK_HALF_PERIOD_MS));

        char payload[48];
        snprintf(payload, sizeof(payload), "\"cycle\":%d,\"pin\":2", cycle);
        trace_event("blink", payload);
    }

    trace_event("done", "\"cycles\":4");
    printf("blink done\n");
    fflush(stdout);
}
