/* Check 2: read buttons and the rotary encoder. */
#include "hos_abi.h"

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    uint32_t back = api->button_presses(HOS_BTN_BACK);
    uint32_t action = api->button_presses(HOS_BTN_ACTION);
    uint32_t encsw = api->button_presses(HOS_BTN_ENC_SW);
    int32_t pos = api->encoder_position();
    api->log_int("back_presses", (int32_t)back);
    api->log_int("action_presses", (int32_t)action);
    api->log_int("enc_sw_presses", (int32_t)encsw);
    api->log_int("encoder_pos", pos);
    api->log_int("action_down", api->button_pressed(HOS_BTN_ACTION));
    return (int)(back + action + encsw);
}
