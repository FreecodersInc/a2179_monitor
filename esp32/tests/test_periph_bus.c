/* Host harness for the peripheral bus verification suite. */
#include <stdio.h>
#include "periph_mgr.h"
#include "sensors.h"
#include "periph_drv.h"

int main(void)
{
    periph_mgr_init();
    sensors_init();
    int fails = periph_check_run();
    return fails == 0 ? 0 : 1;
}
