/* Check 5: C + inline Xtensa assembler compute.
 * Uses rsr.ccount, mull, add, slli and xor executed as native Xtensa code. */
#include "hos_abi.h"

static uint32_t asm_mix(uint32_t a, uint32_t b)
{
    uint32_t prod, shifted, out;
    __asm__ volatile ("mull %0, %1, %2" : "=a"(prod) : "a"(a), "a"(b));
    __asm__ volatile ("slli %0, %1, 3" : "=a"(shifted) : "a"(a));
    __asm__ volatile ("add %0, %1, %2" : "=a"(out) : "a"(prod), "a"(shifted));
    __asm__ volatile ("xor %0, %0, %1" : "+a"(out) : "a"(b));
    return out;
}

int entry(const hos_api_t *api, void *ctx)
{
    (void)ctx;
    uint32_t c0, c1;
    __asm__ volatile ("rsr.ccount %0" : "=a"(c0));
    uint32_t acc = 0;
    for (uint32_t i = 1; i <= 10; ++i) {
        acc += asm_mix(i, 7);
    }
    __asm__ volatile ("rsr.ccount %0" : "=a"(c1));
    /* expected: sum_{i=1..10} ((i*7) + (i<<3)) ^ 7 = 813 */
    api->log_int("asm_result", (int32_t)acc);
    api->log_int("ccount_delta", (int32_t)(c1 - c0));
    api->screen_clear(0);
    api->screen_text(8, 8, "ASM RESULT 813");
    api->screen_flush();
    return acc == 813u ? 0 : 5;
}
