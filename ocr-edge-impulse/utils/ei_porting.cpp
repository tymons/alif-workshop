#include "RTE_Components.h"
#include CMSIS_device_header

#include "ei_porting.hpp"


// Enable and start DWT cycle counter
static void dwt_start() {
    // TRCENA enables trace (needed for DWT->CYCCNT)
    if (!(DCB->DEMCR & DCB_DEMCR_TRCENA_Msk)) {
        DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
    }
    DWT->CYCCNT = 0;
    DWT->CTRL  |= DWT_CTRL_CYCCNTENA_Msk;
}

void ei_porting_init(void) {
    dwt_start();
}

static inline uint64_t cycles_to_us(uint64_t cycles) {
    return (cycles * 1000000ULL) / SystemCoreClock;
}

uint64_t ei_read_timer_us(void) {
    return cycles_to_us(static_cast<uint64_t>(DWT->CYCCNT));
}

uint64_t ei_read_timer_ms(void) {
    return ei_read_timer_us() / 1000ULL;
}

uint64_t ei_read_timer_us_strict(void) {
    return ei_read_timer_us();
}