#pragma once

#include <cstdint>

void porting_init();


uint64_t read_timer_ms(void);
uint64_t read_timer_us(void);
uint64_t read_timer_us_strict(void);