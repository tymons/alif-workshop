#ifndef UART_H
#define UART_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

void uart_callback(uint32_t event);

#ifdef __cplusplus
}
#endif

#endif // UART_H