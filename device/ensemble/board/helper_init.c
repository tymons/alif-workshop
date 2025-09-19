#include "RTE_Components.h"
#include CMSIS_device_header

#include <string.h>
#include <stdio.h>

#include "board_config.h"
#include "uart_tracelib.h"
#include "uart_handler.h"
#include "fault_handler.h"
#include "se_services_port.h"

#include "ext/ext_init.h"
#include "power_management/power_management.h"
#include "npu/npu.h"
#include "display/disp.h"
#include "camera/camera.h"

#include "aipl_dave2d.h"
#include "dave_cfg.h"
#include "dave_d0lib.h"

#include "helper_init.h"



#define VECTOR_TABLE_SIZE   496
#define D1_HEAP_SIZE 0x00170000

static VECTOR_TABLE_Type VectorTable[VECTOR_TABLE_SIZE] __attribute__((aligned (2048))) __attribute__((section (".bss.noinit.ram_vectors")));
static uint8_t d0_heap[D1_HEAP_SIZE] __attribute__((section(".bss.video_mem_heap")));

/**
 * @brief Copies the vector table from its current location to RAM and updates the VTOR register.
 *
 * This function checks if the vector table is already located in RAM. If not, it copies the vector
 * table from its current location (pointed to by the SCB->VTOR register) to the RAM-based vector
 * table. After copying, it ensures memory synchronization using data memory barriers (DMB and DSB)
 * and updates the VTOR register to point to the new vector table in RAM.
 *
 */
void _init_copy_vector_table_to_ram()
{
    if (SCB->VTOR == (uint32_t) VectorTable) {
        return;
    }
    memcpy(VectorTable, (const void *) SCB->VTOR, sizeof VectorTable);
    __DMB();
    // Set the new vector table into use.
    SCB->VTOR = (uint32_t) VectorTable;
    __DSB();
}


/**
 * @brief Initializes the system clocks by enabling the required clock sources.
 *
 * This function enables the 100MHz clock and the high-frequency oscillator (HFOSC)
 * using the SERVICES_clocks_enable_clock function. If an error occurs while enabling
 * either of the clocks, an error message is printed to the console, and the function
 * returns without completing the initialization.
 *
 * @note This function assumes that the SERVICES_clocks_enable_clock function and
 *       the required clock identifiers (CLKEN_CLK_100M, CLKEN_HFOSC) are properly
 *       defined and accessible.
 */
void _init_clock(void)
{
    uint32_t service_error_code = 0;
    /* Enable Clocks */
    uint32_t error_code = SERVICES_clocks_enable_clock(se_services_s_handle, CLKEN_CLK_100M, true, &service_error_code);
    if (error_code || service_error_code)
    {
        printf("SE: 100MHz clock enable error_code=%u se_error_code=%u\r\n", error_code, service_error_code);
        return;
    }

    error_code = SERVICES_clocks_enable_clock(se_services_s_handle, CLKEN_HFOSC, true, &service_error_code);
    if (error_code || service_error_code)
    {
        printf("SE: HFOSC enable error_code=%u se_error_code=%u\r\n", error_code, service_error_code);
        return;
    }
}
/**
 * @brief Enables the CPU instruction cache (I-Cache) and data cache (D-Cache).
 *
 * This function enables the instruction cache and data cache of the CPU
 * to improve performance by reducing memory access latency. It uses
 * the SCB (System Control Block) functions to activate the respective caches.
 */

static void CpuCacheEnable(void)
{
    /* Enable I-Cache */
    SCB_EnableICache();

    /* Enable D-Cache */
    SCB_EnableDCache();
}

static void CpuCacheDisable(void)
{
    /* Disable I-Cache */
    SCB_DisableICache();

    /* Disable D-Cache */
    SCB_DisableDCache();
}

/**
/**
 * @file helper_init.c
 * @brief This file contains utility functions for initializing helper components
 *        used in the project.
 */
void initialize_platform(bool npu_enabled) {
    /* Needed for EthosU and NPU to register handler */
    _init_copy_vector_table_to_ram();

    /* Apply pin configuration */
    board_pins_config();

    /* Initialize GPIOS */
    board_gpios_config();

    /* Initialize the SE services */
    se_services_port_init();

    /* Initialize clocks */
    _init_clock();

    /* Initialize external devices I/Os */
    ext_init();

    /* Enable MIPI power */
    init_power_management();

    // Use common_app_utils for printing
    tracelib_init(NULL, uart_callback);
    fault_dump_enable(true);

    /* Initialize Ethos NPU */
    if (npu_enabled) {
        npu_init();
    }

    /* Cache enable */
    CpuCacheDisable();

    /* Camera init - critical for demo */
    int32_t ret = camera_init();
    if (ret != ARM_DRIVER_OK) {
        printf("Error: Camera init failed %d.\r\n", ret);
        __BKPT(0);
    }

    /* Initialize D/AVE D0 heap */
    if (!d0_initheapmanager(d0_heap, sizeof(d0_heap), d0_mm_fixed_range, NULL, 0, 0, d0_mm_fixed_range, d0_ma_unified)) {
        printf("\r\nError: Heap manager initialization failed\n");
        __BKPT(0);
    }

    // Initialize D/AVE2D
    if (aipl_dave2d_init() != D2_OK) {
        printf("\r\nError: D/AVE2D initialization falied\n");
        __BKPT(0);
    }

    ret = display_init();
    if (ret != ARM_DRIVER_OK) {
        printf("\r\nError: Disaply initialization falied\n");
        __BKPT(2);
    }

}