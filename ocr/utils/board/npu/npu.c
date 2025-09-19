#include "RTE_Components.h"
#include CMSIS_device_header

#include <stdio.h>

#include "ethosu_driver.h"

#include "npu.h"

/* Ethos NPU driver instance. */
static struct ethosu_driver EthosDriver;

/*
  Ethos NPU interrupt handler.
*/
void ETHOS_U55_IRQHandler(void)
{
    ethosu_irq_handler(&EthosDriver);
    // SCB_InvalidateDCache(); // cache need to be invalidated if used
}

/**
 * @brief  Initialises the NPU IRQ
 **/
static void _arm_ethosu_npu_irq_init(void)
{
    const IRQn_Type ethosu_irqnum = (IRQn_Type)(NPULOCAL_IRQ_IRQn);

    /* Register the EthosU IRQ handler in our vector table.
     * Note, this handler comes from the EthosU driver */
    NVIC_DisableIRQ(ethosu_irqnum);
    NVIC_SetVector(ethosu_irqnum, (uint32_t)ETHOS_U55_IRQHandler);
    NVIC_ClearPendingIRQ(ethosu_irqnum);
    NVIC_EnableIRQ(ethosu_irqnum);

    NVIC_SetPriority(ethosu_irqnum, 0x60);
}

/*
  Initializes the Ethos NPU driver.
*/
int32_t npu_init(void)
{
    void *const ethos_base_addr = (void *)NPULOCAL_BASE;

    _arm_ethosu_npu_irq_init();

    /*  Initialize Ethos-U NPU driver. */
    if (ethosu_init(&EthosDriver,    /* Ethos-U device driver */
                    ethos_base_addr, /* Ethos-U base address  */
                    0,               /* Cache memory pointer  */
                    0,               /* Cache memory size     */
                    0,               /* Secure enable         */
                    1)               /* Privileged mode       */
    )
    {
        /* Failed to initialize Arm Ethos-U driver */
        return 1;
    }

    /* Get Ethos-U version */
    struct ethosu_driver_version driver_version;
    struct ethosu_hw_info hw_info;

    ethosu_get_driver_version(&driver_version);
    ethosu_get_hw_info(&EthosDriver, &hw_info);

    printf("Ethos-U version info:\r\n");
    printf("\tArch:       v%u.%u.%u\r\n",
           hw_info.version.arch_major_rev,
           hw_info.version.arch_minor_rev,
           hw_info.version.arch_patch_rev);
    printf("\tDriver:     v%u.%u.%u\r\n",
           driver_version.major,
           driver_version.minor,
           driver_version.patch);
    printf("\tMACs/cc:    %u \r\n", (uint32_t)(1 << hw_info.cfg.macs_per_cc));
    printf("\tCmd stream: v%u\r\n", hw_info.cfg.cmd_stream_version);

    printf("Ethos base NPULOCAL_BASE=0x%08lX init_base=0x%08lX\r\n",
        (unsigned long)NPULOCAL_BASE, (unsigned long)ethos_base_addr);

    return 0;
}