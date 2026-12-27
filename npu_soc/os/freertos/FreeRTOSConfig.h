/* SPDX-License-Identifier: Apache-2.0
 * FreeRTOS on a Cortex-A53 (EL3, as AMD's stand-alone software) or a Cortex-R5F of a Zynq UltraScale+. Everything is allocated statically. */
#ifndef FREERTOS_CONFIG_H
#define FREERTOS_CONFIG_H
#ifdef __aarch64__
#define configINTERRUPT_CONTROLLER_BASE_ADDRESS         0xF9010000UL
#define configINTERRUPT_CONTROLLER_CPU_INTERFACE_OFFSET 0x10000UL
#else
#define configINTERRUPT_CONTROLLER_BASE_ADDRESS         0xF9000000UL
#define configINTERRUPT_CONTROLLER_CPU_INTERFACE_OFFSET 0x1000UL
#endif
#define configUNIQUE_INTERRUPT_PRIORITIES       32
#define configMAX_API_CALL_INTERRUPT_PRIORITY   18              /* interrupts above it (smaller number) are never masked, and must not call FreeRTOS */
#define configTICK_RATE_HZ                      1000
#define configTICK_TYPE_WIDTH_IN_BITS           TICK_TYPE_WIDTH_32_BITS
#define configMAX_PRIORITIES                    8
#define configMINIMAL_STACK_SIZE                256             /* words */
#define configMAX_TASK_NAME_LEN                 12
#define configUSE_PREEMPTION                    1
#define configUSE_TIME_SLICING                  1
#define configUSE_IDLE_HOOK                     1               /* sleeps until the next interrupt */
#define configUSE_TICK_HOOK                     0
#define configUSE_TASK_NOTIFICATIONS            1
#define configTASK_NOTIFICATION_ARRAY_ENTRIES   2               /* 0: periodic task; 1: NPU */
#define configUSE_TASK_FPU_SUPPORT              2               /* every task has floating-point registers */
#define configSUPPORT_STATIC_ALLOCATION         1
#define configKERNEL_PROVIDED_STATIC_MEMORY     1
#define configSUPPORT_DYNAMIC_ALLOCATION        0
#define configUSE_MUTEXES                       0
#define configUSE_TIMERS                        0
#define configUSE_TRACE_FACILITY                0
#define configUSE_NEWLIB_REENTRANT              0               /* only the application's task uses the C library's allocator and printf */
#define INCLUDE_vTaskDelay                      1
#define INCLUDE_vTaskDelete                     1
#define INCLUDE_vTaskSuspend                    1
#define INCLUDE_xTaskGetCurrentTaskHandle       1
#ifndef __ASSEMBLER__
#include <string.h>                                             /* port.c of the Cortex-A53 calls memset() */
void bsp_tick_start(void);
void bsp_tick_clear(void);
void bsp_stop(const char *file, int line);
#endif
#define configSETUP_TICK_INTERRUPT              bsp_tick_start
#define configCLEAR_TICK_INTERRUPT              bsp_tick_clear
#ifdef OS_ASSERT                                                /* a test build: the kernel checks how it is used */
#define configASSERT(x)                         if (!(x)) bsp_stop(__FILE__, __LINE__)
#define configCHECK_FOR_STACK_OVERFLOW          2
#endif
#endif
