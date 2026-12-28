/* SPDX-License-Identifier: Apache-2.0 -- FreeRTOS firmware for a Cortex-R5F (split mode: 2 x 64 KB of tightly coupled memory).
 * FreeRTOS, interrupt handlers, the NPU's hooks and the streaming engine are in this memory: other tasks cannot push them out of the cache. */
ENTRY(_start)
MEMORY
{
  ATCM (rwx) : ORIGIN = 0x00000000, LENGTH = 64K
  BTCM (rw)  : ORIGIN = 0x00020000, LENGTH = 64K
  DRAM (rwx) : ORIGIN = 0x60000000, LENGTH = 127M       /* then 1 MB shared with Linux: BSP_LINK in bsp.h */
}
SECTIONS
{
  /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) }          /* tables for C++ exceptions, which this firmware does not use; they cannot span TCM and DRAM */
  __exidx_start = 0; __exidx_end = 0;
  .tcm_text : {
    KEEP(*(.vectors)) *(.start)
    *tasks.c.o(.text .text.* .rodata .rodata.*) *list.c.o(.text .text.*) *FreeRTOS-Kernel*port.c.o(.text .text.* .rodata .rodata.*) *portASM.S.o(.text .text.*)
    *os_freertos.c.o(.text .text.*) *bsp.c.o(.text .text.*) *stream.c.o(.text .text.*) *libc.a:*memcpy*(.text .text.*) *libc.a:*memcmp*(.text .text.*)
    *app.cc.o(.text.*loop_hop*) *link_r5.cc.o(.text .text.*)
    . = ALIGN(8);
  } > ATCM
  .tcm_data : { *tasks.c.o(.data .data.*) *port.c.o(.data .data.*) *bsp.c.o(.data .data.*) . = ALIGN(8); } > BTCM
  .tcm_bss (NOLOAD) : ALIGN(16) { __tcm_bss_start = .; *(.tcm_bss) *tasks.c.o(.bss .bss.*) *port.c.o(.bss .bss.*) *bsp.c.o(.bss .bss.*) *link_r5.cc.o(.bss .bss.*) . = ALIGN(8); __tcm_bss_end = .; } > BTCM
  .tcm_stacks (NOLOAD) : ALIGN(16) { . += 0x100; __irq_stack_top = .; . += 0x100; __fault_stack_top = .; . += 0x2000; __stack_top = .; } > BTCM
  .text : ALIGN(64) { __image_start = .; *(.text .text.*) *(.rodata .rodata.*) . = ALIGN(16); } > DRAM
  .init_array : { __init_array_start = .; KEEP(*(SORT(.init_array.*) .init_array)) __init_array_end = .; } > DRAM
  .data : ALIGN(64) { *(.data .data.*) . = ALIGN(64); } > DRAM
  npu_dma : ALIGN(64) { __start_npu_dma = .; KEEP(*(npu_dma)) . = ALIGN(64); __stop_npu_dma = .; __image_end = .; } > DRAM
  .bss (NOLOAD) : ALIGN(64) { __bss_start = .; *(.bss .bss.* COMMON) . = ALIGN(64); __bss_end = .; } > DRAM
  __heap_start = .;
  __heap_end = ORIGIN(DRAM) + LENGTH(DRAM);
}
