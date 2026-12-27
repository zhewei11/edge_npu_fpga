/* SPDX-License-Identifier: Apache-2.0 -- FreeRTOS firmware for a Cortex-A53: everything in DRAM (bsp.h) */
ENTRY(_start)
SECTIONS
{
  . = 0x60000000;
  .text : { __image_start = .; *(.start) *(.vectors) *(.text .text.*) *(.rodata .rodata.*) . = ALIGN(16); }
  .init_array : { __init_array_start = .; KEEP(*(SORT(.init_array.*) .init_array)) __init_array_end = .; }
  .data : ALIGN(64) { *(.data .data.*) . = ALIGN(64); }
  npu_dma : ALIGN(64) { __start_npu_dma = .; KEEP(*(npu_dma)) . = ALIGN(64); __stop_npu_dma = .; __image_end = .; }
  .bss (NOLOAD) : ALIGN(64) { __bss_start = .; *(.bss .bss.* COMMON) . = ALIGN(64); __bss_end = .; }
  .stack (NOLOAD) : { . += 0x4000; __stack_top = .; }
  __heap_start = .;
  __heap_end = 0x68000000;
}
