/* SPDX-License-Identifier: Apache-2.0 -- everything in the on-chip memory (npu_tcm) */
ENTRY(_start)
INCLUDE generated/regions.ld
SECTIONS
{
  .text : { *(.text.start) *(.text .text.*) . = ALIGN(4); } > sram
  .rodata : ALIGN(16) { *(.rodata .rodata.* .srodata .srodata.*) . = ALIGN(4);
    __init_array_start = .; KEEP(*(SORT(.init_array.*) .init_array)) __init_array_end = .; } > sram
  _fdata_rom = LOADADDR(.data);
  .data : ALIGN(4) { _fdata = .; *(.data .data.*) __global_pointer$ = . + 0x400; *(.sdata .sdata.*) . = ALIGN(4); _edata = .; } > sram AT > sram
  .bss (NOLOAD) : ALIGN(16) { _fbss = .; *(.sbss .sbss.* .bss .bss.* COMMON) . = ALIGN(4); _ebss = .; } > sram
  end = .;
  _end = .;
  _fstack = ORIGIN(sram) + TCM_SIZE;   /* the bus region is 1 MiB, the memory itself may be smaller */
  ASSERT(_ebss + 8K <= _fstack, "on-chip memory full: less than 8 KiB left for the stack")
  /DISCARD/ : { *(.eh_frame .eh_frame.* .comment .riscv.attributes .note.*) }
}
