/* SPDX-License-Identifier: Apache-2.0
 * Cortex-R5F: stacks, memory map (MPU), caches, floating point, then main(). */
  .syntax unified
  .arm
  .section .vectors, "ax"
  .global _freertos_vector_table
_freertos_vector_table:
  ldr   pc, =_start
  ldr   pc, =undefined
  ldr   pc, =FreeRTOS_SWI_Handler
  ldr   pc, =prefetch_abort
  ldr   pc, =data_abort
  nop
  ldr   pc, =FreeRTOS_IRQ_Handler
  ldr   pc, =fiq
  .ltorg

  .section .start, "ax"
  .global _start
_start:
  cpsid if
  mrc   p15, 0, r0, c1, c0, 0                   /* caches, MPU off; vectors at 0 */
  bic   r0, r0, #0x3000
  bic   r0, r0, #0x5
  bic   r0, r0, #0x40000000                     /* exceptions in ARM state */
  dsb
  mcr   p15, 0, r0, c1, c0, 0
  isb
  cps   #0x12                                   /* IRQ */
  ldr   sp, =__irq_stack_top
  cps   #0x17                                   /* abort */
  ldr   sp, =__fault_stack_top
  cps   #0x1b                                   /* undefined */
  ldr   sp, =__fault_stack_top
  cps   #0x13                                   /* supervisor: interrupt handlers, main() */
  ldr   sp, =__stack_top

  mov   r0, #0
  mcr   p15, 0, r0, c7, c5, 0                   /* invalidate the instruction cache, branch prediction, data cache */
  mcr   p15, 0, r0, c7, c5, 6
  mcr   p15, 0, r0, c15, c5, 0
  ldr   r1, =mpu_map
  mov   r2, #0
1: ldm  r1!, {r3, r4, r5}
  mcr   p15, 0, r2, c6, c2, 0                   /* region number, base, size, access */
  mcr   p15, 0, r3, c6, c1, 0
  mcr   p15, 0, r5, c6, c1, 4
  mcr   p15, 0, r4, c6, c1, 2
  add   r2, r2, #1
  cmp   r2, #16
  blo   1b
  mrc   p15, 0, r0, c1, c0, 2                   /* floating point */
  orr   r0, r0, #0xf00000
  mcr   p15, 0, r0, c1, c0, 2
  isb
  mov   r0, #0x40000000
  vmsr  fpexc, r0

  mrc   p15, 0, r0, c1, c0, 0                   /* MPU, caches, branch prediction */
  orr   r0, r0, #0x1800
  orr   r0, r0, #0x5
  dsb
  mcr   p15, 0, r0, c1, c0, 0
  isb
  ldr   r0, =__bss_start                        /* DRAM, then the tightly coupled memory */
  ldr   r1, =__bss_end
  bl    clear
  ldr   r0, =__tcm_bss_start
  ldr   r1, =__tcm_bss_end
  bl    clear
  ldr   r0, =main
  blx   r0
  b     .
clear:
  mov   r2, #0
2: cmp  r0, r1
  strlo r2, [r0], #4
  blo   2b
  bx    lr

undefined:
  mov   r0, #1
  sub   r1, lr, #4
  mov   r2, #0
  mov   r3, #0
  b     report
prefetch_abort:
  mov   r0, #3
  sub   r1, lr, #4
  mrc   p15, 0, r2, c5, c0, 1
  mrc   p15, 0, r3, c6, c0, 2
  b     report
data_abort:
  mov   r0, #4
  sub   r1, lr, #8
  mrc   p15, 0, r2, c5, c0, 0
  mrc   p15, 0, r3, c6, c0, 0
  b     report
fiq:
  mov   r0, #7
  mov   r1, lr
  mov   r2, #0
  mov   r3, #0
report:
  ldr   r4, =bsp_fault
  bx    r4
  .ltorg

  .balign 4
.macro region base, log2, access, attributes
  .word \base, ((\log2 - 1) << 1 | 1), (\access << 8 | \attributes)
.endm
mpu_map:                                        /* a later region wins. attributes: TEX << 3 | S << 2 | C << 1 | B; 0x05: shared device, 0x0b: write-back, write-allocate, 0x08: not cacheable */
  region 0x00000000, 32, 0x13, 0x05             /* registers, programmable logic: no instructions */
  region 0x00000000, 18, 0x03, 0x08             /* tightly coupled memory */
  region 0x60000000, 29, 0x03, 0x0b             /* DRAM */
  region 0x67f00000, 20, 0x13, 0x0c             /* shared with Linux (BSP_LINK): neither cache sees the other one, so not cacheable, and shareable for the barriers */
  region 0x67f80000, 19, 0x15, 0x0c             /* the half that Linux writes: read-only */
  region 0x7ff00000, 20, 0x10, 0x0c             /* the memory of the PMU firmware: no access */
  .rept 10
  .word 0, 0, 0
  .endr
