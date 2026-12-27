/* SPDX-License-Identifier: Apache-2.0
 * Cortex-A53, EL3: stack, caches, a flat memory map, then main(). The port of FreeRTOS runs its tasks at EL3 too, as AMD's stand-alone software does. */
  .section .start, "ax"
  .global _start
_start:
  msr   daifset, #15
  mrs   x0, mpidr_el1
  and   x0, x0, #0xff
  cbnz  x0, .                                   /* only the first processor */
  ldr   x0, =__stack_top
  mov   sp, x0
  ldr   x0, =_freertos_vector_table
  msr   vbar_el3, x0
  mov   x0, #0xc3e                              /* interrupts and errors to EL3, lower levels have 64 bits, SMC allowed */
  msr   scr_el3, x0
  msr   cptr_el3, xzr                           /* floating point */
  mrs   x0, s3_1_c15_c2_1                       /* CPUECTLR.SMPEN: coherent with the other masters */
  orr   x0, x0, #0x40
  msr   s3_1_c15_c2_1, x0
  ldr   x0, =0xff44                             /* 0: not cacheable, 1: write-back, 2: device nGnRE */
  movk  x0, #0x04, lsl #16
  msr   mair_el3, x0
  ldr   x0, =0x80803520                         /* 4 GB, 4 KB granule, walks: write-back, inner shareable */
  msr   tcr_el3, x0
  ldr   x0, =page_table
  msr   ttbr0_el3, x0
  tlbi  alle3
  ic    iallu
  dsb   sy
  isb
  ldr   x0, =0x30c5183d                         /* MMU, data cache, instruction cache, stack alignment check */
  msr   sctlr_el3, x0
  isb
  ldr   x0, =__bss_start
  ldr   x1, =__bss_end
1: cmp  x0, x1
  b.hs  2f
  stp   xzr, xzr, [x0], #16
  b     1b
2:
  bl    main
  b     .

  .section .rodata, "a"
  .balign 32
page_table:                                     /* 1 GB each */
  .quad 0x00000000 | 0x745                      /* DRAM: normal, inner shareable, accessed */
  .quad 0x40000000 | 0x745
  .quad 0x80000000 | 0x40000000000449           /* programmable logic, registers: device, not executable */
  .quad 0xc0000000 | 0x40000000000449

  .section .vectors, "ax"
  .balign 2048
  .global _freertos_vector_table
.macro entry target
  .balign 128
  b \target
.endm
_freertos_vector_table:                         /* tasks use SP_EL0 at EL3: the first four; interrupt handlers SP_EL3: the second four */
  entry FreeRTOS_SWI_Handler
  entry FreeRTOS_IRQ_Handler
  entry fault
  entry fault
  entry fault
  entry FreeRTOS_IRQ_Handler
  entry fault
  entry fault
  .rept 8
  entry fault
  .endr
fault:
  mrs   x1, elr_el3
  mrs   x2, esr_el3
  mrs   x3, far_el3
  lsr   x0, x2, #26
  b     bsp_fault
