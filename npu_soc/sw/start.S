/* SPDX-License-Identifier: Apache-2.0 -- reset entry: the whole program already sits in on-chip RAM */
  .section .text.start, "ax"
  .globl _start
_start:
  .option push
  .option norelax
  la gp, __global_pointer$
  .option pop
  la sp, _fstack
  la t0, trap
  csrw mtvec, t0
  la a0, _fdata            /* initialised data is copied so that a warm reset starts clean */
  la a1, _edata
  la a2, _fdata_rom
1: bgeu a0, a1, 2f
  lw a3, 0(a2)
  sw a3, 0(a0)
  addi a0, a0, 4
  addi a2, a2, 4
  j 1b
2: la a0, _fbss
  la a1, _ebss
3: bgeu a0, a1, 4f
  sw zero, 0(a0)
  addi a0, a0, 4
  j 3b
4: la s0, __init_array_start  /* C++ static constructors */
  la s1, __init_array_end
6: bgeu s0, s1, 7f
  lw t0, 0(s0)
  jalr t0
  addi s0, s0, 4
  j 6b
7: call app_main
5: j 5b
  .align 4
trap:
  csrr a0, mcause
  csrr a1, mepc
  call plat_trap
  j trap
