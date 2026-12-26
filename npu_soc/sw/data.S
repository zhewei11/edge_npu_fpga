/* SPDX-License-Identifier: Apache-2.0 -- model and test image as linked data (MODEL, IMAGE from the command line) */
#ifdef __APPLE__
#define SYM(x) _##x
  .section __TEXT,__const
#else
#define SYM(x) x
  .section .rodata.model, "a"
#endif
  .globl SYM(model_data)
  .globl SYM(model_data_end)
  .globl SYM(test_image)
  .p2align 4
SYM(model_data):
  .incbin MODEL
SYM(model_data_end):
  .p2align 4
SYM(test_image):
  .incbin IMAGE
  .p2align 2
