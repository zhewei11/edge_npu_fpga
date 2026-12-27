/* SPDX-License-Identifier: Apache-2.0 -- added to the default linker script: the NPU driver's static data (NPU_DMA) gets pages of its own, because
 * os_linux.c puts DMA memory in their place. */
SECTIONS
{
  npu_dma : ALIGN(0x10000)
  {
    __start_npu_dma = .;
    KEEP(*(npu_dma))
    . = ALIGN(0x10000);
    __stop_npu_dma = .;
  }
}
INSERT AFTER .data;
