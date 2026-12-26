# Copyright 2026 EPFL
# Copyright 2026 edge_npu_fpga contributors
# Licensed under the Apache License, Version 2.0, see LICENSE for details.
# SPDX-License-Identifier: Apache-2.0
#
# X-HEEP configuration for the X-HEEP + NVDLA nv_small SoC (edge_npu_fpga).
# Derived from configs/general.py of X-HEEP (https://github.com/x-heep/x-heep). Differences:
#   * CPU cv32e40p (RV32IMC + Zicsr, the 4-stage core; faster than cv32e20 for the
#     MTCNN pre/post-processing done on the MCU)
#   * 8 x 32 KiB SRAM (code 128 KiB / data 128 KiB): the NVDLA firmware + app need ~100 KiB
#   * Ext_peripheral window enlarged to 256 KiB at 0x200C0000: NVDLA CSB space is 16-bit
#     word addressed (paddr[17:2]), so the window must be 256 KiB and 256 KiB aligned
#   * ext_slaves region (0xC0000000) = NVDLA tensor memory (2 MiB, mirrored inside 1 GiB)
#
#   make -C third_party/x-heep mcu-gen X_HEEP_CFG=../../configs/xheep_nvdla.py

from xheep import XHeep
from address_map.address_map import AddressMap
from address_map.address_region import AddressRegion
from cpu.cv32e40p import cv32e40p
from bus_type import BusType
from debug_ss.debug_ss import DebugSS
from memory_ss.memory_ss import MemorySS
from memory_ss.linker_section import LinkerSection
from peripherals.base_peripherals import (
    SOC_ctrl,
    Bootrom,
    SPI_flash,
    W25Q128JW_Controller,
    DMA,
    Power_manager,
    RV_timer_ao,
    Fast_intr_ctrl,
    Ext_peripheral,
    Pad_control,
    GPIO_ao,
)
from peripherals.user_peripherals import (
    RV_plic,
    SPI_host,
    GPIO,
    I2C,
    RV_timer,
    SPI2,
    I2S,
    UART,
)
from linker_script.linker_script import LinkerScript
from interrupts.interrupts import Interrupts
from peripherals.peripheral_domain import PeripheralDomain

NVDLA_CSB_OFFSET = 0x000C0000  # -> 0x200C0000
NVDLA_CSB_SIZE = 0x00040000  # 256 KiB
DLA_MEM_BASE = 0xC0000000


def config():
    system = XHeep()
    system.set_bus_type(BusType.NtoM)
    system.set_cpu(cv32e40p())

    memory_ss = MemorySS()
    memory_ss.add_ram_banks([32] * 8)
    memory_ss.add_linker_section(LinkerSection.by_size("code", 0, 0x00020000))
    memory_ss.add_linker_section(LinkerSection("data", 0x00020000, None))
    system.set_memory_ss(memory_ss)

    system.set_linker_script_config(LinkerScript(stack_size=0x4000, heap_size=0x1000))
    system.set_debug_ss(DebugSS(has_spi_slave=1))

    address_map = AddressMap()
    address_map.add_region(AddressRegion("debug", start_address=0x10000000, length=0x00100000))
    address_map.add_region(
        AddressRegion("base_peripheral_domain", start_address=0x20000000, length=0x00100000))
    address_map.add_region(
        AddressRegion("user_peripheral_domain", start_address=0x30000000, length=0x00100000))
    address_map.add_region(AddressRegion("flash_mem", start_address=0x40000000, length=0x01000000))
    address_map.add_region(AddressRegion("serial_link", start_address=0x50000000, length=0x01000000))
    address_map.add_region(AddressRegion("ext_slaves", start_address=DLA_MEM_BASE, length=0x40000000))
    system.set_address_map(address_map)

    base = PeripheralDomain(name="base_peripheral_domain")
    user = PeripheralDomain(name="user_peripheral_domain")

    base.add_peripheral(SOC_ctrl(0x00000000))
    base.add_peripheral(Bootrom(0x00010000))
    base.add_peripheral(SPI_flash(0x00020000, 0x00008000))
    base.add_peripheral(W25Q128JW_Controller(0x00029000, 0x00007000, cache="yes"))
    base.add_peripheral(DMA(address=0x30000, length=0x10000, num_channels=4,
                            num_master_ports=2, num_channels_per_master_port=2))
    base.add_peripheral(Power_manager(0x00040000))
    base.add_peripheral(RV_timer_ao(0x00050000))
    base.add_peripheral(Fast_intr_ctrl(0x00060000))
    base.add_peripheral(Pad_control(0x00080000))
    base.add_peripheral(GPIO_ao(0x00090000))
    base.add_peripheral(Ext_peripheral(NVDLA_CSB_OFFSET, NVDLA_CSB_SIZE))  # NVDLA CSB

    user.add_peripheral(RV_plic(0x00000000))
    user.add_peripheral(SPI_host(0x00010000))
    user.add_peripheral(GPIO(0x00020000))
    user.add_peripheral(I2C(0x00030000))
    user.add_peripheral(RV_timer(0x00040000))
    user.add_peripheral(SPI2(0x00050000))
    user.add_peripheral(I2S(0x00070000))
    user.add_peripheral(UART(0x00080000))

    system.add_peripheral_domain(base)
    system.add_peripheral_domain(user)

    # Same PLIC map as configs/general.py (52 used lines -> 12 external lines).
    # NVDLA's interrupt uses the fast interrupt controller input (intr_ext_peripheral_i,
    # FIC bit 15 / mcause 31), not the PLIC.
    names = (["null_intr"]
             + ["uart_intr_" + s for s in ("tx_watermark", "rx_watermark", "tx_empty", "rx_overflow",
                                           "rx_frame_err", "rx_break_err", "rx_timeout", "rx_parity_err")]
             + [f"gpio_intr_{i}" for i in range(8, 32)]
             + ["intr_fmt_watermark", "intr_rx_watermark", "intr_fmt_overflow", "intr_rx_overflow",
                "intr_nak", "intr_scl_interference", "intr_sda_interference", "intr_stretch_timeout",
                "intr_sda_unstable", "intr_trans_complete", "intr_tx_empty", "intr_tx_nonempty",
                "intr_tx_overflow", "intr_acq_overflow", "intr_ack_stop", "intr_host_timeout",
                "spi2_intr_event", "i2s_intr_event", "w25q128jw_controller_intr_event"])
    interrupts = Interrupts()
    for i, n in enumerate(names):
        interrupts.add_interrupt(n, i)
    system.set_interrupts(interrupts)
    return system
