#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# CycloneVCRG and the SDRAM connection follow targets/qmtech_5cefa5.py of LiteX-Boards
# (https://github.com/litex-hub/litex-boards), Copyright (c) 2023 Hans Baier, BSD-2-Clause:
# licenses/LiteX-Boards-BSD-2-Clause.txt
"""LiteX SoC: VexRiscv + INT8 NPU sharing one on-chip memory, optionally with SDRAM for larger models.

  python npu_soc/soc/npu_soc.py --target sim                 Verilog for simulation / synthesis estimates
  python npu_soc/soc/npu_soc.py --target cv5cea9 [--build]   Quartus project for 5CEFA9F23I7N

  --sdram        add the 64 MB SDRAM controller and the DMA between SDRAM and on-chip memory
  --sdram-init   simulation only: file loaded into SDRAM at time 0

Address map: 0x10000000 on-chip memory (code, data, tensors), 0x40000000 SDRAM (optional), both cached;
0xe0000000 NPU registers, 0xf0000000 LiteX CSRs.
"""
import argparse
import os
import struct

from migen import *

from litex.build.generic_platform import IOStandard, Pins, Subsignal
from litex.gen import LiteXModule
from litex.soc.integration.builder import Builder
from litex.soc.integration.soc import SoCRegion
from litex.soc.integration.soc_core import SoCCore
from litex.soc.interconnect import wishbone
from litex.soc.interconnect import stream
from litex.soc.interconnect.csr import CSRField, CSRStatus, CSRStorage
from litex.soc.interconnect.csr_eventmanager import EventManager, EventSourcePulse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
RTL = os.path.join(ROOT, "npu_soc/rtl")


class NPU(LiteXModule):
    """npu_core + npu_tcm: `mem` is the CPU's port to the shared memory, `bus` the NPU registers."""

    def __init__(self, platform, kb, init_base):
        self.mem = mem = wishbone.Interface(data_width=32, address_width=32, addressing="word", bursting=True)
        self.bus = bus = wishbone.Interface(data_width=32, address_width=32, addressing="word")
        self.ev = EventManager()
        self.ev.done = EventSourcePulse(description="NPU operation finished.")
        self.ev.finalize()
        self.dma = dma = stream.Endpoint([("adr", 18), ("data", 32), ("we", 1)])      # word accesses from DRAMDMA
        self.dma_rdata = mem.dat_r                                                      # valid the cycle after a read

        # CPU memory port: single accesses take 2 cycles, incrementing bursts 1 cycle per word.
        # A DMA access steals the port for one cycle; it never takes two in a row while the CPU waits.
        a_en, a_adr, burst, cpu_en, last_dma = Signal(), Signal(18), Signal(), Signal(), Signal()
        self.comb += [
            burst.eq(mem.cyc & mem.stb & mem.ack & (mem.cti == 0b010) & ~mem.we),   # prefetch the next word
            cpu_en.eq(((mem.cyc & mem.stb & ~mem.ack) | burst) & ~(dma.valid & dma.ready)),
            dma.ready.eq(~(last_dma & mem.cyc & mem.stb)),
            a_en.eq(cpu_en | (dma.valid & dma.ready)),
            a_adr.eq(Mux(dma.valid & dma.ready, dma.adr, Mux(burst, mem.adr[:18] + 1, mem.adr[:18]))),
        ]
        self.sync += [mem.ack.eq(cpu_en), last_dma.eq(dma.valid & dma.ready)]
        dma_go = dma.valid & dma.ready

        # NPU registers: 2 cycles per access.
        reg_we = Signal()
        self.comb += reg_we.eq(bus.cyc & bus.stb & bus.we & ~bus.ack)
        self.sync += bus.ack.eq(bus.cyc & bus.stb & ~bus.ack)

        b = {n: Signal(w) for n, w in dict(en=1, we=1, be=8, addr=20, wdata=64, rdata=64).items()}
        self.specials += Instance("npu_core",
            i_clk=ClockSignal(), i_rst=ResetSignal(),
            i_reg_we=reg_we, i_reg_addr=bus.adr[:5], i_reg_wdata=bus.dat_w, o_reg_rdata=bus.dat_r, o_irq_o=self.ev.done.trigger,
            o_mem_en=b["en"], o_mem_we=b["we"], o_mem_be=b["be"], o_mem_addr=b["addr"], o_mem_wdata=b["wdata"], i_mem_rdata=b["rdata"])
        self.specials += Instance("npu_tcm", p_KB=kb, p_INIT_BASE=init_base,
            i_clk=ClockSignal(),
            i_a_en=a_en, i_a_we=Mux(dma_go, dma.we, mem.we & ~burst), i_a_be=mem.sel | Replicate(dma_go, 4), i_a_addr=Cat(Signal(2), a_adr),
            i_a_wdata=Mux(dma_go, dma.data, mem.dat_w), o_a_rdata=mem.dat_r,
            i_b_en=b["en"], i_b_we=b["we"], i_b_be=b["be"], i_b_addr=b["addr"], i_b_wdata=b["wdata"], o_b_rdata=b["rdata"])
        for f in ("npu_core.v", "npu_requant.v", "npu_tcm.v"):
            platform.add_source(os.path.join(RTL, f))


class DRAMDMA(LiteXModule):
    """Word-aligned block copy between SDRAM and on-chip memory, directly on the SDRAM controller: `len` starts a copy
    to the chip, `store` one to SDRAM. One copy at a time."""

    def __init__(self, crossbar, mem, mem_rdata):
        from litedram.frontend.dma import LiteDRAMDMAReader, LiteDRAMDMAWriter
        self.src = CSRStorage(32, description="Byte offset in SDRAM.")
        self.dst = CSRStorage(20, description="Byte offset in the on-chip memory.")
        self.len = CSRStorage(24, write_from_dev=False, description="Bytes; writing copies SDRAM -> chip.")
        self.store = CSRStorage(24, write_from_dev=False, description="Bytes; writing copies chip -> SDRAM.")
        self.busy = CSRStatus(description="Copy in progress.")
        dram, chip = Signal(30), Signal(18)                                      # next word address on either side
        rleft, wleft = Signal(22), Signal(22)                                    # to the chip: words to request / to write
        sleft, dleft = Signal(22), Signal(22)                                    # to SDRAM: words to read / to hand over

        self.reader = reader = LiteDRAMDMAReader(crossbar.get_port(mode="read", data_width=32), fifo_depth=64, fifo_buffered=True)
        wport = crossbar.get_port(mode="write", data_width=32)
        self.writer = writer = LiteDRAMDMAWriter(wport, fifo_depth=16)
        self.fifo = fifo = stream.SyncFIFO([("data", 32)], 16)
        room, fetched = Signal(5, reset=16), Signal()                            # fifo places not yet promised to a read
        fetch, queue = Signal(), Signal()
        self.comb += [
            reader.sink.valid.eq(rleft != 0), reader.sink.address.eq(dram),
            mem.adr.eq(chip), mem.data.eq(reader.source.data), mem.we.eq(sleft == 0),
            mem.valid.eq(reader.source.valid | ((sleft != 0) & (room != 0))),
            reader.source.ready.eq(mem.ready),
            fetch.eq((sleft != 0) & mem.valid & mem.ready),
            fifo.sink.valid.eq(fetched), fifo.sink.data.eq(mem_rdata),
            writer.sink.valid.eq(fifo.source.valid), writer.sink.address.eq(dram), writer.sink.data.eq(fifo.source.data),
            fifo.source.ready.eq(writer.sink.ready),
            queue.eq(writer.sink.valid & writer.sink.ready),
            self.busy.status.eq(self.len.re | self.store.re | (wleft != 0) | (dleft != 0)),
        ]
        self.sync += [
            fetched.eq(fetch), room.eq(room - fetch + queue),
            If((reader.sink.valid & reader.sink.ready) | queue, dram.eq(dram + 1)),
            If(mem.valid & mem.ready, chip.eq(chip + 1)),
            If(reader.sink.valid & reader.sink.ready, rleft.eq(rleft - 1)),
            If(mem.valid & mem.ready & mem.we, wleft.eq(wleft - 1)),
            If(fetch, sleft.eq(sleft - 1)),
            If(wport.wdata.valid & wport.wdata.ready, dleft.eq(dleft - 1)),
            If(self.len.re | self.store.re, dram.eq(self.src.storage[2:]), chip.eq(self.dst.storage[2:])),
            If(self.len.re, rleft.eq(self.len.storage[2:]), wleft.eq(self.len.storage[2:])),
            If(self.store.re, sleft.eq(self.store.storage[2:]), dleft.eq(self.store.storage[2:])),
        ]


class NPUSoC(SoCCore):
    def __init__(self, platform, crg, sys_clk_freq, tcm_kb, init_base, cpu_variant, baudrate, sdram=None):
        self.crg = crg
        SoCCore.__init__(self, platform, sys_clk_freq,
            cpu_type="vexriscv", cpu_variant=cpu_variant, cpu_reset_address=0x1000_0000,
            integrated_rom_size=0, integrated_sram_size=0, bus_bursting=True, bus_timeout=1024,
            uart_baudrate=baudrate, uart_fifo_depth=16, timer_uptime=True, ident="VexRiscv + INT8 NPU")
        self.npu = NPU(platform, tcm_kb, init_base)
        self.bus.add_slave("sram", self.npu.mem, SoCRegion(origin=0x1000_0000, size=1 << 20, mode="rwx"))
        self.bus.add_slave("npu", self.npu.bus, SoCRegion(origin=0xe000_0000, size=0x1000, cached=False))
        self.irq.add("npu", use_loc_if_exists=True)
        self.add_constant("TCM_SIZE", tcm_kb * 1024)
        if sdram:
            self.sdrphy, module = sdram
            self.add_sdram("sdram", phy=self.sdrphy, module=module, l2_cache_size=0)     # no L2: nothing to flush before a DMA
            self.dma = DRAMDMA(self.sdram.crossbar, self.npu.dma, self.npu.dma_rdata)


def sdram_module(clk):
    from litedram.modules import W9825G6KH6
    return W9825G6KH6(clk, "1:1")


def sim_sdram(clk, init_file):
    from litedram.phy.model import SDRAMPHYModel
    init = []
    if init_file:
        data = open(init_file, "rb").read()
        data += bytes(-len(data) % 4)
        init = list(struct.unpack(f"<{len(data) // 4}I", data))
    module = sdram_module(clk)
    return SDRAMPHYModel(module, data_width=32, clk_freq=clk, init=init), module


class SimCRG(LiteXModule):
    def __init__(self, platform):
        self.cd_sys = ClockDomain()
        self.comb += [self.cd_sys.clk.eq(platform.request("clk")), self.cd_sys.rst.eq(platform.request("rst"))]


def sim_platform():
    from litex.build.altera import AlteraPlatform
    io = [("clk", 0, Pins(1)), ("rst", 0, Pins(1)), ("serial", 0, Subsignal("tx", Pins(1)), Subsignal("rx", Pins(1)))]
    return AlteraPlatform("5CEFA9F23I7", io)


def cv_platform():
    """5CEFA9F23I7N. PROVISIONAL pins: taken from litex-boards' QMTECH 5CEFA5F23 board (same F23
    package). Check clk50, serial and the LEDs against your board's schematic before programming."""
    from litex_boards.platforms import qmtech_5cefa5
    p = qmtech_5cefa5.Platform()
    p.device = "5CEFA9F23I7"
    return p


class CycloneVCRG(LiteXModule):
    def __init__(self, platform, sys_clk_freq, sdram=False):
        from litex.build.io import DDROutput
        from litex.soc.cores.clock import CycloneVPLL
        self.rst = Signal()
        self.cd_sys = ClockDomain()
        self.pll = pll = CycloneVPLL(speedgrade="-I7")
        self.comb += pll.reset.eq(self.rst | ~platform.request("key", 0))
        pll.register_clkin(platform.request("clk50"), 50e6)
        pll.create_clkout(self.cd_sys, sys_clk_freq)
        if sdram:
            self.cd_sys_ps = ClockDomain()
            pll.create_clkout(self.cd_sys_ps, sys_clk_freq, phase=90)
            self.specials += DDROutput(1, 0, platform.request("sdram_clock"), ClockSignal("sys_ps"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["sim", "cv5cea9"], default="sim")
    ap.add_argument("--sys-clk-freq", type=float, default=50e6)
    ap.add_argument("--tcm-kb", type=int, default=896)
    ap.add_argument("--cpu-variant", default="full")
    ap.add_argument("--baudrate", type=int, default=1_000_000)
    ap.add_argument("--init-base", default="tcm", help="path prefix of the 8 memory initialisation files")
    ap.add_argument("--output-dir", default=os.path.join(ROOT, "build/npu/soc"))
    ap.add_argument("--sdram", action="store_true")
    ap.add_argument("--sdram-init")
    ap.add_argument("--build", action="store_true", help="run Quartus (must be installed)")
    a = ap.parse_args()

    if a.target == "sim":
        platform = sim_platform()
        crg = SimCRG(platform)
        ram = sim_sdram(a.sys_clk_freq, a.sdram_init) if a.sdram else None
    else:
        platform = cv_platform()
        crg = CycloneVCRG(platform, a.sys_clk_freq, a.sdram)
        ram = None
        if a.sdram:
            from litedram.phy import GENSDRPHY
            ram = GENSDRPHY(platform.request("sdram"), a.sys_clk_freq), sdram_module(a.sys_clk_freq)
    soc = NPUSoC(platform, crg, a.sys_clk_freq, a.tcm_kb, a.init_base, a.cpu_variant, a.baudrate, ram)
    if a.target != "sim":
        from litex.soc.cores.led import LedChaser
        soc.leds = LedChaser(platform.request_all("user_led"), a.sys_clk_freq)
    Builder(soc, output_dir=a.output_dir, compile_software=False, compile_gateware=a.build).build(build_name="npu_soc", run=a.build)


if __name__ == "__main__":
    main()
