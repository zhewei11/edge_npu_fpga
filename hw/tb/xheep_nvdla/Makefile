# SPDX-License-Identifier: Apache-2.0
# Full-SoC Verilator simulation: X-HEEP (cv32e40p) + NVDLA nv_small running the RISC-V app.
#
#   make -C hw/tb/xheep_nvdla               # build build/sim/xheep_nvdla/Vtb_xheep_nvdla
#   make -C hw/tb/xheep_nvdla run ELF=... PLUSARGS="+load=...@c0000000"
#
# Needs: make xheep-gen (X-HEEP mcu-gen with configs/xheep_nvdla.py) and the NVDLA file list.
ROOT  := $(abspath ../../..)
OUT   := $(ROOT)/build/sim/xheep_nvdla
# Verilator output dir (override to build a second model next to a running one)
MDIR  ?= $(OUT)
JOBS  ?= 10
TRACE ?= 0
ELF   ?= $(ROOT)/build/xheep_app/nvdla_net_test.elf
IMAGE ?= $(ROOT)/build/dla_image/dla_image.bin

RTL := $(ROOT)/hw/rtl/dla_sync_fifo.sv $(ROOT)/hw/rtl/dla_mem.sv $(ROOT)/hw/rtl/nvdla_dbb_slave.sv \
       $(ROOT)/hw/rtl/nvdla_reg2csb.sv $(ROOT)/hw/rtl/dla_obi_cdc_port.sv $(ROOT)/hw/rtl/nvdla_subsystem.sv \
       $(ROOT)/hw/rtl/dla_rstgen.sv $(ROOT)/hw/rtl/nvdla_xheep_glue.sv $(abspath tb_xheep_nvdla.sv)

VFLAGS := --cc --exe --build -j $(JOBS) -O3 --sv --no-timing --x-assign fast --x-initial fast --noassert \
          -Wno-fatal -Wno-lint -Wno-style -Wno-MODDUP -Wno-TIMESCALEMOD -Wno-MULTIDRIVEN -Wno-STMTDLY \
          -Wno-UNOPTFLAT -Wno-PINMISSING -Wno-IMPLICIT \
          --top-module tb_xheep_nvdla +define+DLA_MEM_DPI \
          -f $(OUT)/xheep.vc -f $(OUT)/nvdla_sim.f \
          -CFLAGS "-O2 -fpermissive" -LDFLAGS "-pthread"
ifeq ($(TRACE),1)
VFLAGS += --trace-fst --trace-structs
endif

all: $(MDIR)/Vtb_xheep_nvdla

$(OUT)/xheep.vc $(OUT)/nvdla_sim.f: gen_filelist.py
	python3 gen_filelist.py

$(MDIR)/Vtb_xheep_nvdla: $(OUT)/xheep.vc $(RTL) tb_xheep_nvdla.cpp
	verilator $(VFLAGS) --Mdir $(MDIR) $(RTL) $(abspath tb_xheep_nvdla.cpp) -o Vtb_xheep_nvdla

run: $(MDIR)/Vtb_xheep_nvdla
	cd $(MDIR) && ./Vtb_xheep_nvdla +elf=$(ELF) +image=$(IMAGE) $(PLUSARGS)

clean:
	rm -rf $(OUT)

.PHONY: all run clean
