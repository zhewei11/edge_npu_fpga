# SPDX-License-Identifier: Apache-2.0
# Host co-simulation: NVDLA nv_small RTL (Verilator) + NVDLA firmware + nvdla_bm + MTCNN app.
#
#   make -C hw/tb/nvdla_ss            # build build/sim/nvdla_ss/Vnvdla_subsystem
#   make -C hw/tb/nvdla_ss run FRAME=build/sim/cases/test1.rgb
#
ROOT      := $(abspath ../../..)
STALL     ?= 0
OUT       := $(ROOT)/build/sim/nvdla_ss$(if $(filter 1,$(STALL)),_stall,)
NVDLA_F   := $(ROOT)/build/nvdla/nv_small_verilator.f
DLA_IMAGE := $(ROOT)/build/dla_image
KMD       := $(ROOT)/third_party/nvdla-sw/kmd
FRAME     ?= $(ROOT)/build/sim/cases/test1.rgb
JOBS      ?= 8
TRACE     ?= 0
CC        ?= cc

RTL := $(ROOT)/hw/rtl/dla_sync_fifo.sv $(ROOT)/hw/rtl/dla_mem.sv $(ROOT)/hw/rtl/nvdla_dbb_slave.sv \
       $(ROOT)/hw/rtl/nvdla_reg2csb.sv $(ROOT)/hw/rtl/dla_obi_cdc_port.sv $(ROOT)/hw/rtl/nvdla_subsystem.sv

CSRC := $(wildcard $(KMD)/firmware/*.c) $(ROOT)/sw/nvdla_bm/nvdla_bm.c \
        $(ROOT)/sw/apps/face_detect/mtcnn.c $(DLA_IMAGE)/dla_nets.c
CFLAGS := -O2 -g -DDLA_2_CONFIG -I$(ROOT)/sw/nvdla_bm/compat -I$(KMD)/include -I$(KMD)/firmware/include \
          -I$(KMD)/firmware -I$(ROOT)/sw/nvdla_bm -I$(DLA_IMAGE) -I$(ROOT)/sw/apps/face_detect \
          -Wno-unused-function -Wno-unused-but-set-variable -Wno-unused-const-variable

VFLAGS := --cc --exe --build -j $(JOBS) -O3 --x-assign fast --x-initial fast --noassert \
          -Wno-fatal -Wno-lint -Wno-style -Wno-MODDUP -Wno-TIMESCALEMOD -Wno-MULTIDRIVEN \
          --top-module nvdla_subsystem +define+DLA_MEM_DPI -f $(NVDLA_F) \
          -CFLAGS "-O2 -I$(ROOT)/sw/nvdla_bm -I$(DLA_IMAGE) -I$(ROOT)/sw/apps/face_detect" \
          -LDFLAGS "$(OUT)/libdlasw.a"
ifeq ($(STALL),1)
VFLAGS += -GDBB_RANDOM_STALL=1
endif
ifeq ($(TRACE),1)
VFLAGS += --trace-fst --trace-depth 4
endif

all: $(OUT)/Vnvdla_subsystem

LIBOBJ := $(patsubst /%.c,$(OUT)/obj/%.o,$(CSRC))
$(OUT)/obj/%.o: /%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OUT)/libdlasw.a: $(LIBOBJ)
	rm -f $@ && ar rcs $@ $^

$(OUT)/Vnvdla_subsystem: $(RTL) tb_nvdla_ss.cpp $(OUT)/libdlasw.a $(NVDLA_F)
	verilator $(VFLAGS) --Mdir $(OUT) $(RTL) $(abspath tb_nvdla_ss.cpp) -o Vnvdla_subsystem

run: $(OUT)/Vnvdla_subsystem
	cd $(OUT) && ./Vnvdla_subsystem +image=$(DLA_IMAGE)/dla_image.bin +frame=$(FRAME) +json=$(OUT)/result.json $(PLUSARGS)

clean:
	rm -rf $(OUT)

.PHONY: all run clean
