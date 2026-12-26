# SPDX-License-Identifier: Apache-2.0
#   make fw   [USE_NPU=0] [OUT=dir]  RISC-V firmware for the LiteX SoC -> $(OUT)/fw.{elf,bin} and TCM hex banks
#   make host                        PC reference build               -> $(H)/$(APP)
#   APP=app (face detection, default) | bench (any .tflite: MODEL=, IMAGE=, ARENA_KB=, OUT=, H=; OPS_MODEL= if MODEL is empty)
#       llm_app (language model: MODEL=x.llm, STEPS=; XDEFS=-DLLM_IN_SDRAM when the model is in SDRAM)
ROOT  := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../..)
SW    := $(ROOT)/npu_soc/sw
MODEL ?= $(ROOT)/build/npu/blazeface_int8.tflite
IMAGE ?= $(ROOT)/build/npu/test1.rgb
SOC   ?= $(ROOT)/build/npu/soc
USE_NPU  ?= 1
APP ?= app
ARENA_KB ?= $(if $(filter bench,$(APP)),0,472)
H    ?= $(ROOT)/build/npu/host
OUT  ?= $(ROOT)/build/npu/fw
include $(SW)/tflm.mk
CROSS  ?= $(ROOT)/toolchain/xpack-riscv-none-elf-gcc-15.2.0-1/bin/riscv-none-elf-
CPUF   := -march=rv32im_zicsr -mabi=ilp32 -mcmodel=medany

ifeq ($(APP),llm_app)      # language models: no TFLite Micro inside
APP_SRC := $(SW)/llm_app.c $(SW)/llm.c $(SW)/npu.c $(SW)/data.S
HOST_SRC := $(SW)/host_main.cc
XDEFS   += -DNPU_NO_STAGE
HTFLM   :=
FTFLM   :=
else
APP_SRC := $(SW)/$(APP).cc $(SW)/npu_kernels.cc $(SW)/npu_kernels_tensor.cc $(SW)/npu_kernels_copy.cc $(SW)/npu_kernels_misc.cc $(SW)/npu_kernels_detect.cc $(SW)/npu_arena.cc $(SW)/npu.c $(SW)/data.S
HOST_SRC = $(SW)/host_main.cc $(M)/debug_log.cc $(M)/micro_time.cc $(M)/system_setup.cc
HTFLM   = $(LIBS_DIR)/host/libtflm.a
FTFLM   = $(LIBS_DIR)/rv32/libtflm.a
endif
ifeq ($(APP),app)          # everything on the chip: a smaller staging area leaves room for the model
XDEFS   += -DNPU_STAGE_BYTES=17408
endif
STEPS   ?= 64
ifeq ($(APP),bench)        # OPS_MODEL: the model to list the operators of, when MODEL itself is an empty file (weights in SDRAM)
OPS_MODEL ?= $(MODEL)
GEN_OPS = @mkdir -p $(@D); $(ROOT)/build/npu_venv/bin/python $(ROOT)/npu_soc/model/gen_ops.py $(OPS_MODEL) $(SW)/npu_kernels.h
$(OUT)/model_ops.inc: $(OPS_MODEL) $(SW)/npu_kernels.h $(ROOT)/npu_soc/model/gen_ops.py
	$(GEN_OPS) > $@
$(H)/model_ops.inc: $(OPS_MODEL) $(SW)/npu_kernels.h $(ROOT)/npu_soc/model/gen_ops.py
	$(GEN_OPS) reference > $@
$(H)/npu_soc/sw/bench.cc.o: $(H)/model_ops.inc
$(OUT)/npu_soc/sw/bench.cc.o: $(OUT)/model_ops.inc
endif
DEFS    := $(TFLM_DEF) -DNDEBUG -DUSE_NPU=$(USE_NPU) -DARENA_KB=$(ARENA_KB) -DMODEL='"$(MODEL)"' -DIMAGE='"$(IMAGE)"' -DSTEPS=$(STEPS) $(XDEFS)
WARN    := -Wall -Wno-address -Wno-unused-parameter -Wno-sign-compare
CXXF    := -std=c++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit

# ---- TFLite Micro as a library, shared by all applications and models
LIBS_DIR := $(ROOT)/build/npu/lib
TFLM_CXX := $(TFLM_DEF) -DNDEBUG $(CXXF) $(TFLM_INC) -w
HLIB := $(patsubst $(TFLM)/%.cc,$(LIBS_DIR)/host/%.o,$(TFLM_SRC))
FLIB := $(patsubst $(TFLM)/%.cc,$(LIBS_DIR)/rv32/%.o,$(TFLM_SRC))
$(LIBS_DIR)/host/libtflm.a: $(HLIB)
	@rm -f $@; ar rcs $@ $^ 2>/dev/null
$(LIBS_DIR)/rv32/libtflm.a: $(FLIB)
	@rm -f $@; $(CROSS)ar rcs $@ $^
$(LIBS_DIR)/host/%.o: $(TFLM)/%.cc
	@mkdir -p $(@D); $(CXX) -O2 $(TFLM_CXX) -c -o $@ $<
$(LIBS_DIR)/rv32/%.o: $(TFLM)/%.cc
	@mkdir -p $(@D); $(CROSS)g++ $(CPUF) -O2 -ffunction-sections -fdata-sections $(TFLM_CXX) -c -o $@ $<

# rebuild when a command-line setting changes (delete the objects: make 3.81 compares whole seconds only)
$(H)/flags $(OUT)/flags: FORCE
	@mkdir -p $(@D); echo '$(DEFS) $(SOC)' | cmp -s - $@ || { rm -rf $(@D)/npu_soc $(@D)/third_party; echo '$(DEFS) $(SOC)' > $@; }
FORCE:

# ---- host
HSRC := $(APP_SRC) $(HOST_SRC)
HOBJ := $(patsubst $(ROOT)/%,$(H)/%.o,$(HSRC))
host: $(H)/$(APP)
$(H)/$(APP): $(HOBJ) $(HTFLM)
	$(CXX) -o $@ $^
$(H)/%.cc.o: $(ROOT)/%.cc $(H)/flags
	@mkdir -p $(@D); $(CXX) -O2 $(CXXF) $(WARN) $(DEFS) $(if $(OPS_MODEL),-DMODEL_OPS='"$(H)/model_ops.inc"') $(TFLM_INC) -I$(SW) -c -MMD -MP -o $@ $<
$(H)/%.c.o: $(ROOT)/%.c $(H)/flags
	@mkdir -p $(@D); $(CC) -O2 -ffp-contract=off $(WARN) $(DEFS) -c -MMD -MP -o $@ $<
$(H)/%.S.o: $(ROOT)/%.S $(H)/flags $(MODEL) $(IMAGE)
	@mkdir -p $(@D); $(CC) $(DEFS) -c -MMD -MP -o $@ $<

# ---- firmware
LITEX  := $(ROOT)/third_party/litex/litex/litex/soc
FINC   := -I$(SW) -I$(SOC)/software/include -I$(LITEX)/software/include -I$(LITEX)/cores/cpu/vexriscv
FFLAGS := $(CPUF) -O2 -ffunction-sections -fdata-sections $(WARN) $(DEFS) $(FINC)
FSRC   := $(SW)/start.S $(SW)/port.c $(APP_SRC)
FOBJ   := $(patsubst $(ROOT)/%,$(OUT)/%.o,$(FSRC))
TCM_SIZE = $(shell sed -n 's/^\#define TCM_SIZE //p' $(SOC)/software/include/generated/soc.h)
fw: $(OUT)/fw.bin
$(OUT)/fw.elf: $(FOBJ) $(SW)/linker.ld $(FTFLM)
	@$(CROSS)g++ $(CPUF) -nostartfiles --specs=nano.specs --specs=nosys.specs -Wl,--gc-sections -Wl,-Map,$@.map -Wl,--no-warn-rwx-segments \
	  -L$(SOC)/software/include -Wl,--defsym=TCM_SIZE=$(TCM_SIZE) -T $(SW)/linker.ld -o $@ $(FOBJ) $(FTFLM) -lm
	$(CROSS)size $@
$(OUT)/fw.bin: $(OUT)/fw.elf
	$(CROSS)objcopy -O binary $< $@
	@python3 $(SW)/bin2banks.py $@ $(OUT)/tcm
$(OUT)/%.cc.o: $(ROOT)/%.cc $(OUT)/flags
	@mkdir -p $(@D); $(CROSS)g++ $(FFLAGS) $(CXXF) $(if $(OPS_MODEL),-DMODEL_OPS='"$(OUT)/model_ops.inc"') $(TFLM_INC) -c -MMD -MP -o $@ $<
$(OUT)/%.c.o: $(ROOT)/%.c $(OUT)/flags
	@mkdir -p $(@D); $(CROSS)gcc $(FFLAGS) -c -MMD -MP -o $@ $<
$(OUT)/%.S.o: $(ROOT)/%.S $(OUT)/flags $(MODEL) $(IMAGE)
	@mkdir -p $(@D); $(CROSS)gcc $(FFLAGS) -c -MMD -MP -o $@ $<
-include $(HOBJ:.o=.d) $(FOBJ:.o=.d)
.PHONY: fw host FORCE
.DEFAULT_GOAL := fw
print-tflm-flags:
	@echo '$(TFLM_DEF) $(TFLM_INC)'
