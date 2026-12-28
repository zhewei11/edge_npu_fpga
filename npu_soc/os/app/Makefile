# SPDX-License-Identifier: Apache-2.0
# The application with TFLite Micro, the NPU driver and the kernels, for one of three targets:
#   make -f npu_soc/os/app/Makefile TARGET=linux | a53 | r5  O=<directory> OPS=<model_ops.inc>       (build_linux.sh, build_freertos.sh)
# linux: a static program for Linux on the Cortex-A53; a53, r5: FreeRTOS firmware for the Cortex-A53 / Cortex-R5F of a Zynq UltraScale+
ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../../..)
S    := $(ROOT)/npu_soc
include $(S)/sw/tflm.mk
XPACK := $(ROOT)/toolchain
ifeq ($(TARGET),linux)
CROSS ?=
CPU   := -mcpu=cortex-a53
OS_C  := $(S)/os/linux/os_linux.c $(S)/os/app/link_linux.cc $(S)/os/link/link_linux.c
LDS   := $(S)/os/linux/npu_dma.ld
LINK   = -static -Wl,-T,$(LDS) -pthread
else
F     := $(ROOT)/third_party/FreeRTOS-Kernel
OS_C  := $(S)/os/freertos/os_freertos.c $(S)/os/freertos/bsp.c $(S)/os/freertos/start_$(TARGET).S $(F)/tasks.c $(F)/queue.c $(F)/list.c
LDS   := $(S)/os/freertos/$(TARGET).ld
LINK   = -nostartfiles --specs=nosys.specs -Wl,-T,$(LDS) -Wl,--no-warn-rwx-segments
endif
ifeq ($(TARGET),a53)
CROSS := $(XPACK)/xpack-aarch64-none-elf-gcc-14.2.1-1.1/bin/aarch64-none-elf-
CPU   := -mcpu=cortex-a53
TDEF  := -DNO_LINK
OS_C  += $(F)/portable/GCC/ARM_AARCH64/port.c $(F)/portable/GCC/ARM_AARCH64/portASM.S
INC   := -I$(F)/include -I$(F)/portable/GCC/ARM_AARCH64 -I$(S)/os/freertos
endif
ifeq ($(TARGET),r5)
CROSS := $(XPACK)/xpack-arm-none-eabi-gcc-14.2.1-1.1/bin/arm-none-eabi-
CPU   := -mcpu=cortex-r5 -mthumb -mfpu=vfpv3-d16 -mfloat-abi=hard
TDEF  := -DCOP_NOT_COHERENT
OS_C  += $(S)/os/app/link_r5.cc $(F)/portable/GCC/ARM_CR5/port.c $(F)/portable/GCC/ARM_CR5/portASM.S
INC   := -I$(F)/include -I$(F)/portable/GCC/ARM_CR5 -I$(S)/os/freertos
endif
FLAGS := $(CPU) -O2 -g1 -ffunction-sections -fdata-sections -DNDEBUG -DUSE_NPU=1 -DNPU_DMA_SECTION $(TFLM_DEF) $(TDEF) $(XDEFS) -I$(S)/sw -I$(S)/os/linux -I$(S)/os/app -I$(S)/os/link $(INC)
CXXF  := -std=c++17 -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit $(TFLM_INC) -w
APP   := $(S)/os/app/app.cc $(addprefix $(S)/sw/,npu_kernels.cc npu_kernels_tensor.cc npu_kernels_copy.cc npu_kernels_misc.cc npu_kernels_detect.cc npu_arena.cc npu_cop.c stream.c) $(OS_C)
OBJ   := $(patsubst $(ROOT)/%,$(O)/%.o,$(APP))
LIB   := $(patsubst $(TFLM)/%.cc,$(O)/tflm/%.o,$(TFLM_SRC) $(M)/debug_log.cc $(M)/micro_time.cc $(M)/system_setup.cc)
$(O)/npu_app: $(OBJ) $(O)/libtflm.a $(LDS)
	@$(CROSS)g++ $(CPU) -Wl,--gc-sections -Wl,-Map,$@.map -o $@ $(OBJ) $(LINK) -Wl,--start-group $(O)/libtflm.a -lm -lc -Wl,--end-group > $@.link 2>&1 || { cat $@.link; exit 1; }
	@$(CROSS)size $@
$(O)/libtflm.a: $(LIB)
	@rm -f $@; $(CROSS)ar rcs $@ $^
$(O)/tflm/%.o: $(TFLM)/%.cc
	@mkdir -p $(@D); $(CROSS)g++ $(FLAGS) $(CXXF) -c -o $@ $<
$(O)/%.cc.o: $(ROOT)/%.cc $(OPS)
	@mkdir -p $(@D); $(CROSS)g++ $(FLAGS) $(CXXF) -DMODEL_OPS='"$(OPS)"' -c -MMD -MP -o $@ $<
# interrupt handlers and what they call: the ports of FreeRTOS do not save floating-point registers for them
$(O)/third_party/FreeRTOS-Kernel/%.c.o $(O)/npu_soc/os/freertos/%.c.o: FLAGS += -mgeneral-regs-only
$(O)/%.c.o: $(ROOT)/%.c
	@mkdir -p $(@D); $(CROSS)gcc $(FLAGS) -Wall -Wno-parentheses -Wno-maybe-uninitialized -c -MMD -MP -o $@ $<
$(O)/%.S.o: $(ROOT)/%.S
	@mkdir -p $(@D); $(CROSS)gcc $(FLAGS) -c -MMD -MP -o $@ $<
-include $(OBJ:.o=.d)
