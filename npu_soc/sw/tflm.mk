# SPDX-License-Identifier: Apache-2.0
# TFLite Micro sources this application needs (upstream files, unmodified).
TFLM   := $(ROOT)/third_party/tflite-micro
FLATB  := $(ROOT)/third_party/flatbuffers-25.9.23
M      := $(TFLM)/tensorflow/lite/micro
# every operator kernel; the linker drops the ones an application does not register
TFLM_OPS := $(filter-out %_test.cc %/kernel_runner.cc %_flexbuffers_generated_data.cc,$(wildcard $(M)/kernels/*.cc))
TFLM_SRC := $(filter-out %_test.cc $(M)/fake_% $(M)/mock_% $(M)/recording_% $(M)/test_helper% $(M)/hexdump.cc $(M)/debug_log.cc $(M)/micro_time.cc $(M)/system_setup.cc, \
              $(wildcard $(M)/*.cc $(M)/arena_allocator/*.cc $(M)/memory_planner/*.cc $(M)/kernels/internal/*.cc)) \
            $(TFLM_OPS)
TFLM_SRC := $(filter-out $(M)/arena_allocator/recording% , $(TFLM_SRC))
TFLM_INC := -I$(TFLM) -I$(FLATB)/include
TFLM_DEF := -DTF_LITE_STATIC_MEMORY -DTF_LITE_DISABLE_X86_NEON
