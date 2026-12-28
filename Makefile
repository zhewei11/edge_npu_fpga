# Copyright 2026 edge_npu_fpga contributors
# SPDX-License-Identifier: Apache-2.0
#
# Edge AI on FPGAs: own NPU (npu_soc) and X-HEEP + NVDLA nv_small (hw, sw).  `make help` lists the targets.

ROOT        := $(abspath .)
PY          := $(ROOT)/.venv/bin/python
XHEEP       := $(ROOT)/third_party/x-heep
RISCV_XHEEP ?= $(firstword $(wildcard $(ROOT)/toolchain/xpack-riscv-none-elf-gcc-*))
XHEEP_ENV   := PATH="$(XHEEP)/.venv/bin:$$PATH" RISCV_XHEEP="$(RISCV_XHEEP)" COMPILER_PREFIX=riscv-none-
VIVADO      ?= vivado
JOBS        ?= 8

MODELS    := $(ROOT)/build/models/mtcnn
LOADABLES := $(ROOT)/build/loadables
DLA_IMAGE := $(ROOT)/build/dla_image
CASES     := $(ROOT)/build/sim/cases
NETS      := pnet_s0 pnet_s1 pnet_s2 pnet_s3 pnet_s4 pnet_s5 rnet onet
IMAGES    := test1 test2
FPGA_OUT  := $(ROOT)/build/fpga/zcu104

.PHONY: help deps models loadables dla-image nvdla-filelists xheep-gen xheep-fpga-setup \
        app app-sim app-nettest cases nvdla-official sim-l2 sim-l2-stall sim-l2-app sim-l3 sim-l3-app \
        fpga-tcl fpga-lint fpga-estimate fpga-estimate-cv fpga-estimate-xheep fpga-project fpga fpga-program fpga-run clean \
        npu-deps npu-model npu-test npu-soc npu-fw npu-sim npu-estimate npu-quartus npu-program npu-run \
        npu-zoo npu-arch npu-arch-models npu-public npu-soc-sim-sdram npu-llm npu-survey npu-soc-sdram npu-quartus-llm \
        npu-cop-test npu-cop-sizes npu-cop-check npu-cop-netlist npu-cop-shared npu-cop-models npu-apps npu-two npu-stream npu-cop-estimate npu-utilization \
        os-deps os-build os-test os-link os-compare

help:
	@echo "Setup      deps              third-party repos @ pinned commits, patches, venvs, toolchain, docker, nv_small RTL"
	@echo "Model      models            MTCNN Caffe -> NVDLA-friendly nets + INT8 calibration (build/models/mtcnn)"
	@echo "           loadables         nvdla_compiler (nv_small, INT8) in the x86 container (build/loadables)"
	@echo "           dla-image         pack loadables into the 2 MiB tensor-memory image + dla_nets.{c,h}"
	@echo "HW         nvdla-filelists   nv_small file lists for Verilator / Vivado (build/nvdla)"
	@echo "           xheep-gen         X-HEEP mcu-gen with configs/xheep_nvdla.py"
	@echo "SW         app               RISC-V face detection ELF for the board (TARGET=zcu104: 15 MHz, UART 9600)"
	@echo "           app-sim           same, TARGET=sim (for sim-l3-app)"
	@echo "Verify     cases             test frames + per-network reference tensors (build/sim/cases)"
	@echo "           nvdla-official    NVIDIA's own nv_small trace tests on the NVDLA RTL (Verilator, CRC-checked)"
	@echo "           sim-l2            L2: Verilator nvdla_subsystem, firmware on the host, every network vs INT8 model"
	@echo "           sim-l2-stall      L2 with random DBB back-pressure, outputs must be bit-identical"
	@echo "           sim-l2-app        L2: full MTCNN on test1/test2 vs the fp32 reference"
	@echo "           sim-l3            L3: X-HEEP cv32e40p + NVDLA RTL, RISC-V ELF, pnet_s5 bit-exact vs L2"
	@echo "           sim-l3-app        L3: full MTCNN frame on the SoC (~1 h of simulation)"
	@echo "FPGA       fpga-lint         elaborate the ZCU104 top with Verilator (no Vivado needed)"
	@echo "           fpga-estimate     NVDLA resource estimate with Yosys (no Vivado needed)"
	@echo "           fpga-estimate-cv  same, for Cyclone V (5CEA9) ALMs/M10K/DSP"
	@echo "           fpga-estimate-xheep  X-HEEP side via sv2v + Yosys (EST_FAMILY=cyclonev|xcup)"
	@echo "           fpga-project      Vivado project (build/fpga/zcu104/vivado)"
	@echo "           fpga              synthesis + implementation + bitstream + reports"
	@echo "           fpga-program      program the ZCU104 over USB-JTAG"
	@echo "           fpga-run          load + run face detection on the board (IMAGE=, UART=)"
	@echo "npu_soc    npu-deps          LiteX, VexRiscv, TFLite Micro @ pinned commits, venvs, RISC-V toolchain"
	@echo " (LiteX +  npu-model         BlazeFace -> INT8 .tflite + test frames (build/npu)"
	@echo "  VexRiscv npu-test          NPU RTL vs TFLite Micro: 12000 random operations + 8900 random operator tests, bit-exact"
	@echo "  + NPU +  npu-fw            RISC-V firmware image (build/npu/fw); npu-soc generates the SoC it needs"
	@echo "  TFLM)    npu-sim           full SoC simulation on the test photos (and every other *.rgb in build/npu), bit-exact vs the PC build"
	@echo "           npu-zoo           8 public .tflite models on the full SoC, bit-exact vs the PC build (~2 min)"
	@echo "           npu-arch          17 architectures (ResNet, U-Net, transformers, YOLOv8n, TCN, ..) on the full SoC, bit-exact (~5 min; first time installs TensorFlow)"
	@echo "           npu-public        11 pretrained public models (MobileNet, ResNet-50, SSD, EfficientDet, MoveNet, ..), bit-exact (~13 min)"
	@echo "           npu-llm           two tiny language models on the full SoC, bit-exact, and compared with float (~3 min)"
	@echo "           npu-survey        data, weights, speed and bandwidth of common edge models (needs npu-sim, npu-zoo, npu-arch, npu-public)"
	@echo "           npu-cop-test      stand-alone coprocessor (docs/npu_coprocessor.md): registers, DMA, faults, random operators and graphs, bit-exact (~2 min)"
	@echo "                             any size: N=16 CORES=4 KB=256 XB=16 ... behind this and the next target"
	@echo "           npu-cop-sizes     the same tests, fewer of them, in four other sizes (~10 min)"
	@echo "           npu-cop-check     no simulation: strict Verilog-2005, proof that no transfer leaves its region (iverilog, yosys, z3; ~20 s)"
	@echo "           npu-cop-netlist   the same tests on the netlist that Yosys makes of the RTL (~1 min)"
	@echo "           npu-cop-shared    several models in one process, with injected hardware errors and recovery (needs npu-apps' models, ~2 min)"
	@echo "           npu-cop-models    39 .tflite models on the coprocessor RTL, bit-exact vs the PC build (~4 min; needs npu-zoo, npu-arch, npu-public)"
	@echo "           npu-apps          hand tracking, ECG, joint mapping on the coprocessor (docs/npu_applications.md)"
	@echo "           npu-stream        causal time-series models hop by hop: bit-exact vs the whole recording, time per hop (docs/npu_realtime.md, ~1 min)"
	@echo "           npu-two           vision and 1 kHz control on two coprocessors that share one DRAM (docs/npu_applications.md, ~4 min)"
	@echo "           npu-cop-estimate  its ZCU102 / ZCU104 resources with Yosys, and its longest paths"
	@echo "           npu-utilization   share of the MAC array in use, causes, larger arrays, zeros in the models (docs/npu_utilization.md)"
	@echo "           os-deps           for the next four, after npu-deps: Linux, FreeRTOS, QEMU, compilers (docs/npu_firmware.md, 0.7 GB)"
	@echo "           os-build          the coprocessor's driver and one application for Linux and FreeRTOS, and a ZCU102 to run them on: QEMU with the NPU's RTL (needs Docker)"
	@echo "           os-test           models, 1 kHz loop, errors on every system and on Linux + FreeRTOS together (~1 min)"
	@echo "           os-link           the link between Linux and the Cortex-R5 (docs/npu_link.md): its rules, failures of either side, its speed (~10 min)"
	@echo "           os-compare        Linux and FreeRTOS side by side: 16 models, two NPU sizes, 1 kHz with and without load (1 - 2 hours)"
	@echo "           npu-estimate      Cyclone V + UltraScale+ resources with Yosys (~1 min)"
	@echo "           npu-quartus       Quartus project for 5CEFA9F23I7N; compiles it when quartus_sh is installed"
	@echo "           npu-quartus-llm   the same with SDRAM and the language-model firmware (build/npu/quartus_sdram)"
	@echo "           npu-program       load the .sof over USB-Blaster;  npu-run IMAGE= UART= sends an image"

deps:
	scripts/fetch_deps.sh

# ---------------------------------------------------------------- model / compiler / image
models:
	$(PY) tools/model/mtcnn_nvdla.py --src models/mtcnn/src --out $(MODELS) --frame 320x240 --min-size 40

loadables:
	tools/nvdla/compile_all.sh $(MODELS) $(LOADABLES)

dla-image:
	$(PY) tools/nvdla/pack.py --manifest $(MODELS)/manifest.json --loadables $(LOADABLES) \
	  --out $(DLA_IMAGE) --reserve frame:230400

# ---------------------------------------------------------------- hardware generation
nvdla-filelists:
	$(PY) hw/nvdla/gen_filelists.py

xheep-gen:
	cd $(XHEEP) && $(XHEEP_ENV) $(MAKE) mcu-gen X_HEEP_CFG=$(ROOT)/configs/xheep_nvdla.py || \
	  echo "note: only the verible formatting step may fail; generation is complete if the packages exist"
	test -f $(XHEEP)/hw/core-v-mini-mcu/include/core_v_mini_mcu_pkg.sv

xheep-fpga-setup:
	cd $(XHEEP) && $(XHEEP_ENV) fusesoc --cores-root . run --no-export --target=zcu104 --setup \
	  openhwgroup.org:systems:core-v-mini-mcu

# ---------------------------------------------------------------- RISC-V software
app:
	TARGET=zcu104 APP=face_detect_nvdla scripts/build_xheep_app.sh

app-sim:
	TARGET=sim APP=face_detect_sim scripts/build_xheep_app.sh

app-nettest:
	TARGET=sim APP=nvdla_net_test APP_FLAGS="-DAPP_NET_TEST=DLA_NET_PNET_S5" scripts/build_xheep_app.sh

# ---------------------------------------------------------------- verification
cases:
	$(PY) tools/sim/cosim_check.py prep --out $(CASES)

define l2_nets
	@mkdir -p $(2)
	@for n in $(NETS); do \
	  (cd $(1) && ./Vnvdla_subsystem +image=$(DLA_IMAGE)/dla_image.bin +net=$$n +in=$(CASES)/$$n.in.bin \
	     +outdir=$(2) > $(2)/$$n.log 2>&1) || { cat $(2)/$$n.log; exit 1; }; \
	  grep -h "rc=" $(2)/$$n.log; \
	done
endef

sim-l2:
	$(MAKE) -C hw/tb/nvdla_ss JOBS=$(JOBS)
	$(call l2_nets,$(ROOT)/build/sim/nvdla_ss,$(ROOT)/build/sim/out)
	@fail=0; for n in $(NETS); do \
	  $(PY) tools/sim/cosim_check.py net --net $$n --outdir $(ROOT)/build/sim/out > $(ROOT)/build/sim/out/$$n.check.log || fail=1; \
	  grep -E "PASS|FAIL" $(ROOT)/build/sim/out/$$n.check.log; \
	done; exit $$fail

nvdla-official:
	$(PY) tools/sim/nvdla_official_tests.py --jobs $(JOBS)

sim-l2-stall: sim-l2
	$(MAKE) -C hw/tb/nvdla_ss JOBS=$(JOBS) STALL=1
	$(call l2_nets,$(ROOT)/build/sim/nvdla_ss_stall,$(ROOT)/build/sim/out_stall)
	@for f in $(ROOT)/build/sim/out/*.bin; do cmp $$f $(ROOT)/build/sim/out_stall/$$(basename $$f) || exit 1; done; \
	  echo "[l2] random-stall outputs bit-identical"

sim-l2-app:
	$(MAKE) -C hw/tb/nvdla_ss JOBS=$(JOBS)
	@for i in $(IMAGES); do \
	  (cd $(ROOT)/build/sim/nvdla_ss && ./Vnvdla_subsystem +image=$(DLA_IMAGE)/dla_image.bin \
	     +frame=$(CASES)/$$i.rgb +json=$(ROOT)/build/sim/out/$$i.app.json > $(ROOT)/build/sim/out/$$i.app.log 2>&1) || exit 1; \
	  $(PY) tools/sim/cosim_check.py app --json $(ROOT)/build/sim/out/$$i.app.json --ref $(CASES)/$$i.ref.json || exit 1; \
	done

sim-l3: app-nettest
	$(PY) hw/tb/xheep_nvdla/gen_filelist.py
	$(MAKE) -C hw/tb/xheep_nvdla JOBS=$(JOBS)
	@mkdir -p $(ROOT)/build/sim/xheep_nvdla/net
	cd $(ROOT)/build/sim/xheep_nvdla/net && ../Vtb_xheep_nvdla +elf=$(ROOT)/build/xheep_app/nvdla_net_test.elf \
	  +image=$(DLA_IMAGE)/dla_image.bin $$($(PY) $(ROOT)/tools/sim/l3_args.py --net pnet_s5 --dump-dir .) \
	  > l3_pnet_s5.log 2>&1; tail -6 l3_pnet_s5.log
	@for t in conv4-1 conv4-2; do cmp $(ROOT)/build/sim/xheep_nvdla/net/pnet_s5.$$t.bin $(ROOT)/build/sim/out/pnet_s5.$$t.bin || exit 1; done; \
	  echo "[l3] pnet_s5 outputs bit-identical to L2"

sim-l3-app: app-sim
	$(PY) hw/tb/xheep_nvdla/gen_filelist.py
	$(MAKE) -C hw/tb/xheep_nvdla JOBS=$(JOBS)
	@mkdir -p $(ROOT)/build/sim/xheep_nvdla/full
	cd $(ROOT)/build/sim/xheep_nvdla/full && ../Vtb_xheep_nvdla +elf=$(ROOT)/build/xheep_app/face_detect_sim.elf \
	  +image=$(DLA_IMAGE)/dla_image.bin \
	  +load=$(CASES)/test1.rgb@$$(awk '/define DLA_BUF_FRAME_ADDR/{sub(/u$$/,"",$$3); sub(/0x/,"",$$3); print $$3}' $(DLA_IMAGE)/dla_nets.h) \
	  +max_cycles=400000000 > full_test1.log 2>&1; tail -4 full_test1.log
	$(PY) tools/sim/cosim_check.py app --uart $(ROOT)/build/sim/xheep_nvdla/full/uart0.log --ref $(CASES)/test1.ref.json

# ---------------------------------------------------------------- FPGA (ZCU104)
fpga-tcl:
	@test -d $(XHEEP)/build || $(MAKE) xheep-fpga-setup
	$(PY) hw/fpga/zcu104/gen_vivado_tcl.py --out $(FPGA_OUT)

fpga-lint: fpga-tcl
	$(PY) hw/fpga/zcu104/lint/lint_fpga_top.py $(FPGA_OUT)/create_project.tcl

fpga-estimate:
	$(PY) tools/fpga/estimate_nvdla_yosys.py

fpga-estimate-cv:
	$(PY) tools/fpga/estimate_nvdla_yosys.py --family cyclonev

EST_FAMILY ?= cyclonev
fpga-estimate-xheep:
	@test -d $(XHEEP)/build || $(MAKE) xheep-fpga-setup
	$(PY) tools/fpga/estimate_xheep_yosys.py --family $(EST_FAMILY)

fpga-project: fpga-tcl
	cd $(FPGA_OUT) && $(VIVADO) -mode batch -nojournal -log create_project.log -source create_project.tcl

fpga: fpga-project
	cd $(FPGA_OUT) && $(VIVADO) -mode batch -nojournal -log build_bitstream.log \
	  -source $(ROOT)/hw/fpga/zcu104/build_bitstream.tcl -tclargs $(JOBS)

fpga-program:
	cd $(FPGA_OUT) && $(VIVADO) -mode batch -nojournal -log program.log -source $(ROOT)/hw/fpga/zcu104/program.tcl

fpga-run:
	scripts/fpga/run_face_detect.sh $(IMAGE)

clean:
	rm -rf build

# ---------------------------------------------------------------- npu_soc: LiteX + VexRiscv + NPU + TFLite Micro
NPU      := $(ROOT)/build/npu
NPU_PY   := $(ROOT)/build/npu_venv/bin/python
LITEX_PY := $(ROOT)/third_party/litex/.venv/bin/python
NPU_IMGS := models/mtcnn/src/test1.jpg models/mtcnn/src/test2.jpg
NPU_SEEDS := 1 2 3 4 5 6 7 8

npu-deps:
	STEPS="npu toolchain zoo survey" scripts/fetch_deps.sh

npu-model:
	$(NPU_PY) npu_soc/model/make_model.py --n 60 --calib $(NPU_IMGS) --test $(NPU_IMGS)
	$(NPU_PY) npu_soc/model/make_frames.py $(NPU) $(NPU_IMGS)

npu-test:
	npu_soc/sim/build_unit.sh
	@pids=; for s in $(NPU_SEEDS); do $(NPU)/unit/obj/Vtb_npu_top $$s 1500 & pids="$$pids $$!"; done; \
	 rc=0; for p in $$pids; do wait $$p || rc=1; done; exit $$rc
	npu_soc/sim/run_kernels.sh 1 300

npu-soc:
	$(LITEX_PY) npu_soc/soc/npu_soc.py > $(NPU)/soc.log 2>&1 || (tail -20 $(NPU)/soc.log; exit 1)

npu-fw: npu-soc $(NPU)/blazeface_int8.tflite
	$(MAKE) -s -C npu_soc/sw fw host -j$(JOBS)
$(NPU)/blazeface_int8.tflite:
	$(MAKE) npu-model

npu-sim: npu-fw
	npu_soc/sim/build_soc.sh
	npu_soc/sim/run_soc.sh $(NPU)/fw $(filter-out $(NPU)/test1.rgb,$(wildcard $(NPU)/*.rgb))

npu-soc-sdram:
	$(LITEX_PY) npu_soc/soc/npu_soc.py --target cv5cea9 --sdram --init-base $(NPU)/fw_llm/tcm --output-dir $(NPU)/quartus_sdram > $(NPU)/quartus_sdram.log 2>&1

ZOO  := $(NPU)/zoo
ZOOM := kws_ds_cnn vww_mobilenet ic_resnet8 ad_autoencoder person_detect keyword_scrambled_8bit dtln_noise_suppression micro_speech_lstm
npu-zoo: npu-soc
	npu_soc/sim/build_soc.sh
	SOC_SIM=$(NPU)/soc_dram_sim npu_soc/sim/build_soc.sh --sdram --sdram-init npu_soc/rtl/npu_core.v
	$(NPU_PY) npu_soc/model/make_inputs.py models/mtcnn/src/test1.jpg $(wildcard $(ZOO)/*.tflite)
	npu_soc/sim/run_zoo.sh $(ZOOM:%=$(ZOO)/%.tflite)
	SDRAM=1 npu_soc/sim/run_zoo.sh $(ZOO)/person_detect.tflite $(ZOO)/ad_autoencoder.tflite

# standard architectures: most with random weights (they show that a model runs and how fast, not how accurate it is),
# PRETRAINED ones with ImageNet weights from Keras
ARCH := $(NPU)/arch
TF_PY := build/npu_tf_venv/bin/python
# time series: separable (depthwise + pointwise) TCNs and a 1-D U-Net; the *_causal ones also run hop by hop (npu-stream)
TIMEM := matchboxnet_3x2x64 eegnet_12x5000 convtasnet_causal dstcn_causal unet1d_causal
ARCHM := resnet18_128 resnet50_96 unet_deconv_96 unet_nearest_96 unet_bilinear_96 vit_tiny_96 transformer_seq128 yolov8n_320 \
         mobilefacenet_112 deeplab_aspp_192 espcn_x3_96 swin_micro_128 tcn_seq256 gru_seq32 $(TIMEM)
PRETRAINED := mobilenet_v3_small_224 efficientnet_b0_224 densenet121_224 inception_v3_299 convnext_tiny_224
PUBLIC := tf2_mobilenet_v2_1.0_224_ptq tfhub_tf2_resnet_50_imagenet_ptq tf2_ssd_mobilenet_v2_coco17_ptq efficientdet_lite0_320_ptq \
          movenet_single_pose_lightning_ptq keras_post_training_unet_mv2_128_quant
npu-arch-models:
	[ -x $(TF_PY) ] || ($(NPU_PY) -m venv build/npu_tf_venv && $(TF_PY) -m pip install -q tensorflow==2.22.1)
	mkdir -p $(ARCH)
	echo $(ARCHM) $(PRETRAINED) | xargs -P 3 -n 5 $(TF_PY) npu_soc/model/make_arch.py $(ARCH) > $(NPU)/arch.log 2>&1 || (tail -5 $(NPU)/arch.log; exit 1)
	@grep "M parameters" $(NPU)/arch.log
	$(NPU_PY) npu_soc/model/make_inputs.py models/mtcnn/src/test1.jpg $(ARCH)/*.tflite
$(ARCH)/%.tflite:
	$(MAKE) npu-arch-models
npu-soc-sim-sdram:
	SOC_SIM=$(NPU)/soc_dram_sim npu_soc/sim/build_soc.sh --sdram --sdram-init npu_soc/rtl/npu_core.v
npu-arch: npu-soc-sim-sdram $(ARCH)/gru_seq32.tflite
	SDRAM=1 JOBS=6 npu_soc/sim/run_zoo.sh $(patsubst %,$(ARCH)/%.tflite,$(filter-out convtasnet_causal eegnet_12x5000,$(ARCHM)))   # these two are mostly CPU work there: 133 M cycles for the first
npu-public: npu-soc-sim-sdram $(ARCH)/convnext_tiny_224.tflite
	$(NPU_PY) npu_soc/model/make_inputs.py models/mtcnn/src/test1.jpg $(PUBLIC:%=$(NPU)/survey/%.tflite)
	SDRAM=1 JOBS=6 MCYC=1500 npu_soc/sim/run_zoo.sh $(PUBLIC:%=$(NPU)/survey/%.tflite) $(PRETRAINED:%=$(ARCH)/%.tflite)

# the NPU as a stand-alone coprocessor (npu_cop.v): AXI4-Lite registers, AXI4 master, own local buffer, command lists
# size of the coprocessor: make npu-cop-test N=16 CORES=4 KB=256 XB=16   (parameters: npu_soc/rtl/cop/npu_cop.v; default 8 x 8, 1 engine)
export N CORES RQ KB WAW XB BANKS MAXB OST PAW
npu-cop-test:
	@npu_soc/sim/test_cop.sh 1000 200
npu-cop-sizes:
	@N=8 CORES=2 RQ=4 KB=64 WAW=6 BANKS=2 npu_soc/sim/test_cop.sh 300
	@N=8 CORES=2 RQ=2 KB=128 WAW=9 BANKS=2 npu_soc/sim/test_cop.sh 300 60
	@N=16 CORES=4 KB=256 XB=16 npu_soc/sim/test_cop.sh 300 60
	@N=32 RQ=8 KB=1024 XB=32 npu_soc/sim/test_cop.sh 300 60
# every tool has to accept the RTL; proof of the rules that all transfers follow
npu-cop-check:
	@npu_soc/sim/check_rtl.sh
# what a synthesis tool (Yosys) has understood, against the same tests
npu-cop-netlist:
	@npu_soc/sim/test_netlist.sh
# the small causal network of a fast control loop, for npu-cop-shared and npu-two; CONTROL=<INT8 .tflite with its .in>: another one
CONTROL ?= $(ARCH)/dstcn_causal.tflite
# several models in one process take turns, with injected hardware errors
SHARED := $(wildcard $(patsubst %,$(NPU)/apps/%_int8.tflite,palm_detection_lite hand_landmark_lite ecg_cnn)) $(CONTROL) $(ZOO)/micro_speech_lstm.tflite $(ARCH)/transformer_seq128.tflite
npu-cop-shared:
	@FRAMES=$(or $(FRAMES),16) npu_soc/sim/run_shared.sh $(SHARED)
# what no trained model here has: filters that other operators compute, depth multipliers along time
MADE := $(NPU)/made
COMPUTED := $(MADE)/computed_filter.tflite
$(COMPUTED): npu_soc/model/make_computed.py
	@mkdir -p $(MADE)
	$(NPU_PY) $< $(MADE)
	$(NPU_PY) npu_soc/model/make_inputs.py models/mtcnn/src/test1.jpg $(MADE)/*.tflite
npu-cop-models: $(COMPUTED)
	JOBS=$(or $(JOBS),8) npu_soc/sim/run_cop.sh $(ZOOM:%=$(ZOO)/%.tflite) $(ARCHM:%=$(ARCH)/%.tflite) $(PUBLIC:%=$(NPU)/survey/%.tflite) $(PRETRAINED:%=$(ARCH)/%.tflite) $(COMPUTED)
# hop by hop, as in a real-time application; name:input rows per second:frames per hop
STREAMS := dstcn_causal:100:1,4 convtasnet_causal:16000:4,10 unet1d_causal:16000:1,4 tcn_seq256:100:1,4
npu-stream: $(ARCH)/unet1d_causal.tflite $(COMPUTED)
	@HOPS=$(or $(HOPS),70) npu_soc/sim/run_streams.sh $(ARCH) $(STREAMS)
	@ENGINE_DONE=1 npu_soc/sim/run_stream.sh $(MADE)/multiplier_causal.tflite 1 4
	@ENGINE_DONE=1 npu_soc/sim/run_stream.sh $(MADE)/computed_causal.tflite 1 2>&1 | grep "has to be a constant" || (echo "FAILED: computed filters were not refused"; exit 1)
# applications (docs/npu_applications.md): MediaPipe hand, ECG, joint mapping; the models are not in the repository, section 7 says where they come from
HAND := $(NPU)/apps/palm_detection_lite_int8.tflite
npu-apps:
	@ls $(NPU)/apps/*_int8.tflite > /dev/null 2>&1 || (echo "no models in $(NPU)/apps, see docs/npu_applications.md section 7"; exit 1)
	JOBS=$(or $(JOBS),3) npu_soc/sim/run_cop.sh $(NPU)/apps/*_int8.tflite
# vision on 4 x 16 x 16 and a control network on 8 x 8, both on the same DRAM; PERIOD: cycles between two control steps
npu-two:
	@ls $(HAND) $(CONTROL) > /dev/null 2>&1 || (echo "npu-two needs $(HAND) and $(CONTROL), see docs/npu_applications.md section 7"; exit 1)
	@PERIOD=$(or $(PERIOD),100000) npu_soc/sim/run_two.sh $(HAND) $(CONTROL)
npu-cop-estimate:
	$(NPU_PY) npu_soc/soc/estimate_yosys.py --cop --depth
npu-utilization:
	$(NPU_PY) npu_soc/model/utilization.py; $(NPU_PY) npu_soc/model/utilization.py --why
	$(NPU_PY) npu_soc/model/sparsity.py $(PUBLIC:%=$(NPU)/survey/%.tflite) $(PRETRAINED:%=$(ARCH)/%.tflite) $(filter-out %dtln_noise_suppression.tflite %micro_speech_lstm.tflite,$(ZOOM:%=$(ZOO)/%.tflite))

# ---------------------------------------------------------------- the coprocessor on Linux and on FreeRTOS, on a simulated ZCU102 (docs/npu_firmware.md)
os-deps:
	STEPS="os toolchain" scripts/fetch_deps.sh
os-build:
	@npu_soc/os/qemu/build_rtl.sh
	@N=16 CORES=4 KB=256 XB=16 npu_soc/os/qemu/build_rtl.sh
	@npu_soc/os/qemu/build_qemu.sh
	@npu_soc/os/build_freertos.sh
	@npu_soc/os/build_linux.sh
os-test:
	@npu_soc/os/compare.py test
os-link:
	@npu_soc/os/link/test.sh
	@npu_soc/os/compare.py linktest
	@npu_soc/os/compare.py link
os-compare:
	npu_soc/os/compare.py models
	npu_soc/os/compare.py models --npu 4x16x16
	npu_soc/os/compare.py realtime
	npu_soc/os/compare.py together

npu-survey:
	$(NPU_PY) npu_soc/model/survey.py --check
	$(NPU_PY) npu_soc/model/survey.py

LLM := $(NPU_PY) npu_soc/model/llm.py
npu-llm: npu-soc
	npu_soc/sim/build_soc.sh
	SOC_SIM=$(NPU)/soc_dram_sim npu_soc/sim/build_soc.sh --sdram --sdram-init npu_soc/rtl/npu_core.v
	$(LLM) export $(ZOO)/stories260K.bin $(ZOO)/tok512.bin $(ZOO)/stories260K.llm
	$(LLM) export $(ZOO)/stories15M.bin $(ZOO)/tokenizer.bin $(ZOO)/stories15M.llm
	$(LLM) prompt $(ZOO)/stories260K.bin $(ZOO)/tok512.bin $(ZOO)/dog.raw --prompt "The dog was happy"
	@pids=; \
	 STEPS=140 MCYC=200 npu_soc/sim/run_llm.sh stories260K $(ZOO)/stories260K.llm chip & pids="$$pids $$!"; \
	 STEPS=20 npu_soc/sim/run_llm.sh uart260K $(ZOO)/stories260K.llm uart $(ZOO)/dog.raw & pids="$$pids $$!"; \
	 STEPS=16 MCYC=160 npu_soc/sim/run_llm.sh stories15M $(ZOO)/stories15M.llm sdram & pids="$$pids $$!"; \
	 rc=0; for p in $$pids; do wait $$p || rc=1; done; exit $$rc
	npu_soc/sim/check_llm.sh stories260K tok512
	npu_soc/sim/check_llm.sh stories15M tokenizer

npu-estimate: npu-soc npu-soc-sdram
	python3 npu_soc/soc/estimate_yosys.py

npu-quartus: npu-fw
	$(LITEX_PY) npu_soc/soc/npu_soc.py --target cv5cea9 --init-base $(NPU)/fw/tcm --output-dir $(NPU)/quartus \
	  $(if $(shell command -v quartus_sh),--build)
	@command -v quartus_sh >/dev/null || echo "Quartus not found: project written to $(NPU)/quartus/gateware (run build_npu_soc.sh there)"

npu-quartus-llm: npu-soc-sdram
	@: > $(NPU)/empty
	$(MAKE) -s -C npu_soc/sw fw APP=llm_app OUT=$(NPU)/fw_llm SOC=$(NPU)/quartus_sdram MODEL=$(NPU)/empty IMAGE=$(NPU)/empty XDEFS=-DLLM_IN_SDRAM STEPS=256
	$(if $(shell command -v quartus_sh),$(LITEX_PY) npu_soc/soc/npu_soc.py --target cv5cea9 --sdram --init-base $(NPU)/fw_llm/tcm --output-dir $(NPU)/quartus_sdram --build,\
	  @echo "Quartus not found: project written to $(NPU)/quartus_sdram/gateware (run build_npu_soc.sh there)")

BOARD_DIR ?= quartus
npu-program:
	quartus_pgm -m jtag -o "p;$(NPU)/$(BOARD_DIR)/gateware/npu_soc.sof"

npu-run:
	$(NPU_PY) npu_soc/sw/npu_run.py --port $(UART) $(IMAGE)
