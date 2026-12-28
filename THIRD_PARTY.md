# Open-source projects used

The NPU, its driver, the integration logic and the applications were written for this project. The CPUs, buses, NVDLA, the model runtime, the compilers and most of the test models come from the open-source projects below.

- Every project is pinned to one version. `scripts/fetch_deps.sh` (`make deps`, `make npu-deps`) downloads them into `third_party/`, `toolchain/` and `build/`; they are **not stored in this repository**.
- The few files from others that are in the repository are listed in section 7.
- "Version" in the tables is the first 8 characters of the commit, and the link points to that version.

## 1. What each of the three designs uses

| Design | Written for this project | Projects used |
|---|---|---|
| **Standalone NPU `npu_cop`** (main line, ZCU102 or larger) | NPU RTL, driver, operators, tests (`npu_soc/rtl/cop`, `npu_soc/sw`, `npu_soc/sim`) | TFLite Micro, FlatBuffers |
| Linux and RTOS firmware for `npu_cop` | Linux kernel drivers, the hardware layer for FreeRTOS, the link between the two, the shared application, the device and timing models for the simulation (`npu_soc/os`) | Linux, FreeRTOS, QEMU, xPack GCC |
| **LiteX SoC** (Cyclone V 5CEFA9F23I7N) | NPU RTL, driver, firmware, SoC configuration (`npu_soc/`) | LiteX, LiteDRAM, LiteX-Boards, Migen, VexRiscv, TFLite Micro, FlatBuffers |
| **X-HEEP + NVDLA** (ZCU104) | The bridge logic between the two, tensor memory, bare-metal firmware layer, face detection program, model conversion (`hw/`, `sw/`, `tools/`) | X-HEEP (with cv32e40p and other IP), NVDLA hardware and software, MTCNN |

## 2. Hardware and SoC

| Project | Version | License | Purpose | Modified? |
|---|---|---|---|---|
| [x-heep/x-heep](https://github.com/x-heep/x-heep) (formerly esl-epfl/x-heep) | [`ba927f13`](https://github.com/x-heep/x-heep/tree/ba927f130f7a43f401141974a4b21bba51cf11cb) | Solderpad 0.51; the source files are marked Apache-2.0 WITH SHL-2.1 | RISC-V MCU: CPU, bus, SRAM, peripherals, debug | One patch, `patches/x-heep/`, which only changes how the Verilator version string is read. In addition, files that its own generator produces again from `configs/xheep_nvdla.py` |
| [nvdla/hw](https://github.com/nvdla/hw) | [`1a65f1f5`](https://github.com/nvdla/hw/tree/1a65f1f5b48268accaa47c95f95c2601918be095) | NVIDIA Open NVDLA License 1.0 | The NVDLA nv_small RTL and NVIDIA's official tests | No |
| [enjoy-digital/litex](https://github.com/enjoy-digital/litex) | [`0795032f`](https://github.com/enjoy-digital/litex/tree/0795032fce382837c6c8b27ab08e0ea2bf26ecea) | BSD-2-Clause | SoC generator: bus, UART, timer, clocks | No |
| [enjoy-digital/litedram](https://github.com/enjoy-digital/litedram) | [`04a7bba0`](https://github.com/enjoy-digital/litedram/tree/04a7bba07a22175eeeaec59ce6735cf8d4518d87) | BSD-2-Clause | SDRAM controller | No |
| [litex-hub/litex-boards](https://github.com/litex-hub/litex-boards) | [`51a4f958`](https://github.com/litex-hub/litex-boards/tree/51a4f958a7c8e8504650624b6c0426128de584a8) | BSD-2-Clause | Pinout of the QMTECH 5CEFA5F23 board, used **for the time being**; compare it with the actual schematic before going to a board | No |
| [m-labs/migen](https://github.com/m-labs/migen) | [`e19524c9`](https://github.com/m-labs/migen/tree/e19524c963a8342952840983047557707fbe0b6a) | BSD-2-Clause | The hardware description language that LiteX uses | No |
| [litex-hub/pythondata-cpu-vexriscv](https://github.com/litex-hub/pythondata-cpu-vexriscv) | [`642ecfed`](https://github.com/litex-hub/pythondata-cpu-vexriscv/tree/642ecfed1c84460555d6d803d660cc60cfc1ecb6) | MIT | CPU of the LiteX SoC: pre-generated Verilog of [SpinalHDL/VexRiscv](https://github.com/SpinalHDL/VexRiscv) (MIT) | No |

## 3. IP included with X-HEEP that is built into the SoC

These are downloaded together with X-HEEP (`third_party/x-heep/hw/vendor`). X-HEEP's `*.lock.hjson` files pin their versions, and they are not modified.

| Project | Version | License | Purpose |
|---|---|---|---|
| [openhwfoundation/cv32e40p](https://github.com/openhwfoundation/cv32e40p) (formerly openhwgroup/cv32e40p) | `a43277c0` | Solderpad 0.51 | **CPU of the X-HEEP version** (RV32IMC) |
| [lowRISC/opentitan](https://github.com/lowRISC/opentitan) | `47a0f479` | Apache-2.0 | UART, I2C, timer, interrupt controller, basic components |
| [x-heep/xheep_opentitan_spi_host](https://github.com/x-heep/xheep_opentitan_spi_host) | `91acf0f3` | Apache-2.0 | SPI controller |
| [x-heep/xheep_dma](https://github.com/x-heep/xheep_dma), [xheep_spi](https://github.com/x-heep/xheep_spi), [xheep_i2s](https://github.com/x-heep/xheep_i2s) | `ef6b7124`, `35c6e5f8`, `61b2d749` | Apache-2.0 WITH SHL-2.1, Apache-2.0 (according to the file headers) | DMA, SPI subsystem, I2S |
| [x-heep/obi_spi_slave](https://github.com/x-heep/obi_spi_slave), [cluster_interconnect](https://github.com/x-heep/cluster_interconnect) | `f08cf8c9`, `1bb8f567` | Solderpad 0.51 | SPI slave, bus arbitration |
| pulp-platform: [axi](https://github.com/pulp-platform/axi), [common_cells](https://github.com/pulp-platform/common_cells), [register_interface](https://github.com/pulp-platform/register_interface), [riscv-dbg](https://github.com/pulp-platform/riscv-dbg) | `e55ae2a7`, `9ca8a765`, `8e8c209e`, `618ee6e0` | Solderpad 0.51 | Bus components, common components, register interface, JTAG debug |
| pulp-platform: [tech_cells_generic](https://github.com/pulp-platform/tech_cells_generic), [gpio](https://github.com/pulp-platform/gpio), [serial_link](https://github.com/pulp-platform/serial_link), [axi_slice](https://github.com/pulp-platform/axi_slice), [obi](https://github.com/pulp-platform/obi) | `fca524a1`, `61b84281`, `c55df03a`, `a4f72bc2`, `0155fc34` | Solderpad 0.51 | Clock components, GPIO, chip-to-chip link, bus components |
| [openhwfoundation/cvfpu](https://github.com/openhwfoundation/cvfpu) (formerly pulp-platform/fpnew) | `79e45313` | Comes with both Apache-2.0 and Solderpad 0.51 | Floating-point unit of cv32e40p; in the file list, but not enabled in this design |

## 4. Software

| Project | Version | License | Purpose | Modified? |
|---|---|---|---|---|
| [tensorflow/tflite-micro](https://github.com/tensorflow/tflite-micro) | [`0afb6241`](https://github.com/tensorflow/tflite-micro/tree/0afb6241d6e1e08e2f09efc4db2ba9eda538794c) | Apache-2.0 | Model runtime. It computes the operators that the NPU does not support on the CPU, and its reference operators are the **reference results** of the NPU tests (except for a few functions it does not have, such as GELU) | No |
| [google/flatbuffers](https://github.com/google/flatbuffers) | [`v25.9.23`](https://github.com/google/flatbuffers/tree/v25.9.23) | Apache-2.0 | Reads `.tflite` files; only the header files are used | No |
| [nvdla/sw](https://github.com/nvdla/sw) | [`79538ba1`](https://github.com/nvdla/sw/tree/79538ba1b52b040a4a4645f630e457fa01839e90) | BSD-3-Clause | `kmd/firmware` is compiled into the RISC-V firmware; `nvdla_compiler` (the official prebuilt program) converts the models | No; the bare-metal layer that replaces the Linux driver is separate, in `sw/nvdla_bm` |
| [xpack-dev-tools/riscv-none-elf-gcc-xpack](https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack) | [`v15.2.0-1`](https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/tag/v15.2.0-1) | Packaging scripts MIT; GCC and newlib under their own licenses | RISC-V compiler; the firmware links the newlib-nano and libgcc that come with it | No |
| [torvalds/linux](https://github.com/torvalds/linux), from [kernel.org](https://www.kernel.org/) | [6.18.71](https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.18.71.tar.xz) | GPL-2.0-only WITH Linux-syscall-note | Linux firmware for `npu_cop`; the minimal configuration is in `npu_soc/os/linux/kernel.config` | No; the driver `npu_cop_drv.c` is a module compiled separately |
| [FreeRTOS/FreeRTOS-Kernel](https://github.com/FreeRTOS/FreeRTOS-Kernel) | [`89592801`](https://github.com/FreeRTOS/FreeRTOS-Kernel/tree/89592801dd8b73329a7583719b7e3567b50910e5) (V11.3.3) | MIT | RTOS firmware for `npu_cop`, using the official `ARM_CR5` and `ARM_AARCH64` ports | No |
| xpack-dev-tools: [aarch64-none-elf-gcc-xpack](https://github.com/xpack-dev-tools/aarch64-none-elf-gcc-xpack), [arm-none-eabi-gcc-xpack](https://github.com/xpack-dev-tools/arm-none-eabi-gcc-xpack) | v14.2.1-1.1 | Packaging scripts MIT; GCC and newlib under their own licenses | Compile the FreeRTOS firmware for Cortex-A53 and Cortex-R5; the firmware links the newlib and libgcc that come with them | No |
| litex-hub: [pythondata-software-picolibc](https://github.com/litex-hub/pythondata-software-picolibc), [pythondata-software-compiler_rt](https://github.com/litex-hub/pythondata-software-compiler_rt) | `6a13ccce`, `6eb76609` | The licenses included with each | Only needed while LiteX's generator runs, **not** linked into the firmware | No |

## 5. Models and data

Apart from MTCNN and the two test photos, none of these are in the repository.

| Source | License | What is used |
|---|---|---|
| [kpzhang93/MTCNN_face_detection_alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment) [`4617f55b`](https://github.com/kpzhang93/MTCNN_face_detection_alignment/tree/4617f55b08846aea1b2328e9c12e48df91b3d725) | MIT | Face detection networks det1–det3 (`models/mtcnn/src`) |
| [FSA/OWI Color Photographs, Library of Congress](https://www.loc.gov/collections/fsa-owi-color-photographs/), obtained through Wikimedia Commons | Public domain (works of the US federal government) | The two test photos; section 7 gives their origin |
| [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | Apache-2.0 | Face detection BlazeFace (short range), converted to INT8 by `npu_soc/model/make_model.py`; hand tracking Hands Lite, converted to INT8 separately |
| [mlcommons/tiny](https://github.com/mlcommons/tiny) | Apache-2.0 | The 4 MLPerf Tiny models: keyword spotting, person presence, image classification, anomalous sound detection |
| Examples that come with [tensorflow/tflite-micro](https://github.com/tensorflow/tflite-micro) | Apache-2.0 | person_detect, keyword_scrambled, micro_speech_lstm, dtln (original: [breizhn/DTLN](https://github.com/breizhn/DTLN), MIT) |
| [google-coral/test_data](https://github.com/google-coral/test_data) | Apache-2.0 | 6 pretrained models: MobileNetV2, ResNet-50, SSD, EfficientDet-Lite0, MoveNet, U-Net (MobileNetV2 backbone) |
| [keras-team/keras](https://github.com/keras-team/keras) applications | Apache-2.0 | 5 sets of ImageNet weights: MobileNetV3-Small, EfficientNet-B0, DenseNet-121, Inception-v3, ConvNeXt-Tiny |
| [karpathy/llama2.c](https://github.com/karpathy/llama2.c), [tinyllamas](https://huggingface.co/karpathy/tinyllamas) | MIT | Two small language models and the tokenizer; the inference program `npu_soc/sw/llm.c` was written for this project |
| `ecg/src/ybc` in [zhewei11/QT_ai_assistant](https://github.com/zhewei11/QT_ai_assistant) | That project does not state the upstream source or a license | The 5 ybc models for ECG. They are only read locally; **confirm the license before publishing or distributing them** |
| [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) (PhysioNet) | ODC-By 1.0 | Calibration and test data for ECG |

The other architectures in `npu_soc/model/make_arch.py` (ResNet, U-Net, ViT, Swin, YOLOv8n, MobileFaceNet, DeepLab, TCN and others) were rebuilt in Keras from their published network structures, with random weights. None of the original authors' code or weights are used.

## 6. Development and verification tools

Used only during development; none of them end up in the hardware or the firmware.

| Project | Version | License | Purpose |
|---|---|---|---|
| [verilator/verilator](https://github.com/verilator/verilator) | 5.038 | LGPL-3.0 or Artistic-2.0 | All RTL simulation and lint |
| [YosysHQ/yosys](https://github.com/YosysHQ/yosys) | 0.71 | ISC | FPGA resource estimates, tests of the synthesized netlist |
| [zachjs/sv2v](https://github.com/zachjs/sv2v) | 0.0.13 | BSD-3-Clause | Converts SystemVerilog to Verilog |
| [steveicarus/iverilog](https://github.com/steveicarus/iverilog), [Z3Prover/z3](https://github.com/Z3Prover/z3) | 12.0, 4.16.0 | GPL-2.0, MIT | The checks in `make npu-cop-check` |
| [google-ai-edge/LiteRT](https://github.com/google-ai-edge/LiteRT) | 2.5.0, quantizer 0.13.0 | Apache-2.0 | Converts models to INT8 and runs them on a PC |
| [tensorflow/tensorflow](https://github.com/tensorflow/tensorflow) | 2.22.1 | Apache-2.0 | Generates the test models |
| [pytorch/pytorch](https://github.com/pytorch/pytorch), [MIT-LCP/wfdb-python](https://github.com/MIT-LCP/wfdb-python) | The versions in the user's environment | BSD-3-Clause, MIT | Read the ECG weights and the ECG data, in that order |
| [qemu/qemu](https://gitlab.com/qemu-project/qemu), from [download.qemu.org](https://download.qemu.org/) | 11.1.4 | GPL-2.0, some files under other compatible licenses | Simulates the ZCU102's processors, which run Linux and FreeRTOS. **Modified**: `npu_soc/os/qemu/qemu.patch`; an NPU device and separate timing for each processor are added as well |
| [x-heep/fusesoc](https://github.com/x-heep/fusesoc), [x-heep/edalize](https://github.com/x-heep/edalize) | As specified by X-HEEP | BSD-2-Clause | X-HEEP's build tools |

The Docker images `ubuntu:20.04` (NVDLA's tools run only on x86-64 Linux) and `debian:trixie-slim` (builds the Linux firmware) are used as well, and so are the Python packages listed in `requirements.txt` and `npu_soc/requirements.txt`.

## 7. Files in this repository that come from others

| File | Source | License | What was changed |
|---|---|---|---|
| `hw/fpga/zcu104/xilinx_xheep_nvdla_wrapper.sv` | `hw/fpga/xilinx_core_v_mini_mcu_wrapper.sv` of X-HEEP (EPFL) | Apache-2.0 WITH SHL-2.1 | About half of the lines come from the original. Only the ZCU104 was kept, and NVDLA's clocks and connections were added |
| `hw/tb/xheep_nvdla/tb_xheep_nvdla.sv` | Same as above | Same as above | Only the X-HEEP connections come from the original |
| `configs/xheep_nvdla.py` | `configs/general.py` of X-HEEP (EPFL) | Apache-2.0 | CPU, memory sizes and NVDLA's address range |
| `npu_soc/soc/npu_soc.py` | `targets/qmtech_5cefa5.py` of LiteX-Boards (Hans Baier) | BSD-2-Clause | Only the clocks and the SDRAM connection follow the original, about 9 lines |
| `tools/model/caffe_pb/` | `ditcaffe.proto` of nvdla/sw, derived from [BVLC/caffe](https://github.com/BVLC/caffe) | BSD-3-Clause, BSD-2-Clause | Unchanged; `ditcaffe_pb2.py` is generated from it |
| `npu_soc/os/qemu/qemu.patch` | QEMU 11.1.4 | Depends on the file: GPL-2.0-or-later, LGPL-2.1-or-later, MIT | A patch file; its context lines come from the original files |
| `models/mtcnn/src/det*.prototxt`, `det*.caffemodel` | kpzhang93/MTCNN_face_detection_alignment (Kaipeng Zhang) | MIT | Unchanged |
| `models/mtcnn/src/test1.jpg` | [Women workers employed as wipers in the roundhouse having lunch in their rest room](https://commons.wikimedia.org/wiki/File:Roundhouse_wipers.jpg), photo by Jack Delano, April 1943; Library of Congress LC-DIG-fsac-1a34808 | Public domain | Cropped to the right half, 640×480 |
| `models/mtcnn/src/test2.jpg` | [Annette del Sur publicizing salvage campaign in yard of Douglas Aircraft Company](https://commons.wikimedia.org/wiki/File:Annette_del_Sur_publicizing_salvage_campaign_1a35347v.jpg), photo by Alfred T. Palmer, October 1942; Library of Congress LC-DIG-fsac-1a35347 | Public domain | Cropped and scaled down to 640×480 |

**Files written for this project that are not under Apache-2.0:** `npu_cop_dev.c`, `icount-model.c` and `timing.c` in `npu_soc/os/qemu/` are compiled into QEMU or loaded by it, and are under GPL-2.0-or-later. In `npu_soc/os/linux/`, the kernel drivers, the interface header and the device tree are under GPL-2.0-only or Apache-2.0, at your choice (the header also has the Linux-syscall-note), and the kernel configuration is under GPL-2.0-only. The first line of each file states its license.

**Use the compiled QEMU only for local testing and do not distribute it:** it loads the Apache-2.0 model of the NPU, while QEMU as a whole is under GPL-2.0, and the two licenses are not compatible.

The full license texts are in `LICENSE`, `licenses/`, `tools/model/caffe_pb/LICENSE` and `models/mtcnn/src/LICENSE.MTCNN`.

The two photos were taken by photographers of the US federal government as part of their official duties. They are in the public domain in the United States, and the Library of Congress states that there are no known restrictions on their use. They show real people, so please use them only as test data, not to endorse or advertise a product.

**All other files were written for this project.** On 2026-12-25, the 155 code files of this repository were compared line by line with 12,088 source files of the projects above. Apart from the files in the table, only interface names, `#include` lines and common statements are the same, and the NPU's RTL (`npu_soc/rtl/`) contains no upstream code. On 2026-12-27, the 43 files in `npu_soc/os/` were compared in the same way with 7,625 source files from TFLite Micro and the relevant directories of QEMU, FreeRTOS and Linux. Apart from `qemu.patch`, only configuration names, device tree properties and common declarations are the same.

## 8. Projects that were evaluated but not used

| Project | Why it was not used |
|---|---|
| [ztachip/ztachip](https://github.com/ztachip/ztachip) | Supports only 8 TFLite operators; U-Net and ordinary transformers would need additions |
| [google-coral/coralnpu](https://github.com/google-coral/coralnpu) | Has the functions we need, but takes about 3 times the logic of a 5CEA9 or more |
| [ucb-bar/gemmini](https://github.com/ucb-bar/gemmini), [tensil-ai/tensil](https://github.com/tensil-ai/tensil), [FeSens/openTPU](https://github.com/FeSens/openTPU), [google/CFU-Playground](https://github.com/google/CFU-Playground) | See [docs/open_source_npu_evaluation.md](docs/open_source_npu_evaluation.md) |
| [sld-columbia/esp](https://github.com/sld-columbia/esp), [Efinix-Inc/tinyml](https://github.com/Efinix-Inc/tinyml) | The platform or board does not match, see [docs/litex_npu_evaluation.md](docs/litex_npu_evaluation.md) |
| Three community implementations of Eyeriss v2 ([BoooC](https://github.com/BoooC/CNN-Accelerator-Based-on-Eyeriss-v2), [SingularityKChen](https://github.com/SingularityKChen/dl_accelerator), [arasi15](https://github.com/arasi15/CNN-Accelerator-Implementation-based-on-Eyerissv2)) | All incomplete; only ideas from the paper were used, no code, see [docs/npu_utilization.md](docs/npu_utilization.md) |

## 9. License of this project

The files written for this project are under the [Apache License 2.0](LICENSE); the files in section 7 keep their original licenses. A few files in `npu_soc/os/` are under the GPL, see section 7. The third-party projects are not in the repository. Once downloaded, each is subject to its own license, which also has to be observed when you distribute build results (bitstreams, firmware).

To change the version of any project, edit `scripts/fetch_deps.sh`, run the tests again and update this document.
