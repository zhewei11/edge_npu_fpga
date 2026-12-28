# edge_npu_fpga: edge AI accelerators on an FPGA

CPU + NPU designs that run a wide range of INT8 neural networks on an FPGA. Models are standard `.tflite` files: vision (ResNet, U-Net, YOLOv8n, MobileNet), transformers, and time series (TCN, LSTM, ECG). The LiteX version can also run small language models.

There are three designs:

| Design | What it is | Target FPGA | Code | Document |
|---|---|---|---|---|
| **Standalone NPU `npu_cop` (main line)** | A custom INT8 NPU that is independent in the same way as NVDLA: it has its own registers, buffer, DMA and interrupt, and connects to the host CPU over AXI. Parameters set its size | ZCU102 or larger | `npu_soc/rtl/cop`, `npu_soc/sw` | [npu_coprocessor.md](docs/npu_coprocessor.md) |
| **LiteX SoC** | A RISC-V CPU (VexRiscv) and a custom NPU share the on-chip memory, so one FPGA is the complete system | Cyclone V 5CEFA9F23I7N | `npu_soc/` | [litex_npu_evaluation.md](docs/litex_npu_evaluation.md) |
| **X-HEEP + NVDLA** | A RISC-V MCU with NVIDIA's open-source accelerator, running MTCNN face detection | ZCU104 | `hw/`, `sw/`, `tools/`, `configs/` | [second half of this page](#x-heep--nvdla-version), [spec_evaluation.md](docs/spec_evaluation.md) |

> **Status (2026-12-27): all three designs have been verified in simulation only.** Vivado/Quartus synthesis, real clock speeds and tests on a board have not been done yet.
> The Linux and FreeRTOS firmware for `npu_cop` is written and has run on a simulated ZCU102 ([comparison](docs/npu_firmware.md)), and so is the [link between the two](docs/npu_link.md).
> Resource figures are Yosys estimates. Times for `npu_cop` assume a 100 MHz clock.

## Current results (`npu_cop`)

| | 8×8 (64 MACs) | Four 16×16 (1,024 MACs) |
|---|---|---|
| MobileNetV2 224×224 | 63 ms | 8.5 ms |
| YOLOv8n 320×320 | 212 ms | 26 ms |
| ResNet-50 224×224 | 691 ms | 67 ms |
| U-Net 96×96 | 56 ms | 6.0 ms |
| ViT-Tiny 96×96 | 58 ms | 17 ms |
| Share of the ZCU102's LUT / BRAM / DSP | 7% / 17% / 4% | 53% / 49% / 51% |

- The times include DRAM transfers but **not the work done on the CPU** (softmax, for example). For times that include the CPU and the operating system, see [npu_firmware.md](docs/npu_firmware.md).
- In simulation at both sizes, 39 models and 15 application model files give output that is bit-exact with TFLite Micro on a PC. There are also about 54,000 random tests.
- Hand tracking at 60 FPS, 1 kHz control and ECG, with recommended configurations: [npu_applications.md](docs/npu_applications.md).

## GitHub projects used

The NPU, its driver and the integration logic were written for this project. Everything else builds on the projects below. **The full list is in [THIRD_PARTY.md](THIRD_PARTY.md)**: the pinned version and license of each project, whether it was modified, and which files here are adapted from someone else's work.

| Project | Used in | Role |
|---|---|---|
| [tensorflow/tflite-micro](https://github.com/tensorflow/tflite-micro) | `npu_cop`, LiteX SoC | Model runtime, and the reference that the tests compare against |
| [enjoy-digital/litex](https://github.com/enjoy-digital/litex), [litedram](https://github.com/enjoy-digital/litedram), [litex-hub/litex-boards](https://github.com/litex-hub/litex-boards), [m-labs/migen](https://github.com/m-labs/migen) | LiteX SoC | SoC generator, SDRAM controller, pinout |
| [SpinalHDL/VexRiscv](https://github.com/SpinalHDL/VexRiscv) | LiteX SoC | RISC-V CPU |
| [x-heep/x-heep](https://github.com/x-heep/x-heep) (formerly esl-epfl/x-heep) | X-HEEP + NVDLA | RISC-V MCU (the CPU is cv32e40p) |
| [nvdla/hw](https://github.com/nvdla/hw), [nvdla/sw](https://github.com/nvdla/sw) | X-HEEP + NVDLA | nv_small accelerator, its firmware and model compiler |
| [kpzhang93/MTCNN_face_detection_alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment) | X-HEEP + NVDLA | Face detection model |
| [torvalds/linux](https://github.com/torvalds/linux) (6.18 long-term release), [FreeRTOS/FreeRTOS-Kernel](https://github.com/FreeRTOS/FreeRTOS-Kernel) | `npu_cop` | The two operating systems that control the NPU |
| [qemu/qemu](https://github.com/qemu/qemu) | `npu_cop` | Simulates the ZCU102's processors, connected to the NPU's RTL; modified |
| [verilator/verilator](https://github.com/verilator/verilator), [YosysHQ/yosys](https://github.com/YosysHQ/yosys) | All | Simulation, resource estimates |

Third-party source code is not stored in this repository. Scripts download the pinned versions.

## Getting started

`make help` lists every target. For the NPU:

```bash
make npu-deps          # download the pinned third-party projects, models and compilers; set up Python
make npu-cop-check     # lint and formal proof of the DMA, no simulation (about 20 seconds)
make npu-cop-test      # registers, DMA, error handling, random operations, compared bit for bit (about 2 minutes)
make npu-cop-test N=16 CORES=4 KB=256 XB=16      # the same for four 16×16 arrays
make npu-zoo npu-arch npu-public                 # run 36 models on the whole LiteX SoC; also produces the models for the next step
make npu-cop-models    # run 39 models on npu_cop (about 4 minutes)
make npu-stream        # time-series models, inference step by step in real time (about 1 minute)
make os-deps os-build  # Linux and FreeRTOS firmware, and the QEMU that simulates the ZCU102 (needs Docker, downloads about 0.7 GB)
make os-test           # models and the 1 kHz loop on four systems (about 1 minute)
make os-link           # Linux sends targets to the 1 kHz loop on the Cortex-R5; what happens when one side fails
```

The X-HEEP + NVDLA version starts with `make deps`; see the [second half](#quick-start).

You need macOS (arm64) or Linux x86-64, Verilator 5 and Python 3.12. Resource estimates and `npu-cop-check` also need Yosys, sv2v, Icarus Verilog and Z3. Building for the FPGA needs a Windows or Linux computer with Vivado or Quartus.

## Directory layout

```
npu_soc/rtl/cop/        RTL of the standalone NPU (npu_cop); the top level is npu_cop.v
npu_soc/rtl/            RTL of the NPU in the LiteX SoC
npu_soc/sw/             driver, NPU operators, firmware, streaming inference, language models
npu_soc/os/             Linux drivers, FreeRTOS firmware, the link between them, simulated ZCU102
npu_soc/sim/            random tests, model tests, simulation of the whole SoC and of two NPUs
npu_soc/model/          generates, converts and analyzes models
npu_soc/apps/           joint mapping, ECG data processing and training
npu_soc/soc/            LiteX SoC, Yosys resource estimates
hw/ sw/ tools/ configs/ X-HEEP + NVDLA version, details in the second half
models/                 MTCNN model and two test photos
scripts/ docker/        dependency downloads, build and board scripts, container for the NVDLA tools
patches/                patches for third-party projects
LICENSE                 license of this project: Apache License 2.0
licenses/               full text of the other licenses that apply to files adapted from third parties
docs/                   documents
```

`build/`, `third_party/`, `toolchain/` and `.venv/` are created by the commands and are not in the repository.

## Documents

| Document | Contents |
|---|---|
| [npu_coprocessor.md](docs/npu_coprocessor.md) | The standalone NPU: architecture, parameters, registers, driver, verification, and the plan for connecting it to a ZCU102 |
| [npu_firmware.md](docs/npu_firmware.md) | Linux and RTOS firmware compared: model run times, 1 kHz real-time behavior, both running together |
| [npu_link.md](docs/npu_link.md) | How a program on Linux and the 1 kHz loop on the Cortex-R5 exchange targets, commands and states, and what happens when one side fails |
| [npu_applications.md](docs/npu_applications.md) | Hand tracking, joint mapping, a 1 kHz time-series network, ECG |
| [npu_realtime.md](docs/npu_realtime.md) | Real-time processing of time-series models such as TCNs |
| [npu_utilization.md](docs/npu_utilization.md) | MAC utilization, and a comparison with Eyeriss v2 |
| [litex_npu_evaluation.md](docs/litex_npu_evaluation.md) | LiteX SoC: options compared, supported models, resources, notes for running on a board |
| [open_source_npu_evaluation.md](docs/open_source_npu_evaluation.md) | Why no existing open-source NPU was adopted as is |
| [spec_evaluation.md](docs/spec_evaluation.md) | Specification review of X-HEEP + NVDLA |
| [cyclone_v_evaluation.md](docs/cyclone_v_evaluation.md) | Moving X-HEEP + NVDLA to a Cyclone V |

# X-HEEP + NVDLA version

A RISC-V SoC with a deep-learning accelerator, built from open-source projects. The application is **MTCNN face detection**:

| Component | Source | Role |
|---|---|---|
| X-HEEP (cv32e40p, RV32IMC) | [x-heep/x-heep](https://github.com/x-heep/x-heep) `ba927f13` | Host MCU: runs the NVDLA firmware, MTCNN pre- and post-processing, UART/JTAG |
| NVDLA nv_small (INT8, 64 MACs) | [nvdla/hw](https://github.com/nvdla/hw) master `1a65f1f5` | Accelerates convolution, pooling and activation |
| NVDLA firmware + compiler | [nvdla/sw](https://github.com/nvdla/sw) master `79538ba1` | `kmd/firmware` (bare-metal port), `nvdla_compiler` (Caffe → loadable) |
| MTCNN P/R/O-Net | Kaipeng Zhang (MIT) | Face detection model (`models/mtcnn/src`) |
| xPack RISC-V GCC 15.2.0-1 | xpack-dev-tools | Cross compiler (`riscv-none-elf-`) |

Target board: **AMD ZCU104** (XCZU7EV-2, programmable logic only, the processing system is not used). X-HEEP supports this board natively, and the pinout is the same as in X-HEEP's ZCU104 flow.

> The models, the build, the RTL co-simulation and the simulation of the whole SoC all pass. **Vivado synthesis, implementation and tests on the board have not been done yet.** Before going to a board, read the open points in [docs/spec_evaluation.md](docs/spec_evaluation.md).

## System architecture

```
                 ZCU104 PL                                       clk_sys 15 MHz │ clk_dla 100 MHz
 ┌────────────────────────────────────────────────────────────────────────────┐
 │ x_heep_system (cv32e40p, 8×32 KiB SRAM, UART, SPI, DMA, FIC ...)           │
 │   ext_peripheral_slave (reg) 0x200C0000 ──► nvdla_reg2csb ──► NVDLA CSB    │
 │   ext_core_instr/data, debug, DMA (OBI) ──► xbar ──► dla_obi_cdc_port ─┐   │
 │   intr_ext_peripheral (FIC #15)  ◄──────────── NVDLA dla_intr          │   │
 └─────────────────────────────────────────────────────────────────────── │ ──┘
                                                                          ▼ (toggle CDC)
                     NV_nvdla (nv_small) ── DBB (AXI) ──► nvdla_dbb_slave ──► dla_mem
                                                                     2 MiB @ 0xC0000000
                                                                     64 × URAM288, read latency 3
```

- **CSB (registers):** the CPU writes `0x200C0000 + 4×reg` as 32-bit MMIO, and `nvdla_reg2csb` converts it to the NVDLA CSB (`addr[17:2]`).
- **Tensor memory:** 2 MiB reserved for NVDLA (weights, descriptors, feature maps, input image), which NVDLA reads and writes over DBB. The CPU, DMA and debugger access it directly at `0xC0000000` (req/ack across the clock domains).
- **Interrupt:** NVDLA `dla_intr` → line 15 of the X-HEEP fast interrupt controller (mcause 31).

### Memory map

| Address | Size | Contents |
|---|---|---|
| `0x0000_0000` | 128 KiB | X-HEEP SRAM: code (ram0–3) |
| `0x0002_0000` | 128 KiB | X-HEEP SRAM: data/bss/stack (ram4–7) |
| `0x2006_0000` | | Fast interrupt controller (PENDING/CLEAR/ENABLE) |
| `0x200C_0000` | 256 KiB | NVDLA CSB registers |
| `0xC000_0000` | 1,256,704 B | `dla_image.bin`: loadables of the 8 networks (weights, descriptors, register streams) |
| `0xC013_2D00` | 230,400 B | Input image, 320×240 RGB888 |
| `0xC016_B100` | 453,632 B | Scratch space for intermediate feature maps |
| `0xC01F_FFFF` | | End of the tensor memory (2 MiB) |

## Files

```
configs/xheep_nvdla.py        X-HEEP mcu-gen configuration (cv32e40p, 8 banks, ext peripheral 0xC0000)
hw/rtl/                       integration RTL: nvdla_subsystem, DBB slave, CSB bridge, CDC, tensor memory, xheep glue
hw/fpga/zcu104/               ZCU104 top, XDC, Vivado project generator, build and programming Tcl, Verilator lint
hw/nvdla/gen_filelists.py     nv_small file lists (shared by Verilator, Vivado and Yosys)
hw/tb/nvdla_ss/               L2: co-simulation of nvdla_subsystem and the firmware built for the host
hw/tb/xheep_nvdla/            L3: the whole SoC (X-HEEP + NVDLA) running a RISC-V ELF
sw/nvdla_bm/                  bare-metal layer for the NVDLA firmware (replaces the Linux KMD), X-HEEP HAL
sw/apps/face_detect/          MTCNN application (image pyramid, NMS, bbox regression, R/O-Net crops)
tools/model/                  Caffe parser, MTCNN reference implementation, NVDLA-friendly rewrite + INT8 calibration
tools/nvdla/                  batch runs of nvdla_compiler, loadable parser, tensor memory image packer
tools/sim/                    prepares simulation data and compares results (cosim_check.py)
tools/fpga/                   Yosys resource estimates (NVDLA; X-HEEP through sv2v)
scripts/                      dependency downloads, X-HEEP app build, running on the board
```

## Requirements

| Purpose | Requirement |
|---|---|
| Models, simulation, software | macOS (arm64) or Linux x86-64; Python 3.10+; Verilator ≥ 5.0; Docker (`nvdla_compiler` and the nv_small RTL generator are x86-64 Linux programs, which run in a `linux/amd64` container on macOS) |
| FPGA | Linux + Vivado (X-HEEP upstream tests with 2024.2); ZCU104 board files (included with X-HEEP) |
| Board | X-HEEP ESL programmer (FT4232H, connected to JTAG + UART on the PMOD), OpenOCD (with ftdi), picocom |
| Resource estimates (optional) | Yosys ≥ 0.40, sv2v (`brew install yosys sv2v`); Vivado and Quartus are not needed |

## Quick start

```bash
make deps              # third-party repositories (pinned commits), patches, venv, RISC-V toolchain, Docker image, nv_small RTL
make models            # MTCNN → NVDLA-friendly networks + INT8 calibration tables (build/models/mtcnn)
make loadables         # nvdla_compiler --configtarget nv_small --cprecision int8 (in the container)
make dla-image         # pack into the tensor memory image + dla_nets.{c,h}
make nvdla-filelists   # nv_small file lists
make xheep-gen         # X-HEEP mcu-gen (configs/xheep_nvdla.py)
make app               # ELF for the board (build/xheep_app/face_detect_nvdla.elf, 15 MHz, UART 9600)
```

### Verification (no FPGA needed)

```bash
make cases             # test images → 320×240 frames, reference tensors for each network, fp32 reference faces
make nvdla-official    # NVIDIA's own nv_small tests (81 tests, each checked by CRC, 1–2 minutes)
make sim-l2            # L2: the 8 networks on the NVDLA RTL, compared with the INT8 model
make sim-l2-stall      # L2 + random DBB back-pressure: the output must be bit-exact
make sim-l2-app        # L2: complete MTCNN (test1/test2) compared with the fp32 reference (IoU ≥ 0.7)
make sim-l3            # L3: X-HEEP runs a RISC-V ELF that drives NVDLA (pnet_s5); the result must be bit-exact with L2
make sim-l3-app        # L3: MTCNN on a whole image (about 46 minutes of simulation)
make fpga-lint         # elaborate the ZCU104 top from the same file set as Vivado (stubs for the Xilinx primitives)
make fpga-estimate     # synthesize NVDLA nv_small for UltraScale+ with Yosys, estimate LUT/FF/DSP/BRAM (about 5 minutes)
make fpga-estimate-cv  # the same for Cyclone V (ALM/M10K/DSP), see docs/cyclone_v_evaluation.md
make fpga-estimate-xheep  # convert the X-HEEP side to Verilog with sv2v and synthesize it with Yosys (EST_FAMILY=cyclonev|xcup, about 6 minutes)
```

### FPGA (needs Vivado)

```bash
source <Vivado>/settings64.sh
make xheep-fpga-setup  # X-HEEP FuseSoC zcu104 target (setup only, to get the X-HEEP file list and SRAM IP scripts)
make fpga              # create the project → synthesis → implementation → bitstream + reports (build/fpga/zcu104/)
make fpga-program      # program the PL over USB-JTAG (J164)
make fpga-run IMAGE=models/mtcnn/src/test1.jpg UART=/dev/ttyUSB2
```

After `make fpga`, check `build/fpga/zcu104/reports/summary.txt` first:

1. `URAM` should be 64 (the tensor memory).
2. The setup slack of `clk_sys` and `clk_dla` should be positive.
3. `cdc.rpt` should show no unhandled clock domain crossings (apart from the async FIFOs inside NVDLA, `dla_obi_cdc_port` and `dla_rstgen`).

`fpga-run` loads these over JTAG in order: ELF → `dla_image.bin` (→ `0xC0000000`) → image (→ `0xC0132D00`), then runs to `_exit`.
`boot_select_i` (SWITCHES in X-HEEP's `pin_assign.xdc`, pin D4) must be 0, otherwise the X-HEEP boot ROM does not wait for the JTAG load.
UART output format:

```
[app] run 0: 2 face(s), ... us total (P-Net pre ... / NVDLA ... / post ..., R-Net ..., O-Net ...)
FACE 0 x1 y1 x2 y2 score l1x..l5x l1y..l5y      # coordinates ×10 (pixels), score ×10000
```

`tools/sim/cosim_check.py app --uart <log> --ref <img>.ref.json` compares the UART results with the fp32 reference.
Loading the 1.2 MB image over 1 MHz JTAG takes several minutes. If the previous run was interrupted, press CPU_RESET before loading again (`monitor reset halt` does not reset NVDLA).

## Verification levels and current results

| Level | What it covers | Result |
|---|---|---|
| L0 | Python reference: fp32 MTCNN, INT8 fake-quant model | The baseline for L2 and L3 |
| L1 | `nvdla_compiler` produces 8 loadables (P-Net at 6 scales, R-Net, O-Net) | All succeed |
| L2 | Verilator: `nvdla_subsystem` RTL + firmware built for the host | All 8 networks return rc=0; the error against the INT8 model is within tolerance ([specification review](docs/spec_evaluation.md), section 7); bit-exact under random back-pressure; test1 (2 faces) and test2 (1 face) give IoU 0.78–0.93 |
| L3 | Verilator: the whole SoC, with cv32e40p running a RISC-V ELF | pnet_s5 is bit-exact with L2; the full test1 frame finds 2/2 faces (IoU 0.86/0.78) in **2.07 s per frame** (CPU 15 MHz, NVDLA 100 MHz); details in the [specification review](docs/spec_evaluation.md) |
| L4 | On a ZCU104 board | Not done yet |

## Notes

- **INT8 calibration:** for Eltwise, the nvdla-sw v1.2 compiler uses only the scale of the first input, and it does not rescale ReLU or pooling.
  `tools/model/mtcnn_nvdla.py` uses union-find to tie these layers and their inputs to one scale. Without this, the R-Net output can be off by up to 48 LSB.
- **int32_t:** in riscv32 newlib, `int32_t` is `long`, which conflicts with the NVDLA firmware's mixed use of `int`. `scripts/build_xheep_app.sh` makes them the same with
  `-D__INT32_TYPE__=int` (both have the same ABI on RV32).
- **X-HEEP mcu-gen:** the final verible formatting step fails if `verible-verilog-format` is not installed. This does not affect the generated files.
- Changes in `third_party/`: `patches/x-heep/0001-*.patch` (parsing of the Verilator version string) and the files generated by mcu-gen.

# License

This project is licensed under the [Apache License 2.0](LICENSE).

The exceptions are a few files that come from others and keep their original license: two RTL files adapted from X-HEEP (Apache-2.0 WITH SHL-2.1), the LiteX SoC configuration (BSD-2-Clause), the MTCNN model (MIT), NVDLA's `ditcaffe.proto` (BSD) and two public-domain test photos. A few files in `npu_soc/os/` are under the GPL. [THIRD_PARTY.md](THIRD_PARTY.md) section 7 lists every file, and the full license texts are in `licenses/` and next to the files.

The third-party projects are not in the repository, and each keeps its own license.
