# Porting study: moving X-HEEP + NVDLA nv_small to a Cyclone V (5CEFA9F23I7N)

> Scope: whether the present ZCU104 version can move to a "Cyclone V mini board" (5CEFA9F23I7N), and how much work that would be.
> Sources:
> - This repository's RTL synthesized with Yosys 0.71 `synth_intel_alm -family cyclonev`, NVDLA and X-HEEP separately:
>   - `make fpga-estimate-cv`
>   - `make fpga-estimate-xheep`
> - Memory use from `build/dla_image/dla_image.json`.
> - L2/L3 simulation data of the ZCU104 version.
>
> **We do not have the board's schematic yet, and Quartus has not been run.** The ALM figures are Yosys estimates: Yosys does not pack ALMs, and it usually maps to more LUTs than Quartus's own synthesis, so read them as ±20%.
>
> Evaluated on 2026-12-15.

> **Update, 2026-12-22:** for a Cyclone V we now recommend `npu_soc/` (LiteX + VexRiscv + NPU) instead. It takes about 6–7% of the ALMs, and face detection needs no external DRAM; see [litex_npu_evaluation.md](litex_npu_evaluation.md). What follows is the study for keeping X-HEEP + NVDLA.

## 1. Conclusion

| Item | Assessment | Explanation |
|---|---|---|
| Logic (ALMs) | **The present configuration does not fit; with a reduced X-HEEP it is borderline** | Estimates:<br>• The present configuration needs about 110–140 K ALMs, 97–124% of the chip's 113,560<br>• Without the peripherals that are not needed, about 86–120 K (76–106%)<br>Only Quartus can show whether it fits |
| On-chip memory | **The tensor memory does not fit** | It needs 1.94 MB, while the whole chip has only 1,220 M10K, about 1.19 MiB |
| External memory | **Required** | The board needs DDR3 or SDRAM (≥ 4 MB); without it, the complete MTCNN cannot run the way it does now |
| DSP, M10K, FF | Sufficient | About 50/342, about 470/1,220 and about 30%, in that order |
| Clocks | Have to be lowered | Speed grade -7: NVDLA is planned at 50 MHz (100 MHz on the ZCU104), the CPU at 20 MHz |
| Time per frame | The same order of magnitude as on the ZCU104 | The ZCU104 simulation gives 2.07 s. Estimates for the Cyclone V:<br>• With DDR3, about 1.9–2.3 s<br>• With SDRAM, about 2.1–2.9 s<br>The CPU remains the bottleneck |
| Tools | Quartus Prime Lite (free) | Runs only on Windows/Linux x86-64; X-HEEP first has to be converted to Verilog with sv2v (verified to work) |

**Recommendation: pass one decision point before investing in hardware work.**

1. Reduce the X-HEEP configuration (section 3).
2. Run synthesis and the Fitter once with Quartus Lite on Windows/Linux (the pins can be virtual pins for now).
3. Start on the external memory bridge and the board port only after ALM utilization is confirmed to be below about 85%.

If it does not fit, you need a larger FPGA (113,560 ALMs is the largest size in the Cyclone V family) or have to stay on the ZCU104.

## 2. Comparison of the chips

| Item | ZCU104 (XCZU7EV-2) | 5CEFA9F23I7N (Cyclone V E A9) |
|---|---|---|
| Logic | 230,400 LUT6 | 113,560 ALM (301 K LE) |
| Registers | 460,800 | 454,240 |
| Block memory | 312 × BRAM36 (11 Mb) + 96 × URAM288 (27 Mb) | 1,220 × M10K (12.2 Mb) + 1.7 Mb of MLAB |
| DSP | 1,728 × DSP48E2 | 342 variable-precision DSP blocks (each can do one 27×27, two 18×18 or three 9×9) |
| Speed grade | -2 | -7 (I = industrial temperature, -40–100 °C) |
| Package I/O | — | F23 = 484-ball FBGA, up to 224 user I/Os |
| Hard processor | Yes (not used in this project) | No (E series) |

Synthesizing the same RTL for both with Yosys gives this conversion: **1 Xilinx LUT6 is about 0.63–0.80 ALMs**. It is based on:

| Block | UltraScale+ | Cyclone V |
|---|---|---|
| NVDLA | 94.5 K LUT | 60–76 K ALM |
| X-HEEP | 70.7 K LUT | 44–54 K ALM |

At this ratio, the logic capacity of the A9 is roughly 60–80% of the ZCU104's, and the ZCU104 version of the design already uses about 73% of that board.

## 3. Resource estimate

| Block | ALM | FF | M10K | MLAB | DSP blocks | Basis |
|---|---|---|---|---|---|---|
| NVDLA nv_small | 60–76 K | 93.1 K | 194 | 308 | About 45 | `make fpga-estimate-cv` |
| X-HEEP (cv32e40p) + NVDLA glue logic | 44–54 K | 32.8 K | 0 | 141 | About 5 | `make fpga-estimate-xheep` |
| X-HEEP SRAM, 256 KiB | — | — | 256 | — | — | 8 × 32 KiB, with each M10K used as 256×32 |
| LABs occupied by MLABs | About 4.5 K | — | — | — | — | Each MLAB uses up one LAB (10 ALMs) |
| External memory controller and bridge | 2–6 K | 3–8 K | 10–20 | — | — | Rule of thumb: the soft logic of DDR3 UniPHY or an SDRAM controller, plus an AXI/OBI → Avalon bridge |
| **Total (present configuration)** | **110–140 K (97–124%)** | **129–134 K (about 29%)** | **460–470 (38%)** | 449 | **About 50 (15%)** | |
| **Total (with a reduced X-HEEP)** | **86–120 K (76–106%)** | About 120 K | 365–375 | | About 50 | See the reductions below |
| Capacity of the chip | 113,560 | 454,240 | 1,220 | About 2,700 | 342 | |

**NVDLA's use of DSPs.** NVDLA uses 7 multipliers of 27×27, 25 of 18×18 and 75 of 9×9 in total. Converted by the capacity of a block:

- Each 27×27 takes 1 block: 7 blocks.
- Two 18×18 share a block: 13 blocks.
- Three 9×9 share a block: 25 blocks.

About 45 blocks in total.

**What X-HEEP consists of.** `--hier` shows the individual modules (cv32e40p takes only about 9%):

| Part | Share | Main contents |
|---|---|---|
| User peripherals | About 35% | The data FIFOs of the two SPI hosts are built from FFs, about 7 K each; I2C, I2S and GPIO take 1–3 K each |
| Always-on peripherals | About 32% | SPI flash controller, 4-channel DMA, W25Q controller |
| Bus crossbar (NtoM) | About 17% | |

**Reductions.** Removing what face detection does not use saves about 20–24 K ALMs in total:

| Item | Estimated saving |
|---|---|
| Remove the user peripherals SPI_host, SPI2, I2C, I2S and GPIO (keep UART, PLIC and RV_timer) | 14–17 K |
| Reduce the DMA from 4 channels to 1 | About 3 K |
| Reduce the SRAM from 8 banks to 5: a smaller crossbar, and 96 fewer M10K | 2–3 K |
| Turn off the SPI slave of the debug module | About 1 K |

Points to watch:

- After the reductions, generate X-HEEP again and run `make sim-l3-app` to confirm that it still works the same.
- Booting from SPI flash requires the SPI flash controller; loading over JTAG does not.
- Switching to the smaller cve2 core is not recommended: it saves only 3–4 K ALMs, and the CPU is already the performance bottleneck.

## 4. Memory: why external DRAM is unavoidable

| Purpose | Size |
|---|---|
| Tensor memory image (weights, inputs and outputs of each network, scratch, image) | 1.94 MB:<br>• persist 1.26 MB<br>• frame 230 KB<br>• scratch 454 KB |
| M10K left on the chip after NVDLA (194), X-HEEP SRAM (256) and the memory controller (about 20) | About 750 ≈ 750 KB (about 850 KB with the SRAM reduced to 5 banks) |

Even with a smaller image and shared input and output buffers, the loadables alone (weights and descriptors) take about 0.7 MB. With the scratch space for P-Net's largest layer on top, this still exceeds what is available on the chip.
The tensor memory (its address stays `0xC0000000`) therefore has to move to external DRAM:

- **DDR3 (recommended)**
  - Uses Quartus's UniPHY with the hard memory controller; the DDR3 has to be connected to banks that support the hard controller.
  - Its bandwidth is far above the 400 MB/s that NVDLA needs at 50 MHz.
  - nv_small was designed to tolerate 64 cycles of memory latency (`PRIMARY_MEMIF_LATENCY_64`).
- **SDR SDRAM**
  - A simple controller that takes few resources.
  - A 16-bit interface gives about 200 MB/s, so NVDLA's part would take 2–4 times as long as with DDR3.
- **The remaining M10K (about 750 KB)** can later hold scratch buffers to reduce DRAM traffic. This is a performance optimization and is not needed in the first version.

## 5. Estimated clocks and performance

| Item | ZCU104 (simulated) | Cyclone V + DDR3 (estimate) | Cyclone V + SDRAM (estimate) |
|---|---|---|---|
| CPU (clk_sys) | 15 MHz | 20 MHz | 20 MHz |
| NVDLA (clk_dla) | 100 MHz | 50 MHz | 50 MHz |
| CPU part | 1.95 s | 1.6–1.9 s (×0.75 for the clock, +10–30% for external memory access) | Same |
| NVDLA part | 0.126 s | 0.30–0.38 s | 0.5–1.0 s |
| **Whole frame** | **2.07 s** | **About 1.9–2.3 s** | **About 2.1–2.9 s** |

- The CPU is still the main bottleneck: pre-processing, cropping and firmware overhead. The software improvements in section 6 of `docs/spec_evaluation.md` apply to the Cyclone V as well.
- The frequencies in the table are planning values. NVDLA is unlikely to reach 100 MHz in speed grade -7; 50 MHz is a conservative starting point, to be adjusted to the results of Quartus's Timing Analyzer.
- The higher the logic utilization, the lower the achievable frequency. If it ends up above 90%, both clocks may have to be lowered further.

## 6. Toolchain and the sv2v check

| Item | ZCU104 | Cyclone V |
|---|---|---|
| Synthesis/implementation | Vivado | Quartus Prime Lite (free, supports Cyclone V). **Check the official Device Support List to confirm that the version you install includes the A9** |
| Platform | Linux/Windows | Windows/Linux x86-64, **does not run on this Mac** |
| SystemVerilog | Vivado reads it directly | Quartus Lite does not support constructs such as `parameter type`, so it first has to be converted to Verilog with **sv2v** |
| PLL | MMCME4 | Cyclone V PLL (`altera_pll` IP) |
| X-HEEP SRAM | `xilinx_mem_gen_8192` | Inferred as M10K (or `altsyncram`) |
| Clock gating | BUFGCE | Replaced by a pass-through or a clock enable (global clocks are limited) |
| Constraints | XDC | SDC (clocks, CDC) + QSF (pins) |
| Programming | `.bit` (hw_server) | `.sof` over USB-Blaster; to load automatically at power-up, convert it to `.jic` and write it to the configuration flash |
| RISC-V debugging | FT4232H on the PMOD | The same OpenOCD setup, with the FTDI adapter connected to the board's GPIO header |

**Verified here:** `tools/fpga/estimate_xheep_yosys.py` uses sv2v 0.0.13 to convert the complete SoC top level into a single Verilog file:

- Input: X-HEEP plus our own RTL, 585 files in total.
- Output: 232 modules.
- Yosys then synthesized this file for both Cyclone V and UltraScale+, and both succeeded.

All the fixes needed for the conversion are in the script:

1. A function in `axi_pkg.sv` contains a local `typedef` that sv2v cannot parse. It is replaced by a direct cast, a change of a single line.
2. `XSIM` is defined to skip the SVA assertions in the AXI library. This affects only simulation checks, not the circuit.
3. In the DMA crossbar, sv2v produced 24 part-selects of a constant, which is not legal Verilog-2005. The name of the corresponding localparam is used instead.
4. `$display`/`$finish` are removed from the FPU functions. This design has no FPU, but Yosys cannot read the file with them.
5. Yosys has to read the file with `read_verilog -defer`. Otherwise it expands unused modules with their default parameters; one arbiter then gets −1 inputs, and Yosys hangs.

Whether Quartus accepts the sv2v output has not been verified. A few more fixes may be needed.

## 7. Information needed about the board

Many vendors sell a "Cyclone V mini board". The following details determine how sections 4 and 8 are done, so please provide the schematic or the user manual:

1. **External memory**: part number, capacity, DDR3 or SDRAM, data width, and the I/O bank it is connected to.
2. **Clock source**: the oscillator's frequency and pin.
3. **Configuration**: whether the board has a built-in USB-Blaster or only a JTAG header, and the part number of the configuration flash (EPCQ/EPCS).
4. **Available GPIO header pins**:
   - at least 5 for RISC-V JTAG (TCK/TMS/TDI/TDO/TRST);
   - 2 for the UART;
   - also LEDs, and buttons for reset and boot select.
5. The model of the USB-JTAG/FTDI adapter you have (for OpenOCD).

## 8. Porting tasks

| # | Task | Contents | Size |
|---|---|---|---|
| 0 | **Reduce X-HEEP and run Quartus first** | Change `configs/xheep_nvdla.py` as described in section 3 and run L3 again; run synthesis and the Fitter in Quartus and confirm the ALM utilization (decision point) | Small to medium |
| 1 | sv2v flow | Separate the conversion steps of `estimate_xheep_yosys.py` and produce the file list for Quartus | Small |
| 2 | **External memory path** | Connect NVDLA's DBB (AXI) and the CPU (OBI) to a DDR3/SDRAM controller over Avalon-MM. The present `nvdla_dbb_slave` assumes a fixed read latency; it has to support a variable latency and several outstanding reads | **Large** |
| 3 | Verification in simulation | Add a DRAM latency model (random latency, back-pressure) to the L2/L3 test benches, and go to the board only after the output is confirmed to be bit-exact with the present one | Medium |
| 4 | Cyclone V top level | PLL, reset synchronization, and Altera versions of the X-HEEP SRAM, clock gating and pads | Medium |
| 5 | Quartus project scripts | QSF (pins, needs the schematic), SDC, and `make` targets to create the project, build and program | Medium |
| 6 | Software | Change X-HEEP's system clock constant (it affects the UART baud rate); the tensor memory address stays the same | Small |

Suggested order: 0 → 1 → 2 → 3 → 4, 5 → board.

- Task 0 needs a computer with Quartus installed.
- Tasks 1–3 need no board and can be completed and verified on this Mac.
- Tasks 4 and 5 need the schematic.
