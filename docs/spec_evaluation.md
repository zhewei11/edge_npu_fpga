# Specification review: X-HEEP + NVDLA nv_small for face detection (ZCU104)

> Sources: this repository's Verilator simulations (L2: RTL of the NVDLA subsystem; L3: RTL of the whole SoC), Yosys synthesis estimates, and the FPGA utilization published by X-HEEP.
> **Vivado synthesis and implementation, timing closure and measurements on a board have not been done yet.** Figures marked "estimate" have to be replaced by the reports of `make fpga`.
> Evaluated on 2026-12-14. On 2026-12-26 the test photos were replaced by ones with a clear origin and clear rights, the models were calibrated again, and L2 and L3 were run again (the FPGA resource estimates are not affected).

## 1. Summary

| Item | Value | Source |
|---|---|---|
| CPU | cv32e40p RV32IMC, 15 MHz (X-HEEP's default for the ZCU104) | Configuration |
| Accelerator | NVDLA nv_small: INT8, 64 MAC/cycle, CBUF 128 KiB, 100 MHz → peak 6.4 GMAC/s | Configuration |
| Tensor memory | 2 MiB (64 × URAM288), of which the image uses 1.94 MB (92.5%) | `dla_image.json` |
| MTCNN computation (320×240, min face 40 px) | About 171 M MACs per frame (P-Net 19.0 M, R-Net 49.0 M, O-Net 103.3 M) | Calculated from the model |
| NVDLA compute time alone | 12.56 M cycles ≈ **126 ms per frame** @100 MHz | L2 |
| Whole frame (with CPU pre- and post-processing and firmware) | **2.07 s per frame (0.48 fps)**, of which NVDLA computation is only 6.1%; varies with the image content (section 5.3) | L3 (test1) |
| Detection results | test1: 2/2 faces, IoU 0.86/0.78 (the same in L2 and L3); test2: 1/1 face, IoU 0.93 (vs the fp32 reference) | L2, L3 |
| FPGA resources (estimate) | About 168 K LUTs (73% of the XCZU7EV's 230 K), about 125 K FFs (27%), BRAM36 128/312, URAM 64/96, about 118/1728 DSPs | Yosys (NVDLA and X-HEEP synthesized separately) |

The conclusions first:

1. **The whole chain works**: RISC-V firmware → CSB registers → NVDLA → interrupt → post-processing. In RTL simulation of the whole SoC, the results are bit-exact with the simulation of the NVDLA subsystem.
2. **NVDLA itself is not the bottleneck**: it takes about 126 ms per frame, mostly because small networks and small feature maps keep its utilization low (5–27%).
3. **The bottleneck is the 15 MHz CPU**: NVDLA uses only 0.13 s of the 2.07 s frame. The rest is image scaling, cropping and post-processing on the CPU, plus about 8–12 ms of firmware overhead each time a network is started (46 times per frame).
   The most effective improvements are a faster CPU clock, batching R/O-Net, and moving the scaling off the CPU (see section 6). Together they should bring a frame close to 0.3 s (about 3 fps), at which point NVDLA's 0.13 s becomes the main part.

## 2. System configuration

| Block | Configuration | Clock |
|---|---|---|
| X-HEEP | cv32e40p (no FPU/PULP), NtoM bus, 8 × 32 KiB SRAM (code 128 KiB / data 128 KiB), UART, SPI, DMA, PLIC, FIC | clk_sys 15 MHz |
| NVDLA nv_small | `NV_nvdla`: CDMA/CSC/CMAC/CACC/SDP/PDP/CDP, no BDMA/Rubik/SDP-LUT | core 100 MHz, CSB 15 MHz |
| Integration logic | `nvdla_reg2csb`, `nvdla_dbb_slave` (AXI subset → memory), `dla_obi_cdc_port`, `dla_mem`, xbar, reset synchronization | Two clock domains |
| Clock generation | 300 MHz differential → MMCME4 (VCO 1200 MHz) → /80 = 15 MHz, /12 = 100 MHz | |

Clock domain crossings: NVDLA has its own asynchronous FIFO between CSB and core, and an interrupt synchronizer. CPU access to the tensor memory uses a req/ack toggle handshake (2 synchronizer stages in each direction, `ASYNC_REG`).
The XDC limits every path between clk_sys and clk_dla with `set_max_delay -datapath_only 10 ns` (instead of cutting them all with clock groups).

## 3. FPGA resources (estimate)

Capacity of the XCZU7EV-2 (ZCU104): 230,400 LUT, 460,800 FF, 312 BRAM36, 96 URAM288, 1,728 DSP48E2.

| Block | LUT | FF | BRAM36 | URAM | DSP | Basis |
|---|---|---|---|---|---|---|
| NVDLA nv_small | About 96 K (94.5 K logic + 1.9 K LUTRAM) | 91.3 K | 64 (CBUF) | 0 | 109 | Yosys 0.71 `synth_xilinx -family xcup` (`tools/fpga/estimate_nvdla_yosys.py`) |
| X-HEEP (cv32e40p) + integration logic | About 71 K (70.7 K) | 32.8 K | 64 | 0 | 9 | sv2v + Yosys `synth_xilinx` (`tools/fpga/estimate_xheep_yosys.py --family xcup`); includes the DBB slave, FIFOs and CDC; SRAM 256 KiB = 8 × 8 BRAM36 |
| Tensor memory, 2 MiB | < 1 K | < 1 K | 0 | 64 | 0 | 64-bit × 256 K; a URAM288 is 4 K × 72 |
| **Total** | **About 168 K / 230.4 K (73%)** | **About 125 K / 460.8 K (27%)** | **128 / 312 (41%)** | **64 / 96 (67%)** | **About 118 / 1,728 (7%)** | |

Notes:
- Yosys and Vivado map differently (Vivado retimes and merges LUTs in another way), so read the LUT/FF figures as ±30%. In our experience, Yosys gives LUT counts that are too high.
- The published X-HEEP figure we quoted at first (25–35 K LUTs) is for a smaller configuration. The configuration in this project (8 banks, NtoM bus, 4-channel DMA, all peripherals) comes to about 71 K LUTs when synthesized with the same flow.
  The bus takes about 17%, the peripherals about 35% (the FIFOs of the SPI hosts are built from FFs) and the DMA about 13%, while cv32e40p takes only about 9%.
  If Vivado's result is high or timing is tight, peripherals that are not needed can be removed (see `docs/cyclone_v_evaluation.md`, section 3).
- Almost all of NVDLA's 64 BRAM36 are the CBUF (32 banks × 2 of 512×72); the other small RAMs map to LUTRAM.
- URAM: the tensor memory is inferred with `RAM_STYLE=ultra`, and 2 pipeline stages on the read side (3 cycles of latency in total) absorb the cascade of 64 URAMs.
  After synthesis, `build_bitstream.tcl` prints the number of URAM288. **Anything other than 64 means that inference failed** (it would use BRAM instead, and there is not enough BRAM).
- Room left: 32 URAMs (1 MiB) are still free, so the tensor memory could grow to 3 MiB for the recognition network of phase two.

## 4. Timing (to be confirmed in Vivado)

| Clock | Target | Risk and response |
|---|---|---|
| clk_sys 15 MHz | X-HEEP's default for the ZCU104 | A very large margin. Raising this clock is the most important lever for performance (section 6); the achievable frequency has to be confirmed in Vivado |
| clk_dla 100 MHz | NVDLA core + tensor memory | Not verified in Vivado. If timing is not met, set `DLA_DIV` to 15 (80 MHz); NVDLA's time grows in proportion |
| Clock domain crossings | 10 ns datapath-only | Check `cdc.rpt` and `clock_interaction.rpt` after implementation |

## 5. Performance

### 5.1 Each network on NVDLA (L2, 100 MHz)

| Network | Input (C×H×W) | MAC | NVDLA cycles | MAC/cycle | Utilization | Interrupts |
|---|---|---|---|---|---|---|
| pnet_s0 | 3×96×72 | 10.31 M | 993,437 | 10.4 | 16.2% | 25 |
| pnet_s1 | 3×69×52 | 4.99 M | 502,708 | 9.9 | 15.5% | 25 |
| pnet_s2 | 3×49×37 | 2.30 M | 248,784 | 9.2 | 14.4% | 25 |
| pnet_s3 | 3×35×26 | 0.93 M | 120,425 | 7.7 | 12.1% | 24 |
| pnet_s4 | 3×25×19 | 0.40 M | 65,059 | 6.1 | 9.6% | 22 |
| pnet_s5 | 3×18×13 | 0.12 M | 37,319 | 3.2 | 5.0% | 20 |
| rnet (per candidate box) | 3×24×24 | 1.53 M | 153,065 | 10.0 | 15.6% | 28 |
| onet (per candidate box) | 3×48×48 | 12.91 M | 740,932 | 17.4 | 27.2% | 38 |

Why utilization is low: the first layer has only 3 input channels (nv_small's atomic-C is 8, so at least 5/8 are wasted). The feature maps are small, so the fixed cost of setting up each layer and starting the DMA takes a large share.
The NVDLA compiler does not accept PReLU, so it is rewritten as `Eltwise_SUM(Scale(1-s)·ReLU(z), Scale(s)·z)`, which adds several SDP operations for each PReLU. There is also one interrupt per layer. With random back-pressure on the DBB (a 25% chance of stalling), the cycles rise by only 1–4%, which shows that memory bandwidth is not the limit.

### 5.2 One frame (test1, 320×240)

| Stage | NVDLA cycles (L2) | Time @100 MHz | Starts |
|---|---|---|---|
| P-Net (6 scales) | 1,941,334 | 19.4 ms | 6 |
| R-Net (32 candidate boxes) | 4,728,892 | 47.3 ms | 32 |
| O-Net (8 candidate boxes) | 5,885,175 | 58.9 ms | 8 |
| **Total** | **12,555,401** | **125.6 ms** | **46** |

### 5.3 CPU overhead (L3: cv32e40p at 15 MHz + NVDLA at 100 MHz)

- A single pnet_s5: the CPU measures **176,180 cycles ≈ 11.7 ms**, while NVDLA actually computes for only 37,319 dla cycles ≈ 0.37 ms.
  The rest is the NVDLA firmware processing descriptors, writing CSB registers one by one, reading and writing the tensor memory through the clock-crossing port, and the interrupt round trips.
- A whole frame (L3, `face_detect_sim.elf` running the complete MTCNN on test1): the program takes 31.85 M sys cycles in total (with boot and initialization). Measured by the application itself:

| Stage | Time (15 MHz CPU) | NVDLA computation within it (L2) | Mostly spent on |
|---|---|---|---|
| P-Net pre-processing (scaling to 6 sizes, conversion to FEATURE_X8) | 287 ms | — | Bilinear scaling pixel by pixel on the CPU + writes through the clock-crossing port |
| P-Net runs (6 times) | 71 ms | 19.4 ms | About 8.5 ms of firmware overhead each time |
| P-Net post-processing (threshold, NMS at each scale, bbox) | 148 ms | — | Floating point (emulated in software) and NMS |
| NMS across scales, box correction and sorting | 122 ms | — | Floating-point NMS; not in the application's own stage timing, but obtained by subtracting the other stages from the total |
| R-Net (32 candidate boxes) | 896 ms | 47.3 ms | About 28 ms per box: cropping and scaling + firmware + reading the results |
| O-Net (8 candidate boxes) | 548 ms | 58.9 ms | About 69 ms per box |
| **Total** | **2,073 ms** | **125.6 ms (6.1%)** | |

  The detection results are identical to L2 (candidate boxes 32 → 8 → 8, 2 faces, IoU 0.857 / 0.781). To run it again: `make sim-l3-app` (about 46 minutes).
- **The time per frame varies with the image content.** Before the photos were replaced, test1 took 1,903 ms. NVDLA's cycles are exactly the same, and 149 of the additional 170 ms come from NMS:
  the new photo has more P-Net candidate boxes (95 → 176 over all scales, fp32 reference), so there are about 4 times as many pairwise overlap calculations, and since the CPU has no floating-point unit, each one takes about 54 µs.
  The firmware keeps at most 256 boxes. If an image really filled that limit, NMS across scales alone would take an estimated 1.8 s (extrapolated from the time per calculation above, not simulated). To bound the worst case, lower this limit or change NMS to integer arithmetic.

### 5.4 Memory use

| Memory | Used | Capacity |
|---|---|---|
| X-HEEP code (ram0–3) | 50.3 KiB (39%) | 128 KiB |
| X-HEEP data/bss/stack (ram4–7) | 71.2 KiB (56%) | 128 KiB |
| Tensor memory | 1,940,736 B (92.5%): loadable 1,256,704 + image 230,400 + scratch 453,632 | 2 MiB |

## 6. Bottlenecks and improvements (ordered by return on effort)

| # | Improvement | Expected effect | Cost |
|---|---|---|---|
| 1 | **Raise clk_sys** (15 → 50 MHz: wrapper parameter `SYS_DIV` 80 → 24; in software, change the reference clock of the X-HEEP target as well, otherwise the UART baud rate is wrong) | CPU part 1.95 s ÷ 3.3 → about 0.71 s per frame; cv32e40p timing has to be confirmed in Vivado | Low: change a parameter, run Vivado again |
| 2 | **Batch R-Net / O-Net** (compile with batch=N and process all candidate boxes at once) | Starts 46 → 8, saving about 38 × 8–12 ms of firmware overhead (about 0.3–0.45 s at 15 MHz); the weights are loaded only once | Medium: `mtcnn_nvdla.py` has to produce batched networks, `mtcnn.c` has to crop in batches |
| 3 | **Use NVDLA's pixel (image) input mode** | Higher CMAC utilization in the first layer; the CPU no longer has to transpose to FEATURE_X8 | Medium: the image-mode path of the nvdla-sw v1.2 compiler and firmware has to be verified first |
| 4 | **Move scaling and cropping out of the CPU's inner loop**: precompute row pointers, remove the bounds check for each pixel, write the results to SRAM first and move them to the tensor memory with the X-HEEP DMA | The 287 ms of P-Net pre-processing and the R/O-Net crops are most of the CPU time and could become 3–5 times faster | Medium |
| 5 | Give the CPU port of the tensor memory bursts or several outstanding requests | The firmware reads and writes descriptors faster | Medium: change `dla_obi_cdc_port` |
| 6 | Record the register sequence in advance (replay) | Bypasses the firmware's scheduling; the cost of a start drops to a few thousand cycles | High: needs an offline trace and a check of the dependencies |

## 7. Accuracy

| Check | Result |
|---|---|
| NVDLA output vs the INT8 fake-quant model (each network), 99% of the errors are below | Face score (logit): P-Net 0.39–0.81, R-Net 0.07, O-Net 0.04; boxes and landmarks (in box widths): 0.033–0.060, 0.020, 0.007–0.015. Where there are enough output values (100 or more), cosine ≥ 0.98 |
| Face/non-face decision vs fp32 | 95–100% agreement (the differences are candidate boxes near the threshold) |
| Complete MTCNN vs the fp32 reference | test1: 2 faces, IoU 0.86 / 0.78, landmark error 1.5 / 3.6 px; test2: 1 face, IoU 0.93, landmark error 1.7 px |
| Memory back-pressure | With random stalls, the output of all 8 networks is bit-exact |

**The pass criterion (`make sim-l2`) uses fixed units, not LSBs:** 99% of the errors have to be below 1.0/0.08 for P-Net, 0.5/0.04 for R-Net and 0.25/0.025 for O-Net (score / boxes and landmarks). How much one LSB represents depends on the calibration photos: after the photos were replaced on 2026-12-26, the LSB of the P-Net score became about 23% smaller, so an error of the same size went from 13 to 17 LSB, while the difference from fp32 actually shrank (99% of the errors 1.40 → 0.82). Of 153 errors planted in the outputs on purpose, this criterion caught 140. Of the 13 it missed, 11 did not actually change the output, and 2 were in the smallest output, which is only 4×2 (pnet_s5).

A key finding: for Eltwise, the nvdla-sw v1.2 compiler uses only the scale of the first input, and it does not rescale ReLU or pooling. If each layer is calibrated separately, the R-Net output is off by up to 48 LSB (logit range ±91 vs ±113).
`tools/model/mtcnn_nvdla.py` uses union-find to tie Eltwise/ReLU/Pooling/Concat and their inputs to one scale, which reduces the R-Net error to 2–4 LSB.

> Only two test images are used at present. For a proper evaluation, run `cosim_check.py` on a subset of WIDER FACE or FDDB (L2 takes about 2.5 minutes per frame), or measure directly on a board.

## 8. To confirm before going to a board

1. `make fpga`: after synthesis URAM288 = 64; setup and hold slack of clk_sys / clk_dla are positive; `cdc.rpt` has no unexpected paths.
2. `make fpga-program` + `make fpga-run`: the UART shows `NVDLA HW version 0x00010001, tensor memory ok`; then compare the `FACE` results.
3. The actual time to load the 1.2 MB image over JTAG (1 MHz TCK, estimated at tens of seconds to several minutes). If it is too slow, raise `adapter speed` or load from SPI flash instead.
4. Power: `reports/power.rpt` (Vivado's estimate).

## 9. Phase two: face recognition

| Item | Plan |
|---|---|
| Flow | MTCNN detection → alignment by similarity transform with the 5 landmarks (CPU, 112×112) → feature network (NVDLA) → feature comparison (CPU, cosine) |
| Candidate networks | MobileFaceNet (about 1.0 M parameters, 0.22 GMAC @112×112) or a smaller ResNet-style network |
| Estimate | 0.22 GMAC ÷ (6.4 GMAC/s × 20% utilization) ≈ 170 ms per face |
| To confirm first | Support for depthwise/group convolution in the nvdla-sw v1.2 compiler; if it is missing, use ordinary convolution or another network |
| Memory | INT8 weights of about 1 MB: extend the tensor memory to 3 MiB (32 more URAMs), or load the two sets of networks at different times |
