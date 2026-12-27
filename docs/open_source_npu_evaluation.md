# Open-source NPUs: can one replace the custom NPU?

Target chip: Cyclone V 5CEFA9F23I7N (113,560 ALMs, 1,220 M10K, 342 DSPs). Evaluated on 2026-12-23.

## 1. Conclusion

Requirement (confirmed on 2026-12-23): **it has to run many kinds of model, and U-Net, ResNet and self-attention/transformers are mandatory**. Small LLMs are a bonus.

**None of the open-source NPUs we examined can run all three of these on a 5CEA9. So far only `npu_soc/` does: the open-source LiteX + VexRiscv + TFLite Micro, together with a custom NPU.**

| | ResNet | U-Net | Self-attention / transformer | Fits in a 5CEA9 |
|---|---|---|---|---|
| **Custom NPU + TFLite Micro** | **Yes**, simulated: 0.39 s (ResNet-18, 128×128), 2.1 s (ResNet-50, 224×224) | **Yes**, simulated: 0.14–0.19 s (96×96), 0.70 s (MobileNetV2 backbone, 128×128) | **Yes**, simulated: 0.24 s (time series), 0.38 s (ViT), 0.77 s (Swin) | **Yes** (7–9 K ALMs) |
| NVDLA nv_small | Yes, verified by NVIDIA | Not confirmed | **No** | Yes, but tight (59–77%) |
| ztachip | You have to add operations | You have to add operations | Only its built-in LLM/ViT engine | Yes (35–47%) |
| Coral NPU | Yes | Yes | Yes | **No**, needs about 3 times the chip or more (304–364%) |

- **NVDLA cannot run self-attention.** It has no operation that multiplies two intermediate results, and nv_small has no lookup table unit either. As for U-Net, the compiler has no upsampling layer. INT8 deconvolution is listed as supported in the official feature table but as still to be done in the roadmap.
- **ztachip can load only 8 TFLite operators.** It has no max pooling, fully connected, deconvolution, upsampling, softmax or matrix multiplication, so standard ResNet, U-Net and transformer files cannot be used directly. Its attention exists only inside its own LLM engine.
- **If you only need small LLMs, ztachip is the open-source option to try first** (see section 5).

Recommendations:

1. **Keep `npu_soc/` as the main line** and next build it with Quartus and run it on a board. Its risk is that it has never been on a board, and this step addresses that directly.
2. **Keep the custom part as small as possible and use open source for the rest.** Only about 660 lines of RTL, the driver and the TFLM operator kernels are custom; the CPU, bus, memory controller and model runtime are open-source projects. The reference results come from Google's TFLite Micro, not from our own definition.
3. **If you still do not want to maintain a custom NPU, you need another board**: a large FPGA that has room for the Coral NPU. None of the projects we examined both fits in a 5CEA9 and runs all three kinds of model.

**An open-source NPU saves you the core design and its verification, but not the integration work**: bus bridges, clock domain crossings, external memory, drivers and bringing it up on a board are up to you whichever one you choose.

## 2. State of verification

| Project | Verification that comes with the project | What we actually ran |
|---|---|---|
| **NVDLA nv_small** | 85 trace tests (with expected CRCs), a UVM test bench, coverage and a test plan | **81/81 applicable tests pass**, each with its CRC actually compared (`make nvdla-official`, 1–2 minutes). The other 4 are for units that nv_small does not have. Earlier we also tested it with 8 networks and random back-pressure |
| **Coral NPU** | 131 cocotb tests, UVM (needs a commercial simulator), random instruction tests, CI | Not run |
| **ztachip** | Random tests layer by layer on the board, compared with a C reference; its CI only compiles the software | Synthesis only, **no simulation** |
| **CFU-Playground** | Python unit tests | 48 for `hps_accel` and 20 for `mnv2_first`, all pass |
| **Custom NPU** | — | 12,000 random tests of basic operations and 44,615 of operators, bit-exact with TFLite Micro's reference operators; 33 TFLite models (19 pretrained, 14 with random weights) and 2 LLMs, bit-exact with the PC version. All in simulation |

**NVIDIA's test bench has a bug**: on this Mac it skips the CRC comparison and still prints PASS (`nvdla.cpp` deletes the data before reading it). [nvdla_official_tests.py](../tools/sim/nvdla_official_tests.py) fixes this in a copy, and counts a test as passed only if its CRC was really compared. To make sure the check works, we changed the CRC of 7 tests on purpose, and all 7 failed as they should.

## 3. Resource requirements

### The NPU alone (synthesized for Cyclone V with Yosys, ±20%)

| NPU | ALM | M10K | MLAB | DSP | Notes |
|---|---|---|---|---|---|
| NVDLA nv_small | 60–76 K | 194 | 308 | About 45 | 64 MACs |
| ztachip (4 pcore version) | 35–43 K | 314 | 264 | About 28 | **Includes a VexRiscv CPU and peripherals**; without its 6 floating-point units |
| Custom NPU | 3.9–4.6 K | 38 | 290 | 28 | 64 MACs |
| CFU `hps_accel` | 2.7–3.2 K | 11 | 0 | 14 | Accelerates only 4×4 convolution and fully connected layers; the first layer is also tied to a fixed image width |
| CFU `mnv2_first` | 1.4–1.7 K | 32 | 0 | 5 | Accelerates only 1×1 convolution |
| Coral NPU (with its vector unit, `RvvCoreMiniAxi`) | **345–413 K** | 144 | 606 | About 124 | **Does not fit**: more than 3 times the capacity of the chip. Synthesized module by module without optimization across modules, so the figure is too high, but not by enough to change the conclusion |

### The whole system (with CPU, bus and DDR3 controller)

| System | ALM | M10K | DSP | External memory |
|---|---|---|---|---|
| NVDLA + LiteX/VexRiscv | **67–88 K (59–77%)** | About 350 (29%) | About 47 | **Required**, DDR3 |
| ztachip | **40–53 K (35–47%)** | About 330 (27%) | About 31 | **Required**, DDR3 |
| Custom NPU + LiteX/VexRiscv | **7.4–8.8 K (7–8%)** | 947 (78%) | 30 | Optional; not needed for models below about 0.4 MB |

The system figures add up the parts that were measured; **the whole system was not synthesized together**. These parts are assumptions:

- DDR3 controller and bridge: 2–6 K ALMs and 10–20 M10K; each MLAB takes another 10 ALMs.
- ztachip's floating-point units (4 adders/subtractors, 2 multipliers): 1–2 K ALMs in total, using Altera's floating-point IP instead.
- The NVDLA system has 128 KB of on-chip memory for the CPU.

Above about 75% of the ALMs, Quartus often has trouble meeting timing, so the upper end of the NVDLA range is risky. With the same 64 MACs, NVDLA needs about 15 times as much logic as the custom NPU, but it performs the same number of multiply-accumulates per cycle, so it is not faster.

### Projects with published figures only

| Project | Published resources | Platform |
|---|---|---|
| openTPU | 156–213 K LUTs | Kintex-7 480T, two DDR3 channels |
| Gemmini 8×8 | 90 K LUTs, 149 DSPs, 52.6 MHz | XCVU19P |
| Gemmini 16×16 | 246 K LUTs, 171 DSPs, 47.6 MHz | XCVU19P |

openTPU and Gemmini 16×16 are far larger than this chip. The logic of Gemmini 8×8 might fit, but the paper does not say whether it includes the Rocket CPU. It also reaches only 52.6 MHz on a high-end FPGA and would be slower still on a Cyclone V, so it is not a candidate.

## 4. Software and models

| | Model input | Operations accelerated | LLM | State |
|---|---|---|---|---|
| **NVDLA** | Only **Caffe** | Convolution, pooling, ReLU, LRN | No | The compiler has not been updated since 2021 and exists only for x86, so it has to run in a container. nv_small has no lookup table unit, so sigmoid and SiLU run on the CPU |
| **ztachip** | TFLite (UINT8/INT8), its own LLM format | 8 TFLite operators: convolution, depthwise convolution, addition, average pooling, concatenation, logistic, reshape, object detection post-processing | SmolLM2-135M, SmolVLM2-256M; the author reports 8 tokens/s on an Arty | Still being updated on 2026-12-22, mainly maintained by one person. New operators have to be written in its own language |
| **Coral NPU** | TFLite (LiteRT-Micro) | RISC-V vector instructions, the widest coverage | Has kernels for Gemma | Maintained by Google |
| **CFU-Playground** | TFLite Micro; other operators run on the CPU | Depends on the accelerator | No | Describes itself as an early prototype |
| **Custom NPU** | TFLite Micro; other operators run on the CPU | See [litex_npu_evaluation.md](litex_npu_evaluation.md) | Small models with the Llama architecture | Maintained by us |

Projects that we ruled out:

- **Tensil**: archived in 2024, and its website's domain now points to another site.
- **openTPU**: its verification for language models is thorough (the board and the simulation are bit-exact), but it does not support vision models and does not fit in this chip.
- **The ready-made accelerators in CFU-Playground**: built for a single model, not general.
- **NEureka/NE16, Vicuna**: need a specific bus or CPU, so the integration would have to be redone.
- **RedMulE, tiny-tpu, hls4ml/FINN**: respectively floating point only, a teaching project without license terms, and a flow that generates new hardware for each model.

## 5. The risks of choosing ztachip anyway

- **Clock speed.** It needs two clocks (125/250 MHz). The Vivado report in the upstream README shows that **timing is not met** on an Artix-7 100T (by 1.85 ns), with 58,335 of 63,400 LUTs used. On a Cyclone V the clocks would probably have to be lowered, and the speed would drop with them. How far will only be known from Quartus.
- **Porting.** The upstream Altera version has only 4 memory modules. Another 6 are missing: dual-clock memory, floating-point multiplication, floating-point addition/subtraction, shifters, clock synchronization and latches. The JTAG also has to change from Xilinx to Altera.
- **Verification.** There is no RTL regression test that runs automatically, so you would have to build one after porting. Its random tests can be reused.
- **Model coverage.** Only 8 operators. For standard ResNet, U-Net and transformer models, you first have to write the missing kernels in its own language and then verify them yourself.
- **Maintenance.** It depends mainly on one author.

## 6. Suggested steps

1. Build `npu_soc/` with Quartus to confirm the ALMs, M10K and clock speed. This needs a Windows or Linux computer but no board.
2. Set the pins according to the schematic. On the board, first run face detection, which needs no external memory, and compare its CRC with the simulation.
3. Connect the external memory and run ResNet, U-Net and a transformer, again comparing the CRCs. Only models above 0.4 MB need this step.
4. Switch to models that you have trained yourself and measure their accuracy in INT8.

If step 1 or 2 fails, reconsider changing the board.

## 7. How to reproduce this

```bash
make nvdla-official        # NVIDIA's official nv_small tests, 1–2 minutes
make fpga-estimate-cv      # Cyclone V resources of NVDLA
make npu-estimate          # resources of the custom NPU and the SoC
make npu-test              # random tests of the custom NPU
make npu-arch              # full-system simulation of 14 standard architectures, such as ResNet, U-Net and transformers
make npu-public            # 11 common pretrained models
```

The synthesis runs of ztachip (commit `bb7347f1`), CFU-Playground (`7f8ec414`) and the Coral NPU (release M3-2026-04-27) were one-off measurements and are not in the repository. They were done like this:

- ztachip: converted to Verilog with GHDL, then `synth_intel_alm`; memories were converted to M10K/MLAB according to their parameters.
- CFU: RTLIL output from Amaranth 0.4.5.
- Coral: converted with sv2v, then synthesized module by module. Cyclone V has no registers with asynchronous load, so these were rewritten as a register plus a multiplexer, which is only suitable for estimating area.

## Sources

- NVDLA: <https://github.com/nvdla/hw>, <https://github.com/nvdla/sw>
- ztachip: <https://github.com/ztachip/ztachip>
- Coral NPU: <https://github.com/google-coral/coralnpu>
- CFU-Playground: <https://github.com/google/CFU-Playground>
- openTPU: <https://github.com/FeSens/openTPU>
- Gemmini: <https://github.com/ucb-bar/gemmini>, <https://www.mdpi.com/1424-8220/23/5/2380>
- Tensil: <https://github.com/tensil-ai/tensil>
