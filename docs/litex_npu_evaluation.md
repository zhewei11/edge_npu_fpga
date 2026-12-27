# An alternative: LiteX + VexRiscv + a custom NPU + TFLite Micro

> Goal: find a CPU + NPU development environment in which everything from the model to the firmware to the FPGA fits together, build it, and estimate its resources.
> Target chip: Cyclone V 5CEFA9F23I7N; ZCU104 figures are given for comparison.
>
> **Verified** (in simulation): random tests of the NPU and 42 operators; the whole SoC running face detection, 19 public pretrained models, 14 standard architectures (random weights) and 2 small language models; Yosys resource estimates.
> **Not verified yet**: Quartus synthesis, place and route and timing; the physical SDRAM interface; running on a board.
>
> Evaluated on 2026-12-22. On 2026-12-23 ResNet, U-Net and transformers were added and support was extended to more models (automatic tiling, LSTM, detection post-processing and others, see 3.1 and section 7).

> The NPU in this document shares the on-chip memory with the CPU. For the standalone coprocessor (with its own buffer, DMA and command lists), see [npu_coprocessor.md](npu_coprocessor.md).

## 1. Conclusion

**For a Cyclone V, we recommend this route.** All the code is in `npu_soc/`, and the original X-HEEP + NVDLA design is unchanged.

| | X-HEEP + NVDLA nv_small | LiteX + VexRiscv + NPU |
|---|---|---|
| Logic of a 5CEA9 (ALMs) | 110–140 K (97–124%), or 86–120 K when reduced | **About 6.5–7.7 K (6–7%)**; about 7.4–8.8 K with SDRAM |
| External DRAM | Required (1.94 MB of tensor memory) | **Not needed** for small models; SDRAM for models above about 0.4 MB |
| Model tools | `nvdla_compiler` (last updated in 2021, x86 container) | Standard `.tflite`, no separate compiler |
| Unsupported operators | Compilation fails, or the model has to change | Fall back to the CPU automatically |
| Language models | Not supported | Small models with the Llama architecture, simulated up to 15 million parameters (section 7) |
| Quartus Lite syntax | Has to be converted with sv2v first | Outputs Verilog directly |
| One detection (simulated) | 2.07 s: MTCNN, ZCU104 clocks | **48 ms**: BlazeFace, 50 MHz |

The two times are **not a direct measure of speedup**: the models, input sizes and clocks are all different. The main difference is that MTCNN starts a network 46 times per frame, while BlazeFace runs only once.

The price:

- The NPU's RTL was written for this repository (about 660 lines); it is not existing IP.
- BlazeFace short-range is a model for selfie distance with a 128×128 input. It does not detect very small faces.

## 2. Options compared

| Option | Toolchain | Suitable for a 5CEA9? | Verdict |
|---|---|---|---|
| **LiteX + VexRiscv + TFLite Micro** | All three are still being updated in 2026; LiteX generates Quartus projects directly and already supports the QMTECH 5CEFA5 board | Yes. VexRiscv with caches takes about 1.2 K ALMs and reaches 140 MHz on a Cyclone V (official README) | **Adopted** |
| CFU-Playground (Google) | Also built on LiteX + TFLM; accelerators are custom CPU instructions | Possible | Describes itself as an early prototype, and its tools support only Linux; all data has to go through the CPU |
| AMD Vitis AI DPU | Commercial grade, the most complete | No, needs a Zynq/ZCU104 | **The first choice if you move to a ZCU104 and have to run large models.** One B4096 core takes about 53.5 K LUTs and 562 DSPs and uses the hard ARM cores |
| Efinix TinyML | Integrated by the vendor, with a face detection example | No, supports only Efinix chips | The easiest low-cost option if you are willing to change boards |
| Gemmini/Chipyard | The mainstream choice in academia, ONNX Runtime | No, aimed at large FPGAs and simulation | Not adopted |
| Coral NPU (Google) | New, open source, RISC-V vector core | No, needs about 3 times the capacity of the chip or more | See the [open-source NPU evaluation](open_source_npu_evaluation.md) |
| ztachip | TFLite and small LLMs, VexRiscv | Possible, about 35–47% of the ALMs, needs DDR3 | See the [open-source NPU evaluation](open_source_npu_evaluation.md) |
| ESP (Columbia) | Can integrate NVDLA | Mainly Xilinx | Too heavy |
| Intel FPGA AI Suite | Vendor tool | No, Cyclone V is not on its list of supported devices | Not adopted |

For the full comparison of replacing the custom NPU with an open-source one (verification, measured resources, risks), see [open_source_npu_evaluation.md](open_source_npu_evaluation.md).

## 3. Architecture

```
              50 MHz, single clock
 VexRiscv (RV32IM, I$/D$) ──Wishbone──┬── UART / Timer (LiteX CSR, 0xF0000000)
                                      ├── NPU registers (0xE0000000)
                                      ├── npu_tcm port A (32-bit, 0x10000000) ◄── DMA ◄─┐
                                      │     896 KB of true dual-port M10K               │
                                      │   npu_tcm port B (64-bit) ── npu_core (64 MACs) │
                                      └── SDRAM controller (optional, 64 MB, 0x40000000)┘
```

- **Shared memory.** The CPU and the NPU have one port each, so no AXI or clock domain crossing is needed.
- **SDRAM is optional** (`npu_soc.py --sdram`). The DMA moves data in both directions between SDRAM and on-chip memory; the NPU only reads and writes on-chip memory.
- **No compiler is needed.** The NPU reads TFLite's original layout directly (NHWC tensors, OHWI weights), and the TFLM kernels fill in the registers at run time.
- **Upstream code is unmodified.** The NPU kernels wrap it from the outside through TFLM's registration mechanism (`npu_soc/sw/npu_kernels*.cc`).

The NPU performs a few basic operations: matrix multiplication, convolution, element-wise operations and table lookup. Software combines them into the various operators:

| Category | Runs on the NPU | Runs on the CPU (accelerated) |
|---|---|---|
| Convolution | CONV_2D, DEPTHWISE_CONV_2D, TRANSPOSE_CONV, including **dilated and grouped convolution** | |
| Matrix | FULLY_CONNECTED, BATCH_MATMUL, the matrix multiplications of **LSTM** | The gating operations of LSTM |
| Pooling and statistics | MAX_POOL_2D, AVERAGE_POOL_2D (any padding), MEAN | |
| Element-wise | ADD, SUB, MUL (with broadcasting), PRELU, MAXIMUM/MINIMUM against a constant | SQUARED_DIFFERENCE, MAXIMUM/MINIMUM of two tensors, FLOOR_DIV/FLOOR_MOD |
| Table lookup | LOGISTIC, TANH, GELU, HARD_SWISH, RELU, RELU6, LEAKY_RELU, ELU, QUANTIZE | SOFTMAX, DEQUANTIZE, CAST, floating-point SQRT/EXP/LOG/RSQRT |
| Data movement | CONCATENATION, TRANSPOSE, PAD, SLICE, STRIDED_SLICE, SPLIT, PACK/UNPACK, RESHAPE, DEPTH_TO_SPACE, SPACE_TO_DEPTH, conversion between BATCH and SPACE | |
| Resizing | RESIZE_NEAREST_NEIGHBOR, RESIZE_BILINEAR (2, 4 and 8 times) | Other factors of RESIZE_BILINEAR |
| Detection | The highest score of each box | TFLite_Detection_PostProcess (the NMS of SSD and EfficientDet) |

All other TFLM operators can run on the CPU. `bench.cc` registers the operators that a model needs automatically (`npu_soc/model/gen_ops.py`); nothing has to be edited by hand.

### 3.1 When intermediate data does not fit on the chip: automatic tiling

With SDRAM, the intermediate data (feature maps) does not all have to fit on the chip:

1. When a model is loaded, `npu_arena.cc` decides for each tensor whether it goes on the chip or into SDRAM. Tensors with a short lifetime get on-chip memory first, because they occupy it for the shortest time and save the most transfers.
2. When an operator meets a tensor in SDRAM, it brings a few rows at a time into a work area on the chip and writes the results back.
3. The user does not have to change the model or specify how it is tiled.

In hardware, only the DMA gained a direction (chip → SDRAM), about 0.2 K more ALMs. The NPU itself did not change.

| File | Contents |
|---|---|
| `npu_soc/rtl/` | `npu_core.v` (NPU), `npu_requant.v` (requantization), `npu_tcm.v` (shared memory) |
| `npu_soc/soc/npu_soc.py` | LiteX SoC; `--target sim` or `cv5cea9`, `--sdram` adds external memory |
| `npu_soc/sw/` | Driver (`npu.c`), tensor placement (`npu_arena.cc`), TFLM kernels (`npu_kernels.cc` convolution and pooling; `_tensor` matrices, broadcasting, resizing; `_copy` data movement; `_misc` LSTM, table lookup, type conversion; `_detect` detection post-processing), startup code; the applications `app.cc` (faces), `bench.cc` (any `.tflite`), `llm_app.c` + `llm.c` (language models) |
| `npu_soc/model/` | BlazeFace conversion to INT8, pre- and post-processing; `llm.py` (converts and checks language models, talks to the board) |
| `npu_soc/sim/` | Unit tests, full-system simulation |

## 4. Verification results

| Item | Result |
|---|---|
| The NPU against reference operations, 12,000 random cases in total of 13 operations | All bit-exact; the whole memory is compared every time, and there are no stray writes |
| Kernels + driver + NPU RTL for 42 operators, against TFLM's upstream kernels (`tb_kernels.cpp`) | All 44,615 random cases are bit-exact; the new kernels ran 41,165 of them, and the rest fell back correctly to the upstream kernels. Tensors are placed randomly on the chip or in external memory. `make npu-test` runs about 8,900 each time |
| The whole SoC on 4 images (1 built in, 3 over the UART) | The output CRC and the detected boxes are identical to TFLM on a PC |
| 19 public pretrained models (7.1, 7.2) | Bit-exact with the PC version |
| 14 standard architectures, random weights (7.3) | Bit-exact with the PC version |
| 2 language models (section 7) | The tokens and all logits are bit-exact with the PC version |
| INT8 against the floating-point model (BlazeFace) | The same number of faces in 3 images, IoU 0.90–0.98; in 1 image neither finds a face (a full-body photo, the face is too small) |
| Rebuilt from a clean directory | Dependencies, models, tests and simulation all pass, and the model files are identical bit for bit |
| Image transfer tool | Tested with the PC version over a virtual serial port, not with a real board yet |

**The PC version is an independent reference**: it uses only unmodified TFLM kernels and none of our code. The exceptions are functions that upstream does not have: GELU, CAST for UINT8, and FLOOR_DIV/FLOOR_MOD for INT32. For these, the PC version uses our code too.

The accuracy of face detection was checked on only 4 images: test1 and test2 in the repository, plus 2 similar public-domain photos (not in the repository). INT8 calibration also used only variations of test1 and test2. Before real use, calibrate and test again with images of the actual scene.

## 5. Resources

Synthesized with Yosys 0.71; the memory blocks and their read multiplexers are calculated separately (`make npu-estimate`):

| 5CEFA9F23I7N | ALM | FF | M10K | DSP |
|---|---|---|---|---|
| NPU | 3.9–4.6 K | 5.9 K | 38 | 28 |
| Whole SoC | **6.5–7.7 K (6–7%)** | 8.3 K (2%) | **946 (78%)** | 30 (9%) |
| Whole SoC + SDRAM controller and two-way DMA | **7.4–8.8 K (7–8%)** | 9.2 K (2%) | **947 (78%)** | 30 (9%) |
| Capacity | 113,560 | 454,240 | 1,220 | 342 |

| ZCU104 (for comparison) | LUT | FF | BRAM36 | DSP |
|---|---|---|---|---|
| Whole SoC (without SDRAM) | 9.1 K (4%) | 7.2 K | 239 (77%) | 78 |

These figures are for the present version and include all the model support that was added. **Memory is the limiting resource, not logic.** For face detection, the 896 KB are used like this:

| Purpose | Size |
|---|---|
| TFLM arena (tensors) | 472 KB (460 KB actually used) |
| Model | 180 KB |
| Code and constants | About 148 KB |
| Built-in test image (can be removed) | 48 KB |
| Other variables, buffers, stack | About 48 KB |

The 5CEA5 of the same family (446 M10K) therefore cannot hold this configuration; it needs external SDRAM.

## 6. Performance

Full-system simulation with the built-in image, converted to 50 MHz:

| Stage | Cycles | Time |
|---|---|---|
| Pre-processing | 0.106 M | 2.1 ms |
| Inference | 2.10 M | 42.1 ms (the NPU is running for 1.78 M cycles, 84%) |
| Post-processing | 0.191 M | 3.8 ms |
| **Total** | **2.40 M** | **48.0 ms, about 21 fps** |
| CPU only, for comparison (TFLM reference kernels) | 793.7 M | 15.9 s |

The NPU version is about 330 times faster than the CPU alone, with the same output CRC. The comparison uses the unoptimized reference kernels; the gap would be smaller with optimized CPU kernels.

- 50 MHz is a planning value; **the actual frequency depends on the Quartus timing report**. Time is inversely proportional to frequency.
- Initialization after startup takes another 0.1 s or so, once.
- Sending an image over the UART (1 Mbaud) takes about 0.5 s, much longer than inference. Real-time operation needs a camera.

## 7. Other models and language models

### 7.1 Small public models (entirely on the chip)

Full-system simulation, converted to 50 MHz, inference time only (`make npu-zoo`):

| Model | Purpose | Model size | Working memory | Cycles | Time |
|---|---|---|---|---|---|
| ad_autoencoder | Anomalous sound detection (fully connected) | 270 KB | 2 KB | 0.09 M | 1.8 ms |
| kws_ds_cnn | Keyword spotting | 53 KB | 22 KB | 0.20 M | 4.1 ms |
| keyword_scrambled_8bit | Keyword spotting (SVDF, CPU) | 29 KB | 8 KB | 0.33 M | 6.7 ms |
| ic_resnet8 | Image classification | 96 KB | 69 KB | 0.34 M | 6.7 ms |
| person_detect | Is a person present? | 294 KB | 80 KB | 0.47 M | 9.3 ms |
| vww_mobilenet | Is a person present? | 325 KB | 89 KB | 0.47 M | 9.4 ms |
| dtln_noise_suppression | Noise suppression (LSTM) | 364 KB | 13 KB | 0.50 M | 10.0 ms |
| micro_speech_lstm | Keyword spotting (LSTM) | 122 KB | 21 KB | 4.61 M | 92.2 ms |

- The ad, kws, ic and vww models come from MLPerf Tiny, the others from TFLM.
- With the weights in SDRAM instead, person_detect takes 11.0 ms and ad_autoencoder 3.5 ms.
- The matrix multiplications of LSTM now run on the NPU, which brought micro_speech_lstm from 1.8 s down to 92.2 ms.

### 7.2 Common pretrained models (weights and some intermediate data in SDRAM)

Public weights, INT8, `make npu-public`. "Intermediate data in SDRAM" is the feature maps that do not fit on the chip and that the driver tiles automatically:

| Model | Purpose | Input | Parameters | Intermediate data in SDRAM | Cycles | Time |
|---|---|---|---|---|---|---|
| MobileNetV3-Small | Image classification | 224×224 | 2.5 M | 0 | 5.06 M | **0.10 s** |
| MobileNetV2 | Image classification | 224×224 | 3.5 M | 1.2 MB | 13.2 M | **0.26 s** |
| EfficientNet-B0 | Image classification | 224×224 | 5.2 M | 3.6 MB | 35.1 M | **0.70 s** |
| DenseNet-121 | Image classification | 224×224 | 8.0 M | 2.7 MB | 86.7 M | **1.73 s** |
| ResNet-50 | Image classification | 224×224 | 25.5 M | 3.4 MB | 106.7 M | **2.13 s** |
| Inception-v3 | Image classification | 299×299 | 23.8 M | 2.1 MB | 115.8 M | **2.32 s** |
| ConvNeXt-Tiny | Image classification | 224×224 | 28.5 M | 3.0 MB | 255.4 M | **5.11 s** |
| SSD-MobileNetV2 | Object detection | 300×300 | 6.0 M | 2.7 MB | 30.4 M | **0.61 s** |
| EfficientDet-Lite0 | Object detection | 320×320 | 3.3 M | 7.2 MB | 61.7 M | **1.23 s** |
| MoveNet Lightning | Human pose | 192×192 | 2.3 M | 0.9 MB | 41.6 M | **0.83 s** |
| U-Net (MobileNetV2 backbone) | Image segmentation | 128×128 | 6.4 M | 1.0 MB | 35.1 M | **0.70 s** |

- **We looked at the actual output of only the three detection models**, with a photo of two people: SSD and EfficientDet both find the two people, and MoveNet places the nose and eyes on the right faces. For the others, the only claim is that they are bit-exact with the PC version.
- **INT8 accuracy has not been evaluated.** We converted MobileNetV3, EfficientNet-B0, DenseNet-121, Inception-v3 and ConvNeXt to INT8 ourselves with crops of two photos, which is too little calibration data. On those same crops, INT8 and floating point agree on the top class in between 52/60 (Inception-v3) and 3/60 (MobileNetV3-Small) of the cases, and another set of calibration photos would give quite different figures. The photos show people, a class that ImageNet does not have, so even the floating-point models are unsure (for MobileNetV3-Small, the median confidence in the top class is only 0.11), which lowers the agreement. Still, the INT8 top class of MobileNetV3-Small is among the floating-point top five in only 11/60 cases, so this file is only good for measuring speed. Before real use, calibrate again with your own data; if that is not enough, use quantization-aware training (QAT).
- MoveNet spends most of its time in floating-point post-processing on the CPU, not on the NPU.

### 7.3 Standard architectures (random weights)

INT8, weights in SDRAM, `make npu-arch`:

| Model | Type | Input | Parameters | Intermediate data in SDRAM | Cycles | Time |
|---|---|---|---|---|---|---|
| ResNet-18 | Image classification | 128×128 | 11.7 M | 0 | 19.4 M | **0.39 s** |
| ResNet-50 | Image classification | 96×96 | 25.5 M | 0.3 MB | 27.2 M | **0.54 s** |
| U-Net, deconvolution | Image segmentation | 96×96 | 0.48 M | 0 | 6.99 M | **0.14 s** |
| U-Net, nearest-neighbor upsampling | Image segmentation | 96×96 | 0.53 M | 0 | 8.16 M | **0.16 s** |
| U-Net, bilinear upsampling | Image segmentation | 96×96 | 0.53 M | 0 | 9.51 M | **0.19 s** |
| DeepLab (dilated convolution) | Image segmentation | 192×192 | 0.82 M | 0.9 MB | 28.9 M | **0.58 s** |
| The structure of YOLOv8n | Object detection | 320×320 | 3.2 M | 1.2 MB | 39.4 M | **0.79 s** |
| MobileFaceNet | Face recognition features | 112×112 | 0.98 M | 0.8 MB | 14.5 M | **0.29 s** |
| ESPCN ×3 | Super-resolution | 96×96 → 288×288 | 0.03 M | 1.2 MB | 7.77 M | **0.16 s** |
| ViT (DeiT-Tiny, 12 layers) | transformer | 96×96 | 5.7 M | 0 | 18.9 M | **0.38 s** |
| Swin (reduced) | transformer | 128×128 | 1.5 M | 0.2 MB | 38.4 M | **0.77 s** |
| Time-series transformer (2 layers) | Time series | 128 steps × 40 | 0.42 M | 0 | 11.8 M | **0.24 s** |
| TCN | Time series | 256 steps × 16 | 0.15 M | 0 | 1.93 M | **38.6 ms** |
| GRU | Time series | 32 steps × 40 | 0.02 M | 0 | 2.56 M | **51.1 ms** |

- **The weights are random.** These tests show that the models run, that the results are correct and how fast they are, but say nothing about accuracy. A real model has to be trained with your own data and its accuracy measured after conversion to INT8; transformers are usually more sensitive to quantization than CNNs.
- **The bottleneck of transformers is softmax and layer normalization on the CPU.** It becomes more pronounced with longer sequences, because the size of attention grows with the square of the sequence length.
- YOLOv8n does not include its NMS post-processing.

### 7.4 Language models

TFLM is not suited to generating text token by token (it has no KV cache), so there is a separate `llm.c`: Llama architecture, INT8 weights (one scale factor per row) and an INT8 KV cache. Matrix multiplication and attention run on the NPU, the rest in fixed-point arithmetic on the CPU.

| | stories260K | stories15M |
|---|---|---|
| Parameters | 260 thousand | 15 million |
| INT8 size | 0.29 MB | 15.7 MB |
| Where the weights are | On the chip, **no external memory needed** | SDRAM |
| Generating one token | 0.75 M cycles | 6.1 M cycles |
| Speed (50 MHz) | **66 tokens/s** | **8.1 tokens/s** |
| Picks the same token as the floating-point model | 189/195 | 191/195 |
| Average loss (INT8/floating point) | 0.544/0.538 | 0.347/0.343 |

The speeds in the table are for short text (up to 20 tokens). **Longer text is slower**, because the softmax of attention runs on the CPU:

- stories260K generating 280 tokens in a row averages 36 tokens/s.
- stories15M generating 90 tokens in a row averages 7.8 tokens/s.

The results of both long runs are also bit-exact with the PC version. Reading the prompt is faster than generating: stories15M takes about 3.3 M cycles per token (15 tokens/s).

Actual output of stories15M (greedy):

> Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She wanted to touch it, but it was too high up. …

**These two models only write children's stories in English.** They cannot answer questions or use other languages. Their purpose is to show that the whole path works.

### 7.5 How large a language model can be

Generating each token reads all the weights once, so:

> maximum tokens/s ≈ memory bandwidth ÷ model size

| External memory | Maximum bandwidth | 15 MB model | 40 MB model | 135 MB model (SmolLM-135M class) |
|---|---|---|---|---|
| None (on the chip) | 400 MB/s | Does not fit | Does not fit | Does not fit |
| 32-bit SDRAM, 50 MHz, 64 MB | 200 MB/s | 8 tokens/s (simulated) | About 3 | Does not fit |
| DDR3, 256 MB or more | 200 MB/s (limited by the present DMA) | About 8 | About 3 | About 1 |

Apart from the entry marked "simulated", these assume that 50–80% of the maximum can be used and have **not been verified**. At present DDR3 only adds capacity, not speed, because the DMA writes only 32 bits per cycle. Widening it to 64 bits would at most double the speed; after that, the limit is the NPU's own memory port (400 MB/s).

- **The practical range is small models of up to 40 million parameters.** They suit short sentences in a fixed domain, parsing commands or generating keywords, and have to be trained with your own data.
- **Models for general chat (500 million parameters or more) do not suit this chip**, because memory bandwidth is the limit whichever NPU is used. If you need one, consider an SoC with an NPU or a larger platform.
- Limits of the engine: model and FFN width ≤ 4096, context ≤ 1024, the size of each head is a multiple of 8, greedy sampling only. The converter reads the `.bin` format of llama2.c.

### 7.6 Models that are not supported at present

| Case | What to do |
|---|---|
| Floating-point or INT16 `.tflite` | Not accelerated and not tested; convert to INT8 |
| Old UINT8 quantization (the official SSD and DeepLab files from 2018, for example) | TFLM does not support it; convert the original model to INT8 again |
| Dynamic input sizes | Fix the size during conversion |
| PyTorch/ONNX models | Convert to `.tflite` first; the conversion flow has not been built yet |
| Operators that TFLM does not have | You have to write the kernel; `run_zoo.sh` reports an error when compiling |

### 7.7 Data volume and bandwidth of common edge AI models

`make npu-survey` calculates the weights, intermediate data, external transfers and speed layer by layer for models such as MobileNetV2, MoveNet, SSD, YOLOv8n, ResNet-50 and MobileFaceNet, and writes the results to `build/npu/survey.json`. Models with a full-system simulation use the simulated time; the others are estimates.

**The estimates are optimistic and only a rough guide.** Compared with the full-system simulations done later:

| Model | Estimated time compared with simulation |
|---|---|
| Mostly convolution: MobileNetV2, SSD, ResNet-50 | −8% to +7% |
| YOLOv8n 320, MobileFaceNet | The estimate is 37–39% too low (operators on the CPU or with several steps, such as SOFTMAX and PRELU) |
| MoveNet | The estimate is 69% too low (floating-point post-processing is not counted) |

## 8. How to use it

```bash
make npu-deps      # LiteX, VexRiscv, TFLite Micro (pinned commits), venv, RISC-V toolchain, test models
make npu-model     # BlazeFace → INT8 .tflite and test images
make npu-test      # random tests of the NPU and the operators
make npu-sim       # face detection: firmware + full-system simulation
make npu-zoo       # 8 public TFLite models
make npu-arch      # 14 standard architectures: ResNet, U-Net, transformers and others (the first run installs TensorFlow to generate the models)
make npu-public    # 11 common pretrained models (about 13 minutes; the first run also needs TensorFlow)
make npu-llm       # 2 language models, also compared with the floating-point models
make npu-survey    # data volume, weights, speed and bandwidth of common edge AI models (run npu-sim, npu-zoo, npu-arch and npu-public first)
make npu-estimate  # resource estimate
make npu-quartus   # create the Quartus project (face detection); builds it directly if Quartus is installed
make npu-quartus-llm   # the same with SDRAM and the language model firmware
make npu-program   # load the .sof over USB-Blaster (language models: BOARD_DIR=quartus_sdram)
make npu-run UART=/dev/ttyUSB0 IMAGE=photo.jpg
```

To use your own TFLite model (the `.in` file with the same name is the input data; `make_inputs.py` can generate it):

```bash
npu_soc/sim/run_zoo.sh my_model.tflite            # model on the chip; ARENA_KB= adjusts the working memory
SDRAM=1 npu_soc/sim/run_zoo.sh my_model.tflite    # model, and intermediate data that does not fit on the chip, in SDRAM
```

Detection models with `TFLite_Detection_PostProcess` often lack their output shapes; `run_zoo.sh` fills them in automatically with `fix_model.py`. For large models that take more than 400 million cycles, raise the limit with `MCYC=`.

To use a language model on a board (the first time, `--load` sends it over the UART; 15.7 MB at 1 Mbaud takes about 2.6 minutes and has to be loaded again after a power cycle):

```bash
build/npu_venv/bin/python npu_soc/model/llm.py send stories15M.bin tokenizer.bin /dev/ttyUSB0 \
  --load stories15M.llm --prompt "Tom had a red car"
```

The firmware and model for face detection are written into the `.sof`, so nothing else has to be loaded after power-up.

## 9. To confirm before going to a board

1. **Pins.** The design currently uses the pins of the QMTECH 5CEFA5F23 board from litex-boards (also an F23 package): clock M9, reset J17, UART TX F19 / RX F18, LEDs V19 / T20. **Wrong pins can damage the board, so check them against your schematic first.**
2. **Whether Quartus Prime Lite offers the 5CEFA9F23I7.** It needs Windows or Linux x86-64.
3. **The build report.** M10K should be about 946, and the clock slack should be positive. A much lower M10K count means that the memory was not inferred as RAM correctly.
4. **SDRAM.** The present setting is two W9825G6KH6 (32-bit, 64 MB in total), the same as on the QMTECH board. If your board has DDR3, use LiteDRAM's Cyclone V DDR3 PHY instead and set the pins and timing again. The clock phase of 90° is a default that has not been tuned on real hardware.
5. **Memory initialization.** `npu_tcm.v` builds the `$readmemh` file names from parameters; whether Quartus accepts this has not been tried.

## 10. Next steps

| Item | Explanation |
|---|---|
| Quartus build | The highest priority; it confirms the resources and the frequency. It needs a Windows or Linux computer but no board |
| Choose the first application and calibrate | Convert to INT8 with your own data and measure the accuracy |
| Face **recognition** | The structure of MobileFaceNet already runs (7.3); trained weights and the comparison step are still missing |
| Speed up large models | Most models at 224×224 or more take over 0.3 seconds; going faster means enlarging the NPU (64 MACs at present, using only 8% of the ALMs and 9% of the DSPs) |
| Camera input | To be done once there is a board; at present images arrive over the UART |
