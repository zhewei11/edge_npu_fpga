# MAC array utilization, and whether to move to Eyeriss v2

**Conclusions (2026-12-24, implemented):**

1. The four improvements are now in the standalone NPU, and MAC utilization at 8×8 is clearly higher: MobileNetV2 49% → 76%, EfficientNet-B0 29% → 53%, ViT-Tiny 56% → 74%, ResNet-50 81% → 91% (figures for version 2; for version 3 see section 5).
2. We adopted the clustering idea of Eyeriss v2: there can be 1–8 independent arrays. **We did not adopt its sparse PEs**, because the weights of our models contain almost no zeros.
3. With the same 1,024 MACs, four 16×16 are better than one 32×32: 64% against 46% for YOLOv8n, 49% against 35% for MobileNetV2.
4. The utilization of four 16×16 is lower than first estimated (ResNet-50: 65% in version 2 and 80% in version 3, against an estimate of 84%), and DRAM bandwidth has become the main limit on overall speed.

Sections 1–4 are the analysis and estimates from **before the improvements**; the measurements are in section 5. To recalculate: `make npu-utilization` (run `npu-zoo`, `npu-arch`, `npu-public` and `npu-cop-models` first).

## 1. Utilization before the improvements

Utilization = MACs of the model ÷ (64 × core cycles in simulation). This looks only at the NPU core, without waiting for DRAM and without the CPU.

| Model | Overall | Ordinary convolution | Depthwise convolution | Fully connected / matrix multiplication |
|---|---|---|---|---|
| Inception-v3 | 89% | 94% | – | 11% |
| U-Net (nearest-neighbor upsampling) | 89% | 93% | – | – |
| ResNet-50 | 81% | 85% | – | 11% |
| ResNet-18 128×128 | 74% | 76% | – | 11% |
| YOLOv8n 320 | 72% | 91% | – | – |
| ViT-Tiny | 56% | 30% | – | 69% |
| MobileNetV2 | 49% | 70% | **10%** | – |
| EfficientNet-B0 | 29% | 74% | **11%** | 11% |
| MobileNetV3-Small | 26% | 51% | **11%** | – |

### Where the cycles are lost (cycle model, share of all cycles)

| Model | Depthwise convolution | Output too slow | Loading weights | Channels do not fill the array | Operations without MACs |
|---|---|---|---|---|---|
| ResNet-50 | 0% | 4% | 4% | 4% | 5% |
| ResNet-18 128×128 | 0% | 2% | 12% | 8% | 2% |
| YOLOv8n 320 | 0% | 4% | 3% | 1% | 23% |
| ViT-Tiny | 0% | 4% | 16% | 3% | 15% |
| MobileNetV2 | 30% | 11% | 5% | 3% | 2% |
| MobileNetV3-Small | 27% | 7% | 10% | 4% | 26% |

The common cause is that **data cannot get in fast enough, not that there are too few PEs**. The core has a single 64-bit memory port, which reading inputs, writing results and loading weights have to share. In depthwise convolution, each input pixel is read, used once and thrown away instead of being reused.

## 2. What happens if the array is simply enlarged (estimated with the cycle model)

| Model | Today's 8×8 (simulated) | One 32×32, same design as today | One 32×32 with the improvements | **Four 16×16 with the improvements** |
|---|---|---|---|---|
| Inception-v3 | 89% | 66% | 86% | **95%** |
| ResNet-50 | 81% | 52% | 72% | **84%** |
| YOLOv8n 320 | 72% | 29% | 47% | **75%** |
| ViT-Tiny | 56% | 26% | 58% | **76%** |
| MobileNetV2 | 49% | 16% | 39% | **60%** |
| MobileNetV3-Small | 26% | 6% | 14% | **31%** |

The last three columns all have 1,024 MACs. Four small arrays that compute different rows of the same layer depend less on the number of channels.

"The improvements" are the four in section 4. The estimate assumes that the memory ports become wider too (128-bit read and 128-bit write for each 16×16 array) and that the work can be divided evenly among the 4 arrays. A fully connected layer with only one pixel cannot be divided evenly, so this table does not apply to small fully connected models.

## 3. Is Eyeriss v2 a good fit?

### Figures from the paper

[Eyeriss v2 (Chen et al., 2019)](https://arxiv.org/abs/1807.07928): 65 nm ASIC, 200 MHz, 192 PEs, 384 MACs.

| Item | Figure | What it means for us |
|---|---|---|
| Dense MobileNet | 1,282 images per second, about 82% of the peak | **Much better than ours**; the clustered network really does help small models |
| Area of the clustered network (HM-NoC) | 2.6% of the total | Cheap, and an idea worth adopting |
| Sparse PEs + dual MACs (v1.5 → v2) | Logic area 1,354k → 2,695k gates, about 2 times; MobileNet about 1.9 times faster | The MACs double as well, so there is no gain for models that have not been pruned |
| Depthwise convolution | Sparse PEs do not help and are even slightly slower | Depthwise convolution is exactly our weakest point |
| External bandwidth limited to 25.6 GB/s | Sparse MobileNet 24% slower | The DDR4 on the PL side of a ZCU102 peaks at only 4.8 GB/s |

The authors themselves note that the clustered network and sparse processing can be adopted separately, and that the first one alone is an option if sparse models are not the goal.

### How many zeros do our models have?

Sparse PEs gain speed by skipping zeros. We measured 16 pretrained models with one test image (weighted by MACs):

| Model | Weights that are zero | Inputs that are zero | Maximum speedup with perfect skipping |
|---|---|---|---|
| ResNet-50 | 2% | 61% | 2.6× |
| Inception-v3 | 3% | 61% | 2.6× |
| SSD-MobileNetV2 | 3% | 39% | 1.7× |
| MobileNetV2 | 3% | 25% | 1.4× |
| ConvNeXt-Tiny | 2% | 18% | 1.2× |
| MobileNetV3-Small | 2% | 12% | 1.2× |
| EfficientNet-B0 | 2% | 10% | 1.1× |

In 15 of the 16, fewer than 10% of the weights are zero; the exception is vww_mobilenet (49%). Older architectures with ReLU have many zero inputs, newer ones (hard-swish, GELU) have few. This is the theoretical maximum, and uneven work distribution would take part of it away in practice.

### Other costs

- **There is no open-source version that can be used directly.** We found no RTL officially released by MIT. The three community versions we found are all incomplete: [BoooC](https://github.com/BoooC/CNN-Accelerator-Based-on-Eyeriss-v2) (MIT license) only has a controller for LeNet-5 and lists known errors in its sparse format; [SingularityKChen](https://github.com/SingularityKChen/dl_accelerator) (not updated since 2020) also lists known errors; [arasi15](https://github.com/arasi15/CNN-Accelerator-Implementation-based-on-Eyerissv2) is a course project. The last two show no license on GitHub.
- **It would amount to designing and verifying the whole NPU again**, and writing the scheduling software that maps each layer onto the PEs.
- **The accumulators have only 20 bits.** TFLite's INT8 convolution uses 32 bits, so a direct copy could not guarantee results that are bit-exact with TFLite.
- **The paper evaluates only CONV, depthwise and fully connected layers** (AlexNet, MobileNet), and no transformers.

### When sparsity is worth another look

When you are willing to prune the models and train them again. In the paper, a pruned AlexNet is about 6 times faster than on v1.5, but a pruned MobileNet is only about 2.3 times faster (with twice as many MACs).

## 4. Estimates before the improvements

The plan was to complete and verify the four improvements at 8×8 first, and then replicate the result into several arrays:

| Improvement | What it solves | Core speedup up to this step (64 MACs, cumulative) |
|---|---|---|
| 1. Window registers for depthwise convolution, reusing pixels already read | Depthwise convolution | MobileNetV2 1.2×, MobileNetV3 1.2× |
| 2. 8 results per cycle, with separate ports for reads and writes | Output too slow | 1.5×, 1.4× |
| 3. Load the next weights while this layer is computing | Loading weights | 1.6×, 1.5× |
| 4. Widen element-wise operations and copies to 8 | Operations without MACs | 1.6×, **2.1×** |
| 5. Move to four 16×16 | Scale | Compared with today's 8×8: about 20×, about 20× |

- Core speed of other models, also after steps 1–4: EfficientNet-B0 2.1×, ViT-Tiny 1.4×, YOLOv8n 1.3×, ResNet-50 1.1×.
- Step 5 has 16 times as many MACs; the estimate for ResNet-50 is about 16×.
- Rough DSP estimate: 1,024 for the MACs and up to about 320 for requantization (about 5 per channel today), about 53% of a ZCU102 in total.

## 5. Measurements after implementation (RTL simulation)

MAC utilization = MACs of the model ÷ (total number of MACs × cycles in which the arrays are busy), without the time spent waiting for DRAM.

| Model | 8×8 before | **8×8 after** | Core speedup (estimate) | **Four 16×16** | Original estimate |
|---|---|---|---|---|---|
| Inception-v3 | 89% | 96% | 1.07× | 85% | 95% |
| ResNet-50 | 81% | 91% | 1.12× (1.1×) | 65% | 84% |
| YOLOv8n 320 | 72% | 87% | 1.21× (1.3×) | 64% | 75% |
| ViT-Tiny | 56% | 74% | 1.32× (1.4×) | 41% | 76% |
| MobileNetV2 | 49% | 76% | 1.55× (1.6×) | 49% | 60% |
| EfficientNet-B0 | 29% | 53% | 1.85× (2.1×) | 28% | – |
| MobileNetV3-Small | 26% | 47% | 1.79× (2.1×) | 20% | 31% |

- **8×8:** close to the estimate, slightly below it.
- **Four 16×16:** below the estimate, especially for ViT and for models with small feature maps. Once the work is cut into small pieces, it is harder to divide evenly among 4 arrays, and the fixed cost of each job takes a larger share.
- **DRAM reduces the overall speed further:** with four 16×16, the arrays are 12.7× faster for ResNet-50, but the overall speed is only 7.6× higher. For the total cycles of each model, see [npu_coprocessor.md](npu_coprocessor.md) section 7.

### Version 3: after dilated and transposed convolution and overlapping DMA

The table above is version 2. Version 3 ([npu_coprocessor.md](npu_coprocessor.md)), from the same day, changed only dilated convolution, transposed convolution, tiling and the DMA. Utilization became:

| Model | 8×8, version 2 → version 3 | Four 16×16, version 2 → version 3 |
|---|---|---|
| Inception-v3 | 96% → 95% | 85% → 86% |
| ResNet-50 | 91% → 95% | 65% → 80% |
| YOLOv8n 320 | 87% → 86% | 64% → 64% |
| ViT-Tiny | 74% → 71% | 41% → 45% |
| MobileNetV2 | 76% → 74% | 49% → 49% |
| EfficientNet-B0 | 53% → 51% | 28% → 28% |
| MobileNetV3-Small | 46% → 46% | 20% → 20% |
| U-Net 128 (transposed convolution 3×3) | 59% → 85% | 12% → 59% |
| DeepLab 192 (dilated convolution) | 73% → 88% | 32% → 51% |
| TCN 256 | 69% → 92% | 42% → 67% |
| Speech separation `convtasnet_causal` | 71% → 78% | 35% → 51% |
| Keyword spotting `matchboxnet_3x2x64` | 51% → 75% | 11% → 32% |

Utilization is much lower when time-series models run as streaming inference, because each hop computes only a few rows and the fixed cost of each layer takes a larger share. In that case the time per hop is what matters; see [npu_realtime.md](npu_realtime.md).

### The best way to arrange 1,024 MACs

| Model | One 32×32 | Four 16×16 |
|---|---|---|
| ResNet-50 96×96 | 45% | 52% |
| YOLOv8n 320 | 46% | 64% |
| MobileNetV2 | 35% | 49% |
| U-Net 96 (transposed convolution) | 46% | 70% |
| ViT-Tiny | 27% | 41% |

The 32×32 simulation used an AXI port twice as wide (256-bit), so the total times cannot be compared directly. Only utilization is compared here.

## 6. Limits

- "With the improvements" in sections 2 and 4 is an estimate from the cycle model; only section 5 is RTL simulation. The total core cycles of the model and of the simulation differ by −10% to +6%. The 10 models with a larger difference (LSTM, PRELU, dilated convolution, some transformers and others) are not listed.
- The speedups cover only the **NPU core**, not DRAM or the CPU. Transformers spend 60–80% of their time on the CPU (softmax, layer normalization), so changing only the array helps little.
- With 1,024 MACs, external memory bandwidth is the main limit and has to be widened as well.
- The share of zeros was measured with only one image per model.
