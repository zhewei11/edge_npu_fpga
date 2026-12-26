# 開源 NPU 評估：能不能取代自製 NPU

目標晶片 Cyclone V 5CEFA9F23I7N（113,560 ALM、1,220 M10K、342 DSP）。評估日期 2026-12-23。

## 1. 結論

需求（2026-12-23 確認）：**要能跑很多種模型，U-Net、ResNet 和 self-attention／transformer 必須能跑**；小型 LLM 是加分項。

**我們查過的開源 NPU，沒有一個能在 5CEA9 上同時跑這三類模型。目前唯一做到的是 `npu_soc/`：開源的 LiteX ＋ VexRiscv ＋ TFLite Micro，加上自製 NPU。**

| | ResNet | U-Net | self-attention／transformer | 放得進 5CEA9 |
|---|---|---|---|---|
| **自製 NPU ＋ TFLite Micro** | **可以**，模擬 0.39 s（ResNet-18，128×128）、2.1 s（ResNet-50，224×224） | **可以**，模擬 0.14–0.19 s（96×96）、0.70 s（MobileNetV2 骨幹，128×128） | **可以**，模擬 0.24 s（時序）、0.38 s（ViT）、0.77 s（Swin） | **可以**（7–9 K ALM） |
| NVDLA nv_small | 可以，NVIDIA 驗證過 | 未確認 | **不行** | 可以，但偏滿（59–77%） |
| ztachip | 要自己加運算 | 要自己加運算 | 只有內建的 LLM／ViT 引擎 | 可以（35–47%） |
| Coral NPU | 可以 | 可以 | 可以 | **不行**，約需 3 倍以上（304–364%） |

- **NVDLA 不能跑 self-attention。** 它沒有兩個中間資料相乘的運算，nv_small 也沒有查表單元。U-Net 方面，編譯器沒有放大層；INT8 反卷積在官方的功能表標示支援，在 roadmap 卻列為待辦。
- **ztachip 只能載入 8 種 TFLite 運算子**，沒有最大池化、全連接、反卷積、放大、softmax 和矩陣相乘，所以標準的 ResNet、U-Net、transformer 檔案都不能直接用。它的 attention 只寫在自己的 LLM 引擎裡。
- **如果只需要小型 LLM，ztachip 才是值得先試的開源選項**（見第 5 節）。

建議：

1. **以 `npu_soc/` 為主線**，下一步用 Quartus 編譯並上板。它的風險是「還沒上過板」，這一步直接處理。
2. **自製部分盡量小，其餘都用開源。** 自製的只有約 660 行 RTL、驅動程式和 TFLM 的運算 kernel；CPU、匯流排、記憶體控制器、模型執行環境都是開源專案。運算的標準答案來自 Google 的 TFLite Micro，不是我們自己定義的。
3. **如果仍然不想維護自製 NPU，就要換板子**：換到放得下 Coral NPU 的大型 FPGA。我們查過的專案中，沒有放得進 5CEA9 又能跑這三類模型的。

**用開源 NPU 能省下的是核心設計與核心驗證，省不掉整合驗證**：匯流排橋接、時脈跨域、外部記憶體、驅動程式和上板，不論選哪個都要自己做。

## 2. 驗證狀況

| 專案 | 專案自帶的驗證 | 我們實際跑過的 |
|---|---|---|
| **NVDLA nv_small** | 85 個 trace 測試（含預期 CRC）、UVM 測試平台、覆蓋率與測試計畫 | **81/81 個適用測試通過**，每個都實際比對 CRC（`make nvdla-official`，1–2 分鐘）。另外 4 個測的是 nv_small 沒有的單元，不適用。先前也用 8 個網路和隨機背壓測過 |
| **Coral NPU** | 131 個 cocotb 測試、UVM（需商用模擬器）、隨機指令測試、CI | 沒有跑 |
| **ztachip** | 在板子上執行的逐層隨機測試，與 C 參考程式比對；CI 只編譯軟體 | 只做了合成，**沒有跑模擬** |
| **CFU-Playground** | Python 單元測試 | `hps_accel` 48 個、`mnv2_first` 20 個，全部通過 |
| **自製 NPU** | — | 12,000 個基本運算和 44,615 個運算子的隨機測試，與 TFLite Micro 參考運算逐位元一致；33 個 TFLite 模型（19 個預訓練、14 個隨機權重）、2 個 LLM 與 PC 版逐位元一致。都是模擬 |

**NVIDIA 的測試平台有一個錯誤**：它在這台 Mac 上會略過 CRC 比對，仍然印出 PASS（`nvdla.cpp` 先刪除資料再讀取）。[nvdla_official_tests.py](../tools/sim/nvdla_official_tests.py) 在複本中修正，並要求每個測試真的比對過 CRC 才算通過。為確認檢查有效，我們對其中 7 個測試故意改錯 CRC，7 個都正確地失敗。

## 3. 資源需求

### NPU 本身（Yosys 合成到 Cyclone V，±20%）

| NPU | ALM | M10K | MLAB | DSP | 說明 |
|---|---|---|---|---|---|
| NVDLA nv_small | 60–76 K | 194 | 308 | 約 45 | 64 MAC |
| ztachip（4 pcore 版） | 35–43 K | 314 | 264 | 約 28 | **已含 VexRiscv CPU 與周邊**；不含 6 個浮點運算單元 |
| 自製 NPU | 3.9–4.6 K | 38 | 290 | 28 | 64 MAC |
| CFU `hps_accel` | 2.7–3.2 K | 11 | 0 | 14 | 只加速 4×4 卷積與全連接，第一層還綁定固定的影像寬度 |
| CFU `mnv2_first` | 1.4–1.7 K | 32 | 0 | 5 | 只加速 1×1 卷積 |
| Coral NPU（含向量單元，`RvvCoreMiniAxi`） | **345–413 K** | 144 | 606 | 約 124 | **放不下**，是晶片容量的 3 倍以上。逐模組合成，沒有跨模組最佳化，會偏高；但不足以改變結論 |

### 整套系統（含 CPU、匯流排、DDR3 控制器）

| 系統 | ALM | M10K | DSP | 外部記憶體 |
|---|---|---|---|---|
| NVDLA ＋ LiteX/VexRiscv | **67–88 K（59–77%）** | 約 350（29%） | 約 47 | **必須**，DDR3 |
| ztachip | **40–53 K（35–47%）** | 約 330（27%） | 約 31 | **必須**，DDR3 |
| 自製 NPU ＋ LiteX/VexRiscv | **7.4–8.8 K（7–8%）** | 947（78%） | 30 | 選配；約 0.4 MB 以下的模型不需要 |

系統值是把量到的各部分相加，**沒有把整套系統一起合成**。其中這幾項是假設：

- DDR3 控制器加橋接 2–6 K ALM、10–20 個 M10K；每 1 個 MLAB 另占 10 個 ALM。
- ztachip 的浮點單元（4 個加減、2 個乘）共 1–2 K ALM，改用 Altera 浮點 IP。
- NVDLA 系統配 128 KB 晶片內記憶體給 CPU。

ALM 超過約 75% 後，Quartus 常難以收斂時脈，所以 NVDLA 的上限值有風險。同樣是 64 MAC，NVDLA 的邏輯約是自製 NPU 的 15 倍，但每週期的乘加數相同，所以不會因此更快。

### 只有公開數字的專案

| 專案 | 公開資源 | 來源平台 |
|---|---|---|
| openTPU | 156–213 K LUT | Kintex-7 480T，兩通道 DDR3 |
| Gemmini 8×8 | 90 K LUT、149 DSP，52.6 MHz | XCVU19P |
| Gemmini 16×16 | 246 K LUT、171 DSP，47.6 MHz | XCVU19P |

openTPU 和 Gemmini 16×16 遠大於這顆晶片。Gemmini 8×8 的邏輯或許放得進去，但論文沒說是否含 Rocket CPU，而且在高階 FPGA 上也只有 52.6 MHz，換到 Cyclone V 會更慢，所以沒有列入候選。

## 4. 軟體與模型

| | 模型輸入 | 能加速的運算 | LLM | 現況 |
|---|---|---|---|---|
| **NVDLA** | 只有 **Caffe** | 卷積、池化、ReLU、LRN | 否 | 編譯器 2021 年後沒更新；只有 x86 版，要在容器中執行。nv_small 沒有查表單元，sigmoid、SiLU 要在 CPU 上算 |
| **ztachip** | TFLite（UINT8／INT8）、自有 LLM 格式 | 8 種 TFLite 運算子：卷積、深度卷積、加法、平均池化、串接、logistic、reshape、物件偵測後處理 | SmolLM2-135M、SmolVLM2-256M；作者稱 Arty 上 8 tokens/s | 2026-12-22 仍在更新，主要由一人維護。新運算子要用它自己的語言寫 |
| **Coral NPU** | TFLite（LiteRT-Micro） | RISC-V 向量指令，覆蓋最廣 | 有 Gemma 運算核心 | Google 維護 |
| **CFU-Playground** | TFLite Micro，其他運算子由 CPU 執行 | 依加速器而定 | 否 | 自稱早期原型 |
| **自製 NPU** | TFLite Micro，其他運算子由 CPU 執行 | 見 [litex_npu_evaluation.md](litex_npu_evaluation.md) | Llama 架構小模型 | 由我們維護 |

不採用的專案：

- **Tensil**：2024 年已封存，官網網域已轉到別的網站。
- **openTPU**：語言模型的驗證很完整（實板與模擬逐位元一致），但不支援影像模型，也放不進這顆晶片。
- **CFU-Playground 的現成加速器**：為單一模型訂做，不通用。
- **NEureka／NE16、Vicuna**：需要特定的匯流排或 CPU，要重做整合。
- **RedMulE、tiny-tpu、hls4ml／FINN**：分別是只有浮點、沒有授權條款的教學專案，以及每個模型要重新產生硬體。

## 5. 若仍要選 ztachip，要面對的風險

- **時脈。** 它需要兩個時脈（125／250 MHz）。上游 README 附的 Vivado 報告在 Artix-7 100T 上**時序未過**（差 1.85 ns），用掉 58,335／63,400 LUT。Cyclone V 上大概要降頻，速度會跟著下降；降多少要等 Quartus 結果。
- **移植。** 上游的 Altera 版只有 4 個記憶體模組，還缺 6 種：雙時脈記憶體、浮點乘法、浮點加減、移位器、時脈同步與 latch。JTAG 也要從 Xilinx 換成 Altera 的。
- **驗證。** 沒有可自動執行的 RTL 回歸測試，移植後要自己建立。它的隨機測試可以沿用。
- **模型覆蓋。** 只有 8 種運算子。標準 ResNet、U-Net 和 transformer 都要先用它自己的語言補寫運算核心，再自己驗證。
- **維護。** 主要依賴一位作者。

## 6. 建議步驟

1. 用 Quartus 編譯 `npu_soc/`，確認 ALM、M10K 和時脈。不需要板子，但需要 Windows 或 Linux 電腦。
2. 對照電路圖設定腳位，先上板跑不需要外部記憶體的人臉偵測，和模擬的 CRC 比對。
3. 接上外部記憶體，跑 ResNet、U-Net、transformer，同樣比對 CRC。模型在 0.4 MB 以上才需要這一步。
4. 換成自己訓練的模型，量 INT8 後的準確度。

第 1 或第 2 步不過，再回頭考慮換板子。

## 7. 重現方式

```bash
make nvdla-official        # NVIDIA 官方 nv_small 測試，1–2 分鐘
make fpga-estimate-cv      # NVDLA 的 Cyclone V 資源
make npu-estimate          # 自製 NPU 與 SoC 的資源
make npu-test              # 自製 NPU 的隨機測試
make npu-arch              # ResNet、U-Net、transformer 等 14 個標準架構的全系統模擬
make npu-public            # 11 個常用的預訓練模型
```

ztachip（commit `bb7347f1`）、CFU-Playground（`7f8ec414`）和 Coral NPU（release M3-2026-04-27）的合成是一次性的量測，沒有放進 repo。做法：

- ztachip：GHDL 轉成 Verilog，再用 `synth_intel_alm`；記憶體依參數換算成 M10K／MLAB。
- CFU：Amaranth 0.4.5 輸出 RTLIL。
- Coral：sv2v 轉換後逐模組合成。Cyclone V 沒有「非同步載入」暫存器，改寫成暫存器加多工器，只適合用來估面積。

## 來源

- NVDLA：<https://github.com/nvdla/hw>、<https://github.com/nvdla/sw>
- ztachip：<https://github.com/ztachip/ztachip>
- Coral NPU：<https://github.com/google-coral/coralnpu>
- CFU-Playground：<https://github.com/google/CFU-Playground>
- openTPU：<https://github.com/FeSens/openTPU>
- Gemmini：<https://github.com/ucb-bar/gemmini>、<https://www.mdpi.com/1424-8220/23/5/2380>
- Tensil：<https://github.com/tensil-ai/tensil>
