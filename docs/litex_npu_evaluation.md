# 替代方案評估：LiteX + VexRiscv + 自製 NPU + TFLite Micro

> 目的：找一套從模型、韌體到 FPGA 都接得起來的 CPU+NPU 開發環境，並實際做出來、評估資源。
> 對象晶片：Cyclone V 5CEFA9F23I7N；ZCU104 數字供對照。
>
> **已驗證**（模擬）：NPU 與 42 種運算子的隨機測試；整顆 SoC 執行人臉偵測、19 個公開的預訓練模型、14 個標準架構（隨機權重）、2 個小型語言模型；Yosys 資源預估。
> **尚未驗證**：Quartus 合成／佈局／時序、SDRAM 實體介面、實際上板。
>
> 評估日期：2026-12-22。2026-12-23 補上 ResNet、U-Net、transformer，並擴充支援的模型（自動分塊、LSTM、偵測後處理等，見 3.1 與第 7 節）。

> 本文的 NPU 和 CPU 共用晶片內記憶體。獨立 co-processor 形式（自己的緩衝區、DMA、命令清單）見 [npu_coprocessor.md](npu_coprocessor.md)。

## 1. 結論

**建議 Cyclone V 改走這條路線。** 程式都在 `npu_soc/`，原本的 X-HEEP + NVDLA 保留不動。

| | X-HEEP + NVDLA nv_small | LiteX + VexRiscv + NPU |
|---|---|---|
| 5CEA9 邏輯（ALM） | 110–140 K（97–124%），精簡後 86–120 K | **約 6.5–7.7 K（6–7%）**；加 SDRAM 約 7.4–8.8 K |
| 外部 DRAM | 必要（張量記憶體 1.94 MB） | 小模型**不需要**；約 0.4 MB 以上的模型加 SDRAM |
| 模型工具 | `nvdla_compiler`（最後更新 2021，x86 容器） | 標準 `.tflite`，不需要另外的編譯器 |
| 不支援的運算子 | 編譯失敗或要改模型 | 自動退回 CPU 執行 |
| 語言模型 | 不支援 | Llama 架構小模型，已模擬到 1,500 萬參數（第 7 節） |
| Quartus Lite 語法 | 需先經 sv2v 轉換 | 直接輸出 Verilog |
| 一次偵測（模擬） | 2.07 s：MTCNN，ZCU104 時脈 | **48 ms**：BlazeFace，50 MHz |

兩個時間**不能直接當成加速倍數**：模型、輸入尺寸和時脈都不同。MTCNN 每幀啟動 46 次網路，BlazeFace 只跑一次，這是主要差別。

代價：

- NPU 的 RTL 是本 repo 自己寫的（約 660 行），不是現成 IP。
- BlazeFace short-range 是自拍距離用的模型，輸入 128×128，畫面中很小的臉偵測不到。

## 2. 比較過的方案

| 方案 | 工具鏈 | 適合 5CEA9？ | 判斷 |
|---|---|---|---|
| **LiteX + VexRiscv + TFLite Micro** | 三者 2026 年都還在更新；LiteX 直接產生 Quartus 專案，已有 QMTECH 5CEFA5 板的支援 | 是。VexRiscv 含快取在 Cyclone V 約 1.2 K ALM、140 MHz（官方 README） | **採用** |
| CFU-Playground（Google） | 同樣建立在 LiteX + TFLM，加速器是 CPU 自訂指令 | 可以 | 自稱早期原型、只支援 Linux；每筆資料都要經過 CPU |
| AMD Vitis AI DPU | 商用等級，最完整 | 否，需要 Zynq／ZCU104 | **若改用 ZCU104 且要跑大模型，這是首選**。B4096 單核約 53.5 K LUT、562 DSP，使用硬核 ARM |
| Efinix TinyML | 廠商整合，已有人臉偵測範例 | 否，只支援 Efinix 晶片 | 願意換板時，最省事的低成本選項 |
| Gemmini／Chipyard | 學術界主流，ONNX Runtime | 否，以大型 FPGA 和模擬為主 | 不採用 |
| Coral NPU（Google） | 新、開源，RISC-V 向量核心 | 否，約需晶片容量的 3 倍以上 | 見 [開源 NPU 評估](open_source_npu_evaluation.md) |
| ztachip | TFLite 與小型 LLM，VexRiscv | 可以，約 35–47% ALM，需 DDR3 | 見 [開源 NPU 評估](open_source_npu_evaluation.md) |
| ESP（Columbia） | 可整合 NVDLA | 以 Xilinx 為主 | 太重 |
| Intel FPGA AI Suite | 廠商工具 | 否，支援清單沒有 Cyclone V | 不採用 |

改用開源 NPU 取代自製 NPU 的完整比較（驗證狀況、實測資源、風險）在 [open_source_npu_evaluation.md](open_source_npu_evaluation.md)。

## 3. 架構

```
              50 MHz，單一時脈
 VexRiscv (RV32IM, I$/D$) ──Wishbone──┬── UART / Timer（LiteX CSR，0xF0000000）
                                      ├── NPU 暫存器（0xE0000000）
                                      ├── npu_tcm 埠 A（32-bit，0x10000000）◄── DMA ◄─┐
                                      │     896 KB 真雙埠 M10K                       │
                                      │   npu_tcm 埠 B（64-bit）── npu_core（64 MAC） │
                                      └── SDRAM 控制器（選配，64 MB，0x40000000）─────┘
```

- **共用記憶體。** CPU 和 NPU 各用一個埠，不需要 AXI 或跨時脈電路。
- **SDRAM 是選配**（`npu_soc.py --sdram`）。DMA 在 SDRAM 和晶片內記憶體之間雙向搬資料，NPU 只讀寫晶片內記憶體。
- **不需要編譯器。** NPU 直接讀 TFLite 原本的排列（NHWC 張量、OHWI 權重），由 TFLM 的 kernel 在執行時填暫存器。
- **上游程式碼未修改。** NPU kernel 以 TFLM 的註冊機制包在外面（`npu_soc/sw/npu_kernels*.cc`）。

NPU 做的是矩陣乘法、卷積、逐元素運算和查表這幾種基本動作，各種運算子由軟體組合出來：

| 類別 | 在 NPU 上執行 | 在 CPU 上執行（有加速） |
|---|---|---|
| 卷積 | CONV_2D、DEPTHWISE_CONV_2D、TRANSPOSE_CONV，含**膨脹（dilated）與分組卷積** | |
| 矩陣 | FULLY_CONNECTED、BATCH_MATMUL、**LSTM** 的矩陣乘法 | LSTM 的閘控運算 |
| 池化與統計 | MAX_POOL_2D、AVERAGE_POOL_2D（任何補邊）、MEAN | |
| 逐元素 | ADD、SUB、MUL（含廣播）、PRELU、和常數比較的 MAXIMUM／MINIMUM | SQUARED_DIFFERENCE、兩個張量的 MAXIMUM／MINIMUM、FLOOR_DIV／FLOOR_MOD |
| 查表 | LOGISTIC、TANH、GELU、HARD_SWISH、RELU、RELU6、LEAKY_RELU、ELU、QUANTIZE | SOFTMAX、DEQUANTIZE、CAST、浮點 SQRT／EXP／LOG／RSQRT |
| 搬移 | CONCATENATION、TRANSPOSE、PAD、SLICE、STRIDED_SLICE、SPLIT、PACK／UNPACK、RESHAPE、DEPTH_TO_SPACE、SPACE_TO_DEPTH、BATCH／SPACE 互轉 | |
| 放大 | RESIZE_NEAREST_NEIGHBOR、RESIZE_BILINEAR（2、4、8 倍） | RESIZE_BILINEAR 的其他倍率 |
| 偵測 | 每個框的最高分 | TFLite_Detection_PostProcess（SSD、EfficientDet 的 NMS） |

TFLM 的其他運算子都能在 CPU 上執行。`bench.cc` 會依模型自動登錄需要的運算子（`npu_soc/model/gen_ops.py`），不必手動改。

### 3.1 中間資料放不進晶片時：自動分塊

加了 SDRAM 之後，中間資料（特徵圖）不必全部放進晶片：

1. `npu_arena.cc` 在載入模型時決定每個張量放晶片內還是 SDRAM，生命週期短的優先放晶片內，因為它們占位置最短、省下的搬移最多。
2. 運算子遇到放在 SDRAM 的張量，就一次搬幾列進晶片內的工作區，算完再寫回去。
3. 使用者不必改模型，也不必指定分塊方式。

硬體只有 DMA 多了「晶片 → SDRAM」的方向，約多 0.2 K ALM；NPU 本身沒有改。

| 檔案 | 內容 |
|---|---|
| `npu_soc/rtl/` | `npu_core.v`（NPU）、`npu_requant.v`（重新量化）、`npu_tcm.v`（共用記憶體） |
| `npu_soc/soc/npu_soc.py` | LiteX SoC；`--target sim` 或 `cv5cea9`，`--sdram` 加外部記憶體 |
| `npu_soc/sw/` | 驅動（`npu.c`）、張量配置（`npu_arena.cc`）、TFLM kernel（`npu_kernels.cc` 卷積與池化；`_tensor` 矩陣、廣播、放大；`_copy` 搬移類；`_misc` LSTM、查表、型別轉換；`_detect` 偵測後處理）、啟動碼；應用程式 `app.cc`（人臉）、`bench.cc`（任意 `.tflite`）、`llm_app.c` + `llm.c`（語言模型） |
| `npu_soc/model/` | BlazeFace 轉 INT8、前後處理；`llm.py`（語言模型轉檔、檢查、與板子對話） |
| `npu_soc/sim/` | 單元測試、全系統模擬 |

## 4. 驗證結果

| 項目 | 結果 |
|---|---|
| NPU 對參考運算，13 種操作共 12,000 個隨機案例 | 全部逐位元一致；每次都比對整塊記憶體，沒有多餘寫入 |
| 42 種運算子的 kernel ＋ 驅動 ＋ NPU RTL，對 TFLM 上游 kernel（`tb_kernels.cpp`） | 44,615 個隨機案例全部逐位元一致，其中 41,165 個由新 kernel 執行，其餘正確退回上游 kernel。張量隨機放在晶片內或外部記憶體。`make npu-test` 每次跑約 8,900 個 |
| 整顆 SoC 跑 4 張影像（1 張內建、3 張經 UART） | 輸出 CRC 與偵測框和 PC 版 TFLM 完全相同 |
| 19 個公開的預訓練模型（7.1、7.2） | 與 PC 版逐位元一致 |
| 14 個標準架構，隨機權重（7.3） | 與 PC 版逐位元一致 |
| 2 個語言模型（第 7 節） | token 與全部 logits 和 PC 版逐位元一致 |
| INT8 對浮點模型（BlazeFace） | 3 張臉數相同，IoU 0.90–0.98；1 張兩者都沒偵測到（全身照，臉太小） |
| 從乾淨目錄重建 | 相依、模型、測試、模擬全部通過，模型檔位元相同 |
| 傳圖工具 | 以虛擬序列埠接 PC 版程式測過，尚未接實體板 |

**PC 版是獨立的標準答案**：它只用未修改的 TFLM kernel，不含我們的程式。例外是上游沒有的功能：GELU、UINT8 的 CAST、INT32 的 FLOOR_DIV／FLOOR_MOD，這幾項 PC 版也用我們的程式。

人臉偵測的準確度只看過 4 張影像：儲存庫裡的 test1、test2，加上 2 張同類的公有領域照片（沒有放進儲存庫）。INT8 校正也只用了 test1、test2 的變化版。正式使用前，應以實際場景的影像重新校正並測試。

## 5. 資源

Yosys 0.71 合成，記憶體方塊與其讀取多工器另外計算（`make npu-estimate`）：

| 5CEFA9F23I7N | ALM | FF | M10K | DSP |
|---|---|---|---|---|
| NPU | 3.9–4.6 K | 5.9 K | 38 | 28 |
| 整顆 SoC | **6.5–7.7 K（6–7%）** | 8.3 K（2%） | **946（78%）** | 30（9%） |
| 整顆 SoC + SDRAM 控制器與雙向 DMA | **7.4–8.8 K（7–8%）** | 9.2 K（2%） | **947（78%）** | 30（9%） |
| 容量 | 113,560 | 454,240 | 1,220 | 342 |

| ZCU104（對照） | LUT | FF | BRAM36 | DSP |
|---|---|---|---|---|
| 整顆 SoC（無 SDRAM） | 9.1 K（4%） | 7.2 K | 239（77%） | 78 |

這些是目前版本的數字，所有新增的模型支援都已包含在內。**限制資源的是記憶體，不是邏輯。** 人臉偵測時 896 KB 的用途：

| 用途 | 大小 |
|---|---|
| TFLM 工作區（張量） | 472 KB（實際用 460 KB） |
| 模型 | 180 KB |
| 程式碼與常數 | 約 148 KB |
| 內建測試影像（可移除） | 48 KB |
| 其餘變數、暫存區、堆疊 | 約 48 KB |

所以同系列的 5CEA5（446 個 M10K）放不下這個配置，必須加外部 SDRAM。

## 6. 效能

全系統模擬，內建影像，以 50 MHz 換算：

| 階段 | 週期 | 時間 |
|---|---|---|
| 前處理 | 0.106 M | 2.1 ms |
| 推論 | 2.10 M | 42.1 ms（NPU 運作 1.78 M 週期，占 84%） |
| 後處理 | 0.191 M | 3.8 ms |
| **合計** | **2.40 M** | **48.0 ms，約 21 fps** |
| 純 CPU 對照（TFLM 參考 kernel） | 793.7 M | 15.9 s |

NPU 版比純 CPU 快約 330 倍，兩者輸出 CRC 相同。對照組用的是未最佳化的參考 kernel，改用最佳化過的 CPU kernel 差距會縮小。

- 50 MHz 是規劃值，**實際頻率要看 Quartus 時序報告**。時間與頻率成反比。
- 開機後初始化另需約 0.1 s，只做一次。
- 經 UART（1 Mbaud）傳一張影像約 0.5 s，會比推論慢得多。要即時運作需要接攝影機。

## 7. 其他模型與語言模型

### 7.1 小型公開模型（全部在晶片內）

全系統模擬，以 50 MHz 換算，只算推論時間（`make npu-zoo`）：

| 模型 | 用途 | 模型大小 | 工作記憶體 | 週期 | 時間 |
|---|---|---|---|---|---|
| ad_autoencoder | 異音偵測（全連接） | 270 KB | 2 KB | 0.09 M | 1.8 ms |
| kws_ds_cnn | 語音關鍵字 | 53 KB | 22 KB | 0.20 M | 4.1 ms |
| keyword_scrambled_8bit | 語音關鍵字（SVDF，CPU） | 29 KB | 8 KB | 0.33 M | 6.7 ms |
| ic_resnet8 | 影像分類 | 96 KB | 69 KB | 0.34 M | 6.7 ms |
| person_detect | 有無人物 | 294 KB | 80 KB | 0.47 M | 9.3 ms |
| vww_mobilenet | 有無人物 | 325 KB | 89 KB | 0.47 M | 9.4 ms |
| dtln_noise_suppression | 降噪（LSTM） | 364 KB | 13 KB | 0.50 M | 10.0 ms |
| micro_speech_lstm | 語音關鍵字（LSTM） | 122 KB | 21 KB | 4.61 M | 92.2 ms |

- ad、kws、ic、vww 四個來自 MLPerf Tiny，其餘來自 TFLM。
- 權重改放 SDRAM 時，person_detect 為 11.0 ms，ad_autoencoder 為 3.5 ms。
- LSTM 的矩陣乘法已改到 NPU 上，micro_speech_lstm 從 1.8 s 降到 92.2 ms。

### 7.2 常用的預訓練模型（權重與部分中間資料在 SDRAM）

公開權重，INT8，`make npu-public`。「SDRAM 中間資料」是放不進晶片、由驅動程式自動分塊處理的特徵圖：

| 模型 | 用途 | 輸入 | 參數 | SDRAM 中間資料 | 週期 | 時間 |
|---|---|---|---|---|---|---|
| MobileNetV3-Small | 影像分類 | 224×224 | 2.5 M | 0 | 5.06 M | **0.10 s** |
| MobileNetV2 | 影像分類 | 224×224 | 3.5 M | 1.2 MB | 13.2 M | **0.26 s** |
| EfficientNet-B0 | 影像分類 | 224×224 | 5.2 M | 3.6 MB | 35.1 M | **0.70 s** |
| DenseNet-121 | 影像分類 | 224×224 | 8.0 M | 2.7 MB | 86.7 M | **1.73 s** |
| ResNet-50 | 影像分類 | 224×224 | 25.5 M | 3.4 MB | 106.7 M | **2.13 s** |
| Inception-v3 | 影像分類 | 299×299 | 23.8 M | 2.1 MB | 115.8 M | **2.32 s** |
| ConvNeXt-Tiny | 影像分類 | 224×224 | 28.5 M | 3.0 MB | 255.4 M | **5.11 s** |
| SSD-MobileNetV2 | 物件偵測 | 300×300 | 6.0 M | 2.7 MB | 30.4 M | **0.61 s** |
| EfficientDet-Lite0 | 物件偵測 | 320×320 | 3.3 M | 7.2 MB | 61.7 M | **1.23 s** |
| MoveNet Lightning | 人體姿態 | 192×192 | 2.3 M | 0.9 MB | 41.6 M | **0.83 s** |
| U-Net（MobileNetV2 骨幹） | 影像分割 | 128×128 | 6.4 M | 1.0 MB | 35.1 M | **0.70 s** |

- **輸出內容看過的只有三個偵測模型**，用一張有兩個人的照片：SSD 和 EfficientDet 都找到兩個人，MoveNet 的鼻子和眼睛落在正確的臉上。其餘只證明「和 PC 版逐位元相同」。
- **INT8 準確度沒有評估。** MobileNetV3、EfficientNet-B0、DenseNet-121、Inception-v3、ConvNeXt 是我們用兩張照片的裁切圖轉成 INT8 的，校正資料太少。用同一批裁切圖比較，INT8 和浮點的第一名類別相同的比例，從 Inception-v3 的 52/60 到 MobileNetV3-Small 的 3/60 不等，換一批校正照片就會差很多。照片是人像，ImageNet 又沒有「人」這一類，浮點模型自己也沒把握（MobileNetV3-Small 第一名的信心，中位數只有 0.11），所以比例會偏低；但 MobileNetV3-Small 的 INT8 第一名只有 11/60 落在浮點的前五名，這個檔案只能用來測速度。正式使用前要用自己的資料重新校正，還是不行就要做量化感知訓練（QAT）。
- MoveNet 大半時間花在 CPU 上的浮點後處理，不在 NPU。

### 7.3 標準架構（隨機權重）

INT8，權重放 SDRAM，`make npu-arch`：

| 模型 | 類型 | 輸入 | 參數 | SDRAM 中間資料 | 週期 | 時間 |
|---|---|---|---|---|---|---|
| ResNet-18 | 影像分類 | 128×128 | 11.7 M | 0 | 19.4 M | **0.39 s** |
| ResNet-50 | 影像分類 | 96×96 | 25.5 M | 0.3 MB | 27.2 M | **0.54 s** |
| U-Net，反卷積 | 影像分割 | 96×96 | 0.48 M | 0 | 6.99 M | **0.14 s** |
| U-Net，nearest 放大 | 影像分割 | 96×96 | 0.53 M | 0 | 8.16 M | **0.16 s** |
| U-Net，bilinear 放大 | 影像分割 | 96×96 | 0.53 M | 0 | 9.51 M | **0.19 s** |
| DeepLab（膨脹卷積） | 影像分割 | 192×192 | 0.82 M | 0.9 MB | 28.9 M | **0.58 s** |
| YOLOv8n 的結構 | 物件偵測 | 320×320 | 3.2 M | 1.2 MB | 39.4 M | **0.79 s** |
| MobileFaceNet | 人臉辨識特徵 | 112×112 | 0.98 M | 0.8 MB | 14.5 M | **0.29 s** |
| ESPCN ×3 | 超解析度 | 96×96 → 288×288 | 0.03 M | 1.2 MB | 7.77 M | **0.16 s** |
| ViT（DeiT-Tiny，12 層） | transformer | 96×96 | 5.7 M | 0 | 18.9 M | **0.38 s** |
| Swin（縮小版） | transformer | 128×128 | 1.5 M | 0.2 MB | 38.4 M | **0.77 s** |
| 時序 transformer（2 層） | 時序 | 128 步 × 40 | 0.42 M | 0 | 11.8 M | **0.24 s** |
| TCN | 時序 | 256 步 × 16 | 0.15 M | 0 | 1.93 M | **38.6 ms** |
| GRU | 時序 | 32 步 × 40 | 0.02 M | 0 | 2.56 M | **51.1 ms** |

- **權重是隨機的。** 這些測試證明「能跑、算得對、多快」，不能說明準確度。實際模型要用自己的資料訓練、轉成 INT8 後再量準確度；transformer 對量化通常比 CNN 敏感。
- **transformer 的瓶頸在 CPU 上的 softmax 和 layer normalization。** 序列越長越明顯，因為 attention 的大小是序列長度的平方。
- YOLOv8n 不含 NMS 後處理。

### 7.4 語言模型

TFLM 不適合逐字生成（沒有 KV cache），所以另外寫了 `llm.c`：Llama 架構，INT8 權重（每列一個縮放係數），KV cache 也是 INT8。矩陣乘法和 attention 在 NPU 上，其餘在 CPU 上以定點運算。

| | stories260K | stories15M |
|---|---|---|
| 參數 | 26 萬 | 1,500 萬 |
| INT8 大小 | 0.29 MB | 15.7 MB |
| 權重位置 | 晶片內，**不需要外部記憶體** | SDRAM |
| 生成一個 token | 0.75 M 週期 | 6.1 M 週期 |
| 速度（50 MHz） | **66 tokens/s** | **8.1 tokens/s** |
| 和浮點模型選同一個 token 的比例 | 189/195 | 191/195 |
| 平均 loss（INT8／浮點） | 0.544／0.538 | 0.347／0.343 |

表中是短文字（20 個 token 以內）的速度。**文字越長越慢**，因為 attention 的 softmax 在 CPU 上：

- stories260K 連續生成 280 個 token，平均 36 tokens/s。
- stories15M 連續生成 90 個 token，平均 7.8 tokens/s。

兩次長文本的結果也都和 PC 版逐位元一致。讀入提示詞比生成快：stories15M 每個 token 約 3.3 M 週期（15 tokens/s）。

stories15M 的實際輸出（greedy）：

> Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She wanted to touch it, but it was too high up. …

**這兩個模型只會寫英文兒童故事**，不能問答，也不會中文。它們的用途是證明整條路徑可行。

### 7.5 能跑多大的語言模型

每生成一個 token 都要把全部權重讀一遍，所以：

> tokens/s 上限 ≈ 記憶體頻寬 ÷ 模型大小

| 外部記憶體 | 頻寬上限 | 15 MB 模型 | 40 MB 模型 | 135 MB 模型（SmolLM-135M 等級） |
|---|---|---|---|---|
| 無（晶片內） | 400 MB/s | 放不下 | 放不下 | 放不下 |
| 32-bit SDRAM，50 MHz，64 MB | 200 MB/s | 8 tokens/s（模擬） | 約 3 | 放不下 |
| DDR3，256 MB 以上 | 200 MB/s（受目前的 DMA 限制） | 約 8 | 約 3 | 約 1 |

除了標「模擬」的一格，其餘是以「可用到上限的 50–80%」推算，**沒有驗證**。DDR3 目前只增加容量，不會變快：DMA 每週期只寫 32 bit。加寬到 64 bit 最多快一倍，之後的上限是 NPU 自己的記憶體埠（400 MB/s）。

- **實際可行的範圍是 4,000 萬參數以內的小模型。** 適合固定領域的短句、指令解析或關鍵字生成，需要用自己的資料訓練。
- **一般聊天用的模型（5 億參數以上）不適合這顆晶片**，不論用哪種 NPU 都受限於記憶體頻寬。需要時應考慮帶 NPU 的 SoC 或更大的平台。
- 引擎限制：維度與 FFN 寬度 ≤ 4096、上下文 ≤ 1024、每個 head 的維度是 8 的倍數、只支援 greedy 取樣。轉檔工具讀 llama2.c 的 `.bin` 格式。

### 7.6 目前不支援的模型

| 情況 | 處理方式 |
|---|---|
| 浮點或 INT16 的 `.tflite` | 沒有加速，也沒有測過，應轉成 INT8 |
| 舊式 UINT8 量化（例如 2018 年的 SSD、DeepLab 官方檔） | TFLM 不支援，要從原始模型重新轉成 INT8 |
| 動態輸入尺寸 | 轉檔時固定尺寸 |
| PyTorch／ONNX 模型 | 先轉成 `.tflite`，轉換流程還沒有做 |
| TFLM 沒有的運算子 | 要自己寫 kernel；`run_zoo.sh` 會在編譯時報錯 |

### 7.7 常用 edge AI 模型的資料量與頻寬

`make npu-survey` 逐層計算 MobileNetV2、MoveNet、SSD、YOLOv8n、ResNet-50、MobileFaceNet 等模型的權重、中間資料、外部傳輸量與速度，結果寫到 `build/npu/survey.json`。有全系統模擬的模型直接採用模擬時間，其餘是推估。

**推估值偏樂觀，只能參考。** 和後來的全系統模擬相比：

| 模型 | 推估和模擬的時間差 |
|---|---|
| 以卷積為主：MobileNetV2、SSD、ResNet-50 | −8% 到 +7% |
| YOLOv8n 320、MobileFaceNet | 推估少算 37–39%（SOFTMAX、PRELU 等 CPU 或多步驟的運算子） |
| MoveNet | 推估少算 69%（浮點後處理沒有算進去） |

## 8. 使用方式

```bash
make npu-deps      # LiteX、VexRiscv、TFLite Micro（固定 commit）、venv、RISC-V 工具鏈、測試模型
make npu-model     # BlazeFace → INT8 .tflite 與測試影像
make npu-test      # NPU 與運算子的隨機測試
make npu-sim       # 人臉偵測：韌體 + 全系統模擬
make npu-zoo       # 8 個公開 TFLite 模型
make npu-arch      # 14 個標準架構：ResNet、U-Net、transformer 等（第一次會安裝 TensorFlow 來產生模型）
make npu-public    # 11 個常用的預訓練模型（約 13 分鐘；第一次同樣需要 TensorFlow）
make npu-llm       # 2 個語言模型，並與浮點模型比較
make npu-survey    # 常用 edge AI 模型的資料量、權重、速度與頻寬（先跑過 npu-sim、npu-zoo、npu-arch、npu-public）
make npu-estimate  # 資源預估
make npu-quartus   # 產生 Quartus 專案（人臉偵測）；有安裝 Quartus 時直接編譯
make npu-quartus-llm   # 同上，含 SDRAM 與語言模型韌體
make npu-program   # 以 USB-Blaster 載入 .sof（語言模型：BOARD_DIR=quartus_sdram）
make npu-run UART=/dev/ttyUSB0 IMAGE=photo.jpg
```

換成自己的 TFLite 模型（同名的 `.in` 是輸入資料，可用 `make_inputs.py` 產生）：

```bash
npu_soc/sim/run_zoo.sh my_model.tflite            # 模型在晶片內；ARENA_KB= 調整工作記憶體
SDRAM=1 npu_soc/sim/run_zoo.sh my_model.tflite    # 模型和放不進晶片的中間資料在 SDRAM
```

含 `TFLite_Detection_PostProcess` 的偵測模型常缺少輸出形狀，`run_zoo.sh` 會自動用 `fix_model.py` 補上。大模型超過 4 億週期時用 `MCYC=` 提高上限。

在板子上使用語言模型（第一次用 `--load` 經 UART 載入；15.7 MB 在 1 Mbaud 約 2.6 分鐘，斷電後要重新載入）：

```bash
build/npu_venv/bin/python npu_soc/model/llm.py send stories15M.bin tokenizer.bin /dev/ttyUSB0 \
  --load stories15M.llm --prompt "Tom had a red car"
```

人臉偵測的韌體和模型會寫進 `.sof`，上電後不需要另外載入。

## 9. 上板前要確認

1. **腳位。** 目前沿用 litex-boards 的 QMTECH 5CEFA5F23 板（同為 F23 封裝）：時脈 M9、重置 J17、UART TX F19／RX F18、LED V19／T20。**接錯腳位可能損壞板子，請先對照你的電路圖。**
2. **Quartus Prime Lite 能否選到 5CEFA9F23I7。** 需要 Windows 或 Linux x86-64。
3. **編譯報告。** M10K 應約 946；時脈 slack 應為正。若 M10K 明顯偏低，代表記憶體沒有正確推論成 RAM。
4. **SDRAM。** 目前設定是兩顆 W9825G6KH6（32-bit，共 64 MB），與 QMTECH 板相同。你的板子若是 DDR3，要改用 LiteDRAM 的 Cyclone V DDR3 PHY，腳位和時序都要重設。時脈相位 90° 是預設值，未在實體上調整過。
5. **記憶體初始化。** `npu_tcm.v` 以參數組出 `$readmemh` 檔名，Quartus 是否接受還沒試過。

## 10. 下一步

| 項目 | 說明 |
|---|---|
| Quartus 編譯 | 最優先，可確認資源與頻率。不需要板子，但需要 Windows 或 Linux 電腦 |
| 選定第一個應用並校正 | 用自己的資料轉 INT8、量準確度 |
| 人臉**辨識** | MobileFaceNet 的結構已能跑（7.3），還缺訓練好的權重和比對流程 |
| 加快大模型 | 224×224 以上的模型多在 0.3 秒以上；要更快就得加大 NPU（目前 64 個 MAC，只用了 8% ALM、9% DSP） |
| 攝影機輸入 | 有板子之後再做，目前影像靠 UART 傳 |
