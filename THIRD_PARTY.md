# 採用的開源專案

NPU、驅動程式、整合電路和應用程式是這個專案自己寫的。CPU、匯流排、NVDLA、模型執行環境、編譯器和大部分測試模型來自下列開源專案。

- 每個專案都固定在一個版本，由 `scripts/fetch_deps.sh`（`make deps`、`make npu-deps`）下載到 `third_party/`、`toolchain/`、`build/`，**不放在這個儲存庫裡**。
- 少數放在儲存庫裡的外來檔案列在第 7 節。
- 表中的「版本」是 commit 的前 8 碼，連結指向那個版本。

## 1. 三套設計各用了什麼

| 設計 | 自己寫的 | 採用的專案 |
|---|---|---|
| **獨立 NPU `npu_cop`**（主線，ZCU102 以上） | NPU 電路、驅動程式、運算子、測試（`npu_soc/rtl/cop`、`npu_soc/sw`、`npu_soc/sim`） | TFLite Micro、FlatBuffers |
| 　`npu_cop` 的 Linux 和 RTOS 韌體 | Linux 核心驅動程式、FreeRTOS 的硬體層、共用的應用程式、模擬用的裝置和時間模型（`npu_soc/os`） | Linux、FreeRTOS、QEMU、xPack GCC |
| **LiteX 版 SoC**（Cyclone V 5CEFA9F23I7N） | NPU 電路、驅動程式、韌體、SoC 組態（`npu_soc/`） | LiteX、LiteDRAM、LiteX-Boards、Migen、VexRiscv、TFLite Micro、FlatBuffers |
| **X-HEEP + NVDLA**（ZCU104） | 兩者之間的橋接電路、張量記憶體、韌體裸機層、人臉偵測程式、模型轉換（`hw/`、`sw/`、`tools/`） | X-HEEP（含 cv32e40p 等 IP）、NVDLA 硬體與軟體、MTCNN |

## 2. 硬體與 SoC

| 專案 | 版本 | 授權 | 用途 | 有沒有改 |
|---|---|---|---|---|
| [x-heep/x-heep](https://github.com/x-heep/x-heep)（原 esl-epfl/x-heep） | [`ba927f13`](https://github.com/x-heep/x-heep/tree/ba927f130f7a43f401141974a4b21bba51cf11cb) | Solderpad 0.51；原始檔標示 Apache-2.0 WITH SHL-2.1 | RISC-V MCU：CPU、匯流排、SRAM、周邊、除錯 | 一個修補：`patches/x-heep/`，只改讀取 Verilator 版本字串的地方。另有它自己的產生器依 `configs/xheep_nvdla.py` 重新產生的檔案 |
| [nvdla/hw](https://github.com/nvdla/hw) | [`1a65f1f5`](https://github.com/nvdla/hw/tree/1a65f1f5b48268accaa47c95f95c2601918be095) | NVIDIA Open NVDLA License 1.0 | NVDLA nv_small 的電路，以及 NVIDIA 官方測試 | 沒有 |
| [enjoy-digital/litex](https://github.com/enjoy-digital/litex) | [`0795032f`](https://github.com/enjoy-digital/litex/tree/0795032fce382837c6c8b27ab08e0ea2bf26ecea) | BSD-2-Clause | SoC 產生器：匯流排、UART、計時器、時脈 | 沒有 |
| [enjoy-digital/litedram](https://github.com/enjoy-digital/litedram) | [`04a7bba0`](https://github.com/enjoy-digital/litedram/tree/04a7bba07a22175eeeaec59ce6735cf8d4518d87) | BSD-2-Clause | SDRAM 控制器 | 沒有 |
| [litex-hub/litex-boards](https://github.com/litex-hub/litex-boards) | [`51a4f958`](https://github.com/litex-hub/litex-boards/tree/51a4f958a7c8e8504650624b6c0426128de584a8) | BSD-2-Clause | QMTECH 5CEFA5F23 板的腳位，**暫時沿用**，上板前要對照實際電路圖 | 沒有 |
| [m-labs/migen](https://github.com/m-labs/migen) | [`e19524c9`](https://github.com/m-labs/migen/tree/e19524c963a8342952840983047557707fbe0b6a) | BSD-2-Clause | LiteX 使用的硬體描述語言 | 沒有 |
| [litex-hub/pythondata-cpu-vexriscv](https://github.com/litex-hub/pythondata-cpu-vexriscv) | [`642ecfed`](https://github.com/litex-hub/pythondata-cpu-vexriscv/tree/642ecfed1c84460555d6d803d660cc60cfc1ecb6) | MIT | LiteX 版的 CPU：[SpinalHDL/VexRiscv](https://github.com/SpinalHDL/VexRiscv)（MIT）已產生好的 Verilog | 沒有 |

## 3. X-HEEP 內附、會編進 SoC 的 IP

這些隨 X-HEEP 一起下載（`third_party/x-heep/hw/vendor`），版本由 X-HEEP 的 `*.lock.hjson` 固定，沒有修改。

| 專案 | 版本 | 授權 | 用途 |
|---|---|---|---|
| [openhwfoundation/cv32e40p](https://github.com/openhwfoundation/cv32e40p)（原 openhwgroup/cv32e40p） | `a43277c0` | Solderpad 0.51 | **X-HEEP 版的 CPU**（RV32IMC） |
| [lowRISC/opentitan](https://github.com/lowRISC/opentitan) | `47a0f479` | Apache-2.0 | UART、I2C、計時器、中斷控制器、基本元件 |
| [x-heep/xheep_opentitan_spi_host](https://github.com/x-heep/xheep_opentitan_spi_host) | `91acf0f3` | Apache-2.0 | SPI 控制器 |
| [x-heep/xheep_dma](https://github.com/x-heep/xheep_dma)、[xheep_spi](https://github.com/x-heep/xheep_spi)、[xheep_i2s](https://github.com/x-heep/xheep_i2s) | `ef6b7124`、`35c6e5f8`、`61b2d749` | Apache-2.0 WITH SHL-2.1、Apache-2.0（依檔頭） | DMA、SPI 子系統、I2S |
| [x-heep/obi_spi_slave](https://github.com/x-heep/obi_spi_slave)、[cluster_interconnect](https://github.com/x-heep/cluster_interconnect) | `f08cf8c9`、`1bb8f567` | Solderpad 0.51 | SPI 從端、匯流排仲裁 |
| pulp-platform：[axi](https://github.com/pulp-platform/axi)、[common_cells](https://github.com/pulp-platform/common_cells)、[register_interface](https://github.com/pulp-platform/register_interface)、[riscv-dbg](https://github.com/pulp-platform/riscv-dbg) | `e55ae2a7`、`9ca8a765`、`8e8c209e`、`618ee6e0` | Solderpad 0.51 | 匯流排元件、共用元件、暫存器介面、JTAG 除錯 |
| pulp-platform：[tech_cells_generic](https://github.com/pulp-platform/tech_cells_generic)、[gpio](https://github.com/pulp-platform/gpio)、[serial_link](https://github.com/pulp-platform/serial_link)、[axi_slice](https://github.com/pulp-platform/axi_slice)、[obi](https://github.com/pulp-platform/obi) | `fca524a1`、`61b84281`、`c55df03a`、`a4f72bc2`、`0155fc34` | Solderpad 0.51 | 時脈元件、GPIO、晶片間連線、匯流排元件 |
| [openhwfoundation/cvfpu](https://github.com/openhwfoundation/cvfpu)（原 pulp-platform/fpnew） | `79e45313` | 附 Apache-2.0 和 Solderpad 0.51 兩份 | cv32e40p 的浮點單元；在檔案清單裡，本設計沒有啟用 |

## 4. 軟體

| 專案 | 版本 | 授權 | 用途 | 有沒有改 |
|---|---|---|---|---|
| [tensorflow/tflite-micro](https://github.com/tensorflow/tflite-micro) | [`0afb6241`](https://github.com/tensorflow/tflite-micro/tree/0afb6241d6e1e08e2f09efc4db2ba9eda538794c) | Apache-2.0 | 模型執行環境。NPU 不支援的運算由它在 CPU 上算，它的參考運算也是 NPU 測試的**標準答案**（GELU 等少數它沒有的功能除外） | 沒有 |
| [google/flatbuffers](https://github.com/google/flatbuffers) | [`v25.9.23`](https://github.com/google/flatbuffers/tree/v25.9.23) | Apache-2.0 | 讀取 `.tflite`，只用標頭檔 | 沒有 |
| [nvdla/sw](https://github.com/nvdla/sw) | [`79538ba1`](https://github.com/nvdla/sw/tree/79538ba1b52b040a4a4645f630e457fa01839e90) | BSD-3-Clause | `kmd/firmware` 編進 RISC-V 韌體；`nvdla_compiler`（官方預先編譯的執行檔）轉換模型 | 沒有；取代 Linux 驅動程式的裸機層另外寫在 `sw/nvdla_bm` |
| [xpack-dev-tools/riscv-none-elf-gcc-xpack](https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack) | [`v15.2.0-1`](https://github.com/xpack-dev-tools/riscv-none-elf-gcc-xpack/releases/tag/v15.2.0-1) | 打包程式 MIT；GCC、newlib 依各自的授權 | RISC-V 編譯器；韌體會連結它附的 newlib-nano 和 libgcc | 沒有 |
| [torvalds/linux](https://github.com/torvalds/linux)，取自 [kernel.org](https://www.kernel.org/) | [6.18.71](https://cdn.kernel.org/pub/linux/kernel/v6.x/linux-6.18.71.tar.xz) | GPL-2.0-only WITH Linux-syscall-note | `npu_cop` 的 Linux 韌體，精簡組態在 `npu_soc/os/linux/kernel.config` | 沒有；驅動程式 `npu_cop_drv.c` 是另外編譯的模組 |
| [FreeRTOS/FreeRTOS-Kernel](https://github.com/FreeRTOS/FreeRTOS-Kernel) | [`89592801`](https://github.com/FreeRTOS/FreeRTOS-Kernel/tree/89592801dd8b73329a7583719b7e3567b50910e5)（V11.3.3） | MIT | `npu_cop` 的 RTOS 韌體，使用官方的 `ARM_CR5` 和 `ARM_AARCH64` 移植 | 沒有 |
| xpack-dev-tools：[aarch64-none-elf-gcc-xpack](https://github.com/xpack-dev-tools/aarch64-none-elf-gcc-xpack)、[arm-none-eabi-gcc-xpack](https://github.com/xpack-dev-tools/arm-none-eabi-gcc-xpack) | v14.2.1-1.1 | 打包程式 MIT；GCC、newlib 依各自的授權 | 編譯 Cortex-A53 和 Cortex-R5 的 FreeRTOS 韌體；韌體會連結它們附的 newlib 和 libgcc | 沒有 |
| litex-hub：[pythondata-software-picolibc](https://github.com/litex-hub/pythondata-software-picolibc)、[pythondata-software-compiler_rt](https://github.com/litex-hub/pythondata-software-compiler_rt) | `6a13ccce`、`6eb76609` | 依各自內附的授權 | 只是 LiteX 的產生器執行時需要，**沒有**連結進韌體 | 沒有 |

## 5. 模型與資料

除了 MTCNN 和兩張測試照片，都不在儲存庫裡。

| 來源 | 授權 | 用了什麼 |
|---|---|---|
| [kpzhang93/MTCNN_face_detection_alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment) [`4617f55b`](https://github.com/kpzhang93/MTCNN_face_detection_alignment/tree/4617f55b08846aea1b2328e9c12e48df91b3d725) | MIT | 人臉偵測網路 det1–det3（`models/mtcnn/src`） |
| [美國國會圖書館 FSA/OWI 彩色照片](https://www.loc.gov/collections/fsa-owi-color-photographs/)，經 Wikimedia Commons 取得 | 公有領域（美國聯邦政府作品） | 兩張測試照片，出處見第 7 節 |
| [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | Apache-2.0 | 人臉偵測 BlazeFace（short range），由 `npu_soc/model/make_model.py` 轉成 INT8；手部追蹤 Hands Lite，另外轉成 INT8 |
| [mlcommons/tiny](https://github.com/mlcommons/tiny) | Apache-2.0 | MLPerf Tiny 的 4 個模型：關鍵字、有無人物、影像分類、異音偵測 |
| [tensorflow/tflite-micro](https://github.com/tensorflow/tflite-micro) 附的範例 | Apache-2.0 | person_detect、keyword_scrambled、micro_speech_lstm、dtln（原作 [breizhn/DTLN](https://github.com/breizhn/DTLN)，MIT） |
| [google-coral/test_data](https://github.com/google-coral/test_data) | Apache-2.0 | 6 個預訓練模型：MobileNetV2、ResNet-50、SSD、EfficientDet-Lite0、MoveNet、U-Net（MobileNetV2 骨幹） |
| [keras-team/keras](https://github.com/keras-team/keras) applications | Apache-2.0 | 5 個 ImageNet 權重：MobileNetV3-Small、EfficientNet-B0、DenseNet-121、Inception-v3、ConvNeXt-Tiny |
| [karpathy/llama2.c](https://github.com/karpathy/llama2.c)、[tinyllamas](https://huggingface.co/karpathy/tinyllamas) | MIT | 兩個小型語言模型和分詞表；推論程式 `npu_soc/sw/llm.c` 是自己寫的 |
| [zhewei11/QT_ai_assistant](https://github.com/zhewei11/QT_ai_assistant) 的 `ecg/src/ybc` | 該專案沒有註明上游和授權 | ECG 的 5 個 ybc 模型。只在本機讀取，**公開或散布前要先確認授權** |
| [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)（PhysioNet） | ODC-By 1.0 | ECG 的校正和測試資料 |

`npu_soc/model/make_arch.py` 的其他架構（ResNet、U-Net、ViT、Swin、YOLOv8n、MobileFaceNet、DeepLab、TCN 等）是用 Keras 照公開的網路結構重新搭的，權重是隨機的，沒有使用原作者的程式或權重。

## 6. 開發與驗證工具

只在開發時使用，不會進到硬體或韌體裡。

| 專案 | 版本 | 授權 | 用途 |
|---|---|---|---|
| [verilator/verilator](https://github.com/verilator/verilator) | 5.038 | LGPL-3.0 或 Artistic-2.0 | 所有 RTL 模擬和檢查 |
| [YosysHQ/yosys](https://github.com/YosysHQ/yosys) | 0.71 | ISC | FPGA 資源預估、合成後網表的測試 |
| [zachjs/sv2v](https://github.com/zachjs/sv2v) | 0.0.13 | BSD-3-Clause | SystemVerilog 轉 Verilog |
| [steveicarus/iverilog](https://github.com/steveicarus/iverilog)、[Z3Prover/z3](https://github.com/Z3Prover/z3) | 12.0、4.16.0 | GPL-2.0、MIT | `make npu-cop-check` 的檢查 |
| [google-ai-edge/LiteRT](https://github.com/google-ai-edge/LiteRT) | 2.5.0，量化工具 0.13.0 | Apache-2.0 | 模型轉 INT8、在 PC 上執行 |
| [tensorflow/tensorflow](https://github.com/tensorflow/tensorflow) | 2.22.1 | Apache-2.0 | 產生測試用的模型 |
| [pytorch/pytorch](https://github.com/pytorch/pytorch)、[MIT-LCP/wfdb-python](https://github.com/MIT-LCP/wfdb-python) | 使用者環境的版本 | BSD-3-Clause、MIT | 依序用於讀 ECG 權重、讀 ECG 資料 |
| [qemu/qemu](https://gitlab.com/qemu-project/qemu)，取自 [download.qemu.org](https://download.qemu.org/) | 11.1.4 | GPL-2.0，部分檔案用其他相容授權 | 模擬 ZCU102 的處理器，執行 Linux 和 FreeRTOS。**有修改**：`npu_soc/os/qemu/qemu.patch`，另外加入 NPU 裝置和每顆處理器各自的時間 |
| [x-heep/fusesoc](https://github.com/x-heep/fusesoc)、[x-heep/edalize](https://github.com/x-heep/edalize) | X-HEEP 指定 | BSD-2-Clause | X-HEEP 的建置工具 |

另外用到 Docker 的 `ubuntu:20.04` 映像（NVDLA 的工具只能在 x86-64 Linux 上執行）和 `debian:trixie-slim` 映像（編譯 Linux 韌體），以及 `requirements.txt`、`npu_soc/requirements.txt` 列的 Python 套件。

## 7. 儲存庫裡來自別人的檔案

| 檔案 | 來源 | 授權 | 改了什麼 |
|---|---|---|---|
| `hw/fpga/zcu104/xilinx_xheep_nvdla_wrapper.sv` | X-HEEP 的 `hw/fpga/xilinx_core_v_mini_mcu_wrapper.sv`（EPFL） | Apache-2.0 WITH SHL-2.1 | 約一半的行來自原檔。只留 ZCU104，加上 NVDLA 的時脈和連線 |
| `hw/tb/xheep_nvdla/tb_xheep_nvdla.sv` | 同上 | 同上 | 只有 X-HEEP 的接線部分來自原檔 |
| `configs/xheep_nvdla.py` | X-HEEP 的 `configs/general.py`（EPFL） | Apache-2.0 | CPU、記憶體大小和 NVDLA 的位址區 |
| `npu_soc/soc/npu_soc.py` | LiteX-Boards 的 `targets/qmtech_5cefa5.py`（Hans Baier） | BSD-2-Clause | 只有時脈和 SDRAM 接法參考原檔，約 9 行 |
| `tools/model/caffe_pb/` | nvdla/sw 的 `ditcaffe.proto`，源自 [BVLC/caffe](https://github.com/BVLC/caffe) | BSD-3-Clause、BSD-2-Clause | 沒有改；`ditcaffe_pb2.py` 由它產生 |
| `npu_soc/os/qemu/qemu.patch` | QEMU 11.1.4 | 依各個檔案：GPL-2.0-or-later、LGPL-2.1-or-later、MIT | 修補檔，前後文的幾行來自原檔 |
| `models/mtcnn/src/det*.prototxt`、`det*.caffemodel` | kpzhang93/MTCNN_face_detection_alignment（Kaipeng Zhang） | MIT | 沒有改 |
| `models/mtcnn/src/test1.jpg` | [Women workers employed as wipers in the roundhouse having lunch in their rest room](https://commons.wikimedia.org/wiki/File:Roundhouse_wipers.jpg)，Jack Delano 攝，1943 年 4 月；國會圖書館 LC-DIG-fsac-1a34808 | 公有領域 | 裁切右半邊，640×480 |
| `models/mtcnn/src/test2.jpg` | [Annette del Sur publicizing salvage campaign in yard of Douglas Aircraft Company](https://commons.wikimedia.org/wiki/File:Annette_del_Sur_publicizing_salvage_campaign_1a35347v.jpg)，Alfred T. Palmer 攝，1942 年 10 月；國會圖書館 LC-DIG-fsac-1a35347 | 公有領域 | 裁切並縮成 640×480 |

**自己寫、但不是 Apache-2.0 的檔案：** `npu_soc/os/qemu/` 的 `npu_cop_dev.c`、`icount-model.c`、`timing.c` 會編進或載入 QEMU，用 GPL-2.0-or-later。`npu_soc/os/linux/` 的核心驅動程式、介面標頭檔和裝置樹是 GPL-2.0-only 或 Apache-2.0 任選（標頭檔另有 Linux-syscall-note），核心組態檔是 GPL-2.0-only。各檔案第一行都有標示。

**編好的 QEMU 請只在本機測試用，不要散布：** 它會載入 Apache-2.0 的 NPU 模型，而 QEMU 整體是 GPL-2.0，兩者的授權不相容。

授權全文在 `LICENSE`、`licenses/`、`tools/model/caffe_pb/LICENSE` 和 `models/mtcnn/src/LICENSE.MTCNN`。

兩張照片是美國聯邦政府的攝影師在公務中拍攝的，在美國屬於公有領域，國會圖書館也註明沒有已知的使用限制。照片裡是真實人物，請只當測試資料用，不要用來代言或宣傳產品。

**其餘檔案都是自己寫的。** 2026-12-25 把本儲存庫的 155 個程式檔和上述專案的 12,088 個原始檔逐行比對過：除了上表的檔案，只有介面名稱、`#include` 和一般語句相同；NPU 的電路（`npu_soc/rtl/`）沒有來自上游的程式碼。2026-12-27 用同樣方法把 `npu_soc/os/` 的 30 個檔案和 QEMU、FreeRTOS、Linux 的相關目錄、TFLite Micro 共 7,483 個原始檔比對過，除了 `qemu.patch`，只有設定項名稱、裝置樹屬性和常見的宣告相同。

## 8. 評估過、沒有採用的專案

| 專案 | 沒有採用的原因 |
|---|---|
| [ztachip/ztachip](https://github.com/ztachip/ztachip) | 只支援 8 種 TFLite 運算，U-Net 和一般 transformer 要自己補 |
| [google-coral/coralnpu](https://github.com/google-coral/coralnpu) | 功能足夠，但約需 5CEA9 三倍以上的邏輯 |
| [ucb-bar/gemmini](https://github.com/ucb-bar/gemmini)、[tensil-ai/tensil](https://github.com/tensil-ai/tensil)、[FeSens/openTPU](https://github.com/FeSens/openTPU)、[google/CFU-Playground](https://github.com/google/CFU-Playground) | 見 [docs/open_source_npu_evaluation.md](docs/open_source_npu_evaluation.md) |
| [sld-columbia/esp](https://github.com/sld-columbia/esp)、[Efinix-Inc/tinyml](https://github.com/Efinix-Inc/tinyml) | 平台或板子不合，見 [docs/litex_npu_evaluation.md](docs/litex_npu_evaluation.md) |
| Eyeriss v2 的三個社群實作（[BoooC](https://github.com/BoooC/CNN-Accelerator-Based-on-Eyeriss-v2)、[SingularityKChen](https://github.com/SingularityKChen/dl_accelerator)、[arasi15](https://github.com/arasi15/CNN-Accelerator-Implementation-based-on-Eyerissv2)） | 都不完整；只參考論文的概念，沒有使用程式碼，見 [docs/npu_utilization.md](docs/npu_utilization.md) |

## 9. 本專案自己的授權

自己寫的檔案採用 [Apache License 2.0](LICENSE)；第 7 節的檔案保留原本的授權。`npu_soc/os/` 有少數檔案是 GPL，見第 7 節。第三方專案不在儲存庫裡，下載後各自適用它們的授權，散布編譯結果（bitstream、韌體）時也要一併遵守。

更換任何一個專案的版本時，要改 `scripts/fetch_deps.sh`、重跑測試，並更新這份文件。
