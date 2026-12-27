# edge_npu_fpga：FPGA 上的 Edge AI 加速器

在 FPGA 上執行多種 INT8 神經網路的 CPU + NPU 設計。模型用標準的 `.tflite`：影像（ResNet、U-Net、YOLOv8n、MobileNet）、transformer、時間序列（TCN、LSTM、ECG）；LiteX 版也能跑小型語言模型。

這裡有三套設計：

| 設計 | 內容 | 目標 FPGA | 程式 | 文件 |
|---|---|---|---|---|
| **獨立 NPU `npu_cop`（主線）** | 自製 INT8 NPU，像 NVDLA 一樣獨立：有自己的暫存器、緩衝區、DMA 和中斷，經 AXI 接到主 CPU。大小由參數決定 | ZCU102 以上 | `npu_soc/rtl/cop`、`npu_soc/sw` | [npu_coprocessor.md](docs/npu_coprocessor.md) |
| **LiteX 版 SoC** | RISC-V CPU（VexRiscv）和自製 NPU 共用晶片內記憶體，一顆 FPGA 就是完整系統 | Cyclone V 5CEFA9F23I7N | `npu_soc/` | [litex_npu_evaluation.md](docs/litex_npu_evaluation.md) |
| **X-HEEP + NVDLA** | RISC-V MCU 加上 NVIDIA 的開源加速器，執行 MTCNN 人臉偵測 | ZCU104 | `hw/`、`sw/`、`tools/`、`configs/` | [本頁後半](#x-heep--nvdla-版)、[spec_evaluation.md](docs/spec_evaluation.md) |

> **狀態（2026-12-27）：三套都只在模擬中驗證過。** Vivado／Quartus 合成、實際時脈和上板都還沒做。
> `npu_cop` 的 Linux 和 FreeRTOS 韌體已寫好，在模擬的 ZCU102 上跑過（[比較](docs/npu_firmware.md)）。
> 資源是 Yosys 預估；`npu_cop` 的時間以假設的 100 MHz 換算。

## 目前結果（`npu_cop`）

| | 8×8（64 個 MAC） | 4 個 16×16（1,024 個 MAC） |
|---|---|---|
| MobileNetV2 224×224 | 63 ms | 8.5 ms |
| YOLOv8n 320×320 | 212 ms | 26 ms |
| ResNet-50 224×224 | 691 ms | 67 ms |
| U-Net 96×96 | 56 ms | 6.0 ms |
| ViT-Tiny 96×96 | 58 ms | 17 ms |
| 占 ZCU102 的 LUT／BRAM／DSP | 7%／17%／4% | 53%／49%／51% |

- 時間含 DRAM 搬運，**不含 CPU 上的工作**（例如 softmax）；加上 CPU 和作業系統的時間見 [npu_firmware.md](docs/npu_firmware.md)。
- 39 個模型和 15 個應用模型檔在兩種大小的模擬中，輸出都和 PC 版的 TFLite Micro 逐位元相同；另有約 5.4 萬個隨機測試。
- 手部追蹤 60 FPS、1 kHz 控制、ECG 的結果和建議配置：[npu_applications.md](docs/npu_applications.md)。

## 採用的 GitHub 專案

NPU、驅動程式和整合電路是自己寫的，其餘建立在這些專案上。**完整清單在 [THIRD_PARTY.md](THIRD_PARTY.md)**：每個專案的固定版本、授權、有沒有修改，以及哪些檔案改寫自別人。

| 專案 | 用在哪一套 | 角色 |
|---|---|---|
| [tensorflow/tflite-micro](https://github.com/tensorflow/tflite-micro) | `npu_cop`、LiteX 版 | 模型執行環境，也是測試的標準答案 |
| [enjoy-digital/litex](https://github.com/enjoy-digital/litex)、[litedram](https://github.com/enjoy-digital/litedram)、[litex-hub/litex-boards](https://github.com/litex-hub/litex-boards)、[m-labs/migen](https://github.com/m-labs/migen) | LiteX 版 | SoC 產生器、SDRAM 控制器、腳位 |
| [SpinalHDL/VexRiscv](https://github.com/SpinalHDL/VexRiscv) | LiteX 版 | RISC-V CPU |
| [x-heep/x-heep](https://github.com/x-heep/x-heep)（原 esl-epfl/x-heep） | X-HEEP + NVDLA | RISC-V MCU（CPU 是 cv32e40p） |
| [nvdla/hw](https://github.com/nvdla/hw)、[nvdla/sw](https://github.com/nvdla/sw) | X-HEEP + NVDLA | nv_small 加速器、韌體和模型編譯器 |
| [kpzhang93/MTCNN_face_detection_alignment](https://github.com/kpzhang93/MTCNN_face_detection_alignment) | X-HEEP + NVDLA | 人臉偵測模型 |
| [torvalds/linux](https://github.com/torvalds/linux)（6.18 長期版）、[FreeRTOS/FreeRTOS-Kernel](https://github.com/FreeRTOS/FreeRTOS-Kernel) | `npu_cop` | 控制 NPU 的兩種作業系統 |
| [qemu/qemu](https://github.com/qemu/qemu) | `npu_cop` | 模擬 ZCU102 的處理器，接上 NPU 的 RTL；有修改 |
| [verilator/verilator](https://github.com/verilator/verilator)、[YosysHQ/yosys](https://github.com/YosysHQ/yosys) | 全部 | 模擬、資源預估 |

第三方原始碼不放在這個儲存庫裡，由腳本下載固定的版本。

## 開始使用

`make help` 列出所有指令。NPU 的部分：

```bash
make npu-deps          # 下載固定版本的第三方專案、模型、編譯器，建立 Python 環境
make npu-cop-check     # 語法和 DMA 的形式證明，不用模擬（約 20 秒）
make npu-cop-test      # 暫存器、DMA、錯誤處理、隨機運算，逐位元比對（約 2 分鐘）
make npu-cop-test N=16 CORES=4 KB=256 XB=16      # 換成 4 個 16×16
make npu-zoo npu-arch npu-public                 # LiteX 版整顆 SoC 跑 36 個模型，也產生下一步要用的模型
make npu-cop-models    # 39 個模型在 npu_cop 上執行（約 4 分鐘）
make npu-stream        # 時間序列模型逐段即時推論（約 1 分鐘）
make os-deps os-build  # Linux 和 FreeRTOS 韌體，以及模擬 ZCU102 的 QEMU（需要 Docker，下載約 0.7 GB）
make os-test           # 四種系統跑模型和 1 kHz 迴圈（約 1 分鐘）
```

X-HEEP + NVDLA 版從 `make deps` 開始，見[後半](#快速開始)。

需要 macOS（arm64）或 Linux x86-64、Verilator 5、Python 3.12。資源預估和 `npu-cop-check` 另外需要 Yosys、sv2v、Icarus Verilog、Z3。FPGA 編譯需要裝有 Vivado 或 Quartus 的 Windows／Linux 電腦。

## 目錄

```
npu_soc/rtl/cop/        獨立 NPU（npu_cop）的電路，最上層是 npu_cop.v
npu_soc/rtl/            LiteX 版的 NPU 電路
npu_soc/sw/             驅動程式、NPU 運算子、韌體、逐段推論、語言模型
npu_soc/os/             Linux 驅動程式、FreeRTOS 韌體、模擬的 ZCU102、兩者的比較
npu_soc/sim/            隨機測試、模型測試、整顆 SoC 和兩顆 NPU 的模擬
npu_soc/model/          模型的產生、轉換和分析
npu_soc/apps/           關節映射、ECG 的資料處理和訓練
npu_soc/soc/            LiteX SoC、Yosys 資源預估
hw/ sw/ tools/ configs/ X-HEEP + NVDLA 版，細目見後半
models/                 MTCNN 模型和兩張測試照片
scripts/ docker/        下載相依套件、建置與上板腳本、NVDLA 工具的容器
patches/                對第三方專案的修補
LICENSE                 本專案的授權：Apache License 2.0
licenses/               改寫自第三方的檔案所適用的其他授權全文
docs/                   文件
```

`build/`、`third_party/`、`toolchain/` 和 `.venv/` 由指令產生，不在儲存庫裡。

## 文件

| 文件 | 內容 |
|---|---|
| [npu_coprocessor.md](docs/npu_coprocessor.md) | 獨立 NPU 的架構、參數、暫存器、驅動程式、驗證，以及接到 ZCU102 的規劃 |
| [npu_firmware.md](docs/npu_firmware.md) | Linux 和 RTOS 韌體的比較：跑模型的時間、1 kHz 即時性、兩者同時執行 |
| [npu_applications.md](docs/npu_applications.md) | 手部追蹤、關節映射、1 kHz 時序網路、ECG |
| [npu_realtime.md](docs/npu_realtime.md) | TCN 等時間序列模型的即時處理 |
| [npu_utilization.md](docs/npu_utilization.md) | MAC 使用率，以及和 Eyeriss v2 的比較 |
| [litex_npu_evaluation.md](docs/litex_npu_evaluation.md) | LiteX 版 SoC：方案比較、支援的模型、資源、上板注意事項 |
| [open_source_npu_evaluation.md](docs/open_source_npu_evaluation.md) | 為什麼沒有直接採用現成的開源 NPU |
| [spec_evaluation.md](docs/spec_evaluation.md) | X-HEEP + NVDLA 的規格評估 |
| [cyclone_v_evaluation.md](docs/cyclone_v_evaluation.md) | X-HEEP + NVDLA 改用 Cyclone V 的評估 |

# X-HEEP + NVDLA 版

以開源專案組成的 RISC-V + 深度學習加速器 SoC，應用是 **MTCNN 人臉偵測**：

| 元件 | 來源 | 角色 |
|---|---|---|
| X-HEEP（cv32e40p，RV32IMC） | [x-heep/x-heep](https://github.com/x-heep/x-heep) `ba927f13` | 主控 MCU：跑 NVDLA 韌體、MTCNN 前後處理、UART/JTAG |
| NVDLA nv_small（INT8，64 MAC） | [nvdla/hw](https://github.com/nvdla/hw) master `1a65f1f5` | 卷積／池化／激活加速 |
| NVDLA 韌體 + 編譯器 | [nvdla/sw](https://github.com/nvdla/sw) master `79538ba1` | `kmd/firmware`（裸機移植）、`nvdla_compiler`（Caffe → loadable） |
| MTCNN P/R/O-Net | Kaipeng Zhang（MIT） | 人臉偵測模型（`models/mtcnn/src`） |
| xPack RISC-V GCC 15.2.0-1 | xpack-dev-tools | 交叉編譯（`riscv-none-elf-`） |

目標板：**AMD ZCU104**（XCZU7EV-2，只用 PL，不用 PS）。X-HEEP 原生支援這塊板，腳位與 X-HEEP 的 ZCU104 流程相同。

> 模型、編譯、RTL 協同模擬和整顆 SoC 的模擬都已通過；**Vivado 合成／實作與上板尚未執行**。上板前請先看 [docs/spec_evaluation.md](docs/spec_evaluation.md) 的「待確認」各項。

## 系統架構

```
                 ZCU104 PL                                       clk_sys 15 MHz │ clk_dla 100 MHz
 ┌────────────────────────────────────────────────────────────────────────────┐
 │ x_heep_system (cv32e40p, 8×32 KiB SRAM, UART, SPI, DMA, FIC ...)           │
 │   ext_peripheral_slave (reg) 0x200C0000 ──► nvdla_reg2csb ──► NVDLA CSB     │
 │   ext_core_instr/data, debug, DMA (OBI) ──► xbar ──► dla_obi_cdc_port ──┐   │
 │   intr_ext_peripheral (FIC #15)  ◄──────────── NVDLA dla_intr          │   │
 └─────────────────────────────────────────────────────────────────────── │ ──┘
                                                                          ▼ (toggle CDC)
                     NV_nvdla (nv_small) ── DBB (AXI) ──► nvdla_dbb_slave ──► dla_mem
                                                                     2 MiB @ 0xC0000000
                                                                     64 × URAM288, 讀延遲 3
```

- **CSB（暫存器）**：CPU 以 32-bit MMIO 寫 `0x200C0000 + 4×reg`，`nvdla_reg2csb` 轉成 NVDLA CSB（`addr[17:2]`）。
- **張量記憶體**：NVDLA 專用的 2 MiB 記憶體（權重、描述子、特徵圖、輸入影像），NVDLA 由 DBB 讀寫；CPU/DMA/除錯器經 `0xC0000000` 直接存取（跨時脈 req/ack）。
- **中斷**：NVDLA `dla_intr` → X-HEEP fast interrupt controller 第 15 線（mcause 31）。

### 記憶體映射

| 位址 | 大小 | 內容 |
|---|---|---|
| `0x0000_0000` | 128 KiB | X-HEEP SRAM：code（ram0–3） |
| `0x0002_0000` | 128 KiB | X-HEEP SRAM：data/bss/stack（ram4–7） |
| `0x2006_0000` | | Fast interrupt controller（PENDING/CLEAR/ENABLE） |
| `0x200C_0000` | 256 KiB | NVDLA CSB 暫存器 |
| `0xC000_0000` | 1,256,704 B | `dla_image.bin`：8 個網路的 loadable（權重、描述子、暫存器流） |
| `0xC013_2D00` | 230,400 B | 輸入影像 320×240 RGB888 |
| `0xC016_B100` | 453,632 B | 中間特徵圖 scratch |
| `0xC01F_FFFF` | | 張量記憶體結束（2 MiB） |

## 檔案

```
configs/xheep_nvdla.py        X-HEEP mcu-gen 設定（cv32e40p、8 banks、ext peripheral 0xC0000）
hw/rtl/                       整合 RTL：nvdla_subsystem、DBB slave、CSB 橋、CDC、張量記憶體、xheep glue
hw/fpga/zcu104/               ZCU104 top、XDC、Vivado 專案產生器與建置/燒錄 Tcl、Verilator lint
hw/nvdla/gen_filelists.py     nv_small 檔案清單（Verilator / Vivado / Yosys 共用）
hw/tb/nvdla_ss/               L2：nvdla_subsystem + 主機端韌體協同模擬
hw/tb/xheep_nvdla/            L3：整顆 SoC（X-HEEP + NVDLA）跑 RISC-V ELF
sw/nvdla_bm/                  NVDLA 韌體裸機層（取代 Linux KMD）＋ X-HEEP HAL
sw/apps/face_detect/          MTCNN 應用（影像金字塔、NMS、bbox 回歸、R/O-Net 裁切）
tools/model/                  Caffe 解析、MTCNN 參考實作、NVDLA 友善改寫 + INT8 校正
tools/nvdla/                  nvdla_compiler 批次編譯、loadable 解析、張量記憶體映像打包
tools/sim/                    模擬資料準備與比對（cosim_check.py）
tools/fpga/                   Yosys 資源預估（NVDLA；X-HEEP 經 sv2v）
scripts/                      相依套件取得、X-HEEP app 建置、上板執行
```

## 環境需求

| 用途 | 需求 |
|---|---|
| 模型／模擬／軟體 | macOS（arm64）或 Linux x86-64；Python 3.10+；Verilator ≥ 5.0；Docker（`nvdla_compiler` 與 nv_small RTL 產生是 x86-64 Linux 程式，macOS 上以 `linux/amd64` 容器執行） |
| FPGA | Linux + Vivado（X-HEEP 上游以 2024.2 測試）；ZCU104 board files（X-HEEP 已附） |
| 上板 | X-HEEP ESL programmer（FT4232H，接 PMOD 上的 JTAG + UART）、OpenOCD（含 ftdi）、picocom |
| 資源預估（選用） | Yosys ≥ 0.40、sv2v（`brew install yosys sv2v`），不需 Vivado／Quartus |

## 快速開始

```bash
make deps              # 第三方 repo（固定 commit）、修補、venv、RISC-V 工具鏈、Docker 映像、nv_small RTL
make models            # MTCNN → NVDLA 友善網路 + INT8 校正表（build/models/mtcnn）
make loadables         # nvdla_compiler --configtarget nv_small --cprecision int8（容器內）
make dla-image         # 打包成張量記憶體映像 + dla_nets.{c,h}
make nvdla-filelists   # nv_small 檔案清單
make xheep-gen         # X-HEEP mcu-gen（configs/xheep_nvdla.py）
make app               # 上板用 ELF（build/xheep_app/face_detect_nvdla.elf，15 MHz、UART 9600）
```

### 驗證（不需 FPGA）

```bash
make cases             # 測試影像 → 320×240 幀、各網路參考張量、fp32 參考人臉
make nvdla-official    # NVIDIA 官方 nv_small 測試（81 個，逐一比對 CRC，1–2 分鐘）
make sim-l2            # L2：8 個網路在 NVDLA RTL 上執行，與 INT8 模型比對
make sim-l2-stall      # L2 + DBB 隨機背壓：輸出必須逐位元相同
make sim-l2-app        # L2：完整 MTCNN（test1/test2）與 fp32 參考比對（IoU ≥ 0.7）
make sim-l3            # L3：X-HEEP 跑 RISC-V ELF 驅動 NVDLA（pnet_s5），結果需與 L2 逐位元相同
make sim-l3-app        # L3：整張影像的 MTCNN（模擬約 46 分鐘）
make fpga-lint         # 以 Vivado 相同檔案集合 elaborate ZCU104 top（Xilinx primitive 用 stub）
make fpga-estimate     # Yosys 合成 NVDLA nv_small 到 UltraScale+，預估 LUT/FF/DSP/BRAM（約 5 分鐘）
make fpga-estimate-cv  # 同上，目標 Cyclone V（ALM/M10K/DSP），見 docs/cyclone_v_evaluation.md
make fpga-estimate-xheep  # X-HEEP 端經 sv2v 轉 Verilog 後用 Yosys 合成（EST_FAMILY=cyclonev|xcup，約 6 分鐘）
```

### FPGA（需要 Vivado）

```bash
source <Vivado>/settings64.sh
make xheep-fpga-setup  # X-HEEP FuseSoC zcu104 target（只 setup，取得 X-HEEP 檔案清單與 SRAM IP 腳本）
make fpga              # 產生專案 → 合成 → 實作 → bitstream + 報告（build/fpga/zcu104/）
make fpga-program      # 經 USB-JTAG（J164）燒錄 PL
make fpga-run IMAGE=models/mtcnn/src/test1.jpg UART=/dev/ttyUSB2
```

`make fpga` 完成後請先確認 `build/fpga/zcu104/reports/summary.txt`：

1. `URAM` 應為 64（張量記憶體）；
2. `clk_sys`、`clk_dla` 的 setup slack 為正；
3. `cdc.rpt` 中沒有未處理的跨時脈路徑（NVDLA 內部 async FIFO、`dla_obi_cdc_port`、`dla_rstgen` 以外）。

`fpga-run` 經 JTAG 依序載入：ELF → `dla_image.bin`（→ `0xC0000000`）→ 影像（→ `0xC0132D00`），執行到 `_exit`。
`boot_select_i`（X-HEEP `pin_assign.xdc` 的 SWITCHES，腳位 D4）需為 0，X-HEEP bootrom 才會等待 JTAG 載入。
UART 輸出格式：

```
[app] run 0: 2 face(s), ... us total (P-Net pre ... / NVDLA ... / post ..., R-Net ..., O-Net ...)
FACE 0 x1 y1 x2 y2 score l1x..l5x l1y..l5y      # 座標 ×10（像素），score ×10000
```

`tools/sim/cosim_check.py app --uart <log> --ref <img>.ref.json` 會把 UART 結果與 fp32 參考比對。
JTAG 1 MHz 下載 1.2 MB 映像約需數分鐘；若前一次執行中斷，請先按 CPU_RESET 再載入（`monitor reset halt` 不會重置 NVDLA）。

## 驗證層級與目前結果

| 層級 | 內容 | 結果 |
|---|---|---|
| L0 | Python 參考：fp32 MTCNN、INT8 fake-quant 模型 | 作為 L2/L3 的比對基準 |
| L1 | `nvdla_compiler` 產生 8 個 loadable（P-Net ×6 尺度、R-Net、O-Net） | 全部成功 |
| L2 | Verilator：`nvdla_subsystem` RTL + 主機端編譯的韌體 | 8 個網路 rc=0；與 INT8 模型的誤差都在容許範圍內（[規格評估](docs/spec_evaluation.md) 第 7 節）；隨機背壓下逐位元相同；test1（2 臉）、test2（1 臉）IoU 0.78–0.93 |
| L3 | Verilator：整顆 SoC，cv32e40p 執行 RISC-V ELF | pnet_s5 與 L2 逐位元相同；test1 整幀 2/2 臉（IoU 0.86/0.78），**2.07 s／幀**（CPU 15 MHz、NVDLA 100 MHz），細節見 [規格評估](docs/spec_evaluation.md) |
| L4 | ZCU104 上板 | 尚未執行 |

## 注意事項

- **INT8 校正**：nvdla-sw v1.2 編譯器對 Eltwise 只採用第一個輸入的 scale、ReLU/Pooling 不做 rescale。
  `tools/model/mtcnn_nvdla.py` 以 union-find 把這些層與其輸入綁成同一 scale，否則 R-Net 輸出偏差可達 48 LSB。
- **int32_t**：riscv32 newlib 的 `int32_t` 是 `long`，與 NVDLA 韌體混用 `int` 衝突；`scripts/build_xheep_app.sh` 以
  `-D__INT32_TYPE__=int` 統一（RV32 上兩者 ABI 相同）。
- **X-HEEP mcu-gen** 最後的 verible 排版步驟若找不到 `verible-verilog-format` 會失敗，產生結果不受影響。
- `third_party/` 的修改：`patches/x-heep/0001-*.patch`（Verilator 版本字串解析）以及 mcu-gen 產生檔。

# 授權

本專案採用 [Apache License 2.0](LICENSE)。

例外是少數來自別人的檔案，它們保留原本的授權：兩個改寫自 X-HEEP 的電路檔（Apache-2.0 WITH SHL-2.1）、LiteX 的 SoC 組態（BSD-2-Clause）、MTCNN 模型（MIT）、NVDLA 的 `ditcaffe.proto`（BSD）和兩張公有領域的測試照片。逐檔清單在 [THIRD_PARTY.md](THIRD_PARTY.md) 第 7 節，授權全文在 `licenses/` 和各檔案旁邊。

第三方專案不在儲存庫裡，各自適用原本的授權。
