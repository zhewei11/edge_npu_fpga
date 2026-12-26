# 移植評估：X-HEEP + NVDLA nv_small 改用 Cyclone V（5CEFA9F23I7N）

> 範圍：把目前的 ZCU104 版本移到「Cyclone V mini board」（5CEFA9F23I7N）上，評估可行性與工作量。
> 資料來源：
> - Yosys 0.71 `synth_intel_alm -family cyclonev` 合成本 repo 的 RTL，NVDLA 與 X-HEEP 分開合成：
>   - `make fpga-estimate-cv`
>   - `make fpga-estimate-xheep`
> - `build/dla_image/dla_image.json` 的記憶體用量。
> - ZCU104 版的 L2/L3 模擬數據。
>
> **尚未取得板子的電路圖，也還沒跑 Quartus。** ALM 數字是 Yosys 預估：Yosys 不做 ALM 打包，對映出的 LUT 也通常比 Quartus 自己合成多，請以 ±20% 看待。
>
> 評估日期：2026-12-15。

> **2026-12-22 更新：** Cyclone V 建議改用 `npu_soc/`（LiteX + VexRiscv + NPU），約占 6–7% ALM，人臉偵測不需要外部 DRAM，見 [litex_npu_evaluation.md](litex_npu_evaluation.md)。以下是沿用 X-HEEP + NVDLA 時的評估。

## 1. 結論

| 項目 | 判斷 | 說明 |
|---|---|---|
| 邏輯（ALM） | **目前的配置放不下；精簡 X-HEEP 後落在邊緣** | 估計值：<br>• 目前配置約 110–140 K ALM，是晶片 113,560 的 97–124%<br>• 拿掉用不到的周邊後約 86–120 K（76–106%）<br>是否放得下，要等 Quartus 結果才能確定 |
| 晶片內記憶體 | **張量記憶體放不下** | 需要 1.94 MB，整顆晶片的 M10K 只有 1,220 塊，約 1.19 MiB |
| 外部記憶體 | **必要條件** | 板上要有 DDR3 或 SDRAM（≥ 4 MB）；沒有的話，完整 MTCNN 無法照現在的方式執行 |
| DSP、M10K、FF | 足夠 | 依序約 50/342、約 470/1,220、約 30% |
| 時脈 | 須降低 | -7 速度等級：NVDLA 規劃 50 MHz（ZCU104 為 100 MHz），CPU 20 MHz |
| 整幀時間 | 與 ZCU104 版同一量級 | ZCU104 模擬為 2.07 s。Cyclone V 預估：<br>• 搭 DDR3 約 1.9–2.3 s<br>• 搭 SDRAM 約 2.1–2.9 s<br>瓶頸仍是 CPU |
| 工具 | Quartus Prime Lite（免費） | 只能在 Windows／Linux x86-64 上執行；X-HEEP 要先用 sv2v 轉成 Verilog（已驗證可轉） |

**建議：先過一道決策關卡，再投入硬體工作。**

1. 精簡 X-HEEP 配置（第 3 節）。
2. 在 Windows／Linux 上用 Quartus Lite 跑一次合成與 Fitter（腳位可先設為 virtual pin）。
3. 確認 ALM 使用率低於約 85% 之後，才開始做外部記憶體橋接與板級移植。

如果放不下，就要換更大的 FPGA（Cyclone V 家族最大就是 113,560 ALM 這一級），或留在 ZCU104。

## 2. 晶片比較

| 項目 | ZCU104（XCZU7EV-2） | 5CEFA9F23I7N（Cyclone V E A9） |
|---|---|---|
| 邏輯 | 230,400 LUT6 | 113,560 ALM（301 K LE） |
| 暫存器 | 460,800 | 454,240 |
| 區塊記憶體 | 312 × BRAM36（11 Mb）＋ 96 × URAM288（27 Mb） | 1,220 × M10K（12.2 Mb）＋ MLAB 1.7 Mb |
| DSP | 1,728 × DSP48E2 | 342 個 variable-precision DSP block（各可做 1 個 27×27、2 個 18×18 或 3 個 9×9） |
| 速度等級 | -2 | -7（I = 工業級溫度，-40～100 °C） |
| 封裝 I/O | — | F23 = 484-ball FBGA，最多 224 個使用者 I/O |
| 處理器硬核 | 有（本專案沒用） | 無（E 系列） |

同一份 RTL 在兩邊用 Yosys 合成後換算：**1 個 Xilinx LUT6 約等於 0.63–0.80 個 ALM**。換算依據如下：

| 區塊 | UltraScale+ | Cyclone V |
|---|---|---|
| NVDLA | 94.5 K LUT | 60–76 K ALM |
| X-HEEP | 70.7 K LUT | 44–54 K ALM |

照這個比例，A9 的邏輯容量大約相當於 ZCU104 的 60–80%；而 ZCU104 版的設計本身就用掉約 73%。

## 3. 資源預估

| 區塊 | ALM | FF | M10K | MLAB | DSP block | 依據 |
|---|---|---|---|---|---|---|
| NVDLA nv_small | 60–76 K | 93.1 K | 194 | 308 | 約 45 | `make fpga-estimate-cv` |
| X-HEEP（cv32e40p）＋ NVDLA 膠合邏輯 | 44–54 K | 32.8 K | 0 | 141 | 約 5 | `make fpga-estimate-xheep` |
| X-HEEP SRAM 256 KiB | — | — | 256 | — | — | 8 × 32 KiB，每塊 M10K 以 256×32 使用 |
| MLAB 占用的 LAB | 約 4.5 K | — | — | — | — | 每個 MLAB 用掉一個 LAB（10 個 ALM） |
| 外部記憶體控制器與橋接 | 2–6 K | 3–8 K | 10–20 | — | — | 經驗值：DDR3 UniPHY 的軟邏輯，或 SDRAM 控制器，加上 AXI/OBI → Avalon 橋接 |
| **合計（目前配置）** | **110–140 K（97–124%）** | **129–134 K（約 29%）** | **460–470（38%）** | 449 | **約 50（15%）** | |
| **合計（精簡 X-HEEP 後）** | **86–120 K（76–106%）** | 約 120 K | 365–375 | | 約 50 | 見下方精簡清單 |
| 晶片容量 | 113,560 | 454,240 | 1,220 | 約 2,700 | 342 | |

**NVDLA 的 DSP 用量。** NVDLA 共用到 7 個 27×27、25 個 18×18、75 個 9×9 乘法器。依每個 block 的容量換算：

- 27×27 每個占 1 個 block：7 個；
- 18×18 每 2 個一個 block：13 個；
- 9×9 每 3 個一個 block：25 個；

合計約 45 個 block。

**X-HEEP 的組成。** 用 `--hier` 看各模組（cv32e40p 只占約 9%）：

| 部分 | 占比 | 主要內容 |
|---|---|---|
| user 周邊 | 約 35% | 兩個 SPI host 的資料 FIFO 用 FF 實作，各約 7 K；I2C、I2S、GPIO 各 1–3 K |
| always-on 周邊 | 約 32% | SPI flash 控制器、4 通道 DMA、W25Q 控制器 |
| 匯流排 crossbar（NtoM） | 約 17% | |

**精簡清單。** 人臉偵測用不到的部分，合計約可省 20–24 K ALM：

| 項目 | 估計可省 |
|---|---|
| 拿掉 user 周邊 SPI_host、SPI2、I2C、I2S、GPIO（保留 UART、PLIC、RV_timer） | 14–17 K |
| DMA 從 4 通道降為 1 通道 | 約 3 K |
| SRAM 從 8 bank 降為 5 bank：crossbar 變小，也少用 96 個 M10K | 2–3 K |
| 關掉除錯模組的 SPI slave | 約 1 K |

精簡清單須注意：

- 精簡後要重新產生 X-HEEP，並重跑 `make sim-l3-app` 確認功能不變。
- 若要從 SPI flash 開機，必須保留 SPI flash 控制器；用 JTAG 載入則不需要。
- 不建議改用較小的 cve2 核心：只省 3–4 K ALM，但 CPU 本來就是效能瓶頸。

## 4. 記憶體：為什麼一定要外部 DRAM

| 用途 | 大小 |
|---|---|
| 張量記憶體映像（權重、各網路的輸入輸出、scratch、影像） | 1.94 MB：<br>• persist 1.26 MB<br>• frame 230 KB<br>• scratch 454 KB |
| 晶片內扣掉 NVDLA（194）、X-HEEP SRAM（256）、記憶體控制器（約 20）後剩下的 M10K | 約 750 塊 ≈ 750 KB（SRAM 減為 5 bank 時約 850 KB） |

即使把影像縮小、共用輸入輸出緩衝區，光是 loadable（權重與描述子）就有約 0.7 MB。再加上 P-Net 最大一層的 scratch，仍然超過晶片內可用量。
因此張量記憶體（位址 `0xC0000000` 不變）要改接外部 DRAM：

- **DDR3（建議）**
  - 走 Quartus 的 UniPHY／硬體記憶體控制器；DDR3 必須接在支援硬體控制器的 bank 上。
  - 頻寬遠高於 NVDLA 在 50 MHz 時需要的 400 MB/s。
  - nv_small 原本就設計成可容忍 64 cycle 的記憶體延遲（`PRIMARY_MEMIF_LATENCY_64`）。
- **SDR SDRAM**
  - 控制器簡單、資源少。
  - 16-bit 介面約 200 MB/s，NVDLA 部分的時間會變成 DDR3 的 2–4 倍。
- **剩下的 M10K（約 750 KB）**：之後可以拿來放 scratch 緩衝區，減少 DRAM 流量。這屬於效能最佳化，第一版不需要。

## 5. 時脈與效能預估

| 項目 | ZCU104（模擬） | Cyclone V + DDR3（預估） | Cyclone V + SDRAM（預估） |
|---|---|---|---|
| CPU（clk_sys） | 15 MHz | 20 MHz | 20 MHz |
| NVDLA（clk_dla） | 100 MHz | 50 MHz | 50 MHz |
| CPU 部分 | 1.95 s | 1.6–1.9 s（時脈換算 ×0.75，存取外部記憶體 +10–30%） | 同左 |
| NVDLA 部分 | 0.126 s | 0.30–0.38 s | 0.5–1.0 s |
| **整幀** | **2.07 s** | **約 1.9–2.3 s** | **約 2.1–2.9 s** |

- 主要瓶頸仍是 CPU：前處理、裁切、韌體開銷。`docs/spec_evaluation.md` 第 6 節的軟體改善在 Cyclone V 上同樣適用。
- 表中頻率是規劃值。-7 速度等級跑 NVDLA 100 MHz 不太可能，50 MHz 是保守起點，實際要依 Quartus 時序分析（Timing Analyzer）的結果調整。
- 邏輯使用率愈高，可達頻率愈低。若最後落在 90% 以上，兩個時脈可能都要再往下調。

## 6. 工具鏈與 sv2v 驗證

| 項目 | ZCU104 | Cyclone V |
|---|---|---|
| 合成／實作 | Vivado | Quartus Prime Lite（免費，支援 Cyclone V）。**A9 是否在你安裝的版本內，請以官方 Device Support List 確認** |
| 執行平台 | Linux／Windows | Windows／Linux x86-64，**不能在這台 Mac 上跑** |
| SystemVerilog | Vivado 直接讀 | Quartus Lite 不支援 `parameter type` 等語法，要先用 **sv2v** 轉成 Verilog |
| PLL | MMCME4 | Cyclone V PLL（`altera_pll` IP） |
| X-HEEP SRAM | `xilinx_mem_gen_8192` | 推論成 M10K（或用 `altsyncram`） |
| 時脈閘控 | BUFGCE | 改成直通或 clock enable（全域時脈數有限） |
| 約束 | XDC | SDC（時脈、CDC）＋ QSF（腳位） |
| 燒錄 | `.bit`（hw_server） | `.sof` 經 USB-Blaster；要開機自動載入，須轉成 `.jic` 寫進設定 flash |
| RISC-V 除錯 | FT4232H 接 PMOD | 同一套 OpenOCD；FTDI 轉接器改接板上的 GPIO 排針 |

**本次已驗證：** `tools/fpga/estimate_xheep_yosys.py` 用 sv2v 0.0.13 把完整的 SoC 頂層轉成單一 Verilog 檔：

- 輸入：X-HEEP 加上我們的 RTL，共 585 個檔案。
- 輸出：232 個模組。
- 這份檔案接著用 Yosys 合成到 Cyclone V 與 UltraScale+，兩者都成功。

轉換時需要的修正都已寫進腳本：

1. `axi_pkg.sv` 的 function 裡有區域 `typedef`，sv2v 無法解析；改成直接 cast，只改一行。
2. 定義 `XSIM`，跳過 AXI 函式庫中的 SVA 斷言。這只影響模擬檢查，不影響電路。
3. sv2v 在 DMA crossbar 產生了 24 處「對常數取 part-select」，這不是合法的 Verilog-2005；改用對應的 localparam 名稱。
4. 移除 FPU 函式裡的 `$display`／`$finish`。本設計不含 FPU，Yosys 要拿掉這些才能讀入。
5. Yosys 要用 `read_verilog -defer` 讀檔。否則它會把沒用到的模組照預設參數展開，其中一個 arbiter 的輸入數會變成 −1，導致 Yosys 卡住。

Quartus 對 sv2v 輸出的接受度還沒驗證，可能還需要零星修正。

## 7. 需要的板子資訊

市面上叫「Cyclone V mini board」的板子有很多家。以下資訊決定第 4、8 節的做法，請提供電路圖或使用手冊：

1. **外部記憶體**：型號、容量、DDR3 或 SDRAM、資料寬度，以及接在哪一個 I/O bank。
2. **時脈來源**：振盪器的頻率與接腳。
3. **設定方式**：板上是否內建 USB-Blaster，還是只有 JTAG 排針；設定 flash 的型號（EPCQ／EPCS）。
4. **可用的 GPIO 排針**：
   - RISC-V JTAG 至少 5 支（TCK/TMS/TDI/TDO/TRST）；
   - UART 2 支；
   - 另外需要 LED，以及 reset、boot select 用的按鍵。
5. 你手上的 USB-JTAG／FTDI 轉接器型號（給 OpenOCD 用）。

## 8. 移植工作項目

| # | 項目 | 內容 | 規模 |
|---|---|---|---|
| 0 | **精簡 X-HEEP 並先跑 Quartus** | 依第 3 節修改 `configs/xheep_nvdla.py`，重跑 L3；在 Quartus 跑合成與 Fitter，確認 ALM 使用率（決策關卡） | 小～中 |
| 1 | sv2v 流程 | 把 `estimate_xheep_yosys.py` 的轉換步驟獨立出來，產生 Quartus 用的檔案清單 | 小 |
| 2 | **外部記憶體路徑** | NVDLA DBB（AXI）與 CPU（OBI）經 Avalon-MM 接到 DDR3／SDRAM 控制器。現有 `nvdla_dbb_slave` 假設讀延遲固定，要改成可變延遲，並支援多筆未完成的讀取 | **大** |
| 3 | 模擬驗證 | 在 L2/L3 testbench 加入 DRAM 延遲模型（隨機延遲、背壓），確認輸出與現在逐位元相同後才上板 | 中 |
| 4 | Cyclone V 頂層 | PLL、重置同步，以及 X-HEEP SRAM、時脈閘控、pad 的 Altera 版本 | 中 |
| 5 | Quartus 專案腳本 | QSF（腳位，需要電路圖）、SDC，以及 `make` 目標：產生專案、編譯、燒錄 | 中 |
| 6 | 軟體 | 修改 X-HEEP 系統時脈常數（影響 UART 鮑率）；張量記憶體位址不變 | 小 |

建議順序：0 → 1 → 2 → 3 → 4、5 → 上板。

- 項目 0 需要一台裝了 Quartus 的電腦。
- 項目 1–3 不需要板子，在這台 Mac 上就能完成並驗證。
- 項目 4、5 需要電路圖。
