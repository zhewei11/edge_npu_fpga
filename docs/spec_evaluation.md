# 規格評估：X-HEEP + NVDLA nv_small 人臉偵測（ZCU104）

> 資料來源：本 repo 的 Verilator 模擬（L2：NVDLA 子系統 RTL；L3：整顆 SoC RTL）、Yosys 合成預估，以及 X-HEEP 官方公布的 FPGA 使用率。
> **Vivado 合成／實作、時序收斂與上板量測尚未執行**；標示「預估」的數字須以 `make fpga` 的報告取代。
> 評估日期：2026-12-14；2026-12-26 換成來源與權利清楚的測試照片，重新校正，並重跑 L2 與 L3（FPGA 資源的預估不受影響）。

## 1. 摘要

| 項目 | 數值 | 來源 |
|---|---|---|
| CPU | cv32e40p RV32IMC，15 MHz（X-HEEP ZCU104 預設） | 設定 |
| 加速器 | NVDLA nv_small：INT8，64 MAC/cycle，CBUF 128 KiB，100 MHz → 峰值 6.4 GMAC/s | 設定 |
| 張量記憶體 | 2 MiB（64 × URAM288），映像佔用 1.94 MB（92.5%） | `dla_image.json` |
| MTCNN 運算量（320×240，min face 40 px） | 約 171 M MAC／幀（P-Net 19.0 M、R-Net 49.0 M、O-Net 103.3 M） | 模型計算 |
| NVDLA 純運算時間 | 12.56 M cycles ≈ **126 ms／幀** @100 MHz | L2 |
| 整幀時間（含 CPU 前後處理與韌體） | **2.07 s／幀（0.48 fps）**，其中 NVDLA 純運算只占 6.1%；會隨畫面內容變動（5.3 節） | L3（test1） |
| 偵測結果 | test1：2/2 臉 IoU 0.86/0.78（L2 與 L3 相同）；test2：1/1 臉 IoU 0.93（vs fp32 參考） | L2、L3 |
| FPGA 資源（預估） | LUT 約 168 K（XCZU7EV 230 K 的 73%），FF 約 125 K（27%），BRAM36 128/312，URAM 64/96，DSP 約 118/1728 | Yosys（NVDLA 與 X-HEEP 分別合成） |

結論先講：

1. **功能鏈路已打通**：RISC-V 韌體 → CSB 暫存器 → NVDLA → 中斷 → 後處理，在整顆 SoC 的 RTL 模擬中與 NVDLA 子系統模擬逐位元一致。
2. **NVDLA 本身不是瓶頸**：每幀約 126 ms 的 NVDLA 時間，主要被「小網路、小特徵圖」拖低使用率（5–27%）。
3. **瓶頸在 15 MHz 的 CPU**：整幀 2.07 s 中 NVDLA 只用 0.13 s，其餘是 CPU 的影像縮放、裁切、後處理，以及每次啟動網路約 8–12 ms 的韌體開銷（一幀啟動 46 次）。
   最有效的改善是提高 CPU 時脈、批次化 R/O-Net、把縮放移出 CPU（見第 6 節），三者合計估計可接近 0.3 s／幀（約 3 fps，屆時 NVDLA 的 0.13 s 成為主要部分）。

## 2. 系統配置

| 區塊 | 配置 | 時脈 |
|---|---|---|
| X-HEEP | cv32e40p（無 FPU/PULP），NtoM 匯流排，8 × 32 KiB SRAM（code 128 KiB / data 128 KiB），UART、SPI、DMA、PLIC、FIC | clk_sys 15 MHz |
| NVDLA nv_small | `NV_nvdla`：CDMA/CSC/CMAC/CACC/SDP/PDP/CDP，無 BDMA/Rubik/SDP-LUT | core 100 MHz，CSB 15 MHz |
| 整合邏輯 | `nvdla_reg2csb`、`nvdla_dbb_slave`（AXI 子集 → 記憶體）、`dla_obi_cdc_port`、`dla_mem`、xbar、reset 同步 | 兩個時脈域 |
| 時脈產生 | 300 MHz 差動 → MMCME4（VCO 1200 MHz）→ /80 = 15 MHz、/12 = 100 MHz | |

跨時脈處理：NVDLA 內建 CSB ↔ core 非同步 FIFO 與中斷同步器；CPU 存取張量記憶體走 req/ack toggle handshake（每方向 2 級同步，`ASYNC_REG`）；
XDC 以 `set_max_delay -datapath_only 10 ns` 限制所有 clk_sys ↔ clk_dla 路徑（不使用 clock groups 一刀切）。

## 3. FPGA 資源（預估）

XCZU7EV-2（ZCU104）容量：230,400 LUT、460,800 FF、312 BRAM36、96 URAM288、1,728 DSP48E2。

| 區塊 | LUT | FF | BRAM36 | URAM | DSP | 依據 |
|---|---|---|---|---|---|---|
| NVDLA nv_small | 約 96 K（邏輯 94.5 K + LUTRAM 1.9 K） | 91.3 K | 64（CBUF） | 0 | 109 | Yosys 0.71 `synth_xilinx -family xcup`（`tools/fpga/estimate_nvdla_yosys.py`） |
| X-HEEP（cv32e40p）＋整合邏輯 | 約 71 K（70.7 K） | 32.8 K | 64 | 0 | 9 | sv2v + Yosys `synth_xilinx`（`tools/fpga/estimate_xheep_yosys.py --family xcup`）；含 DBB slave、FIFO、CDC；SRAM 256 KiB = 8 × 8 BRAM36 |
| 張量記憶體 2 MiB | < 1 K | < 1 K | 0 | 64 | 0 | 64-bit × 256 K，URAM288 為 4 K × 72 |
| **合計** | **約 168 K / 230.4 K（73%）** | **約 125 K / 460.8 K（27%）** | **128 / 312（41%）** | **64 / 96（67%）** | **約 118 / 1,728（7%）** | |

說明：
- Yosys 與 Vivado 的對映不同（Vivado 會 retime、LUT 合併方式不同），LUT/FF 請以 ±30% 看待；經驗上 Yosys 的 LUT 數偏高。
- X-HEEP 原先引用的公布值（25–35 K LUT）是較小的配置；本專案的配置（8 bank、NtoM 匯流排、4 通道 DMA、完整周邊）以同一流程合成約 71 K LUT。
  其中匯流排約 17%、周邊約 35%（SPI host 的 FIFO 以 FF 實作）、DMA 約 13%，cv32e40p 只占約 9%。
  若 Vivado 結果偏高或時序吃緊，可精簡用不到的周邊（見 `docs/cyclone_v_evaluation.md` 第 3 節）。
- NVDLA 的 64 顆 BRAM36 幾乎都是 CBUF（32 bank × 2 顆 512×72）；其餘小 RAM 對映成 LUTRAM。
- URAM：張量記憶體以 `RAM_STYLE=ultra` 推論，讀出加 2 級 pipeline（共 3 cycle 延遲）以吸收 64 顆 URAM 的 cascade。
  合成後 `build_bitstream.tcl` 會印出 URAM288 數量；**不是 64 代表推論失敗**（會改用 BRAM，而 BRAM 不夠）。
- 剩餘空間：URAM 還有 32 顆（1 MiB），可擴充張量記憶體到 3 MiB 給第二階段的辨識網路使用。

## 4. 時序（待 Vivado 確認）

| 時脈 | 目標 | 風險與對策 |
|---|---|---|
| clk_sys 15 MHz | X-HEEP ZCU104 預設 | 餘裕極大；提高此時脈是最主要的效能槓桿（第 6 節），可達頻率需以 Vivado 確認 |
| clk_dla 100 MHz | NVDLA core + 張量記憶體 | 未經 Vivado 驗證；若不收斂，`DLA_DIV` 改 15（80 MHz）即可，NVDLA 時間等比增加 |
| 跨時脈 | 10 ns datapath-only | 實作後檢查 `cdc.rpt`、`clock_interaction.rpt` |

## 5. 效能

### 5.1 各網路在 NVDLA 上的執行（L2，100 MHz）

| 網路 | 輸入 (C×H×W) | MAC | NVDLA cycles | MAC/cycle | 使用率 | 中斷數 |
|---|---|---|---|---|---|---|
| pnet_s0 | 3×96×72 | 10.31 M | 993,437 | 10.4 | 16.2% | 25 |
| pnet_s1 | 3×69×52 | 4.99 M | 502,708 | 9.9 | 15.5% | 25 |
| pnet_s2 | 3×49×37 | 2.30 M | 248,784 | 9.2 | 14.4% | 25 |
| pnet_s3 | 3×35×26 | 0.93 M | 120,425 | 7.7 | 12.1% | 24 |
| pnet_s4 | 3×25×19 | 0.40 M | 65,059 | 6.1 | 9.6% | 22 |
| pnet_s5 | 3×18×13 | 0.12 M | 37,319 | 3.2 | 5.0% | 20 |
| rnet（每個候選框） | 3×24×24 | 1.53 M | 153,065 | 10.0 | 15.6% | 28 |
| onet（每個候選框） | 3×48×48 | 12.91 M | 740,932 | 17.4 | 27.2% | 38 |

使用率偏低的原因：第一層只有 3 個輸入通道（nv_small 的 atomic-C 是 8，至少浪費 5/8）；特徵圖小，每層固定的設定與 DMA 啟動成本占比高；
NVDLA 編譯器不接受 PReLU，改寫成 `Eltwise_SUM(Scale(1-s)·ReLU(z), Scale(s)·z)`，每個 PReLU 多出數個 SDP 運算；每層一次中斷。DBB 加入隨機背壓（25% 機率停頓）時 cycles 只增加 1–4%，表示記憶體頻寬不是限制。

### 5.2 一幀（test1，320×240）

| 階段 | NVDLA cycles（L2） | 時間 @100 MHz | 啟動次數 |
|---|---|---|---|
| P-Net（6 個尺度） | 1,941,334 | 19.4 ms | 6 |
| R-Net（32 個候選框） | 4,728,892 | 47.3 ms | 32 |
| O-Net（8 個候選框） | 5,885,175 | 58.9 ms | 8 |
| **合計** | **12,555,401** | **125.6 ms** | **46** |

### 5.3 CPU 開銷（L3：cv32e40p 15 MHz + NVDLA 100 MHz）

- 單次 pnet_s5：CPU 量到 **176,180 cycles ≈ 11.7 ms**，其中 NVDLA 實際運算只有 37,319 dla cycles ≈ 0.37 ms。
  其餘是 NVDLA 韌體處理描述子、逐一寫 CSB 暫存器、經跨時脈埠讀寫張量記憶體，以及中斷往返。
- 整幀（L3，`face_detect_sim.elf` 跑完整 MTCNN，test1）：程式共 31.85 M sys cycles（含開機與初始化），App 自量：

| 階段 | 時間（15 MHz CPU） | 其中 NVDLA 純運算（L2） | 主要花在 |
|---|---|---|---|
| P-Net 前處理（6 個尺度縮放、轉 FEATURE_X8） | 287 ms | — | CPU 逐像素雙線性縮放 + 經跨時脈埠寫入 |
| P-Net 執行（6 次） | 71 ms | 19.4 ms | 每次約 8.5 ms 韌體開銷 |
| P-Net 後處理（門檻、各尺度的 NMS、bbox） | 148 ms | — | 浮點（軟體模擬）與 NMS |
| 跨尺度的 NMS、框修正與排序 | 122 ms | — | 浮點 NMS；不在 App 的分段計時內，由合計減去其他各段得到 |
| R-Net（32 個候選框） | 896 ms | 47.3 ms | 每框約 28 ms：裁切縮放 + 韌體 + 讀結果 |
| O-Net（8 個候選框） | 548 ms | 58.9 ms | 每框約 69 ms |
| **合計** | **2,073 ms** | **125.6 ms（6.1%）** | |

  偵測結果與 L2 完全相同（候選框 32 → 8 → 8，2 臉，IoU 0.857 / 0.781）。重跑：`make sim-l3-app`（約 46 分鐘）。
- **整幀時間會隨畫面內容變動。** 換照片之前的 test1 是 1,903 ms。NVDLA 的 cycles 完全相同，多出的 170 ms 有 149 ms 來自 NMS：
  新照片的 P-Net 候選框較多（各尺度合計 95 → 176 個，fp32 參考），兩兩計算重疊的次數約為 4 倍，而 CPU 沒有浮點單元，每次約 54 µs。
  韌體最多保留 256 個框；若畫面真的塞滿，光跨尺度的 NMS 推估就要約 1.8 s（依上述每次時間外推，未模擬）。要限制最壞時間，可以調低這個上限，或把 NMS 改成整數運算。

### 5.4 記憶體使用

| 記憶體 | 使用 | 容量 |
|---|---|---|
| X-HEEP code（ram0–3） | 50.3 KiB（39%） | 128 KiB |
| X-HEEP data/bss/stack（ram4–7） | 71.2 KiB（56%） | 128 KiB |
| 張量記憶體 | 1,940,736 B（92.5%）：loadable 1,256,704 + 影像 230,400 + scratch 453,632 | 2 MiB |

## 6. 瓶頸與改善建議（依投資報酬排序）

| # | 改善 | 預期效果 | 成本 |
|---|---|---|---|
| 1 | **提高 clk_sys**（15 → 50 MHz：wrapper 參數 `SYS_DIV` 80 → 24；軟體端同步修改 X-HEEP target 的參考時脈，UART 鮑率才會正確） | CPU 端 1.95 s ÷ 3.3 → 整幀約 0.71 s；需 Vivado 確認 cv32e40p 時序 | 低：改參數、重跑 Vivado |
| 2 | **R-Net / O-Net 批次化**（以 batch=N 編譯，一次處理所有候選框） | 啟動次數 46 → 8，省掉約 38 × 8–12 ms 的韌體開銷（15 MHz 時約 0.3–0.45 s）；權重只載入一次 | 中：`mtcnn_nvdla.py` 產生 batch 版網路、`mtcnn.c` 改成批次裁切 |
| 3 | **輸入改用 NVDLA 的 pixel（image）輸入模式** | 第一層 CMAC 使用率提高；CPU 端不必轉置成 FEATURE_X8 | 中：nvdla-sw v1.2 編譯器與韌體的 image-mode 路徑需先驗證 |
| 4 | **縮放／裁切移出 CPU 熱迴圈**：預先算好行指標、去掉逐像素邊界檢查，結果先寫 SRAM 再以 X-HEEP DMA 搬到張量記憶體 | P-Net 前處理 287 ms 與 R/O-Net 裁切是 CPU 時間的大宗，可望降 3–5 倍 | 中 |
| 5 | 張量記憶體 CPU 埠改成 burst／多筆 outstanding | 韌體讀寫描述子更快 | 中：改 `dla_obi_cdc_port` |
| 6 | 預先錄製暫存器序列（replay） | 繞過韌體排程，啟動成本降到數千 cycles | 高：需離線 trace 並確認依賴關係 |

## 7. 精度

| 檢查 | 結果 |
|---|---|
| NVDLA 輸出 vs INT8 fake-quant 模型（每個網路），99% 的誤差小於 | 人臉分數（logit）：P-Net 0.39–0.81、R-Net 0.07、O-Net 0.04；框和特徵點（框寬的倍數）：0.033–0.060、0.020、0.007–0.015。輸出值夠多（100 個以上）時 cosine ≥ 0.98 |
| 人臉／非人臉判定 vs fp32 | 一致率 95–100%（差異在門檻附近的候選框） |
| 完整 MTCNN vs fp32 參考 | test1：2 臉 IoU 0.86 / 0.78，landmark 誤差 1.5 / 3.6 px；test2：1 臉 IoU 0.93，landmark 誤差 1.7 px |
| 記憶體背壓 | 隨機停頓下 8 個網路輸出逐位元相同 |

**合格標準（`make sim-l2`）用固定單位，不用 LSB：** 99% 的誤差要小於 P-Net 1.0／0.08、R-Net 0.5／0.04、O-Net 0.25／0.025（分數／框和特徵點）。一個 LSB 代表多少由校正照片決定：2026-12-26 換照片後，P-Net 分數的 LSB 變小約 23%，同樣大小的誤差從 13 變成 17 LSB，和 fp32 的差距反而變小（99% 的誤差 1.40 → 0.82）。在輸出裡故意植入 153 個錯誤，這個標準抓到 140 個；沒抓到的 13 個裡，11 個其實沒有改變輸出，2 個在只有 4×2 的最小輸出（pnet_s5）。

關鍵發現：nvdla-sw v1.2 編譯器的 Eltwise 只用第一個輸入的 scale、ReLU/Pooling 不做 rescale。若各層各自校正，R-Net 輸出偏差達 48 LSB（logit 範圍 ±91 vs ±113）。
`tools/model/mtcnn_nvdla.py` 以 union-find 把 Eltwise/ReLU/Pooling/Concat 與其輸入綁成同一個 scale 後，R-Net 的誤差降到 2–4 LSB。

> 目前只用兩張測試影像；正式評估請以 WIDER FACE 或 FDDB 子集跑 `cosim_check.py`（L2 速度約 2.5 分鐘／幀）或直接上板量測。

## 8. 上板前待確認

1. `make fpga`：合成後 URAM288 = 64；clk_sys / clk_dla setup、hold slack 為正；`cdc.rpt` 無未預期路徑。
2. `make fpga-program` + `make fpga-run`：UART 出現 `NVDLA HW version 0x00010001, tensor memory ok`，再比對 `FACE` 結果。
3. JTAG 下載 1.2 MB 映像的實際時間（1 MHz TCK，預估數十秒到數分鐘）；若太慢可把 `adapter speed` 提高，或改由 SPI flash 載入。
4. 功耗：`reports/power.rpt`（Vivado 預估）。

## 9. 第二階段：人臉辨識

| 項目 | 規劃 |
|---|---|
| 流程 | MTCNN 偵測 → 5 點 landmark 相似變換對齊（CPU，112×112）→ 特徵網路（NVDLA）→ 特徵比對（CPU，cosine） |
| 候選網路 | MobileFaceNet（約 1.0 M 參數、0.22 GMAC @112×112）或更小的 ResNet 類網路 |
| 估算 | 0.22 GMAC ÷（6.4 GMAC/s × 20% 使用率）≈ 170 ms／臉 |
| 需先確認 | nvdla-sw v1.2 編譯器對 depthwise/group 卷積的支援；若不支援，需改成一般卷積或換網路 |
| 記憶體 | INT8 權重約 1 MB：張量記憶體擴到 3 MiB（再用 32 顆 URAM），或兩組網路分時載入 |
