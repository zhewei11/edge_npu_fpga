# The NPU as a standalone coprocessor (npu_cop)

This version makes the NPU an independent unit in the same way as NVDLA: it has its own register interface, its own on-chip memory and its own DMA. The CPU only issues commands and waits for an interrupt.

**Status (2026-12-25, version 5):** a full review of the RTL, the driver and the tests found 20 problems. All are fixed, and the missing tests were added (section 8). In RTL simulation at 8×8 and at four 16×16, 39 TFLite models and the application models (hand tracking, ECG and others) are bit-exact with the PC version.

- **The two most serious problems gave wrong results silently:** models whose filter is computed by another operator, such as template matching for image tracking (item 17), and real-time networks with two or more layers that use a depth multiplier (item 20). None of the models reported earlier falls into either case, so their results stand.
- **The problem with the largest effect on speed:** five valid shapes silently fell back to the CPU. As a result EEGNet, a common network for 12-lead ECG, ran almost entirely on the CPU (item 18). The NPU now runs all five.
- Results for the other models did not change, and their speed is the same or slightly better.

**Not done yet:** Vivado synthesis, real clock speed, tests on a board. The Linux and FreeRTOS firmware is written and has run the same models on a simulated ZCU102 (2026-12-27); see [npu_firmware.md](npu_firmware.md) for the comparison.

| Version | Contents |
|---|---|
| 5 | Full review: AXI compatibility, error handling, several models sharing one NPU, the interface Linux needs; the NPU runs more shapes |
| 4 | Data can stay on the chip between layers, and a scheduled command list can be saved and sent again (section 6). The hand-tracking frame that has to find the hand again went from 25.4 to 12.1 ms |
| 3 | Dilated convolution and PReLU in hardware, transposed convolution in one pass, back-to-back DMA transfers that overlap, streaming inference for time-series models ([npu_realtime.md](npu_realtime.md)) |
| 2 | Four improvements, and the size became a parameter |

For results in real applications (hand tracking, ECG and others), see [npu_applications.md](npu_applications.md).

## 1. Compared with the original design and NVDLA

| | Original (inside the LiteX SoC) | **Standalone (`npu_cop`)** | NVDLA nv_small |
|---|---|---|---|
| CPU control interface | Wishbone registers | AXI4-Lite registers + interrupt | CSB registers + interrupt |
| Data memory | 896 KB **shared** with the CPU | **Its own** 512 KB (configurable), not visible to the CPU | Its own 128 KB (CBUF) |
| External memory | Moved by the SoC's DMA, scheduled by the CPU | Its own AXI4 master, 64/128/256-bit | Its own AXI master (DBB), 64-bit |
| What the CPU does | Sets up, starts and waits for every tile | Writes one command list per operator and rings the doorbell once | Sets registers for every layer |
| CPUs it works with | Tied to this LiteX SoC | Any CPU with AXI: the ARM cores of a Zynq, X-HEEP (needs an adapter), VexRiscv | Any (needs an adapter) |
| Operations | 8×8 INT8 MACs, 42 TFLite operators | 8×8 to 32×32, 1–8 arrays, the same operators | 8×8 INT8 MACs, CNNs only |

The original shared-memory version (`npu_core.v`) is unchanged and still suits small systems without a hard CPU, such as a Cyclone V. The core of the standalone version was rewritten; its registers and results are the same as the original's.

## 2. Architecture

```
 Host CPU (ARM + Linux, or RISC-V)
   │ AXI4-Lite                                    ▲ interrupt
   ▼                                              │
┌─ npu_cop ─────────────────────────────────────────────────────┐
│ npu_host registers ──► npu_cmd command list                   │
│                       │                                       │
│        ┌──────────────┼── × CORES ────────────────────────┐   │
│        │ npu_engine                                       │   │
│        │   npu_loader ─► weight buffer (two halves)       │   │
│        │   npu_seq ────► npu_pe_array (N×N) ─► npu_post   │   │
│        │        ▲ reads N bytes     writes N bytes │      │   │
│        │   npu_lbuf on-chip buffer (KB, banked)  ◄─┘      │   │
│        └──────────────┬───────────────────────────────────┘   │
│        npu_load_dma, npu_store_dma (8 queued each, overlap)   │
└───────────────────────┬───────────────────────────────────────┘
                        │ AXI4 master, XB bytes
                        ▼
              DRAM: command lists, weights, all tensors
```

| Module | What it does |
|---|---|
| `npu_host` | AXI4-Lite registers, interrupt |
| `npu_cmd` | Fetches the command list and executes it in order |
| `npu_load_dma`, `npu_store_dma` | 2-D transfers between DRAM and the buffers, with any alignment; the next transfer is requested while the previous one's data is still on its way |
| `npu_lbuf` | The buffer of each array, split into banks and accessible from any byte address |
| `npu_loader` | While one job is computing, loads the weights and quantization parameters of the next |
| `npu_seq` | Generates the read addresses in order, N bytes per cycle |
| `npu_pe_array` | N×N multipliers, adder tree, accumulators, window registers for depthwise convolution |
| `npu_post` | Requantization, table lookup, result FIFO |

### The four improvements

| Improvement | How it works |
|---|---|
| 1. Depthwise convolution reuses pixels | For kernels up to 8 wide and 32 high, the last 7 pixels are kept, so a whole kernel row is computed per cycle |
| 2. Separate reads and writes, N results per cycle | Reads for the computation use one RAM port; write-back and DMA use the other. There are `RQ` requantization units |
| 3. The next weights load during computation | The two halves of the weight buffer take turns; when a layer is split into tiles, the same weights are loaded only once |
| 4. Wider element-wise operations and copies | N per cycle, up from 2–4 |

### Dilated, transposed and long-kernel convolution

| Operation | How it works |
|---|---|
| Dilated convolution | The hardware address generator has one spacing for rows and one for columns; only the rows that are used are loaded from DRAM |
| Dilated depthwise convolution | With spacing d, the columns are split into d groups that are computed in turn, so the window registers can still reuse pixels |
| Transposed convolution (stride s×s) | Split into up to s×s ordinary convolutions. Each one computes one phase of the output and writes it straight to its place |
| 1-D depthwise convolution with a long kernel | Folded into rows of 8 taps |
| Tile height | The driver estimates the cycles for several heights and takes the fastest |

### How several arrays share the work (decided by the driver)

- Ordinary layers: each array computes different **rows**. The weights are read from DRAM once and sent to all arrays at the same time.
- Layers with a small feature map and many channels: each array computes different **output channels** and loads its own weights.
- Element-wise operations: each array computes a different section. Copies use only the first array, because DRAM is the bottleneck.

## 3. Parameters: changing the overall size

Set these at the top level, in `npu_soc/rtl/cop/npu_cop.v`. **The driver reads the size from the CONFIG registers at run time, so it does not have to be recompiled.**

| Parameter | Meaning | Allowed values | Default |
|---|---|---|---|
| `N` | Side of the array; each array has N×N MACs | 8, 16, 32 | 8 |
| `CORES` | Number of arrays | 1–8 | 1 |
| `RQ` | Results each array requantizes per cycle | N, N/2, N/4 | N |
| `KB` | Buffer of each array | Powers of 2, 64–1024 | 512 |
| `WAW` | log2 of the weight buffer depth; each word is N×N bytes | See below | 10 (N=8), 9 (others) |
| `XB` | AXI data width (bytes) | 8, 16, 32, not more than N | 8 |
| `BANKS` | Number of banks in the buffer | 2, 4, 8, 16 | 4 |
| `MAXB` | Maximum words in one AXI burst | 1–128 | 16 |
| `OST` | Maximum bursts in flight in each direction | 1–16 | 16 |
| `PAW` | AXI address width | 49–64 | 49 |

**Lower limits for running TFLite operators:** `KB` ≥ 16×N, and `WAW` must give the weight buffer at least 4096/N words (9 for N=8, 8 for N=16, 7 for N=32). Smaller configurations are only useful for testing the hardware. Unsupported combinations stop at the very start of synthesis or simulation, so they never produce faulty hardware.

**`XB`=32 (256-bit) is wider than any processor port on Zynq UltraScale+** (128-bit at most). It needs a width converter in between, or a direct connection to a DDR4 controller in the FPGA fabric.

Every make target accepts these parameters, for example:

```bash
make npu-cop-test   N=16 CORES=4 KB=256 XB=16
make npu-cop-models N=16 CORES=4 KB=256 XB=16
```

## 4. Registers (32-bit, byte addresses)

| Address | Name | Description |
|---|---|---|
| 0x00 | ID | `0x4E505543` |
| 0x04 | CONFIG | [31:24] N, [23:16] WAW, [15:0] KB |
| 0x08 | STATUS | [0] busy, [1] any array, [2] load, [3] store, [11:8] error code. Write 1 = abort |
| 0x0C | IRQ_ENABLE | [0] done, [1] SIGNAL command, [2] error |
| 0x10 | IRQ_STATUS | Same bits, write 1 to clear |
| 0x14 | FENCE | Value of the last SIGNAL |
| 0x18 / 0x1C | LIST_LO / HI | Physical address of the command list. It must be aligned to XB bytes (the driver uses 64), otherwise error 7 is reported |
| 0x20 | DOORBELL | Writing the list length (in 64-bit words) starts it. Ignored while busy |
| 0x24 | COUNT | Command words executed |
| 0x28 / 0x2C | CYCLES / CORE_CYCLES | Total cycles of this list / cycles in which at least one array was busy |
| 0x30 / 0x34 | WORDS_IN / OUT | AXI words read / written |
| 0x38 | CONFIG2 | [31:24] BANKS, [23:16] XB, [15:8] RQ, [7:0] CORES |
| 0x3C | VERSION | The upper 16 bits are the interface version, currently 2. The driver does not use the NPU if it does not recognize the version |
| 0x40 + 16r | REGION r (0–3) | Base low/high, size low/high. The base can start at any byte |
| 0x80 | AXI | [6:4] AxPROT, [3:0] AxCACHE, applied to every transfer. `0x23` after reset; writes are ignored while busy |

Only full 32-bit writes are accepted. Writes to some of the bytes have no effect.

Error codes: 1 unknown command, 2 incomplete list, 3 outside a region, 4 read error, 5 write error, 6 aborted, 7 list not aligned. After an error, fix the cause and ring the doorbell again; no reset is needed.

**Abort and reset:** an abort resets the arrays, waits for the bursts already sent to finish, and then raises the error interrupt. It can therefore stop even a job whose wrong parameters would keep it running for hours. The exception is DRAM that does not respond at all: AXI does not allow a burst to be abandoned halfway, so the abort never completes. In that case, reset the NPU together with the AXI path. **Never reset the NPU on its own while it is busy.**

**Regions:** commands contain only a region number and an offset, never a physical address, and every transfer is range-checked. After reset all regions have size 0, so the NPU's data transfers cannot reach memory that the host CPU has not opened. The address of the list itself is not covered by this check. On Linux only the kernel driver should set it.

## 5. Command list (64-bit words, [63:56] is the command)

| Command | Contents |
|---|---|
| 0 NOP | |
| 1 REG | [47:40] arrays, [36:32] job register, [31:0] value; waits until the next job can be accepted. Writing register 0 = start |
| 2 LOAD | 3 words: region + offset \| number of rows, row length, buffer address \| [63:56] arrays, row spacing on both sides |
| 3 STORE | Same format, opposite direction |
| 4 WAIT | [47:40] arrays; [0] arrays idle, [1] loads done, [2] stores done, [3] the last started job has begun computing, [4] all stores except the last are done |
| 5 SIGNAL | Writes FENCE, optionally raises an interrupt |
| 6 END | Waits for everything to finish, then raises the done interrupt |

- "Arrays" is a bit mask; 0 means all of them (for STORE, the first one). One LOAD can send to several arrays at the same time.
- Each array can have one job computing and one waiting. The waiting job loads its weights ahead of time.
- Flags in job register 1: [23] reuse the previous job's weights and parameters, [24] the weights take more than half of the weight buffer, [25] do not use the window registers for depthwise convolution.
- Flag [27] (element-wise operations): the second operand is only as long as register 15 (a multiple of N) and starts again from the beginning when it runs out. PReLU's slope table uses this to finish in one pass.
- Job registers for dilation and transposition: 13 = padding top \| left, 28 = dilation of rows \| columns, 29 = address spacing between neighboring kernel columns, 30 = address spacing between neighboring output rows.
- LOAD and STORE can each have 8 transfers queued. They do **not wait for dependencies automatically**; WAIT sets the order.

## 6. Software

`npu_cop.c` provides the same `npu.h` interface as the original `npu.c`, so the 42 TFLite Micro operators need no changes. Moving to a new platform takes three functions:

```c
uint32_t cop_read(uint32_t reg);                                       /* read a register */
int cop_map(const void *p, uint32_t *region, uint64_t *offset);        /* pointer → region + offset; -1: the NPU cannot reach it */
int cop_run(const uint64_t *list, uint32_t words, uint32_t *cycles);   /* ring the doorbell, wait for the interrupt; must abort on a timeout */
```

**Platforms already written:** Linux (kernel driver plus `/dev/npu0`) and FreeRTOS (Cortex-A53 and Cortex-R5), all in `npu_soc/os/`. For the comparison and how to use them, see [npu_firmware.md](npu_firmware.md).

If the processor's cache is not coherent with the NPU (on a Cortex-R5, for example), compile with `-DCOP_NOT_COHERENT`. `cop_run()` then has to clean and invalidate, before and after the run, all the memory that the list reads and writes. You also have to implement `cop_send()` (a `cop_run` without cache maintenance), `cop_clean()` and `cop_drop()`.

An application has to handle two things:

- **Call `cop_ready()` at the start.** A return value of 0 means there is no NPU, the version does not match, or the NPU cannot reach the driver's data. The model still gives correct results, but the CPU does all the work, which is slow.
- **Do not use a frame in which the hardware failed.** Data between layers may still be on the chip, so the CPU cannot take over. `npu_error()` stays at 1, every later operation refuses to run, and `Invoke()` reports an error. Call `npu_recover()` and compute the whole frame again.

Other points:

- The driver splits large tensors into tiles automatically; the model does not have to change.
- New fields in `npu_conv_t`: `dil_h`, `dil_w` (dilation), `up_h`, `up_w` (stride of a transposed convolution), `ring`, `ring_at` (the input is a ring buffer).
- `npu_pin(p, n)` keeps a block of constants on the chip, so later operations that use it no longer read it from DRAM. It can take up to 3/4 of the buffer.
- `npu_batch(1)` … `npu_batch(0)` puts the work in between into one list; these can be nested. Always call `npu_sync()` before the CPU reads a result or changes an input. The TFLite operators already do this. Do the same in your own operators, otherwise every job sends its own list and waits for its own interrupt.

### What still runs on the CPU

Shapes and types that the NPU cannot handle fall back automatically to TFLite Micro's reference operators. The results are still correct but much slower, so **check how much work stays on the CPU whenever you bring in a new model**: the counter `npu::on_cpu` records how often this happened, and the test program prints `N of them on the CPU` after each type of operator.

| Still on the CPU | Advice |
|---|---|
| Part of softmax; the squared difference and reciprocal square root in layer normalization | The main bottleneck for transformers; the next step is to move them into hardware |
| Floating point, INT16, INT4 | Convert the model fully to INT8. The TFLite converter leaves ELU in floating point; use ReLU instead |
| Additions and multiplications that broadcast along a middle axis, averages over just one middle axis, matrix multiplications in which only some batch dimensions are broadcast | Rare |
| Nearest-neighbor resizing by a factor that is not an integer, PReLU whose slope changes from row to row | Rare |
| Transposed convolution wider than 4,095; a depth multiplier above 1 when kernel area × input channels exceeds 4,096; very wide images combined with a filter that does not fit in the weight buffer | Rare |

### Keeping data on the chip between layers (`npu_fuse.h`)

After `npu_fuse(1)`, convolution, depthwise convolution, max pooling, element-wise operations, channel padding and bilinear resizing are only recorded at first. They are scheduled together when someone needs a result (`npu_sync()`):

1. **Grouping:** consecutive operations go into the same group until the buffer is full.
2. **Dividing the work:** within a group, each array is responsible for the same section of rows in every tensor. When the next layer needs neighboring rows, the scheduler picks the cheaper option: each array computes a few extra rows, or the rows are exchanged through DRAM.
3. **When it does not fit:** large tensors are cut into strips, and the operations before and after take turns computing a few rows each. If necessary, the operation that produces a large tensor is postponed until just before its reader.
4. **Waiting:** the scheduler tracks which locations the arrays and the DMA are using and inserts a WAIT only where there would be a real conflict. Weights are loaded up to two operations ahead.

`npu_dead(p, n)` tells the driver that nobody will read a tensor again, which is what makes it possible to skip writing it back to DRAM. For TFLite Micro, `npu_fuser.h` works this out from the model's graph, so **the model does not have to change**. It switches itself off for models with control flow (several subgraphs). Convolutions whose filter, bias or PReLU slope is computed by another operator are not queued but run directly. It relies on TFLite Micro's profiler hook to learn when each operator starts and ends, so **do not define `TF_LITE_STRIP_ERROR_STRINGS` when compiling**: the hook would disappear and everything would slow down. `npu_fuser.h` reports this as a compile error.

`npu_replay(memory, words)` provides memory in which command lists are saved. When the same operations with the same addresses come again, the list is sent again without being rescheduled. This suits real-time applications in which every frame is the same. The two hand models together need about 75 KB.

`npu_record(memory, words)` … `npu_record(0, 0)` also saves all the work in between as a command list. After that, `npu_repeat(memory)` sends it again without even comparing the operations. `stream_record()` for streaming inference uses this ([npu_realtime.md](npu_realtime.md) section 3). No operation in between may need the CPU.

**Several models:** one process can load several models and run them in turn, for example palm and landmark. The driver has only one copy of its state, so a process can use only one NPU, from one thread, and `npu_pin()` holds only one block of constants. To use two NPUs, use one process or one processor for each.

**The cost:** a list can become very long (5.9 ms for palm), and no other work can be inserted while it runs. If a fast task has to share the NPU, use a second NPU or leave this feature off.

Operations that the CPU has to do (softmax, transpose, layer normalization and so on) break up the groups, so transformers, LSTMs and time-series models do not benefit at present.

## 7. Results

### Speed (RTL simulation)

The unit is millions of cycles; at 100 MHz, 1 million cycles = 10 ms. DRAM transfers are included (40 cycles of read latency). **Work on the CPU is not included** (softmax, layer normalization and so on).

| Model | Version 1, 8×8 | **Version 4, 8×8** | Version 3, four 16×16 | **Version 4, four 16×16** |
|---|---|---|---|---|
| MobileNetV3-Small | 4.16 | 2.09 (1.99×) | 0.73 | 0.59 (7.1×) |
| MobileNetV2 | 10.70 | 6.33 (1.69×) | 1.34 | 0.85 (12.6×) |
| EfficientNet-B0 | 23.47 | 12.47 (1.88×) | 3.76 | 2.83 (8.3×) |
| MobileFaceNet | 16.27 | 4.89 (3.33×) | 0.90 | 0.51 (32.1×) |
| MoveNet | 10.68 | 5.83 (1.83×) | 1.51 | 0.88 (12.2×) |
| YOLOv8n 320 | 26.29 | 21.21 (1.24×) | 3.28 | 2.63 (10.0×) |
| ResNet-50 224 | 79.09 | 69.08 (1.14×) | 6.82 | 6.74 (11.7×) |
| Inception-v3 | 105.14 | 95.44 (1.10×) | 8.63 | 8.77 (12.0×) |
| U-Net 96 (transposed convolution 2×2) | 6.72 | 5.64 (1.19×) | 0.60 | 0.60 (11.3×) |
| U-Net 128 (MobileNetV2 backbone, transposed convolution 3×3) | 26.99 | 11.41 (2.36×) | 1.72 | 1.60 (16.9×) |
| DeepLab 192 (dilated convolution) | 22.96 | 12.06 (1.90×) | 2.10 | 1.22 (18.9×) |
| TCN (256 steps) | 1.40 | 0.74 (1.90×) | 0.12 | 0.12 (11.7×) |
| ViT-Tiny 96 | 7.22 | 5.82 (1.24×) | 1.71 | 1.71 (4.2×) |

The figures in brackets are relative to version 1. Four 16×16 means 128-bit AXI and 256 KB for each array. The version 3 figures include the PReLU operation that was added later.

- **From version 3 to version 4 (four 16×16):** MobileNet-style models, MoveNet, MobileFaceNet and DeepLab are 1.2–1.8× faster, and hand tracking is 1.9–2.2× faster. Of 41 models, 18 gained more than 5% and most of the others did not change. Only DenseNet-121 (5%) and Inception-v3 (2%) became slower.
- **8×8 improves less** (1.01× in the median, 1.6× at most), because its bottleneck was always computation, not DRAM. The largest slowdown is 2%.
- **DRAM traffic** drops by 35–87% for MobileNet-style models, YOLOv8n, DeepLab and others, which helps even more when other bus masters share the memory. For ResNet and U-Net 128 it drops by only 10–20%.
- **Large ResNet, Inception and DenseNet models improve little:** the residual additions in the first layers of ResNet-50 need two tensors of 200 KB each at the same time, which do not fit in a 256 KB buffer. In Inception and DenseNet, concatenation breaks up the groups.

### Resources (Yosys estimates, not from Vivado)

| Configuration | MACs | LUT | FF | BRAM36 | DSP | Share of ZCU102 (LUT / BRAM / DSP) |
|---|---|---|---|---|---|---|
| Version 1, 8×8 | 64 | 8.7 K | 7.0 K | 146 | 74 | 3% / 16% / 3% |
| **8×8 (default)** | 64 | 20.5 K | 12.9 K | 152 | 96 | 7% / 17% / 4% |
| One 16×16, 512 KB, `XB=16` | 256 | 40.1 K | 29.6 K | 176 | 320 | 15% / 19% / 13% |
| **Four 16×16, 256 KB each, `XB=16`** | 1,024 | 145.8 K | 99.9 K | 448 | 1,280 | 53% / 49% / 51% |
| One 32×32, 1,024 KB, `XB=32`, `RQ=8` | 1,024 | 72.9 K | 62.9 K | 392 | 1,056 | 27% / 43% / 42% |

- The fixes in version 5 did not add any resources.
- 8×8 needs about 2.4 times as many LUTs as version 1, mostly for the wider data paths. `RQ=2` saves about 23% of the LUTs at 8×8 (measured on version 2).
- **With the same 1,024 MACs, one 32×32 needs only half the LUTs of four 16×16,** but its utilization is lower for small feature maps and depthwise convolution ([npu_utilization.md](npu_utilization.md)).
- On a ZCU104, four 16×16 need too much BRAM (144%), and so does 32×32 (126%). The buffers would have to move to UltraRAM, which has not been done yet.

### Verification

The reference results all come from TFLite Micro's reference operators, and the comparison must be bit-exact.

| Test | Scope | Result |
|---|---|---|
| 38 TFLite models, after PReLU was added | 8×8, four 16×16 | All identical |
| 10 models (version 2 hardware) | One 16×16, one 32×32, four 8×8 | All identical |
| Random operations | 11,500 in total at 5 sizes, including dilation, transposition, long kernels and ring-buffer inputs | 0 errors |
| Random tests of the 42 operators | 2,387 at 8×8 and 1,487 at four 16×16, 92–93% of them run by the NPU | 0 errors |
| Streaming inference of time-series models | 4 networks, 2 sizes, several hop lengths and DRAM timings | Bit-exact with offline inference |
| Hardware tests | Registers, interrupts, transfers, random job streams, AXI errors, 5 sizes | Pass |
| Conflict check of the command lists | Every list above | No conflicts |
| 50 errors planted on purpose | RTL and driver; 31 of them were new in version 3 | 48 caught; the other 2 do not change the result (one only affects speed, one only removes an extra safety margin) |

**Verification of version 4**

| Test | Scope | Result |
|---|---|---|
| 38 models + 11 application model files | 8×8, four 16×16 | All bit-exact |
| Random operations | 16,400 in total at 5 sizes | 0 errors |
| Random tests of the 42 operators | 4 sizes, at least 1,787 for each | 0 errors |
| Streaming inference of time-series models | 4 networks, 2 sizes | Bit-exact with offline inference |
| The original shared-memory NPU | 8,911 operator tests (`make npu-test`) | 0 errors |
| Random operator graphs | Branches, skip connections, memory reuse, in-place operations, one tensor read with different shapes, random buffer limits, 5 sizes | 1,000 graphs, 0 errors |
| Next frame | Run the same graph again with the saved list after scrambling all intermediate results; also change one parameter to confirm that the old list is not used | Included in the row above |
| Second frame of real models (lists sent again, `COP_FRAMES=2`) | The 49 model files above, two sizes | All identical; the PC version runs the same number of frames, because the output of models with an LSTM changes from frame to frame |
| Memory and undefined-behavior checks | Four 16×16, 9 seeds with 50 graphs each (3 of the seeds on the final version, 6 before lists could be sent again) | No problems found |
| 56 scheduling errors planted on purpose | `npu_fuse.h` | 49 caught (7 of them are redundant protections that only fail when removed together); 6 only affect speed or are protections for cases that cannot occur; 1 is so rare that the tests did not hit it |

**Errors caught in version 4:** the random graphs found two driver errors that the model tests had not reached, both fixed. In in-place operations, the remaining rows of the old tensor were written back after the new tensor and overwrote the new data. With large resize factors, a work table ran past the end of its array. The test generator itself also had two errors (reading outside an array, a wrong length), which for a while made the planted-error results look better than they were. The table above was recalculated after fixing them.

**Real errors found along the way (versions 2 and 3):** when a job that outputs raw INT32 values ended, leftovers in the requantization pipeline made the next job write one extra result. The original tests ran only one job at a time and could not catch this. The new "random job streams" (overlapping execution must give the same result as running the jobs one by one) caught it, and it is fixed.

Version 3 also revealed a race in the driver: when a round used fewer arrays than the previous one, weights could be overwritten before they had been read. A wait was added to fix it.

In addition, the conflict checker itself once reported false errors with 1,024 KB buffers (it treated a 20-bit address as signed). The hardware was correct, and the tests passed after the checker was fixed.

Random tests after PReLU was added: 10,500 operations in total at 5 sizes, 0 errors; 7 further PReLU errors were planted and all were caught. Two problems were found and fixed on the way: the driver refused to run when tiles were very small and there were many channels, and the test program ended without a message when that happened.

**Verification of version 5** (the final version, everything run again)

| Test | Scope | Result |
|---|---|---|
| 39 TFLite models | 8×8, four 16×16, single frames and two consecutive frames | All bit-exact |
| Application models: hand tracking, ECG, joint mapping, 1 kHz time-series network | 15 model files, two sizes, single frames and two consecutive frames; the time-series network also runs step by step, once per 1 ms | All bit-exact |
| Streaming inference of real-time networks | 4 networks and 1 special case with a depth multiplier, two sizes | Bit-exact with offline inference; models whose filter is computed by another operator are refused with an explanation |
| Random operations | 8,800 in total at 5 sizes | 0 errors |
| Random operator graphs (including lists sent again for the next frame) | 3,040 in total at 5 sizes | 0 errors |
| Random tests of the 42 operators | 42,638 in total at 5 sizes, 94% of them run by the NPU; the rest are special cases tested on purpose | 0 errors |
| Speed | 53 model files, compared with the version before the review | The largest slowdown is 0.7%; models with LSTM, attention or many small matrices are faster, by up to 29% |
| Shared-memory NPU (uses the same operator code) | 4,500 random operations, 8,913 operator tests; the whole SoC with RISC-V firmware runs face detection, 8 small public models and 17 standard architectures | All bit-exact |

Not verified yet: Vivado synthesis, clock speed, tests on a board, model accuracy, and running an LLM on this version.

### Current limits

- Max pooling still computes only one pixel per cycle, and global average pooling does not reuse pixels.
- Depthwise convolution with a kernel wider than 8 or higher than 32 takes a slower path.

### Commands

```bash
make npu-cop-test        # all tests at one size, about 2 minutes
make npu-cop-sizes       # four more sizes, about 10 minutes
make npu-cop-check       # checks without simulation: lint, mathematical proof of the transfer rules, about 20 seconds (needs iverilog, yosys, z3)
make npu-cop-netlist     # run the tests again on the netlist synthesized by Yosys, about 1 minute
make npu-cop-shared      # 6 models in turn, with hardware errors injected on the way (run npu-apps, npu-zoo and npu-arch first)
make npu-cop-models      # 39 models
make npu-apps            # hand tracking, ECG, joint mapping (npu_applications.md)
make npu-two             # one NPU for vision and one for 1 kHz control, sharing one DRAM
make npu-stream          # streaming inference of time-series models, about 1 minute
make npu-cop-estimate    # Yosys resource estimate and longest path
make npu-utilization     # MAC utilization
```

## 8. Full review (version 5)

All earlier tests passed, but they all used the same approach. This review used different tools, different ways of using the NPU, and deliberate damage, to see what the original tests had missed.

### Problems found and fixed

| # | Problem | What would happen | How it was found |
|---|---|---|---|
| 1 | Wrong addresses when a region's base was not aligned to an AXI word | Reads and writes in the wrong place, possibly reading data from before the region | Reproduced by a new test |
| 2 | An abort could not stop a job with wrong parameters or a very long transfer | The NPU hangs for hours and only a reset helps | Reproduced by a new test |
| 3 | Write data was sent only after the address had been accepted | Some memory controllers accept them only when both are present; each side waits for the other and everything locks up | Reproduced by a new memory model |
| 4 | The driver did not report hardware errors to its caller | The application uses wrong results | Reproduced by injecting errors |
| 5 | Loading two models in one process crashed | Palm + landmark is exactly this case | Reproduced by a new test |
| 6 | A reset lasting only one cycle left a false interrupt flag | The driver believes the work is already done | Reproduced by random resets |
| 7 | With more than 24 types of operator in a model, the scheduler was not notified | Data that has not been written back to DRAM may be read | Reading the code |
| 8 | The driver's own arrays were not necessarily in memory that the NPU can reach | On Linux, the very first list would fail | Reading the code |
| 9 | AxCACHE and AxPROT were hard-wired | The ZCU102 ports with hardware cache coherency could not be used | Reading the code and AMD's documentation |
| 10 | Writing only some bytes was treated as writing the whole register | A width converter could ring the doorbell by accident | Reading the code |
| 11 | There was no version register | A new driver with an old bitstream would silently give wrong results | Reading the code |
| 12 | A command list that was not aligned was not reported | Wrong commands are executed | Reading the code |
| 13 | Unsupported parameter combinations were not checked | Faulty hardware is synthesized | Reading the code |
| 14 | One declaration was legal only in SystemVerilog | Tools that read `.v` files by the older standard reject it | Icarus Verilog reported an error |
| 15 | Some operators sent a separate command list for every transfer and every small matrix | Each list costs the CPU one interrupt. That is thousands per frame for a transformer and more than thirty thousand for an LSTM, which on Linux could take longer than the computation itself | Counting the lists sent per frame |
| 16 | After operations had been reordered, one field in the scheduler was too large | When only part of a tensor is resized, the driver refuses to run and the whole inference fails. This is rare, and it is reported rather than giving wrong results | A larger set of random operator graphs |
| **17** | A filter or PReLU slope computed by another operator was still treated as a constant | **Silently wrong results, without any error message** | Reading the code, then a model that reproduced it |
| 18 | Five valid shapes silently fell back to the CPU: several images at once, fully connected layers with more than 4,096 inputs, images wider than 4,095 or with a row that does not fit in the buffer, depthwise convolution with a depth multiplier above 1, matrix multiplication with a transposed first operand | Correct results, but slow and without any notice | Listing every random test case that stayed on the CPU |
| 19 | Defining `TF_LITE_STRIP_ERROR_STRINGS` when compiling (an option for TFLite Micro release builds) silently switched the scheduler off | The hand-tracking frame that has to find the hand again went from 12.1 to 25.5 ms | Reading the code, then measuring |
| 20 | The converter for real-time streaming inference (`stream_convert.cc`): two or more layers with a depth multiplier got the same filter, and a filter computed by another operator was also treated as a constant | The converted network gives wrong results, with no notice during conversion (the comparison in `run_stream.sh` does catch it) | Reading the code, then two models that reproduced it |

Items 1–6 and 15–20 were first reproduced or measured, then confirmed to be fixed. The others were found by reading the code or with a tool. All of these tests stay in the commands below and run again with every change.

**The fix for item 15:** the jobs of one operator are now merged into one list. The simulation never counted the CPU's interrupt time, so the earlier speed figures did not show this problem. The last two columns assume that Linux needs 20 µs for each interrupt and show how much time that would add at four 16×16. The figure later measured on the simulated ZCU102 was about 7 µs per list ([npu_firmware.md](npu_firmware.md)), so the real effect is about a third of what the table shows:

| Model | Lists per frame, before | Now | Time added by interrupts, before | Now |
|---|---|---|---|---|
| LSTM that finds R peaks | 32,038 | 4,036 | +331% | +48% |
| ConvNeXt-Tiny | 22,690 | 283 | +319% | +5% |
| Swin (reduced) | 7,122 | 260 | +394% | +16% |
| ViT-Tiny 96 | 1,895 | 333 | +221% | +40% |
| DenseNet-121 | 1,032 | 253 | +20% | +5% |
| EfficientDet-Lite0 | 770 | 38 | +40% | +2% |
| Time-series transformer | 412 | 63 | +150% | +24% |
| U-Net 96 (nearest-neighbor upsampling) | 265 | 13 | +61% | +3% |

Hand tracking always had only 16 lists, an effect of about 3%, and did not change. Merging also shortens the NPU time of most models in the table: by up to 4% at 8×8 and up to 18% at four 16×16 (ConvNeXt-Tiny).

**An example for item 18:** EEGNet for 12 leads, 10 seconds at 500 Hz (`eegnet_12x5000`) has about 32 million multiply-accumulates. Its first convolution, its depthwise convolution and its fully connected layer used to run on the CPU. Now the NPU runs all of it: 7.3 ms at 8×8, 6 lists per frame, with bit-exact output.

### Checks added

| Check | How | Result |
|---|---|---|
| How a different set of tools understands this RTL | Yosys turns the RTL into a netlist, then the same bit-exact tests run on it | Pass; no latches, no combinational loops |
| Syntax | Icarus (Verilog-2005), slang (Verilog-2005 and SystemVerilog-2017), Verilator | 0 errors |
| Mathematical proof | z3 proves that transfers never leave the region or cross a 4 KB boundary, that bursts are never too long, and that a waiting request never changes | Holds for any base, length, stride and timing. Proved with the real bit widths for `XB`=16 (49-bit addresses) and with narrower counters for `XB`=8 and 32 |
| Reset or abort at any moment | Random jobs and transfers are stopped halfway, then the next list must work; also one reset at every single cycle of a short list | Pass |
| Registers hold arbitrary values at power-up | Simulation with random initial values | Pass |
| AXI rules | Data arriving before the address, interleaved reads of two IDs, random back-pressure; no signal may change while it waits | Pass |
| Extreme parameters | `MAXB` 1–128, `OST` 1–16, `BANKS` 2–16, `PAW` 64 | Pass |
| Several models in turn, with hardware errors injected on the way | 6 models (the two hand models, ECG, the 1 kHz time-series network, LSTM, transformer) in random order, with `npu_recover()` and a rerun after each error; then again with 5 models that have a depth multiplier or a filter computed by another operator | 220 frames at 8×8 and 32 frames at four 16×16, all correct. All 48 injected errors were reported, and the reruns gave correct results |
| No NPU, or a version mismatch | The same 6 models | `cop_ready()` returns 0, the CPU does all the work, and the results are correct |
| Two NPUs sharing one DRAM | Recorded command lists are played back | 1 kHz control still meets its deadline, see [npu_applications.md](npu_applications.md) section 5 |
| Code coverage | RTL lines executed by the hardware tests | 98%; the 7 lines not executed are all constant functions evaluated during synthesis, not circuits |
| The CPU reads or writes data too early | When an operator starts, its input is not finished yet (as in a real model); 12 errors were also planted, mostly a missing wait | 10 caught; the other 2 do not change the result, because the end of a list always waits |
| The driver code added for item 18 | 15 planted errors | 2 were missed at first; all were caught after the tests were strengthened |
| Memory and undefined behavior | The random operations, the operator graphs and all 42 operators run again under checking tools (8×8) | No problems in the NPU code; only the random functions of two test programs were fixed |
| Deliberate damage to the new hardware features | One error planted in each of abort, reset, address alignment, write ordering and so on | All 11 caught |
| Logic depth | The longest path in the Yosys netlist, with a rough delay estimate | About 6.8 ns at 8×8 and about 7.3 ns at 16×16 and 32×32, before place and route. This leaves room at 100 MHz; higher clocks have to wait for Vivado |

### Limits that remain

- **One process, one NPU, one thread.** See section 6.
- **An abort does not complete if DRAM does not respond at all.** See section 4.
- **A ZCU104 needs UltraRAM to fit four 16×16.** The buffer code would have to change, which has not been done yet.
- **Not verified yet:** Vivado synthesis and clock speed, tests on a board, power, running an LLM on this version, and model accuracy on real data (except ECG).

## 9. Connecting to a ZCU102 (planned, not done yet)

| npu_cop | ZCU102 |
|---|---|
| AXI4-Lite slave | `M_AXI_HPM0` of the PS, through SmartConnect |
| AXI4 master (128-bit with `XB`=16) | `S_AXI_HPC0` of the PS (the processor's DDR4, cache-coherent) or `S_AXI_HP0` (not coherent), or a DDR4 controller in the FPGA fabric |
| `irq_o` (active high, released only when the flag is cleared) | `pl_ps_irq0`, set to level-high in Linux |
| `aclk`, `aresetn` | `pl_clk0` of the PS and its reset; the whole NPU has a single clock |

### Cache coherency

After the ARM writes data, the data may still be in the cache, and the NPU would read the old data from DRAM. There are two ways to handle this:

| | HP port | HPC port (try this first) |
|---|---|---|
| Who keeps it coherent | Software: flush before the doorbell, invalidate after the interrupt | Hardware (CCI-400) |
| Register 0x80 | Leave at `0x23` | Write `0x2B` (non-secure, cacheable) |
| Linux settings | The ordinary DMA API | Add `dma-coherent` to the device tree. The boot image must also write `0x3` to `0xFF41A040` while the processors are still in reset; writing it later has no effect |

The HPC column follows an example that AMD tested on a ZCU102. We have not tried it on real hardware. With the HP port, Linux makes the NPU's buffers uncached, which slows the CPU's work down considerably ([npu_firmware.md](npu_firmware.md) section 2). TFLite Micro aligns tensors to only 16 bytes while a cache line is 64 bytes, so with the HP port neighboring tensors can share a cache line. The HPC port is therefore less error-prone.

### On Linux (written: `npu_soc/os/linux`)

1. **Memory:** the kernel driver allocates contiguous DMA memory and sets it up as regions; the program gets it with `mmap()`. The tensor arena, the weights and the command lists go into one block. The driver's own data is collected in the `npu_dma` section with `-DNPU_DMA_SECTION` and replaced by another block of DMA memory at startup.
2. **Ordering:** the doorbell uses `writel()` and status reads use `readl()`; both include the memory barriers that are needed.
3. **Interrupts:** by default the driver sleeps until the interrupt. `poll_us` makes it poll for a while before it sleeps.
4. **Timeout:** after the time limit it aborts, and returns only when the NPU is idle. If the NPU cannot be stopped, the driver accepts no more work and does not free the memory.
5. **Protection:** only one program at a time can open `/dev/npu0`. The lists it writes can only reach its own buffers, which the hardware checks.
6. **Device tree:** `npu_cop.dtso`, compatible string `edge-npu,npu-cop`.

### When the fast loop runs on a Cortex-R5 (written: `npu_soc/os/freertos`)

[npu_applications.md](npu_applications.md) recommends a second NPU for 1 kHz control, driven by the R5.

- **Memory:** the program is about 416 KB (including TFLite Micro and the operators for all test models), and the static data of the NPU driver is 291 KB. Both are in DDR. FreeRTOS, interrupt handling, the streaming inference engine and their stacks are in TCM (about 29 KB), so other work cannot push them out of the cache.
- **Cache:** the R5's cache is not kept coherent with the NPU automatically. The firmware cleans and invalidates it according to the contents of each list. A real-time loop in which every hop is the same only needs this for its input and output, which takes about 1 µs.
- **Clock:** the R5 uses the processor's cycle counter to measure time. The counter may stop while the processor sleeps (`wfi`), so it does not sleep when idle. At startup the counter is checked against the timer interrupt, and the firmware stops if they do not agree.

## 10. Relation to beamforming

Now that the NPU is standalone, beamforming can become **another** unit of the same kind, with its own registers, DMA and interrupt, passing its results to the NPU through DRAM. The two do not affect each other and can be verified separately. The NPU itself only computes INT8 and cannot do beamforming directly.

## 11. Next steps

1. Synthesize for the ZCU102 with Vivado to confirm the clock speed and resources.
2. Let Linux and the Cortex-R5 exchange data (shared memory plus inter-processor interrupts), see [npu_firmware.md](npu_firmware.md) section 8.
3. At present only the jobs within one operator are merged. Neighboring operators that do not need the CPU could also share a list, which would reduce the interrupts of transformers further.
4. Extend on-chip data between layers to concatenation, average pooling and streaming inference of time series.
5. Raise the DRAM bandwidth with a wider AXI port or a second one.
6. Move softmax and layer normalization into hardware.

## Files

| File | Contents |
|---|---|
| `npu_soc/rtl/cop/` | All RTL of the standalone version; the top level is `npu_cop.v` |
| `npu_soc/rtl/npu_requant.v` | Requantization unit, shared with the original core |
| `npu_soc/sw/npu_cop.c`, `npu_cop.h` | Driver |
| `npu_soc/sw/npu_fuse.h`, `npu_fuser.h` | Scheduler that keeps data on the chip between layers; derives tensor lifetimes from a TFLite model |
| `npu_soc/sim/cop_model.h`, `cop_check.h` | AXI memory model, conflict check for the command lists |
| `npu_soc/sim/tb_cop.cpp`, `tb_npu.cpp`, `tb_kernels.cpp`, `cop_host.cc` | Tests, and running models with the PC as the host CPU |
| `npu_soc/sw/stream.c`, `npu_soc/model/stream_convert.cc` | Streaming inference engine and converter for time-series models |
| `npu_soc/sim/cop_config.sh`, `test_cop.sh` | Size parameters, all tests at one size |
| `npu_soc/sim/check_rtl.sh`, `test_netlist.sh` | Lint and formal proof, tests of the synthesized netlist |
| `npu_soc/sim/shared_test.cc`, `run_shared.sh` | Several models in turn, injected hardware errors, behavior without an NPU |
| `npu_soc/sim/two_npus.cc`, `run_two.sh` | Two NPUs of different sizes sharing one DRAM |
| `npu_soc/soc/estimate_yosys.py`, `netlist_depth.py` | Resource estimate, longest path |
