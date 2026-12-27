# Real-time processing of time-series models (TCN, DW + PW, 1-D U-Net)

Audience: hardware and software engineers who want to run real-time signals such as speech or sensor data on `npu_cop`.

**Conclusions (2026-12-24, verified in RTL simulation only):**

1. The NPU now runs dilated, depthwise (DW), pointwise (PW) and transposed convolution directly, without loading the weights again for every row.
2. New: streaming inference hop by hop. Each hop computes only the new data, and past data stays in ring buffers. The output is bit-exact with processing the whole recording at once.
3. A 91-layer speech separation network (0.28 M parameters, 16 kHz) at 100 MHz on 8×8: with a hop every 4 ms, the slowest takes 0.97 ms (24%).
4. With small hops, **a larger array helps only a little**: with 16 times as many MACs, a 4 ms hop is only about 1.8 times faster. The bottleneck is the fixed cost of each layer and the DRAM latency.

## 1. Why the total amount of computation is not enough

How long 1 second of audio takes offline and whether real-time processing keeps up are two different questions:

| | Offline | Real time |
|---|---|---|
| Input | The whole sequence at once | Only a few new rows per hop |
| What matters | Total time | **The slowest hop** has to be shorter than the hop length |
| Main costs | MACs, amount of data moved | Fixed cost of starting each layer, DRAM latency |

Total latency = how far the model looks ahead + hop length + compute time. A causal model does not look ahead, so only the last two apply.

## 2. What changed in the hardware and the driver

| Operation | Before | Now |
|---|---|---|
| Dilated convolution | One NPU call per output row, loading the weights each time | The hardware supports dilation in both rows and columns; the weights are loaded once |
| Dilated depthwise convolution | Took the slow path | Columns that are d apart form a group with its own set of window registers, so pixels are still reused |
| 1-D depthwise convolution with a long kernel (9 or more) | One tap per cycle | Folded into rows of 8 taps, one row per cycle |
| 1-D convolution whose channel count is not a multiple of N | The array is not filled | Time points of the same window are merged into input channels |
| Transposed convolution | One call per output row | Split into several ordinary convolutions (one per phase), done in one pass |
| Images with a single row (1×T) | Tiles could only be split by columns | Turned into T×1 automatically and tiled along time |
| Small transfers | Each one waited for all data of the previous one | Consecutive transfers overlap, so the DRAM latency is paid only once |

The last item was only discovered while measuring real-time models, and it matters a lot for small hops: `dstcn_causal` with 4 frames per hop on four 16×16 went from 43.8 K to 18.2 K cycles.

### Offline speed (the whole sequence at once)

In thousands of cycles, including DRAM (40 cycles of read latency).

| Model | 8×8, before → now | Four 16×16, before → now |
|---|---|---|
| `tcn_seq256` (TCN) | 1,246 → 738 (1.69×) | 443 → 120 (3.7×) |
| `convtasnet_causal` (speech separation) | 3,853 → 3,057 (1.26×) | 1,302 → 725 (1.80×) |
| `matchboxnet_3x2x64` (keyword spotting) | 217 → 149 (1.45×) | 90 → 43 (2.1×) |
| DeepLab 192 (dilated convolution) | 15,939 → 12,196 (1.31×) | 6,174 → 2,103 (2.9×) |
| U-Net 128 (transposed convolution 3×3) | 24,752 → 11,443 (2.2×) | 10,259 → 1,722 (6.0×) |
| U-Net 96 (transposed convolution 2×2) | 6,047 → 5,656 (1.07×) | 927 → 604 (1.54×) |

## 3. How to use streaming inference

```
 causal INT8 .tflite ──► stream_convert ──► net.stream ──► stream.c (host CPU) ──► npu_cop
```

| File | Contents |
|---|---|
| `npu_soc/model/stream_convert.cc` | Converter, runs on a PC |
| `npu_soc/sw/stream.c`, `stream.h` | The engine: plain C, needs neither an OS nor TFLite. Tested on both Linux and FreeRTOS |
| `npu_soc/sim/run_stream.sh` | Converts, simulates, and compares every byte with TFLite Micro computing the whole sequence |

```c
stream_open(&s, file, frames, mem);          /* frames: frames per hop; mem: stream_bytes() bytes */
for (;;) {
  memcpy(stream_in(&s, 0), new_samples, n);  /* new data for this hop */
  stream_run(&s);                            /* one hop, usually a single command list */
  play(stream_out(&s, 0));
}
```

**Writing the command lists in advance (recommended for fast loops such as 1 kHz):** call `stream_record(&s, lists, bytes)` once after `stream_open()`, and the driver writes the command lists for every position of the ring buffers ahead of time. In each later hop the CPU only has to copy the input and ring the doorbell once; nothing is scheduled again. For `dstcn_causal` on a Cortex-R5, the time from the timer to the finished result goes from 564 to 278 µs per hop ([npu_firmware.md](npu_firmware.md) section 3).

- The cost is memory and startup time: the ring buffers of `dstcn_causal` repeat every 256 hops, the lists take 2 MB in total, and writing them takes 0.09–0.16 seconds.
- To bring all ring buffers back to the same position as soon as possible, the length of each one becomes a power of 2, which makes them larger: from 42 KB to 72 KB for `dstcn_causal`.
- If there is not enough memory, `stream_record()` returns 0 and everything else still works.

- **A frame** is the smallest number of input rows for which every layer produces a whole number of output rows. The converter works it out; a network with a stride of 8 followed by 2, for example, has frames of 16 samples.
- **Constants stay on the chip:** weights and quantization parameters use up to 3/4 of each array's buffer and are loaded only once, at the start. Those that do not fit are read from DRAM in every hop.
- **The converter explains why a model is not supported.** At the end it checks the number of time steps in every tensor and refuses the model if they do not match. The review on 2026-12-25 found two kinds of model that were silently converted wrongly. Both are fixed ([npu_coprocessor.md](npu_coprocessor.md) section 8, item 20), but **always run the byte-by-byte comparison in `run_stream.sh` for a new model**.
- **When the hardware fails** (a DRAM error or a timeout, for example), `stream_run()` returns −1. Call `npu_recover()` and then `stream_run()` again. The input does not have to be filled in again, and the history is not damaged. In a test in which a random 25% of the hops failed and were repeated, the output was still bit-exact.

### What the converter requires of a model

| Requirement | Reason |
|---|---|
| Causal padding: pad only on the side of the past | Streaming has no future data |
| Only 1-D convolution, such as `Conv1D`, `DepthwiseConv1D` and `Conv1DTranspose` in Keras | The engine only moves forward in time. `Conv2D((k, 1))` also works: each row has several positions (the leads of an ECG, for example) that share the weights |
| Filters, biases and PReLU slopes are constants, not computed by other operators | They have to be written to the file during conversion |
| BatchNorm goes **before** the activation function, such as PReLU; BatchNorm after a transposed convolution goes **before** the cropping | Otherwise TFLite cannot fold it into the convolution, which adds multiplications and additions by constants |
| No global average over the whole sequence, no softmax, no layer normalization | They need the whole sequence, or have no NPU version yet |

Supported operations: CONV_2D, DEPTHWISE_CONV_2D (the depth multiplier may be larger than 1), TRANSPOSE_CONV, FULLY_CONNECTED, ADD, MUL (between two tensors), CONCATENATION along the channels, RESHAPE, PAD, STRIDED_SLICE (cutting off the first rows or taking the last one), and functions of one input such as PReLU, sigmoid and tanh.

**Models that are not causal** (MatchboxNet, for example) can compute the whole window again in every hop: a 1.3-second window takes only 1.5 ms on 8×8, still much faster than real time.

## 4. Measurements

At an assumed 100 MHz, taking the **slowest hop**. Load = compute time ÷ hop length; it has to stay below 100%. All output is bit-exact with offline inference.

### Speech separation network `convtasnet_causal`

91 layers, 24 DW + PW blocks, dilation 1–128, 0.28 M parameters. 1 frame = 16 samples = 1 ms.

| Per hop | 8×8 | Four 16×16 |
|---|---|---|
| 1 ms (16 samples) | 0.74 ms (74%) | 0.46 ms (46%) |
| 2 ms (32 samples) | 0.82 ms (41%) | 0.48 ms (24%) |
| 4 ms (64 samples) | 0.97 ms (24%) | 0.54 ms (13%) |
| 10 ms (160 samples) | 1.41 ms (14%) | 0.67 ms (7%) |
| 20 ms (320 samples) | 2.11 ms (10%) | 0.84 ms (4%) |

**Effect of DRAM and of where the constants are** (load of the same network):

| Condition | 8×8, 4 ms | 8×8, 10 ms | Four 16×16, 4 ms | Four 16×16, 10 ms |
|---|---|---|---|---|
| Latency of 40 cycles (baseline) | 24% | 14% | 13% | 7% |
| Latency of 200 cycles | 32% | 17% | 24% | 12% |
| All constants stay in DRAM | 35% | 18% | 17% | 8% |
| Random DRAM timing | 38% | 22% | 32% | 16% |

- Each buffer of four 16×16 is only 256 KB, which holds just 56% of the constants (348 KB); the 512 KB of 8×8 holds them all. This is one reason why a large array has a limited advantage with small hops.
- The time per hop is almost constant, varying by no more than about 1% (with fixed DRAM timing).

### Other networks

| Network | 1 frame | Per hop | 8×8 | Four 16×16 |
|---|---|---|---|---|
| `tcn_seq256` | 1 feature row (10 ms) | 10 ms | 0.28 ms (2.8%) | 0.08 ms (0.8%) |
| `tcn_seq256` | 1 feature row (10 ms) | 40 ms | 0.36 ms (0.9%) | 0.10 ms (0.2%) |
| `dstcn_causal` | 2 feature rows (20 ms) | 20 ms | 0.27 ms (1.3%) | 0.12 ms (0.6%) |
| `dstcn_causal` | 2 feature rows (20 ms) | 80 ms | 0.38 ms (0.5%) | 0.18 ms (0.2%) |
| `unet1d_causal` | 64 samples (4 ms) | 4 ms | 1.23 ms (30.9%) | 0.53 ms (13.2%) |
| `unet1d_causal` | 64 samples (4 ms) | 16 ms | 2.02 ms (12.6%) | 0.67 ms (4.2%) |

- `tcn_seq256`: TCN classifier, 256 steps × 16 features. `dstcn_causal`: separable TCN, kernel length 9–17, dilation 1–8. `unet1d_causal`: 1-D U-Net that works directly on the waveform.
- The weights of these networks are random. They show that the networks run, that the results are correct and how fast they are, **but say nothing about accuracy**.

## 5. Design advice

1. **Process 4–10 frames per hop.** On 8×8, a hop of the speech network takes 74% at 1 ms, 24% at 4 ms and 14% at 10 ms.
2. **Make the constants fit in the buffer** (within 3/4 of `KB`). For a 4 ms hop on 8×8, the load is 35% with the constants in DRAM and 24% with them on the chip. A larger buffer also costs fewer LUTs and DSPs than a larger array.
3. **The number of layers matters more than the number of MACs.** On 8×8, a 1×1 convolution from 128 to 64 channels takes about 1,500 cycles for 1 frame and only about 2,800 for 10, because about 1,000 of them move the weights into the array. For the same amount of computation, a wide and shallow network is faster.
4. **A short kernel with a large dilation is cheap; a long kernel costs more.** For a single depthwise layer on 8×8 with 4 frames per hop, going from dilation 1 to 64 with a kernel length of 3 is only 14% slower, while going from dilation 1 to 4 with a kernel length of 9–16 is 65% slower. The larger the dilation, the more DRAM the history takes.
5. **Evaluate with conservative DRAM conditions first.** On a ZCU102 that shares its DDR4 with Linux, the latency is longer than 40 cycles and varies. Leave at least half of the time as a margin.

## 6. Not verified or not done yet

- **Clock speed and real hardware:** 100 MHz is an assumption. Nothing has been synthesized with Vivado or run on a board.
- **Host CPU time:** the numbers above cover only the NPU and DRAM. For the time including the work of a Cortex-A53 or Cortex-R5, interrupts and scheduling, see [npu_firmware.md](npu_firmware.md) (simulated; there are no measurements on real hardware yet).
- **Feature extraction** (FFT, mel) does not run on the NPU.
- **Models that look a few frames ahead** cannot be converted at present.
- **The fixed cost can still be reduced:** vision models can already keep data on the chip between layers (`npu_fuse.h`, see [npu_coprocessor.md](npu_coprocessor.md) section 6), but streaming inference does not use this yet, and its data still goes through DRAM.

## 7. Running it again

```bash
make npu-stream                                   # 4 networks and 2 special cases, compared bit for bit with offline results
make npu-stream N=16 CORES=4 KB=256 XB=16         # another size, about 3 minutes
RATE=16000 npu_soc/sim/run_stream.sh my_model.tflite 4 10     # your own model: 4 and 10 frames per hop
```

Your own model needs a test input file with the same name and the extension `.in` beside it; `npu_soc/model/make_inputs.py` can generate it. The environment variable `COP_LATENCY=200` changes the DRAM latency, `COP_RANDOM=1` uses random timing, and `FAULTS=25` makes 25% of the hops fail and repeats them.
