# Real applications: hand tracking, joint mapping, a 1 kHz time-series network, ECG

Audience: hardware and software engineers who want to use `npu_cop` in real-time applications. Date: 2026-12-25.

**Requirements:** no frame may be dropped (section 2 shows the error caused by a single dropped frame). The board has not been chosen yet; the ZCU102 is the minimum.

Real applications were run on the RTL simulation of `npu_cop` to answer one question: **can vision at 60 FPS ("slow thinking") and 1 kHz control ("fast action") run at the same time?**

**Conclusions**

1. **As far as NPU time is concerned, yes, but it takes two NPUs of different sizes.** Vision uses four 16×16 and control uses one 8×8. On a shared NPU, a single vision command list would occupy it for several ms, far longer than the 1 ms control period. When both NPUs compete for one DRAM, the slowest control step takes 0.20 ms, and 0.36 ms in the worst case (section 5).
2. **The NPU part no longer drops frames.** A frame that has to find the hand again runs palm + landmark, which now takes 12.1 ms in total (25.4 ms before); a frame is 16.7 ms. This was achieved by keeping data on the chip between layers. An ordinary tracking frame takes 4.3 ms. With Linux and the operations on the CPU included (simulated Cortex-A53, [npu_firmware.md](npu_firmware.md) section 2), the figures are 13.6 ms and 4.6 ms. Cropping, the INT16 tail and the QP on the ARM have not been measured, so it is still uncertain whether the whole pipeline reaches 60 FPS.
3. **Do not use an MLP for joint mapping yet.** The prototype takes only 0.08 ms on the NPU, but the pinch success rate falls from 93% to about 50%. Offline replays show that at 60 FPS it is fast enough to run the existing QP with 1 step per frame, with a pinch rate of 90.8%.
4. **A 1 kHz time-series network needs only 0.14 ms of every 1 ms on 8×8.** With the worst DRAM timing it takes 0.31 ms, which still meets the deadline (section 4). Only speed was evaluated here.
5. **All 5 ybc models for ECG run on the NPU.** For R-peak detection we recommend the U-Net over the LSTM: the accuracy is similar, and the NPU time differs by a factor of more than 400. Almost all missed heartbeats come from the 3 mV amplitude threshold, not from the model (section 6).
6. **ECG is a light load for the NPU** (less than 1% with the U-Net), but the present classification features use the next 30 beats, so real-time use needs retraining.

All NPU times are cycle counts from RTL simulation, converted with an **assumed clock of 100 MHz**. They include DRAM transfers (40 cycles of read latency) but **not the CPU, the camera or image cropping**. Nothing has been through Vivado or run on a board yet.

## 1. Where the requirements come from

The example is vision-based teleoperation of the ROBOTIS HX5-D20 dexterous hand ([hx5-d20-teleop](https://github.com/zhewei11/hx5-d20-teleop)):

| | Period | Contents |
|---|---|---|
| Slow thinking | 16.7 ms (60 FPS) | Crop → landmark (palm first if the hand was lost) → filter → mapping/QP → 20 target angles |
| Fast action | 1 ms (1 kHz) | Read feedback → compute → send commands; Protocol 2.0 occupies the bus for about 0.48 ms each time |

It currently runs at 30 FPS. If it were simply switched to 60 FPS, frames that have to detect the hand again would be dropped, and the QP could not keep up either.

## 2. Hand tracking (MediaPipe Lite, INT8)

These are the landmark and palm models of MediaPipe Hands Lite, converted fully to INT8. Their output is bit-exact with TFLite Micro.

| Configuration (share of the ZCU102's LUTs) | landmark | palm | Tracking frame, share of 16.7 ms | Frame that finds the hand again: palm + landmark |
|---|---|---|---|---|
| 8×8 (7%) | 33.0 ms | 69.4 ms | 198%, too slow | 102.4 ms, too slow |
| One 16×16, 512 KB (15%) | 12.0 ms | 25.5 ms | 72% | 37.5 ms, too slow |
| Two 16×16, 512 KB each | 6.7 ms | 13.6 ms | 40% | 20.3 ms, too slow |
| **Four 16×16, 256 KB each (53%)** | **4.3 ms** | **7.8 ms** | **26%** | **12.1 ms (73%), fast enough** |

The 12.1 ms of four 16×16 corresponds to a minimum clock of about **73 MHz**, compared with 153 MHz before the change. When the DRAM read latency rises from 40 to 200 cycles the time is 12.4 ms, and at 400 cycles it is 14.0 ms.

### Why no frame may be dropped

Teleoperation recordings were replayed (139,968 frames) to see how far the fingers move within one frame (33 ms, the gap left by one dropped frame at 60 FPS). When an image is dropped, the fingertip command lags by about half of that distance:

| | 95% of the frames are within | 99% | Maximum |
|---|---|---|---|
| Additional fingertip error | About 9 mm | About 13 mm | About 20 mm |

In 14.4% of the frames the additional error is 5 mm or more, while a pinch tolerates only about 1 mm. Dropping even one frame is therefore not acceptable.

### How 25.4 ms became 12.1 ms

| Improvement | Explanation |
|---|---|
| Data stays on the chip between layers | Each array is always responsible for the same rows, and the next layer reads directly from the buffer; only the rows at the boundaries go through DRAM. DRAM traffic for the two models falls from 39.1 MB to 5.1 MB |
| Boundary rows first | The other arrays wait only for the boundary, so it is computed and sent first while the array carries on with the middle |
| Large tensors that do not fit are cut into strips | The expansion convolution and the depthwise convolution after it take turns computing a few rows each |
| The 3-channel input of the first layer | The kernel columns are folded into channels, which keeps the multipliers fully used |
| Bilinear upsampling | One job per phase, also kept on the chip |
| PReLU | The slope table is reused in a loop inside the hardware (a new job flag), so a whole tile is one job |

The compute units are now busy 85–87% of the time (45% for landmark before the change).

### Host work: the command list is scheduled only once

Scheduling itself takes time: about 1.8 ms for the two models on this Mac, and several times longer on a Cortex-A53, enough to cancel out what was saved. A model performs the same operations at the same addresses in every frame, so the driver saves the list from the first scheduling (`npu_replay`) and afterwards just sends it again:

| On this Mac, per frame | landmark | palm |
|---|---|---|
| Scheduled again every time | 0.51 ms | 1.26 ms |
| **Saved list sent again** | **0.03 ms** | **0.11 ms** |
| Before the change (layer by layer) | 0.12 ms | 0.22 ms |

The first frame still has to be scheduled, so run palm and landmark once each at startup as a warm-up. Measured with Linux on the simulated Cortex-A53, the first frame takes 21.0 and 9.5 ms and every later frame 9.0 and 4.6 ms, of which the NPU accounts for 7.8 and 4.3 ms.

### Two more places where frames can be lost, unrelated to NPU speed

1. **The frame in which the hand is lost has no output in the first place.** The usual MediaPipe flow returns "no hand" as soon as the landmark confidence is too low, and runs palm only in the next frame. However fast the NPU is, that frame has no coordinates. There are two ways to change this:
   - Redo the work within the same frame: landmark → palm → landmark, 16.4 ms in total. That leaves almost no margin at 100 MHz; the clock should be above 120 MHz to be safe.
   - **Run palm first in every frame** and use it to check the tracking box before landmark: a constant 12.1 ms per frame, without sudden long frames. This is what we recommend, but its tracking quality and power have not been evaluated yet.
2. **How images are queued.** There should be a queue of 1–2 frames between the camera and the NPU, instead of discarding images while the NPU is busy. Even if a stage occasionally takes longer than 16.7 ms, the image is then only late, not lost. The stages (cropping, NPU, tail, QP) have to run in parallel, each in less than 16.7 ms.

**Accuracy limit:** with landmark entirely in INT8, the error of the 3D coordinates grows noticeably. The last 4 operations (1×1 convolution, depthwise convolution, mean, and the fully connected layer for the 3D coordinates; about 4.0 M multiply-accumulates or 2.8% in total) need higher precision. `npu_cop` only has INT8, so the ARM has to compute this part in floating point. A rough estimate is 2–4 ms on one Cortex-A53; **this has not been measured**. The 2D coordinates are not affected.

## 3. Joint mapping: MLP and QP

The bottleneck today is the QP (quadratic program) for the thumb, measured at 16.1 ms per frame. The experiment used the QP as the teacher: the answers for 39 recordings with 147,026 frames were recalculated offline, and an MLP was trained to imitate them. The test uses 6 recordings that the MLP has not seen, and the metrics come from the code in hx5-d20-teleop.

9,000 frames, 3,850 of them pinching:

| Method | Touches the finger to be pinched | Frames where fingers penetrate each other by more than 1 mm | Thumb tip distance from the present QP (mean) |
|---|---|---|---|
| Today: 30 FPS, 3 steps per frame | 93.0% | 0% | — |
| 30 FPS, 1 step per frame | 86.1% | 1.9% | 4.0 mm |
| **60 FPS, 1 step per frame** | **90.8%** | **0.2%** | **2.1 mm** |
| MLP (114 K parameters) | 45–50% | 15–17% | 12–13 mm |
| MLP guesses first, QP corrects with 1 step | 62–65% | 15–18% | 8–9 mm |

- **The MLP is not good enough, and the hardware is not the reason.** INT8 and floating point have the same error. A larger network, adding the previous frame's state, and a higher weight on the pinch error all brought no clear improvement. The QP's answer depends on the path it has taken and on the collision limits, which cannot be learned from the current hand shape alone.
- **With 1 step per frame, the QP can run at 60 FPS.** On this Mac the median falls from about 14 ms to about 5 ms, and the slowest 1% takes about 9 ms. The 60 FPS images were interpolated from 30 FPS recordings, and this **has not been tried on a real hand**. Before using it, go through the hand project's own safety tests.
- **Changing the QP alone is not enough.** MediaPipe takes 8.9, depth 4.5 and the controller 2.0 ms at present. With about 5 ms for the QP the total is still about 20 ms, more than 16.7 ms. MediaPipe has to run in parallel with the rest or move to the NPU. All of these are times on a Mac. **How long the QP, depth and controller take on the Cortex-A53 of a ZCU102 has not been measured.** We expect it to be slower than the Mac, and this is the largest unknown for the whole pipeline at 60 FPS.
- **NPU time of the MLP:** 0.08 ms on 8×8 with 25 K parameters and 0.33 ms with 114 K. If a better training method turns up later, the hardware will not stand in the way.

## 4. A 1 kHz time-series network

The control loop has to finish one computation every 1 ms. This section only looks at whether the NPU is fast enough, measured with a causal time-series network of about 26 K parameters. The network is not in the repository.

| Compute time of one step every 1 ms | 8×8 | Four 16×16 |
|---|---|---|
| DRAM read latency of 40 cycles | **0.14 ms (14%)** | 0.08 ms |
| 10 times the DRAM latency | 0.29 ms | — |
| Random DRAM timing (slowest step) | 0.31 ms | — |

The output is bit-exact with TFLite Micro computing the whole sequence at once. Together with the 0.48 ms that feedback and commands occupy the bus, about 0.2–0.4 ms of the same 1 ms is left for the controller. The controller's time on a Cortex-R5 has not been measured yet. The operating system, driver and cache maintenance take about 8 µs on the R5, or about 21 µs on a busy system ([npu_firmware.md](npu_firmware.md) section 3).

For how streaming inference works, what it requires of a model, and the commands to measure your own network, see [npu_realtime.md](npu_realtime.md).

## 5. Configuration with two NPUs

Nothing can be inserted in the middle of an NPU command list, so a fast task has to wait for as long as the longest list of the slow task. Now that data stays on the chip, one list covers many layers and takes longer:

| Running | Longest list on four 16×16 |
|---|---|
| landmark | 4.2 ms |
| palm | **5.9 ms** |

In addition, the weights of the control network should stay in the on-chip buffer all the time, where a vision model sharing the NPU would overwrite them. We therefore recommend separate NPUs:

| | Slow thinking | Fast action |
|---|---|---|
| NPU | Four 16×16 | One 8×8 |
| Processor | Cortex-A53 + Linux | Cortex-R5 + FreeRTOS, which avoids Linux's jitter. Both firmwares are written, see [npu_firmware.md](npu_firmware.md) for the comparison, and so is the link that carries the targets to the 1 kHz loop, see [npu_link.md](npu_link.md) |
| Work | Hand tracking, QP, ECG | Time-series network, control, sending commands |
| Time used | 4.3/16.7 ms, or 12.1/16.7 ms when finding the hand again | 0.14–0.31/1 ms |
| LUT / BRAM / DSP of the ZCU102 | 53% / 49% / 51% | 7% / 17% / 4% |

Together this is about 60% of the LUTs, 66% of the BRAM and 55% of the DSPs (Yosys estimate, without the DDR controller and the interconnect; LUT use is on the high side, and the clock speed will only be known after Vivado). Both NPUs are the same RTL with different parameters.

### Both accessing DRAM at the same time

The RTL of both NPUs was connected to one DRAM model and simulated together (`make npu-two`): the vision NPU runs palm without stopping, while the control NPU runs the time-series network of section 4 at a fixed period. The table shows the **slowest of 40 steps** on the control NPU, in ms (100 MHz). The test computes a step every 0.25 ms, more often than the real 1 ms, so that the two NPUs collide more often.

| Available DRAM bandwidth | Control alone | First come, first served | Taking turns | Control has priority |
|---|---|---|---|---|
| 12 GB/s | 0.142 | 0.144 | 0.142 | 0.142 |
| 3.2 GB/s | 0.142 | 0.162 | 0.144 | 0.144 |
| 1.6 GB/s | 0.143 | 0.201 | 0.159 | 0.146 |
| **Worst neighbor** (the large NPU only moves data and computes nothing), 3.2 GB/s | 0.142 | 0.251 | 0.146 | 0.144 |
| **Worst neighbor**, 1.6 GB/s | 0.143 | **0.360** | 0.163 | 0.146 |

- **1 kHz meets its deadline:** 0.20 ms at most next to a real vision model, and only 0.36 ms next to the worst neighbor, both below 1 ms.
- **The vision NPU is hardly affected:** a frame is at most 0.7% slower than when it runs alone.
- **With plenty of DRAM bandwidth, any arbitration works.** When bandwidth is tight, giving the control NPU priority works best. The DDR controller of a Zynq can set priorities for its ports.
- Only the two NPUs compete here. A real system also has the ARM, a camera and a display, and this has not been verified with a real DDR4 controller, so leave a margin.

**Running palm and landmark in turn from the same program:** the review on 2026-12-25 found that the old driver crashed when a second model was loaded. This is fixed and now part of the regular tests ([npu_coprocessor.md](npu_coprocessor.md) section 8).

## 6. ECG (ybc models)

`ecg/src/ybc` in [QT_ai_assistant](https://github.com/zhewei11/QT_ai_assistant) has 5 models. All were converted to INT8 and run on the NPU, and at both sizes the output is bit-exact with TFLite Micro. The test data is MIT-BIH: calibration uses only 11 records of the training set (DS1), and accuracy uses the 22 records of the test set (DS2).

**Heartbeat classification (N/S/V, 49,281 beats, beat positions taken from the annotations)**

| Model | Parameters | Accuracy: floating point → INT8 | S sensitivity/precision (INT8) | V sensitivity/precision (INT8) | Per beat, 8×8 | Four 16×16 |
|---|---|---|---|---|---|---|
| `icentia_mitbih_ds1_finetuned_73_93` (the one the project uses now) | 171 K | 95.87% → 95.87% | 31.8%/58.0% | 90.2%/95.7% | 0.66 ms | 0.26 ms |
| `icentia_only_171431` | 171 K | 91.97% → 91.83% | 66.8%/45.8% | 93.7%/60.0% | 0.66 ms | 0.26 ms |
| `icentia_repvgg_8771` | **8.8 K** | 91.99% → 91.92% | 59.4%/38.6% | 88.7%/63.9% | **0.19 ms** | **0.07 ms** |

- **RepVGG:** the three branches of each block are merged into one convolution, and the floating-point output does not change. The INT8 model is only 17 KB and gives the same decision as the floating-point version for 99.36% of the beats.
- It finds more class S beats but also raises more false alarms: six out of ten beats that it labels S are not S. It was not fine-tuned on MIT-BIH, and neither was the `only` version, so this does not show that the architecture is worse.

**R-peak detection (correct within 150 ms)**

| Model | Sensitivity/precision: floating point | INT8 | NPU time per second of ECG, 8×8 | Four 16×16 |
|---|---|---|---|---|
| U-Net (`icentia_unet_rpeak_wo_skip`) | 89.48%/98.21% | 89.46%/98.22% | **1.0 ms** (2.04 ms for a segment every 2 seconds) | 0.3 ms |
| Bidirectional LSTM (`ecg2rr/lstm.h5`) | 88.28%/99.32% | 88.12%/98.98% | **437 ms** (a 4-second window every 1 second) | 194 ms |

**We recommend the U-Net for R-peak detection.** The accuracy of the two is similar, but the LSTM takes more than 400 times as long: each segment has 4,000 time steps, every step has to wait for the previous one, and the weights are read from DRAM again each time. A bidirectional LSTM also cannot start until the whole segment has arrived. Pre- and post-processing use the project's own code (`main.py`, `main_unet.py`, `ecg2rr/detector.py`).

**Almost all missed heartbeats are caused by the preprocessing, not by the model.** The project sets a whole second to zero when its amplitude is above 3 mV or below 0.1 mV, and 11.3% of the beats in the test set fall into such seconds (almost all of record 213). Raising only the upper limit from 3 mV to 10 mV, with everything else unchanged:

| U-Net (INT8) | Sensitivity | Precision |
|---|---|---|
| Upper limit 3 mV (now) | 89.46% | 98.22% |
| Upper limit 10 mV | **99.92%** | **99.55%** |

These are results on MIT-BIH. A real device has different noise and gain, so confirm the limit with your own data.

**Going to real time means changing the algorithm, not the hardware:**
- The RR features use the next 30 beats. With past beats only, accuracy falls to 95.30% and **the sensitivity for S falls from 31.8% to 13.3%**, so the model has to be retrained with causal features.
- Each beat needs the waveform up to 0.5 seconds after the R peak. The filter is a zero-phase filter that runs forward and backward; real-time use needs a causal filter instead.
- Class S is weak to begin with (about two thirds are missed), which is a property of the original model. Treat the results as a screening signal, not as a diagnosis.

## 7. Running it again

The data and weights stay in their own projects and are only read here.

```bash
make npu-apps                                    # the models in this document, 8×8, compared bit for bit with TFLite Micro
make npu-apps N=16 CORES=4 KB=256 XB=16          # four 16×16
make npu-two                                     # one NPU for vision and one for 1 kHz control, sharing one DRAM, about 4 minutes
make npu-stream                                  # 4 real-time networks, streaming inference (npu_realtime.md)
```

The models are in `build/npu/apps/`. To produce them again:

| Step | Program (`npu_soc/apps/`) |
|---|---|
| ECG: MIT-BIH → inputs, labels, floating-point answers, weights | `ecg_data.py` (with the ECG project's Python environment) |
| ECG: rebuild, INT8, accuracy | `make_ecg.py`, `write_input.py`, `ecg_causal.py` (TensorFlow) |
| ECG: the LSTM model for R peaks | `ecg_lstm.py` (the ECG project's environment to prepare the data, TensorFlow to convert) |
| QP teacher: one file per recording | `retarget_teacher.py` (use a **copy** of the hand project, because its tools write a cache) |
| MLP: training, INT8 | `train_retarget.py` (TensorFlow) |
| Comparison of QP and MLP | `retarget_eval.py` |

The two INT8 hand models and the time-series network of section 4 are not in this repository. Without the hand models, `npu-two` cannot run, and `npu-apps` and `npu-cop-shared` run only the models that are in the folder; the other `make npu-*` targets are not affected. By default, the control network of `npu-two` is the public `dstcn_causal` with one step every 1 ms, so its numbers differ from the table in section 5. Use `CONTROL=` and `PERIOD=` to select your own network and period. For the hand models, convert MediaPipe's `hand_landmark_lite.tflite` and `palm_detection_lite.tflite` fully to INT8 yourself and put them in `build/npu/apps/`; `npu_soc/model/make_inputs.py` generates the inputs.
