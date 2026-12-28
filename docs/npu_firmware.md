# Linux and RTOS firmware compared: what changes when running models

Audience: firmware and system engineers who have to decide which operating system controls `npu_cop`.

**Status (2026-12-27):** both firmwares are written. They run the same models, and the output is bit-exact with the PC version. There is no board, so everything runs on a **simulated ZCU102**: the operating systems are the real Linux 6.18 and FreeRTOS 11.3.3, and the NPU is the real circuit (RTL). Only the processor's time is an estimate; section 7 explains how accurate it is.

## Conclusion

**Use both, each with its own NPU: Linux on the Cortex-A53 for vision and large models, FreeRTOS on the Cortex-R5 for 1 kHz control.** This combination has already run together in simulation, with correct output on both sides.

| Question | Result |
|---|---|
| Which one runs models faster? | **They are almost the same.** On the same A53, Linux takes only 0–4% longer than FreeRTOS (8×8) or 0–13% longer (four 16×16, where everything above 5% is either a small model under 2 ms or ViT) |
| How much does the processor matter? | **Far more than the operating system.** The same model takes 1.0–2.1 times as long on the R5 as on the A53 (8×8), or 1.1–5.9 times as long (four 16×16). The gap is largest for models with a lot of CPU work: transformers, TCNs and LSTMs. Hand tracking at 60 FPS meets its deadline on the A53, with about 3 ms left for cropping and the QP; on the R5 it would drop frames |
| Is 1 kHz on time? | **Both meet the deadline, and the RTOS is much steadier.** The slowest of 4,000 consecutive steps on a busy system: 295 µs for FreeRTOS on the R5, 339 µs for PREEMPT_RT Linux, 742 µs for standard Linux |
| What goes wrong most easily? | **Connect the NPU to an HPC port, and give the vision program real-time priority.** On an HP port, which is not cache-coherent, a transformer on Linux is 3 times slower. At normal priority on a busy system, the slowest hand-landmark frame goes from 4.9 to 9.7 ms |

**If you want to maintain only one:** choose PREEMPT_RT Linux. In simulation it also meets the 1 kHz deadline, but its worst case has to be measured on a board over a long time before you can rely on it for 1 kHz control. FreeRTOS alone is not recommended, because you would have to port most of the camera, network and file system support yourself.

## 1. What was compared

| | Linux | FreeRTOS, Cortex-A53 | FreeRTOS, Cortex-R5 |
|---|---|---|---|
| Processor | 4 Cortex-A53 cores, 1.2 GHz, 64-bit | One of those cores | Cortex-R5F, 500 MHz, 32-bit |
| Cache | 32 KB per core, 1 MB shared L2 | Same | 32 KB, no L2; plus 128 KB of dedicated memory (TCM) |
| Cache coherency with the NPU | Handled by hardware (HPC port) | Handled by hardware (HPC port) | The firmware has to maintain the cache itself |
| Version | 6.18.71, standard and PREEMPT_RT | V11.3.3 | V11.3.3 |

The middle column is a control: it uses the same processor as Linux, so the only difference left is the operating system. The right-hand column is the RTOS configuration you would actually use on a ZCU102, because all four A53 cores usually belong to Linux.

The application, the NPU driver and TFLite Micro are **the same source code** in all three. Only the layer underneath differs (section 6). FreeRTOS was chosen because it has official ports for both the Cortex-R5 and the Cortex-A53.

All times below assume that the NPU runs at 100 MHz.

## 2. Running models: time per frame

Time is measured from the input being in place to the output being finished. It includes the NPU, the operating system and the operations on the CPU (softmax and layer normalization, for example). The unit is ms, and the first two warm-up frames are not counted. On all four systems, the output of every model is bit-exact with the PC version.

**8×8 (64 MACs)**

| Model | Lists | NPU alone | Linux, A53 | FreeRTOS, A53 | Extra on Linux | FreeRTOS, R5 | R5 relative to A53 |
|---|---|---|---|---|---|---|---|
| ECG heartbeat classifier CNN | 6 | 0.65 | 0.76 | 0.73 | +3.9% | 1.26 | 1.73 |
| Keyword spotting DS-CNN | 4 | 0.67 | 0.76 | 0.73 | +3.7% | 1.08 | 1.47 |
| Person detection (MobileNetV1 0.25) | 4 | 1.97 | 2.11 | 2.09 | +1.2% | 2.82 | 1.35 |
| ECG R-peak U-Net | 10 | 2.03 | 2.22 | 2.17 | +2.2% | 3.41 | 1.57 |
| TCN, 256 steps | 33 | 7.38 | 8.16 | 7.96 | +2.6% | 16.3 | 2.05 |
| MobileNetV3-Small 224 | 50 | 20.9 | 21.9 | 21.7 | +1.2% | 26.6 | 1.23 |
| Time-series transformer | 63 | 19.0 | 24.3 | 23.8 | +1.8% | 40.6 | 1.70 |
| Hand landmarks | 6 | 33.0 | 33.3 | 33.3 | +0.2% | 35.0 | 1.05 |
| MobileNetV2 224 | 6 | 63.3 | 63.6 | 63.6 | +0.1% | 65.9 | 1.04 |
| ViT-Tiny 96 | 333 | 57.6 | 67.2 | 65.7 | +2.3% | 105 | 1.60 |
| Palm detection | 10 | 69.3 | 70.6 | 70.5 | +0.1% | 76.2 | 1.08 |
| U-Net 96 | 13 | 76.9 | 77.3 | 77.2 | +0.1% | 79.1 | 1.03 |
| U-Net (MobileNetV2 backbone) 128 | 25 | 114 | 115 | 115 | +0.1% | 120 | 1.04 |
| YOLOv8n 320 | 76 | 212 | 218 | 217 | +0.2% | 241 | 1.11 |
| ECG R-peak LSTM | 4,004 | 421 | 607 | 586 | +3.5% | 1,155 | 1.97 |
| ResNet-50 224 | 13 | 691 | 691 | 691 | +0.0% | 696 | 1.01 |

**Four 16×16 (1,024 MACs)**

| Model | Lists | NPU alone | Linux, A53 | FreeRTOS, A53 | Extra on Linux | FreeRTOS, R5 | R5 relative to A53 |
|---|---|---|---|---|---|---|---|
| Keyword spotting DS-CNN | 4 | 0.13 | 0.21 | 0.19 | +13% | 0.54 | 2.82 |
| ECG heartbeat classifier CNN | 6 | 0.25 | 0.36 | 0.33 | +11% | 0.91 | 2.78 |
| Person detection (MobileNetV1 0.25) | 4 | 0.53 | 0.66 | 0.64 | +4.2% | 1.40 | 2.21 |
| ECG R-peak U-Net | 10 | 0.55 | 0.73 | 0.68 | +8.0% | 1.98 | 2.92 |
| TCN, 256 steps | 33 | 1.19 | 1.94 | 1.77 | +9.2% | 10.4 | 5.86 |
| Hand landmarks | 6 | 4.31 | 4.61 | 4.56 | +1.0% | 6.21 | 1.36 |
| MobileNetV3-Small 224 | 50 | 5.85 | 6.89 | 6.63 | +3.9% | 11.7 | 1.76 |
| MobileNetV2 224 | 6 | 8.46 | 8.82 | 8.77 | +0.6% | 10.8 | 1.23 |
| Palm detection | 10 | 7.80 | 8.99 | 8.90 | +1.0% | 14.2 | 1.60 |
| U-Net 96 | 13 | 8.63 | 9.03 | 8.95 | +0.8% | 10.9 | 1.22 |
| Time-series transformer | 63 | 5.30 | 11.0 | 10.6 | +4.0% | 29.0 | 2.73 |
| U-Net (MobileNetV2 backbone) 128 | 25 | 16.0 | 17.1 | 16.9 | +1.0% | 21.8 | 1.29 |
| ViT-Tiny 96 | 333 | 16.5 | 27.7 | 25.6 | +8.2% | 70.0 | 2.73 |
| YOLOv8n 320 | 76 | 26.2 | 31.9 | 31.5 | +1.5% | 55.3 | 1.76 |
| ResNet-50 224 | 14 | 67.4 | 68.1 | 67.9 | +0.2% | 73.0 | 1.07 |

- "Lists" is the number of times per frame that the NPU is called. Each time, the CPU has to send the commands, wait for the interrupt and carry on.
- The LSTM is missing from the second table. It calls the NPU 4,004 times per frame for a tiny amount of work each time, so a larger NPU hardly helps, and it was measured only at 8×8.
- **The faster the NPU, the larger the share of the operating system and the CPU.** This is why the differences are larger in the second table.
- **A large NPU does not suit the R5.** The TCN takes 10.4 ms on the R5, of which the NPU computes for only 1.19 ms. The rest is spent waiting for the R5.
- The first frame has to schedule the work and is much slower: palm detection takes 21.0 ms on Linux and 60.1 ms on the R5. Run one warm-up frame after startup.
- PREEMPT_RT Linux differs from standard Linux by less than 4%, so it is not listed separately.

### Hand tracking at 60 FPS: only the A53 is fast enough

When a frame has to find the hand again, palm detection and hand landmarks run one after the other, and a frame has only 16.7 ms (four 16×16):

| | Linux, A53 | FreeRTOS, A53 | FreeRTOS, R5 |
|---|---|---|---|
| Both models together | 13.6 ms | 13.5 ms | **20.4 ms, drops frames** |
| Left for cropping, the INT16 tail and the QP | 3.1 ms | 3.2 ms | Nothing |

There is not much time left, so work such as the QP has to run on another A53 core at the same time. How long these parts take on an A53 has not been measured yet.

### Where the time goes

| Model | Processor | NPU | Cache maintenance | Operating system | CPU operations | Total |
|---|---|---|---|---|---|---|
| Hand landmarks | Linux, A53 | 4.31 | – | 0.04 | 0.26 | 4.61 |
|  | FreeRTOS, A53 | 4.31 | – | 0.01 | 0.23 | 4.56 |
|  | FreeRTOS, R5 | 4.31 | 0.33 | 0.02 | 1.55 | 6.21 |
| Time-series transformer | Linux, A53 | 5.30 | – | 0.46 | 5.28 | 11.0 |
|  | FreeRTOS, A53 | 5.30 | – | 0.16 | 5.15 | 10.6 |
|  | FreeRTOS, R5 | 5.30 | 2.34 | 0.20 | 21.1 | 29.0 |

(Four 16×16, in ms.)

- **The operating system's share is small.** Each NPU call costs about 7 µs extra on Linux, about 2.5 µs on FreeRTOS on the A53 and about 3 µs on the R5. A frame usually makes between a few and a few dozen calls. The LSTM is the exception: with 4,004 calls per frame, Linux takes about 16 ms longer.
- **On the same A53, the CPU operations are also slightly slower on Linux,** because the kernel code that runs at every sleep and wake-up pushes other data out of the L1 cache.
- **The R5 is slow because of the CPU operations.** The same work takes 4–15 times as long as on the A53: the clock is less than half as fast, there is no L2 cache, and reading DRAM is slower too. The more CPU work a model has, the larger the gap.

### Three settings that matter more than the choice of operating system (Linux)

**1. Connect the NPU to an HPC port of the ZCU102.** Hardware keeps an HPC port cache-coherent, but not an HP port. With an HP port, Linux makes the NPU's buffers uncached, so every CPU access goes to DRAM:

| Model | NPU | HPC port | HP port | HP relative to HPC |
|---|---|---|---|---|
| Keyword spotting DS-CNN | 8×8 | 0.76 ms | 0.86 ms | 1.1 |
| TCN, 256 steps | 8×8 | 8.16 ms | 12.0 ms | 1.5 |
| Time-series transformer | 8×8 | 24.3 ms | 75.4 ms | **3.1** |
| Hand landmarks | Four 16×16 | 4.61 ms | 5.58 ms | 1.2 |

**2. Give the vision program real-time priority (`NPU_RT=1`).** At normal priority on a busy system, other work gets in ahead of the program. The table shows hand landmarks on four 16×16 while four other programs keep the CPUs busy:

| | Median per frame | Slowest frame |
|---|---|---|
| Normal priority | 4.8 ms | **9.7 ms** |
| Real-time priority | 4.9 ms | 4.9 ms |
| Real-time priority, PREEMPT_RT | 4.8 ms | 4.8 ms |

As calculated above, a frame that has to find the hand again has only about 3.1 ms to spare, so a single interruption like this drops a frame.

**3. Poll first, then sleep.** With `NPU_POLL_US=1000`, the driver watches the NPU for 1 ms and sleeps only if the NPU is not done by then. The extra time per call drops from about 7 µs to about 3 µs, the same as FreeRTOS. One LSTM frame goes from 607 to 589 ms. The cost is that waiting occupies a CPU, so this is off by default.

## 3. The 1 kHz loop: is it on time?

The test is `dstcn_causal` on 8×8, a TCN that computes one step at a time. Every 1 ms a timer wakes the program, which puts in one step of new data, calls the NPU and reads the result. Each case runs 500 steps, and there is also a long test of 4,000 steps under load. "Under load" means that lower-priority work constantly copies memory and tasks wake each other up; on Linux it also reads and writes files and creates processes.

| System | Timer wake-up latency, no load | Under load | Step finished, no load | Under load |
|---|---|---|---|---|
| Linux, A53 | 3.7/7.5 | 30.4/144 | 281/289 | 326/**762** |
| Linux, A53, own core | 4.7/11.1 | 33.9/55.9 | 283/290 | 324/**349** |
| Linux PREEMPT_RT, A53 | 3.5/5.7 | 30.6/38.2 | 281/292 | 321/**341** |
| Linux PREEMPT_RT, A53, own core | 4.9/8.3 | 38.1/53.2 | 283/296 | 313/**351** |
| FreeRTOS, A53 | 1.9/2.8 | 3.4/4.3 | 275/276 | 280/**280** |
| **FreeRTOS, R5** | 2.0/2.0 | 2.9/3.3 | 278/283 | 295/**295** |

In µs, median/maximum. **No step took longer than 1 ms**, and the NPU alone accounts for about 270 µs.

- **Without load there is little difference.**
- **Under load, FreeRTOS is hardly affected, while Linux shows jitter.** This is the long test of 4,000 steps, measured from the timer to the result being available:

| System | Median | 99% | 99.9% | Slowest step | Over 1 ms |
|---|---|---|---|---|---|
| Linux, A53 | 324 | 403 | 532 | **742** | 0 |
| Linux, A53, own core | 325 | 349 | 356 | **360** | 0 |
| Linux PREEMPT_RT, A53 | 324 | 333 | 336 | **339** | 0 |
| Linux PREEMPT_RT, A53, own core | 313 | 342 | 351 | **352** | 0 |
| **FreeRTOS, R5** | 295 | 295 | 295 | **295** | 0 |

(In µs.)

- **The worst case of standard Linux varies:** the slowest step in three tests was 469, 762 and 742 µs, so it should not be used for 1 kHz control as it is. PREEMPT_RT, or a core reserved for the control program, makes it much steadier (slowest step 339–360 µs).
- **PREEMPT_RT meets the 1 ms deadline in simulation, but this is not a guarantee.** The test covers only 4 seconds, without real drivers for a network or a camera. On the R5 nothing else is running, so its worst case is easier to control.

**On the R5, record the command list first.** The commands are the same in every step, so the driver can write them once at startup (`stream_record()`) and then only send them again every 1 ms. This cuts a step on the R5 from 564 to 278 µs, and on the A53 from 356 to 281 µs (Linux). It costs about 2 MB of memory and about 0.1–0.2 seconds at startup.

**If DRAM is slower:** with the CPU's DRAM read time doubled and the NPU's DRAM latency raised to 5 times, the slowest step is 408 µs on Linux, 392 µs with FreeRTOS on the A53 and 403 µs on the R5, still less than half of 1 ms.

## 4. Both running together

This is the recommended configuration: Linux on the four A53 cores runs hand landmarks on four 16×16, while FreeRTOS on the R5 runs the 1 kHz loop on a separate 8×8. The two real operating systems and the RTL of both NPUs run in the same simulation.

| | On its own | Together | Together, with extra load on Linux |
|---|---|---|---|
| Linux: hand landmarks, average per frame (normal priority) | 4.61 ms | 4.61 ms | 5.27 ms |
| R5: timer wake-up latency, median/maximum | 2.0/2.0 µs | 2.0/2.0 µs | 2.0/2.0 µs |
| R5: step finished, median/maximum | 278/283 µs | 278/283 µs | 278/283 µs |

[npu_link.md](npu_link.md) describes how the two exchange targets, commands and states, and what happens when one of them fails.

The output on both sides is bit-exact, and the speed is almost the same as when each runs on its own. **This only shows that the two can coexist. It does not show that they are unaffected when they compete for DRAM,** because the simulation does not make the processors and the NPUs compete for it. Competition between the two NPUs was tested separately in RTL, see [npu_applications.md](npu_applications.md) section 5: the slowest step of the control NPU goes from 0.14 ms to 0.20 ms.

## 5. Other differences

| | Linux, A53 | FreeRTOS, R5 |
|---|---|---|
| From startup until models can run | About 0.04 seconds after the kernel starts (minimal configuration); several seconds for a normal distribution | About 11 ms, almost all of it the clock self-check at startup (section 6) |
| Image size | Kernel 4.0 MB, NPU driver 15 KB, application 1.6 MB | 0.7 MB in total |
| Where the model is stored | An ordinary file that can be replaced at any time | Loaded into DRAM together with the firmware; changing the model means loading it again |
| Camera, network, file system, display | Drivers already exist | You have to port most of them yourself |
| When the application has a bug | Only that program is terminated; the NPU can only reach its own buffers | No protection, the whole system may crash |
| When the NPU reports an error | An error is returned and the next list runs normally (tested with an address out of range and a timeout) | Same |
| Timeout precision | In steps of 4 ms; a 2 ms limit aborts after about 9–12 ms | A 2 ms limit aborts after about 3 ms |
| Debugging | gdb, perf, system log | JTAG, UART |

FreeRTOS also runs on the A53, but that means giving up one of Linux's cores, or not using Linux at all. It is therefore only a control here.

## 6. How the firmware is written

```
              app.cc: loads models, runs frames and the 1 kHz loop, measures time (same in all three)
        TFLite Micro + NPU operators + npu_cop.c driver + stream.c (same in all three)
  ┌───────────────────────────────┬─────────────────────────────────────────┐
  │ Linux: os_linux.c             │ FreeRTOS: os_freertos.c, bsp.c          │
  │ /dev/npu0 (ioctl, mmap)       │ NPU registers directly, interrupt       │
  │ kernel module npu_cop_drv.c   │ notifies the task; start_a53.S, _r5.S   │
  └───────────────────────────────┴─────────────────────────────────────────┘
```

| | Linux | FreeRTOS |
|---|---|---|
| NPU code (without comments) | Kernel module 269 lines + interface 32 lines + application layer 229 lines | 216 lines |
| Hardware you look after yourself | Device tree 14 lines; Linux handles the rest | Timer, interrupt controller, UART and cache 130 lines; startup code 72 lines (A53) or 112 lines (R5) |
| Which memory the NPU can reach | Only the kernel driver can set this; the hardware blocks wrong addresses from the program | The firmware sets it itself, with no further protection |
| Waiting for the NPU | Sleeps until the interrupt; can poll for a while first | The task is suspended and the interrupt notifies it directly |
| Cache on the R5 | Not applicable | The cache lines that a list uses are cleaned and invalidated before and after each list, according to its contents |

**The R5 does not sleep when idle.** It uses the processor's cycle counter as its clock. The counter may stop during sleep (`wfi`), and time would then run slow ([a measured example, also on a Cortex-R5](https://e2e.ti.com/support/microcontrollers/arm-based-microcontrollers-group/arm-based-microcontrollers/f/arm-based-microcontrollers-forum/399883/tms570lc4357-wfi-clock-couter)). QEMU does not simulate this. The firmware therefore leaves the system idle for 11 ms at startup, checks that the clock and the timer agree, and stops if they do not.

**Using it for your own program:** on Linux, `npu_app <package>` runs a package that contains commands, models and test inputs, packed by `run.py`. To write your own application, follow `run_model()` and `run_loop()` in `app.cc`; both functions work unchanged on either side.

**A simulation that looks fine does not verify the R5's cache handling.** QEMU has no cache, so the results are correct even if cache maintenance is missing, and the error appears only on a board. A separate checker therefore records whether every cache line was maintained according to the rules. All R5 tests have 0 violations, and when 8 of the cache operations were removed on purpose, all 8 were caught.

**When porting or changing the firmware, start with the checking build:** in the version built by `XDEFS=-DOS_ASSERT npu_soc/os/build_freertos.sh`, FreeRTOS checks interrupt priorities, stack overflow and how its functions are called. On an error it stops and prints the file name and line number. The current firmware passes on both processors. Before going back to the normal build, delete `build/os/app/a53` and `r5`, otherwise nothing is recompiled.

## 7. Where the numbers come from and how far to trust them

| Part | Method | Confidence |
|---|---|---|
| Model output, driver behavior | The real operating systems and drivers with the NPU's RTL | High: compared bit for bit |
| NPU time | Cycle-by-cycle RTL simulation | High, but 100 MHz and the DRAM latency (40 cycles) are assumptions |
| Processor time | QEMU executes the real instructions, with an average cost for each class of instruction; the caches, TLB, DRAM and register accesses are modeled as well | Medium: an estimate, not a cycle-accurate simulation |
| Processors and NPUs competing for DRAM | **Not simulated** | Estimated by lengthening the latency, see section 3 |

The processor part was calibrated against published measurements:

| Item | Simulated | Published measurement |
|---|---|---|
| A53 integer performance (Dhrystone) | 2.81 DMIPS/MHz | 3 (TI AM62x) |
| A53 memory latency L1/L2/DRAM | 2.6/15.6/133–151 ns | About 3/20/150 ns (ZCU102) |
| A53 memory copy | About 1,000 MB/s | 887 MB/s (TI AM62x) |
| R5 memory copy (DDR, cached) | 73 MB/s | 65 MB/s (TI TDA4VM) |
| FreeRTOS on the R5, from interrupt to handler | 0.40 µs | About 0.6 µs, including toggling a pin (Zynq UltraScale+) |
| Timer wake-up on Linux PREEMPT_RT | No load: median 4.9, maximum 8.3 µs; under load: 38 and 53 µs | Mode 7 µs, maximum 17 µs (Zynq UltraScale+, isolated core, under load) |

**When reading the numbers:**

- **Ratios are more reliable than absolute values.** The processor time of all three is estimated in the same way, so most errors cancel out.
- **The real worst case will be worse than shown here.** The simulation has no competition for DRAM and no real drivers for a network or a disk, and the longest measurement covers only 4 seconds. In the published measurements above, the R5 also occasionally takes a few µs longer.
- **"Under load" is on the strict side for Linux.** The simulated load flushes the whole shared L2 cache, so timer wake-ups are several times slower than in the published measurements.
- **Linux uses a minimal configuration.** A distribution has a larger kernel and more background programs, so its jitter may be larger.

## 8. What is still needed before running on a board

1. **Hardware connections:** the registers and interrupts of the NPUs have to be reachable from both the A53 and the R5. For the NPU used by the R5, we suggest connecting the registers to `M_AXI_HPM0_LPD` in the low-power domain and changing the address to match. This has not been confirmed in Vivado yet.
2. **Boot settings for the HPC port:** cache coherency needs one register to be written in the boot image, see [npu_coprocessor.md](npu_coprocessor.md) section 9.
3. **Device tree:** apply `npu_cop.dtso` and `r5_link.dtso` (both in `npu_soc/os/linux/`) on top of the ZCU102's own device tree. The second one reserves 512 MB of memory for the R5 and describes the link to it. Both apply to the kernel's tree, but have not been booted on a board.
4. **Loading the R5:** in the simulation QEMU starts it directly. On a board, the FSBL or Linux's remoteproc has to load it. U-Boot uses the same memory by default, see [npu_link.md](npu_link.md) section 7.
5. **Stopping Linux from switching off hardware that the R5 uses:** the R5 uses UART1, TTC0, TTC1 and the PL clock of its NPU.
   - `r5_link.dtso` keeps Linux's drivers away from the serial port and the timers.
   - After startup, Linux turns off clocks that none of its drivers uses. Add the kernel parameter `clk_ignore_unused`, or let the R5 register its use with the PMU firmware.
   - Give the R5's NPU a PL clock of its own, for example `pl_clk1`. If both NPUs share one, removing Linux's NPU driver can stop both, and the R5 hangs at its next access.
6. **Communication between Linux and the R5:** written and tested in the simulation, see [npu_link.md](npu_link.md). Section 7 there lists what it needs on a board.
7. **The application itself:** the camera, communication with the actuators and the actual control program are outside the scope of this work.

## 9. Running it again

```bash
make npu-deps os-deps     # third-party source code, compilers, QEMU (os-deps is about 0.7 GB)
make os-build             # QEMU, the NPU's RTL, both firmwares (building Linux needs Docker)
make os-test              # the four systems, plus both running together, about 1 minute
make os-link              # the link between Linux and the R5 (npu_link.md)
make os-compare           # the comparison in this document, 1–2 hours
npu_soc/os/run.py freertos-r5 "model kws_ds_cnn 5,loop dstcn_causal 1000 100"      # run a single system
```

The models come from `make npu-zoo npu-arch npu-public`. The ECG and hand models are not in the repository and are skipped automatically when they are missing; see [npu_applications.md](npu_applications.md) section 7 for how to get them.

## Files

| Path | Contents |
|---|---|
| `npu_soc/os/app/` | The shared application and its build rules |
| `npu_soc/os/linux/` | Kernel drivers for the NPU and the link, `/dev/npu0` interface, kernel configuration, device tree, the Linux layer |
| `npu_soc/os/freertos/` | The FreeRTOS layer, startup code, memory layout |
| `npu_soc/os/link/` | The link between Linux and the firmware on the R5 |
| `npu_soc/os/qemu/` | For the simulation: NPU device, processor timing, cache checker, QEMU patch |
| `npu_soc/os/run.py`, `compare.py` | Run one system; run the whole comparison and print the tables |

## Sources of the published measurements

- [Memory latency and bandwidth of the ZCU102 (OSPERT 2018)](https://rtsl.cps.mw.tum.de/personal_page/mcaccamo/papers/mpsoc_mem_OSPERT18.pdf)
- [PREEMPT_RT latency on Zynq UltraScale+ (Enclustra, presentation by AMSC)](https://www.enclustra.com/en/company/news-events/news/preempt-rt-latency-benchmarking-of-the-cortex-a53-processor/)
- [Cortex-A53 performance of the AM62x (TI SPRAD45)](https://www.ti.com/lit/pdf/sprad45)
- [Memory copy speed of the Cortex-R5 (TI forum)](https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1099577/tda4vm-llvm-r5-c-library-memset-memcpy-too-slow)
- [Interrupt jitter of FreeRTOS on the R5 of Zynq UltraScale+ (FreeRTOS forum)](https://forums.freertos.org/t/high-interrupt-jitter-on-r5-mpsoc/19458)
- [Communication latency between the A53 and the R5 (NG-RES 2025)](https://drops.dagstuhl.de/storage/01oasics/oasics-vol128-ng-res2025/html/OASIcs.NG-RES.2025.2/OASIcs.NG-RES.2025.2.html)
