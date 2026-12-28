# The link between Linux and the Cortex-R5

Audience: engineers who write the program on Linux ("slow thinking", vision at 60 frames per second) or the control loop on the Cortex-R5 ("fast action", 1 kHz), and have to connect the two.

**Status (2026-12-27):** written for both sides and tested on a **simulated ZCU102**: the real Linux 6.18 and FreeRTOS 11.3.3 and the RTL of both NPUs, with an estimated processor time ([npu_firmware.md](npu_firmware.md) section 7). It has not run on a board; section 7 lists what that needs.

## Conclusion

```
 Linux, Cortex-A53, NPU 0                                 FreeRTOS, Cortex-R5, NPU 1

 picture → network → target   ── only the newest counts ──►   every 1 ms: setpoints → network → motors
 start, stop, limits          ── each one, in order ──────►   (never waits for Linux)
 log, display, next picture   ◄── answers, state of every step
```

| Question | Result |
|---|---|
| How long from a picture until the firmware follows the new target? | 5.1 ms (median), 5.6 ms at most; 5.4 and 5.9 ms on a busy Linux. 4.6 ms of it is the hand-landmark network on four 16×16; then the target waits up to 1 ms for the next step |
| What does the link cost the 1 kHz loop? | 4 µs per step, less than 10 µs at most, including the setpoints |
| Can Linux disturb the loop through the link? | **No.** Not one of the steps was late while a program sent a million targets per second, or overwrote the shared memory with random numbers |
| What happens when Linux crashes? | **The firmware keeps its 1 ms period and holds its position.** The same happens within 2 ms when only the program is killed |

## 1. Using it

A program on Linux includes `npu_soc/os/link/link_linux.h` and is compiled together with `link_linux.c`; it needs nothing else:

```c
link_t l; link_result_t r; link_state_t s;
if (link_open(&l, NULL) || link_attach(&l, 1000)) return 1;      /* waits up to 1 s for the firmware */
link_call(&l, LINK_CMD_START, NULL, &r, 100);                    /* follow the targets from now on */
for (;;) {
  link_target_t t = {0};
  wait_for_a_picture(), t.stamp = link_time();
  run_the_network(t.value);                                      /* 32 values, for example one per joint */
  t.reach_us = 16667;                                            /* be there when the next one comes */
  t.valid_us = 50000;                                            /* 50 ms after the picture: hold the position if no newer target has come */
  if (!link_send(&l, &t)) break;                                 /* the firmware has started again: link_attach(), START */
  while (!link_next(&l, &s)) write_to_the_log(&s);               /* every step since the last time */
}
```

The firmware's loop is in `npu_soc/os/app/link_r5.cc`, function `step()`. Two comments show where your code reads the sensors and writes the setpoints to the motors.

| Message | Direction | Contents | Rule |
|---|---|---|---|
| Target, 160 bytes | Linux → R5 | 32 values, time of the picture, when to be there, how long it is valid | Only the newest one counts |
| Command, 32 bytes | Linux → R5 | Start, stop, speed limit, ping | Executed once each, in order, one per step, and answered. Up to 15 may wait |
| State, 256 bytes | R5 → Linux | Setpoints, status, delays, 16 free values, for example the network's output | One per step; the last 1,023 steps can be read |

- **To change the messages,** edit `link_messages.h` and build both sides again. If one side is older, `link_attach()` returns `LINK_OTHER_LAYOUT` instead of working with wrong data.
- **One program controls, any number may watch.** A second controlling program gets `EBUSY`. A program for logging or display opens the link with `link_watch()` and cannot write anything.
- **The firmware does not trust the targets** (`setpoints.h`). It moves in a straight line to the target within the given time, never faster than its own limit. It refuses a target with NaN or values out of range, and one that is already too old, for example because Linux stood still between the picture and the target. When no valid target is left, it holds its position. The limits in `link_r5.cc` (±3.2 rad, 20 rad/s) are examples: **set them for your machine.**

## 2. How fast it is

Linux runs hand landmarks 60 times per second on four 16×16; the firmware runs a TCN 1,000 times per second on an 8×8. "Under load", other programs on Linux copy memory, write files and start processes all the time. The vision program has real-time priority (`NPU_RT=1`). Each run has 60 pictures, 300 commands and 994 measured steps. The pictures come at 59.94 per second, so each one falls on another moment of the firmware's 1 ms period:

| Median / maximum | Linux | Under load | PREEMPT_RT Linux | Under load |
|---|---|---|---|---|
| Picture → target sent | 4.63 / 4.64 ms | 4.90 / 4.93 ms | 4.62 / 4.63 ms | 4.91 / 4.96 ms |
| Picture → firmware follows the target | 5.13 / 5.62 ms | 5.41 / 5.89 ms | 5.12 / 5.61 ms | 5.41 / 5.89 ms |
| Command → executed | 0.51 / 1.00 ms | 0.50 / 0.99 ms | 0.51 / 1.00 ms | 0.50 / 1.00 ms |
| Executed → the program has the answer | 10 / 12 µs | 42 / 81 µs | 11 / 15 µs | 52 / 94 µs |
| R5, each step: link and setpoints | 4.0 / 7.9 µs | 4.0 / 7.9 µs | 4.0 / 7.9 µs | 4.0 / 7.9 µs |
| R5, each step: everything | 280 / 284 µs | 280 / 284 µs | 280 / 284 µs | 280 / 284 µs |
| R5: late steps | 0 of 994 | 0 of 994 | 0 of 994 | 0 of 994 |

- **Most of the link's own delay is the wait for the next step.** The firmware looks at the memory once per step, so a message waits between 0 and 1 ms. An interrupt would save that time, but then Linux could disturb the loop.
- **The memory itself hardly matters:** one line (32 bytes) there and back takes 1.1 µs.
- **Every picture arrived:** in each of the four runs the firmware took all 60 targets, and no picture had to wait for the one before. The setpoints reached every target exactly in time, except the last one, because the run ends before that.

## 3. When one side fails

All of this was done on the simulated board, with standard and PREEMPT_RT Linux. In every case the network's output on the R5 stayed bit-exact.

| What happens | Result |
|---|---|
| A program sends targets and commands as fast as it can (114,000 targets in 100 ms) | 0 late steps; the firmware takes the newest target and one command in each step |
| A faulty program overwrites the shared memory with random numbers (600,000 words) | 0 late steps, no message accepted; the rejected ones are counted |
| A target is too old when it arrives, or its time stamp comes from another clock | The firmware refuses it, counts it and stays where it is |
| The program is killed while it sends (20 times, half of them with a child process that still has the file open) | The firmware holds its position after 2 ms at most, and the next program can start at once |
| **Linux stops with a kernel panic** | The firmware goes on in time and holds its position |
| The firmware does nothing for 5 ms | The program sees from the time stamps that the state is old; nothing is lost |
| The firmware starts again | The program is told (`LINK_RESTARTED`) and has a new session after about 1 ms. Old targets and commands are not executed again |
| The kernel driver is removed and loaded again | Works again after about 1 ms |

## 4. How it works

**Shared memory and nothing else.** 1 MB of DRAM at `0x67f00000`, reserved in the device tree. Each side writes only its own half, and this is enforced: the kernel driver maps the firmware's half read-only, and the memory protection unit of the R5 does the same with the other half.

**Rings whose writer never waits.** Targets, commands, answers and states are rings with one writer. The writer overwrites the oldest item without looking at the readers. A reader gets a complete item or learns that it came too late. So a side that is slow or has crashed cannot stop the other one.

**Sessions.** A program takes a ticket from the firmware, and each ticket is accepted only once. When the program ends, however it ends, the kernel driver clears the session number. Every message has a checksum that includes the session and its position, so leftovers of an earlier program are not accepted.

**Interrupts in one direction only.** The firmware rings Linux (an inter-processor interrupt) when it has answered a command, when its status changes, and once every 64 steps. Programs can sleep until then. Nothing on Linux can interrupt the firmware.

**No cache.** The R5's data cache is not coherent with the A53. Both sides therefore use this memory uncached, and copy 32 bytes with one instruction. When the compiler was free to split the copies into single words, reading a new target took the R5 12.6 µs instead of 3.3 µs.

**One clock.** Both sides read the same counter of the chip (100 MHz), so a time stamp from Linux can be compared directly with one from the R5. A real ZCU102 reports 99.99 MHz ([boot log](https://github.com/centennialsoftwaresolutions/centennialsoftwaresolutions.github.io/blob/bd36a8c4c78c5c796081c43991f89872df182c73/help/install-petalinux-2025-1-and-boot-zcu102/README.md)); the library accepts a difference of up to 1%, and the tests of section 3 run with this value.

## 5. Why not RPMsg

RPMsg (OpenAMP) is the usual way to connect Linux and a Cortex-R5. It is a good choice for occasional messages. For this link it has three disadvantages:

- **It is a queue.** A 1 kHz loop does not want the oldest target but the newest one, and a full queue has to be handled on both sides.
- **Each message usually interrupts the R5,** so a faulty program on Linux could disturb the loop.
- **It was not made for this.** TI measured 28 µs on average and 203 µs at most there and back for 1 byte on an AM64x with real-time Linux, and 147 and 334 µs for 496 bytes. The same engineer writes that RPMsg was designed for ease of use, "NOT designed for ultra-low latency" ([TI forum](https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1410313/am6442-communication-latency-issues-between-a53-and-r5-in-a-linux-rt-system)).

The two can be used together, for example remoteproc to load the firmware and this link for the data.

## 6. How it was tested

| Test | What it covers | Result |
|---|---|---|
| Every order of the memory accesses of both sides, with up to 2–4 switches between them, depending on the case (`link_test.cc`) | Rings, sessions, 15 commands at once; the program is killed, or the firmware restarts, at every single access | 95 million runs, 0 failures. `make os-link` does a small part of them |
| Random orders on a memory as weakly ordered as Arm allows | The memory barriers | 75,000 runs, 0 failures. Each of the 10 barriers was left out once, and every time a failure was found |
| Two real threads on an Arm processor (`link_stress.cc`) | The real code, at full speed | 145,000 sessions, 23 million commands, 43 million states, 0 failures |
| Random, impossible and old messages | Checksums, setpoints | 6 million steps, nothing wrong accepted |
| The simulated ZCU102 (sections 2 and 3) | Both operating systems, driver, interrupts, both NPUs | All passed |
| The same with a kernel that checks its locks and memory (lockdep, KASAN, kmemleak) | The kernel driver | No reports |

The tests found real errors, among them a deadlock: with 16 unanswered commands, the firmware could no longer read the oldest one. The limit is now 15, and a test covers it.

**How far to trust the times:** the processor time is an estimate, and the processors and NPUs do not compete for DRAM in this simulation. On an Ultra96, a board with the same family of chip, one byte took about 1 µs in each direction, including the reading of the timer ([NG-RES 2025](https://drops.dagstuhl.de/storage/01oasics/oasics-vol128-ng-res2025/html/OASIcs.NG-RES.2025.2/OASIcs.NG-RES.2025.2.html)); the simulation gives 1.1 µs for both directions together. A board may therefore be about 1 µs slower per message, which matters little next to the wait of up to 1 ms. A control run in which every read of the R5 from DRAM takes 600 ns instead of 260 ns gives 5.4 µs per step for link and setpoints instead of 4.0 µs, 12 µs at most: still about 1% of the period.

## 7. What is still needed on a board

1. **Device tree:** apply `npu_cop.dtso` and `r5_link.dtso` (`npu_soc/os/linux/`) in the boot loader, before Linux starts. Both apply to the kernel's own device tree of the ZCU102 (checked with 6.18.71), but this has never been booted.
2. **Memory:** the overlay reserves the 512 MB from `0x60000000` to `0x7fffffff` for the firmware; the last 1 MB of it belongs to AMD's PMU firmware ([kernel patch](https://lkml.iu.edu/hypermail/linux/kernel/2306.1/04024.html)) and is not touched. **U-Boot uses this area by default:** in a [PetaLinux 2025.1 boot log](https://github.com/centennialsoftwaresolutions/centennialsoftwaresolutions.github.io/blob/bd36a8c4c78c5c796081c43991f89872df182c73/help/install-petalinux-2025-1-and-boot-zcu102/README.md) it puts the RAM disk at `0x7777a000` and the device tree at `0x77768000`. Tell U-Boot to stay below `0x60000000` (`initrd_high`, `fdt_high`), and start the firmware only when U-Boot has loaded everything.
3. **Starting the firmware:** the memory layout is made for the boot loader. The kernel's device tree also describes the R5 for Linux's remoteproc; if that driver is in your kernel, switch its node off. Loading the firmware with remoteproc should be possible too, but its node then needs the firmware's memory areas (`memory-region`); not tried here.
4. **Timers and clocks:** the firmware uses TTC0 and TTC1. Switch them on in the Vivado design; the overlay keeps Linux away from them. Linux must not stop any clock that the firmware needs: add `clk_ignore_unused` to its command line and give the firmware's NPU a clock of its own ([npu_firmware.md](npu_firmware.md) section 8, item 5).
5. **Restarting Linux:** by default this resets the whole chip, including the R5. That is also true for the automatic restart after a kernel panic (`panic=`); in the test of section 3, Linux just stopped. The kernel offers `shutdown_scope` = `subsystem` for the A53 alone; not tried here. The link is ready for it: the firmware keeps running, and the driver starts with a clean state.
6. **The interrupt:** channel 7 of the inter-processor interrupts (GIC number 61) must not be used by anything else. AMD's OpenAMP examples use the same one.
7. **If the R5 itself stops,** programs on Linux see that the state gets old, but nothing restarts the firmware. A real machine needs a watchdog on the R5, and motors that stop when no commands come.
8. **Security:** whoever can open `/dev/r5link` can move the machine, within the limits of `setpoints.h`. The file belongs to root (mode 0660). The checksums protect against faults, not against an attacker.

## 8. Running it again

```bash
make os-deps os-build     # see npu_firmware.md section 9
make os-link              # everything in this document, about 10 minutes
npu_soc/os/link/test.sh   # only the protocol, on this computer, about a minute
npu_soc/os/run.py both "link attach,link targets 60 60,link quit / serve dstcn_causal 1000"      # a single run
```

`npu_soc/os/app/link_linux.cc` lists all test commands. The hand-landmark model is not in the repository. Without it, `make os-link` uses MobileNetV3-Small, and the times in section 2 change accordingly.

| Path | Contents |
|---|---|
| `npu_soc/os/link/link_messages.h` | The messages: **the file to change for your application** |
| `npu_soc/os/link/link.h` | The protocol, the same code for both sides |
| `npu_soc/os/link/setpoints.h` | From targets to a setpoint for each step |
| `npu_soc/os/link/link_linux.h`, `.c` | The library for programs on Linux |
| `npu_soc/os/linux/r5_link_drv.c`, `r5_link.dtso` | Kernel driver (`/dev/r5link`) and device tree |
| `npu_soc/os/app/link_r5.cc` | The control loop of the firmware |
| `npu_soc/os/app/link_linux.cc`, `npu_soc/os/link/link_test.cc`, `link_stress.cc` | Tests and measurements |

## Sources

- Registers of the inter-processor interrupts and the system counter: AMD UG1087, [IPI](https://docs.amd.com/r/en-US/ug1087-zynq-ultrascale-registers/IPI-Module), [IOU_SCNTR](https://docs.amd.com/r/en-US/ug1087-zynq-ultrascale-registers/IOU_SCNTR-Module)
- [Communication latency between the A53 and the R5 (NG-RES 2025)](https://drops.dagstuhl.de/storage/01oasics/oasics-vol128-ng-res2025/html/OASIcs.NG-RES.2025.2/OASIcs.NG-RES.2025.2.html)
- [RPMsg latency on an AM64x with real-time Linux (TI forum)](https://e2e.ti.com/support/processors-group/processors/f/processors-forum/1410313/am6442-communication-latency-issues-between-a53-and-r5-in-a-linux-rt-system)
- [Shared memory and the cache of the Cortex-R5 (TI SPNA238)](https://ti.com/lit/pdf/spna238)
- [Read latency of a Cortex-R5F, 228 ns from LPDDR4 on an AM62x (TI SPRAD45)](https://www.ti.com/lit/pdf/sprad45)
