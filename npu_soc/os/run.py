#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Runs the application (app/app.cc) on one operating system, on a simulated ZCU102 whose NPU is the RTL.

run.py SYSTEM SCRIPT [-n NAME] [--npu 8x8|4x16x16] [--set KEY=VALUE ...] [--time KEY=VALUE ...] [--latency CYCLES] [--trace] [--crash]
  SYSTEM  linux          Linux with voluntary preemption, Cortex-A53       linux-rt   the same with PREEMPT_RT
          freertos-a53   FreeRTOS on one Cortex-A53                       freertos-r5   FreeRTOS on one Cortex-R5F
          both, both-rt  Linux on the Cortex-A53 with NPU 0, at the same time FreeRTOS on a Cortex-R5F with NPU 1 (8 x 8)
  SCRIPT  a file of scripts/, or commands separated by commas:  "memory,null 100,model kws_ds_cnn 5";  both: "<Linux> / <FreeRTOS>"
  --set   settings of os_linux.c (NPU_CPU=3, NPU_POLL_US=20 ...), CMDLINE=... for the kernel, DTB=... for another device tree, KERNEL=debug,
          COUNTER_HZ=99990000: what the processor says about its system counter; a real ZCU102 says this, here it is 100000000
  --time  parameters of the time model (qemu/timing.c), e.g. a53_dram=150    --latency  of the DRAM for the NPU, default 40 cycles
  --crash both: Linux is expected to stop with a kernel panic, and the firmware to go on until it ends by itself
The log is build/os/run/<SYSTEM>.<NPU>.<NAME>.log; the exit code is 0 if every result was right."""
import argparse, contextlib, fcntl, os, pathlib, struct, subprocess, sys, threading, time
ROOT = pathlib.Path(__file__).resolve().parents[2]
NPU, OS, HERE = ROOT / "build/npu", ROOT / "build/os", ROOT / "npu_soc/os"
SIZES = {"8x8": "n8c1r8k512w10x8b4", "4x16x16": "n16c4r16k256w9x16b4"}
PACKAGE = 0x68000000                                           # freertos/bsp.h


def model(name, needed=True):
    for d in ("zoo", "arch", "apps", "survey"):
        if (NPU / d / f"{name}.tflite").exists():
            return NPU / d / f"{name}.tflite"
    if needed:
        sys.exit(f"no model {name} in {NPU}: make npu-zoo npu-arch npu-public, or docs/npu_applications.md for the applications")


@contextlib.contextmanager
def one_at_a_time():                                            # several run.py start together and need the same new files
    (OS / "ref").mkdir(parents=True, exist_ok=True)
    with open(OS / "ref/lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def reference(name):
    """What the PC computes with TFLite Micro's own kernels: one CRC per output (the program of sim/run_cop.sh)."""
    out = OS / "ref" / f"{name}.crc"
    m = model(name)
    with one_at_a_time():
        if out.exists() and out.stat().st_mtime > m.stat().st_mtime:
            return out
        d = OS / "ref" / name
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["make", "-s", "-C", str(ROOT / "npu_soc/sw"), "host", "APP=bench", f"IMAGE={m.with_suffix('.in')}", "ARENA_KB=0", f"MODEL={m}", f"H={d}"], check=True)
        text = subprocess.run([str(d / "bench")], check=True, capture_output=True, text=True).stdout
        crcs = [l.split(":")[1].split()[0] for l in text.splitlines() if l.startswith("crc output")]
        assert crcs and "done status 0" in text, name
        out.write_text("".join(c + "\n" for c in crcs))
    return out


def stream(name):
    d = NPU / "stream" / name
    with one_at_a_time():
        if not (d / "net.stream").exists():                     # without a number of frames, and with the engine "done": only the conversion
            subprocess.run([str(ROOT / "npu_soc/sim/run_stream.sh"), str(model(name))], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, ENGINE_DONE="1"))
    return d


def commands(script):
    p = HERE / "scripts" / script
    return [l.strip() for l in (p.read_text().splitlines() if p.exists() else script.split(",")) if l.strip()]


def files(lines):
    need = {}
    for word, name, *_ in (l.removeprefix("link ").split() for l in lines if len(l.split()) > 2):
        if word in ("model", "vision"):
            m = model(name)
            need |= {f"{name}.tflite": m, f"{name}.in": m.with_suffix(".in"), f"{name}.crc": reference(name)}
        if word in ("loop", "serve"):
            d = stream(name)
            need |= {f"{name}.stream": d / "net.stream", f"{name}.ref": d / "reference.bin", f"{name}.in": model(name).with_suffix(".in")}
    return need


def pack(lines, npu=0):
    """One file with the script and the models: struct Package in app.cc. Tensors and command lists of the NPU start at 64-byte boundaries."""
    items = {"script": ("\n".join(lines) + "\n").encode()} | {n: p.read_bytes() for n, p in files(lines).items()}
    at = (16 + 64 * len(items) + 63) & ~63
    head, body = struct.pack("<8sII", b"NPUPACK1", len(items), npu), b""
    for name, data in items.items():
        assert len(name) < 56, name
        head += struct.pack("<56sII", name.encode(), at + len(body), len(data))
        body += data + bytes(-len(data) % 64)
    return head.ljust(at, b"\0") + body


def initramfs(items):
    """cpio, format newc: (name, mode, data)"""
    out = bytearray()
    for i, (name, mode, data) in enumerate([*items, ("TRAILER!!!", 0, b"")]):
        n = name.encode() + b"\0"
        out += b"070701" + b"".join(b"%08X" % v for v in (i + 1, mode, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(n), 0)) + n
        out += bytes(-len(out) % 4) + data
        out += bytes(-len(out) % 4)
    return bytes(out)


def firmware(cpu, package, base):
    pathlib.Path(f"{base}.pack").write_bytes(package)
    return ["-device", f"loader,file={base}.pack,addr={PACKAGE:#x},force-raw=on", "-device", f"loader,file={OS}/app/{cpu}/npu_app,cpu-num={4 if cpu == 'r5' else 0}"]


def qemu(system, tag, base, package, settings, times, trace, latency, package_r5=None):
    cmd = [str(OS / "qemu/qemu-system-aarch64"), "-display", "none", "-monitor", "none", "-no-reboot", "-m", "2G",
           "-icount", "shift=0,sleep=off", "-plugin", ",".join([str(OS / "timing.so"), *times]), "-d", "plugin", "-global", f"npu-cop.latency={latency}",
           "-global", "arm_gic.num-priority-bits=5"]              # 32 interrupt priorities as in the chip, QEMU's default is 256
    machine = f"xlnx-zcu102,npu0={OS}/rtl/{tag}.so"
    if trace:
        cmd += ["-global", f"npu-cop.trace={base}.trace"]
    if package_r5:
        machine += f",npu1={OS}/rtl/{SIZES['8x8']}.so,rpu=on"
    if not system.startswith("freertos"):
        k = OS / "linux" / settings.pop("KERNEL", "rt" if system.endswith("-rt") else "voluntary")
        modules = ["npu_cop_drv.ko"] + ["r5_link_drv.ko"] * bool(package_r5)
        pathlib.Path(f"{base}.initrd").write_bytes(initramfs([("init", 0o100755, (OS / "app/linux/npu_app").read_bytes()), *((m, 0o100644, (k / m).read_bytes()) for m in modules),
                                                             ("npu.pack", 0o100644, package), ("dev", 0o40755, b"")]))
        line = f"console=ttyPS0,115200 quiet panic={settings.pop('PANIC', -1)} rdinit=/init cma=128M " + settings.pop("CMDLINE", "")
        dtb = settings.pop("DTB", "zcu102_qemu_r5.dtb" if package_r5 else "zcu102_qemu.dtb")
        cmd += ["-M", machine, "-smp", "6" if package_r5 else "4", "-global", f"cortex-a53-arm-cpu.cntfrq={settings.pop('COUNTER_HZ', 100000000)}", "-kernel", str(k / "Image"), "-dtb", str(k / dtb), "-initrd", f"{base}.initrd",
                "-append", " ".join([line, *(f"{a}={b}" for a, b in settings.items())])]
        if package_r5:
            return cmd + firmware("r5", package_r5, base) + ["-serial", "stdio", "-serial", f"file:{base}.r5"]
    else:
        cpu = system.split("-")[1]
        cmd += firmware(cpu, package, base)
        cmd += ["-serial", "null"] if cpu == "r5" else []          # UART1
        cmd += ["-M", machine, "-smp", "6", "-global", "xlnx-zynqmp.boot-cpu=rpu-cpu[0]"] if cpu == "r5" else ["-M", machine + ",secure=on", "-smp", "1", "-global", "cortex-a53-arm-cpu.cntfrq=100000000"]
    return cmd + ["-serial", "stdio"]


def end_with(p, console):                                       # stops the board when the firmware has ended, or after two minutes
    for _ in range(1200):
        if p.poll() is not None:
            return
        if console.exists() and "\ndone, " in console.read_text(errors="replace"):
            break
        time.sleep(0.1)
    p.terminate()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("system", choices=["linux", "linux-rt", "freertos-a53", "freertos-r5", "both", "both-rt"]), a.add_argument("script")
    a.add_argument("-n", "--name"), a.add_argument("--npu", default="8x8", choices=SIZES), a.add_argument("--trace", action="store_true"), a.add_argument("--latency", type=int, default=40)
    a.add_argument("--set", action="append", default=[]), a.add_argument("--time", action="append", default=[]), a.add_argument("--show", action="store_true", help="only write the files and print the command"), a.add_argument("--crash", action="store_true")
    o = a.parse_args()
    script, _, script_r5 = o.script.partition(" / ")
    if bool(script_r5) != o.system.startswith("both"):
        sys.exit("both needs two scripts: '<Linux> / <FreeRTOS>'")
    name = o.name or pathlib.Path(script).stem.split(",")[0].replace(" ", "_")
    base = OS / "run" / f"{o.system}.{o.npu}.{name}"
    base.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(s.split("=", 1) for s in o.set) | ({"PANIC": 0} if o.crash else {})
    cmd = qemu(o.system, SIZES[o.npu], base, pack(commands(script)), settings, o.time, o.trace, o.latency, pack(commands(script_r5), 1) if script_r5 else None)
    if o.show:
        return print(" ".join(cmd))
    t = time.time()
    pathlib.Path(f"{base}.r5").unlink(missing_ok=True)
    with open(f"{base}.log", "w") as log:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ok = False
        if o.crash:
            threading.Thread(target=end_with, args=(p, pathlib.Path(f"{base}.r5")), daemon=True).start()
        for raw in p.stdout:
            text = raw.decode(errors="replace").replace("\r", "")
            log.write(text), log.flush()
            sys.stdout.write(text), sys.stdout.flush()
            if o.crash and "Kernel panic" in text:
                ok = True
            if text.startswith("done, ") and not o.crash:
                ok = text.startswith("done, 0 failures")
                if o.system.startswith("freertos"):            # Linux turns the computer off
                    p.terminate()
            if text.startswith("cache: ") and " 0 violations" not in text:      # qemu/timing.c: cache maintenance of the R5
                ok = False
        p.wait()
        if script_r5:
            text = "".join(f"r5: {l}\n" for l in pathlib.Path(f"{base}.r5").read_text(errors="replace").replace("\r", "").splitlines())
            ok = ok and "\nr5: done, 0 failures" in text
            log.write(text), sys.stdout.write(text)
        log.write(f"host: {time.time() - t:.1f} s, exit {p.returncode}\n")
    for s in (".initrd", ".pack", ".r5"):
        pathlib.Path(f"{base}{s}").unlink(missing_ok=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
