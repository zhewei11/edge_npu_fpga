#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Linux and FreeRTOS side by side: many runs of run.py at the same time, then a table of their logs (docs/npu_firmware.md).

compare.py models   [--npu 8x8|4x16x16]    every model of scripts/models.txt on every system: where the time of a frame goes
compare.py realtime [--npu ..]             1 kHz: timer and network, alone and next to other work
compare.py test                            a little of everything on every system, for a change of the driver
compare.py together                        Linux with the vision NPU and FreeRTOS on the Cortex-R5 with the control NPU, at the same time
compare.py linktest                        the same two with the link between them (docs/npu_link.md): what happens when one side fails
compare.py link                            how fast the link is: 60 pictures per second on Linux, 1 kHz on the Cortex-R5
compare.py table NAME                      only the tables, from the logs of the last run
--systems, --jobs: which and how many at a time"""
import argparse, concurrent.futures, pathlib, re, subprocess, sys, time
from run import model
HERE = pathlib.Path(__file__).resolve().parent
RUN = HERE.parents[1] / "build/os/run"
SYSTEMS = ["linux", "linux-rt", "freertos-a53", "freertos-r5"]
TITLE = {"linux": "Linux, A53", "linux-rt": "Linux RT, A53", "freertos-a53": "FreeRTOS, A53", "freertos-r5": "FreeRTOS, R5"}


def run(system, npu, name, script, settings=(), options=()):
    t = time.time()
    p = subprocess.run([sys.executable, str(HERE / "run.py"), system, script, "-n", name, "--npu", npu, *(x for s in settings for x in ("--set", s)), *options], capture_output=True, text=True)
    ok = p.returncode == 0
    print(f"{'ok  ' if ok else 'FAIL'} {system} {npu} {name}, {time.time() - t:.0f} s" + ("" if ok else "\n" + "\n".join((p.stdout + p.stderr).splitlines()[-12:])), flush=True)
    return ok


def all_of(jobs, n):
    with concurrent.futures.ThreadPoolExecutor(n) as pool:
        return all(list(pool.map(lambda j: run(*j), jobs)))


def log(system, npu, name):
    p = RUN / f"{system}.{npu}.{name}.log"
    return p.read_text() if p.exists() else ""


def model_list(npu):                                            # (name, frames) of those that are there: some are not in the repository
    lines = [l.split() for l in (HERE / "scripts/models.txt").read_text().splitlines() if l.strip() and l[0] != "#"]
    return [(name, frames) for name, frames, *only in lines if (not only or npu in only) and model(name, False)]


FRAME = re.compile(r"^model (\S+): (\S+); us per frame: ([\d.]+) = NPU ([\d.]+) \+ caches ([\d.]+) \+ system ([\d.]+) \+ CPU ([\d.]+); (\d+) lists; arena (\d+) KB; first frame ([\d.]+), setup ([\d.]+)", re.M)


def model_table(npu, systems):
    print(f"\n{npu}, ms per frame: all = NPU + caches + system + CPU")
    for name, _ in model_list(npu):
        for s in systems:
            m = FRAME.search(log(s, npu, name))
            if not m:
                print(f"{name:42s} {TITLE[s]:14s} -")
                continue
            v = [float(x) / 1000 for x in m.group(3, 4, 5, 6, 7, 10, 11)]
            print(f"{name:42s} {TITLE[s]:14s} {v[0]:9.3f} = {v[1]:8.3f} + {v[2]:6.3f} + {v[3]:6.3f} + {v[4]:8.3f}   {m.group(8):>5s} lists, first {v[5]:8.3f}, setup {v[6]:8.3f}{'' if m.group(2) == 'bit-exact' else '  ' + m.group(2)}")


# Linux with one processor that does nothing else: the kernel keeps its own work and its timer tick away from it, the program and the NPU's interrupt are on it
ALONE = ("NPU_CPU=3", "CMDLINE=isolcpus=managed_irq,domain,3 nohz_full=3 rcu_nocbs=3")
REALTIME = [("linux", "shared", ()), ("linux", "own", ALONE), ("linux-rt", "shared", ()), ("linux-rt", "own", ALONE), ("freertos-a53", "shared", ()), ("freertos-r5", "shared", ())]
SPREAD = r": n (\d+), us: min ([\d.]+), mean ([\d.]+), median ([\d.]+), 99% ([\d.]+), 99.9% ([\d.]+), max ([\d.]+)"


def realtime_jobs(npu, systems, samples):
    for load in (0, 1):
        for s, how, settings in REALTIME:
            if s in systems:
                yield s, npu, f"realtime_{how}_{load}", f"load {load},timer 1000 {samples},loop dstcn_causal 1000 {samples}", settings


def realtime_table(npu, systems):
    print(f"\n{npu}, 1 kHz, us" + " " * 28 + "timer: median   99.9%     max |  timer to result: median   99.9%     max | late")
    for load in (0, 1):
        for s, how, _ in REALTIME:
            t = log(s, npu, f"realtime_{how}_{load}")
            a, b = re.search("^timer wake-up" + SPREAD, t, re.M), re.search("^  timer to result" + SPREAD, t, re.M)
            late = re.search(r"^loop .*: (\S+), (\d+) of (\d+) hops later", t, re.M)
            if s in systems and a and b and late:
                name = TITLE[s] + (", own processor" if how == "own" else "")
                print(f"{'load' if load else 'idle'} {name:32s} {a.group(4):>15s} {a.group(6):>7s} {a.group(7):>7s} | {b.group(4):>24s} {b.group(6):>7s} {b.group(7):>7s} | {late.group(2)} of {late.group(3)}"
                      + ("" if late.group(1) == "bit-exact" else "  " + late.group(1)))


def test_jobs(systems):
    for s in systems:
        yield s, "8x8", "test", "errors,null 20,model kws_ds_cnn 3,load 1,loop dstcn_causal 1000 20,load 0,lists 0,loop dstcn_causal 1000 20"
    yield "both", "4x16x16", "test", "model kws_ds_cnn 5,timer 1000 150 / errors,model kws_ds_cnn 3,lists 0,loop dstcn_causal 1000 80"


# 4 x 16 x 16 and 8 x 8. FreeRTOS first writes its command lists (0.2 s), then 300 hops: Linux has to compute until then
def together_jobs(systems):
    for s in ("both", "both-rt"):
        for load in (0, 1):
            if s.replace("both", "linux") in systems:
                yield s, "4x16x16", f"together_{load}", f"load {load},model hand_landmark_lite_int8 130 / timer 1000 100,loop dstcn_causal 1000 300"


def together_table(systems):
    for s, npu, name, _ in together_jobs(systems):
        print(f"\n{s} {name}")
        for l in log(s, npu, name).splitlines():
            if re.match(r"(r5: )?(model|loop .* at|  timer to result|timer|hand_landmark\S*:|done|cache)", l):
                print("  " + l[:210])


SERVE = " / serve dstcn_causal 1000"


def linktest_jobs(systems):
    faults = "link attach,link flood 100,link garbage 50,link stale,link stall 5000,link restart,link kill 20,link reload,link targets 60 60,link quit" + SERVE
    for s in ("both", "both-rt"):
        if s.replace("both", "linux") in systems:
            yield s, "8x8", "link_faults", faults, ("COUNTER_HZ=99990000",)
            yield s, "8x8", "link_panic", "link attach,link crash" + SERVE + " 200", (), ("--crash",)


def link_jobs(systems):
    net = next(n for n in ("hand_landmark_lite_int8", "mobilenet_v3_small_224") if model(n, False))        # the first one is not in the repository
    for s in ("both", "both-rt"):
        for load in (0, 1):
            if s.replace("both", "linux") in systems:
                yield s, "4x16x16", f"link_{load}", f"load {load},link attach,link ping 300,link vision {net} 60 60,link quit" + SERVE, ("NPU_RT=1",)
    for name, options in {"link_memory": (), "link_memory_slow": ("--time", "r5_nc_load=600")}.items():         # both sides only wait for each other; then the usual loop
        yield "both", "8x8", name, "link echo 1000,link attach,link targets 60 60,link quit / echo 1001,serve dstcn_causal 1000", (), options


def link_table(systems):
    rows = [("command: until it is executed", "  until the step that executes it"), ("  then until the program has the answer", "  from there until this program has the answer"),
            ("picture: until its target is sent", "  from the picture until its target is sent"), ("  until the firmware has taken it", "  from the time stamp until the firmware takes it"),
            ("R5, per step: link and setpoints", "r5:   link and setpoints"), ("  whole step", "r5:   step, start to end"), ("  wake-up", "r5:   wake-up after the timer"),
            ("one line there and back", "link: one line there and back, both sides only wait for it")]
    for s, npu, name, *_ in link_jobs(systems):
        t = log(s, npu, name)
        print(f"\n{s} {npu} {name}, us:" + f"{'median':>20s}{'99%':>10s}{'max':>10s}")
        for title, start in rows:
            m = re.search("^" + re.escape(start) + SPREAD, t, re.M)
            if m:
                print(f"  {title:40s}{m.group(4):>10s}{m.group(5):>10s}{m.group(7):>10s}")
        for l in t.splitlines():
            if re.match(r"link: (vision|\d+ of|targets)|r5: serve \S+ at|done|r5: done|cache", l):
                print("  " + l[:230])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["models", "realtime", "together", "linktest", "link", "test", "table"]), a.add_argument("name", nargs="?")
    a.add_argument("--npu", default="8x8"), a.add_argument("--jobs", type=int, default=4), a.add_argument("--systems", default=",".join(SYSTEMS))
    a.add_argument("--only", default="", help="models whose name contains this"), a.add_argument("--samples", type=int, default=300)
    o = a.parse_args()
    systems, ok = o.systems.split(","), True
    if o.what == "models":
        ok = all_of([(s, o.npu, name, f"model {name} {frames}") for name, frames in model_list(o.npu) if o.only in name for s in systems], o.jobs)
    if o.what == "models" or o.name == "models":
        model_table(o.npu, systems)
    if o.what == "test":
        ok = all_of(test_jobs(systems), o.jobs)
        print("ALL SYSTEMS PASS" if ok else "FAILED")
    if o.what == "together":
        ok = all_of(together_jobs(systems), o.jobs)
    if o.what == "together" or o.name == "together":
        together_table(systems)
    if o.what == "linktest":
        ok = all_of(linktest_jobs(systems), o.jobs)
        print("THE LINK PASSES" if ok else "FAILED")
    if o.what == "link":
        ok = all_of(link_jobs(systems), o.jobs)
    if o.what == "link" or o.name == "link":
        link_table(systems)
    if o.what == "realtime":
        ok = all_of(realtime_jobs(o.npu, systems, o.samples), o.jobs)
    if o.what == "realtime" or o.name == "realtime":
        realtime_table(o.npu, systems)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
