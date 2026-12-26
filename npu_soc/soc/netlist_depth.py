#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Longest register-to-register paths of a flattened Yosys netlist (synth_xilinx -family xcup, write_json): LUT levels and a rough delay.

  netlist_depth.py net.json [how many]

Yosys has no timing data for UltraScale+ and places nothing, so the delays are rules of thumb for speed grade -2: 0.12 ns per LUT, 0.35 ns per net plus
0.08 ns for every doubling of its fan-out above 4, 0.015 ns per carry bit. Good for finding the paths that will limit the clock and for comparing versions;
only Vivado's timing report says what clock the NPU reaches. (estimate_yosys.py --cop --depth)
"""
import collections
import json
import math
import re
import sys

FF = {"FDRE", "FDSE", "FDCE", "FDPE"}
CLOCKS = {"C", "CLK", "clk", "WCLK", "CLKARDCLK", "CLKBWRCLK"}
BRAM = {"RAMB36E2", "RAMB18E2"}


def analyse(path, count=8, top="npu_cop"):
    """[(ns, levels, from, to, largest fan-out)], worst first and one per pair of register groups, and {levels: endpoints}"""
    m = json.load(open(path))["modules"][top]
    name, fan, drv, cells = {}, collections.Counter(), {}, {}
    for n, v in m["netnames"].items():
        for i, b in enumerate(v["bits"]):
            if isinstance(b, int):
                key = (v.get("hide_name", 0), len(n), f"{n}[{i}]" if len(v["bits"]) > 1 else n)
                if b not in name or key < name[b]:
                    name[b] = key
    for cn, c in m["cells"].items():
        pins = [(p, i, b, c["port_directions"][p] == "input") for p, bits in c["connections"].items() for i, b in enumerate(bits) if isinstance(b, int)]
        cells[cn] = (c["type"], [x[:3] for x in pins if x[3]], [x[:3] for x in pins if not x[3]], c.get("parameters", {}))
        for p, i, b, is_in in pins:
            if is_in:
                fan[b] += 1
            else:
                drv[b] = (cn, p, i)
    net = lambda b: 0.35 + 0.08 * max(0.0, math.log2(max(fan[b], 1) / 4))
    number = lambda p, k: int(p.get(k, "0"), 2) if isinstance(p.get(k, "0"), str) and set(p.get(k, "0")) <= {"0", "1"} else 0
    arr, prev = {}, {}

    open_ = set()                                  # their inputs are being computed

    def arrival(b):                                # depth first, without recursion: paths may be long
        stack = [b]
        while stack:
            x = stack[-1]
            if x in arr:
                stack.pop()
            elif x in open_:                       # all its inputs are known now
                arr[x] = compute(x)
                open_.discard(x)
                stack.pop()
            else:
                open_.add(x)
                need = [y for y in sources(x) if y not in arr]
                if any(y in open_ for y in need):
                    raise SystemExit(f"combinational loop at {name.get(x)}")
                stack += need
        return arr[b]

    def pins(x):
        """the inputs an output depends on without a clock edge"""
        if x not in drv:
            return []
        cn, p, i = drv[x]
        t, ins, _, par = cells[cn]
        if t.startswith("LUT") or t.startswith("MUXF") or t == "INV":
            return ins
        if t.startswith("CARRY"):
            return [z for z in ins if z[0] not in ("S", "DI") or z[1] <= i]
        if t == "DSP48E2":
            inside = [number(par, k) for k in ("AREG", "BREG", "MREG", "PREG")]
            return [] if inside[2] or inside[3] or (inside[0] and inside[1]) else [z for z in ins if z[0] in ("A", "B", "C", "D")]
        if t.startswith("RAM") and t not in BRAM:  # LUT RAM: the read is asynchronous
            return [z for z in ins if z[0].startswith(("ADDR", "DPRA")) and not z[0].startswith("ADDRH")]
        return []

    def sources(x):
        return {z[2] for z in pins(x)}

    def compute(x):
        if x not in drv:
            return 0.0, 0                          # an input of the NPU
        cn, p, i = drv[x]
        t, _, _, par = cells[cn]
        opts = []
        for q, j, y in pins(x):
            a, n = arr[y]
            if t == "INV":
                opts.append((a, n, y))             # becomes part of a LUT
            elif t.startswith("MUXF"):
                opts.append((a + (net(y) + 0.08 if q == "S" else 0.05), n, y))
            elif t.startswith("CARRY") and q in ("CI", "CI_TOP", "CYINIT"):
                opts.append((a + 0.02 + (0.06 if p == "O" else 0), n, y))
            elif t.startswith("CARRY"):
                opts.append((a + net(y) + 0.12 + 0.015 * (i - j), n + 1, y))
            else:
                opts.append((a + net(y) + (2.0 if t == "DSP48E2" else 0.15 if t.startswith("RAM") else 0.12), n + 1, y))
        if opts:
            r = max(opts)
            prev[x] = r[2]
            return r[:2]
        if t == "DSP48E2":
            return (0.25 if number(par, "PREG") else 1.0 if number(par, "MREG") else 2.0), 0
        return (0.08 if t in FF else 0.9 if t in BRAM else 0.3), 0

    ends = []
    for cn, (t, ins, outs, par) in cells.items():
        if not (t in FF or t.startswith(("RAM", "SRL")) or "npu_ram_rw_r" in t or t == "DSP48E2"):
            continue
        for p, i, x in ins:
            if p in CLOCKS or (t == "DSP48E2" and p in "ABC" and not number(par, p + "REG")):
                continue
            a, n = arrival(x)
            ends.append((a + net(x) + (0.35 if t in BRAM or "npu_ram" in t else 0.25 if t == "DSP48E2" else 0.05), n, x, name.get(outs[0][2], (0, 0, cn))[2] if outs else cn))
    ends.sort(key=lambda e: e[:2], reverse=True)
    group = lambda s: re.sub(r"\[\d+\]", "", re.sub(r"g_(core|lane|rq|pe)\[\d+\]", r"g_\1", s))
    worst, seen = [], set()
    for ns, n, x, to in ends:
        y, most = x, fan[x]
        while prev.get(y) is not None:
            y = prev[y]
            most = max(most, fan[y])
        k = (group(name.get(y, (0, 0, "input"))[2]), group(to))
        if k not in seen:
            seen.add(k)
            worst.append((ns, n, name.get(y, (0, 0, "input"))[2], to, most))
        if len(worst) >= count:
            break
    return worst, dict(sorted(collections.Counter(e[1] for e in ends).items()))


def show(worst, levels, indent=""):
    ns, n = worst[0][0], max(levels)
    print(f"{indent}longest paths: {n} LUT levels, about {ns:.1f} ns, so roughly {1000 / ns:.0f} MHz before Vivado has placed anything")
    for ns, n, a, b, most in worst:
        print(f"{indent}  {ns:5.2f} ns {n:3d} levels, fan-out up to {most:5d}: {a} -> {b}")


if __name__ == "__main__":
    w, h = analyse(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
    show(w, h)
    print("endpoints by LUT levels:", h)
