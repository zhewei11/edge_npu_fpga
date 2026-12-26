#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pre-Vivado/Quartus resource estimate of NVDLA nv_small with Yosys.

    python3 tools/fpga/estimate_nvdla_yosys.py [--family xcup|cyclonev] [--top NV_nvdla] [--out DIR]

--family xcup     (default) UltraScale+ via synth_xilinx  -> build/fpga/yosys
--family cyclonev Cyclone V via synth_intel_alm (MISTRAL_* cells) -> build/fpga/yosys_cyclonev

Synthesises the exact nv_small file set (build/nvdla/nv_small_files.txt, same defines as the
Vivado flow) to xcup primitives and writes <out>/<top>.stat.txt / .json. Yosys and Vivado map
differently (Yosys has no retiming, maps fewer adders to DSPs, packs LUTs differently), so treat the
result as an estimate (+-30% LUT/FF); the authoritative numbers come from
build/fpga/zcu104/reports/utilization.rpt after `make fpga`.
"""
import argparse, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--top", default="NV_nvdla")
    ap.add_argument("--files", default=os.path.join(ROOT, "build/nvdla/nv_small_files.txt"))
    ap.add_argument("--vf", default=os.path.join(ROOT, "build/nvdla/nv_small_verilator.f"))
    ap.add_argument("--family", choices=("xcup", "cyclonev"), default="xcup")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = os.path.join(ROOT, "build/fpga/yosys" + ("" if a.family == "xcup" else "_" + a.family))
    os.makedirs(a.out, exist_ok=True)
    # .vlib = simulation-only libraries (not instantiated under SYNTHESIS)
    files = [l.strip() for l in open(a.files) if l.strip() and not l.strip().endswith(".vlib")]
    incs, defs = [], []
    for l in open(a.vf):
        l = l.strip()
        if l.startswith("+incdir+"):
            incs.append(l[8:])
        elif l.startswith("+define+") and l[8:] not in ("NO_PLI", "NO_PLI_OR_EMU"):
            defs.append(l[8:])
    opts = " ".join(f"-D{d}" for d in defs) + " " + " ".join(f"-I{i}" for i in incs)
    ys = os.path.join(a.out, f"{a.top}.ys")
    stat = os.path.join(a.out, f"{a.top}.stat")
    with open(ys, "w") as f:
        for p in files:
            f.write(f"read_verilog -defer {opts} {p}\n")
        f.write(f"hierarchy -check -top {a.top}\n")
        if a.family == "xcup":
            f.write(f"synth_xilinx -family xcup -top {a.top} -flatten -noiopad -noclkbuf\n")
        else:
            f.write(f"synth_intel_alm -family cyclonev -top {a.top}\n")
        f.write(f"tee -o {stat}.txt stat\n")
        f.write(f"tee -q -o {stat}.json stat -json\n")
    t0 = time.time()
    log = os.path.join(a.out, f"{a.top}.log")
    r = subprocess.run(["yosys", "-q", "-l", log, ys], cwd=a.out)
    print(f"[yosys] rc={r.returncode} in {time.time() - t0:.0f} s, log {log}")  # ~5 min, ~1 GB on an M-series Mac
    if r.returncode:
        return r.returncode
    d = json.load(open(stat + ".json"))
    cells = d["design"]["num_cells_by_type"] if "design" in d else {}
    if a.family == "cyclonev":
        summary = cyclonev_summary(cells)
        json.dump(summary, open(os.path.join(a.out, f"{a.top}.summary.json"), "w"), indent=1)
        for k, v in summary.items():
            print(f"  {k:24s} {v}")
        return 0
    lut = sum(v for k, v in cells.items() if re.fullmatch(r"LUT[1-6]", k))
    ff = sum(v for k, v in cells.items() if re.fullmatch(r"FD[CPRSE]E?", k))
    lutram = sum(v for k, v in cells.items() if k.startswith("RAM") and not k.startswith("RAMB"))
    summary = {
        "LUT (logic)": lut, "LUTRAM cells": lutram, "FF": ff, "CARRY4/8": cells.get("CARRY4", 0) + cells.get("CARRY8", 0),
        "DSP48E2": cells.get("DSP48E2", 0), "RAMB36E2": cells.get("RAMB36E2", 0),
        "RAMB18E2": cells.get("RAMB18E2", 0), "URAM288": cells.get("URAM288", 0),
    }
    json.dump(summary, open(os.path.join(a.out, f"{a.top}.summary.json"), "w"), indent=1)
    for k, v in summary.items():
        print(f"  {k:14s} {v}")
    return 0


def cyclonev_summary(cells):
    """Mistral cell counts -> rough ALM estimate. An ALM holds one 6-input LUT, or two LUTs of
    <=5 inputs that share inputs, plus 2 adder bits and 4 FFs. Yosys does not pack ALMs; Quartus
    typically packs 1.5-1.8 small LUTs per ALM, so the range below brackets the fitter result."""
    g = lambda k: cells.get(k, 0)
    lut6 = g("MISTRAL_ALUT6")
    lut_small = sum(g(f"MISTRAL_ALUT{i}") for i in (2, 3, 4, 5)) + g("MISTRAL_NOT")
    arith = g("MISTRAL_ALUT_ARITH")
    ff = g("MISTRAL_FF")
    lo = max(lut6 + lut_small / 2 + arith / 2, ff / 4)
    hi = max(lut6 + lut_small / 1.5 + arith / 2, ff / 4)
    return {
        "ALUT6": lut6, "ALUT2-5": lut_small, "ALUT_ARITH (bits)": arith, "FF": ff,
        "ALM estimate (low)": round(lo), "ALM estimate (high)": round(hi),
        "M10K": g("MISTRAL_M10K"), "MLAB": g("MISTRAL_MLAB"),
        "MUL27X27": g("MISTRAL_MUL27X27"), "MUL18X18": g("MISTRAL_MUL18X18"), "MUL9X9": g("MISTRAL_MUL9X9"),
    }


if __name__ == "__main__":
    sys.exit(main())
