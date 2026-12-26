#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Resource estimate of the X-HEEP side of the SoC (X-HEEP + NVDLA glue) with sv2v + Yosys.

    python3 tools/fpga/estimate_xheep_yosys.py [--family cyclonev|xcup] [--hier] [--out DIR]

Needs sv2v (brew install sv2v) and Yosys, plus `make xheep-fpga-setup` (X-HEEP file list).
Steps:
  1. takes the ZCU104 file list (X-HEEP FuseSoC tcl + our RTL, see hw/fpga/zcu104/gen_vivado_tcl.py)
  2. converts it to one Verilog-2005 file with sv2v (top: the ZCU104 wrapper), with the fixes a
     Quartus flow also needs (see docs/cyclone_v_evaluation.md section 6):
       - axi_pkg.sv: function-local typedef sv2v cannot parse -> plain cast (patched copy)
       - XSIM defined: skips SVA assertions in the AXI library
       - apb_to_reg.sv / axi_lite_to_apb.sv dropped (unused, need the APB interface)
       - part-selects of literal constants emitted by sv2v -> the matching localparam
       - real'() casts, $finish/$display inside functions removed (FPU code, not instantiated)
  3. Yosys: NVDLA (NV_nvdla) and the tensor memory (dla_mem) are black boxes, as are the Xilinx
     primitives and X-HEEP's SRAM macro (8 x xilinx_mem_gen_8192 = 256 KiB). So the result is
     X-HEEP logic + glue only; add NVDLA (estimate_nvdla_yosys.py) and the SRAM yourself.
--hier keeps the hierarchy and prints the biggest modules (totals are ~30% higher than flat).
About 8 min and ~2 GB on an M-series Mac. Treat as an estimate: Yosys maps more LUTs than Vivado
or Quartus synthesis.
"""
import argparse, functools, json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "hw/fpga/zcu104"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_vivado_tcl as zcu  # noqa: E402
from estimate_nvdla_yosys import cyclonev_summary  # noqa: E402

TOP = zcu.TOP
DROP = ("register_interface/src/apb_to_reg.sv", "axi/src/axi_lite_to_apb.sv")
AXI_PKG = "pulp_platform/axi/src/axi_pkg.sv"


def file_list(out):
    x = zcu.parse_xheep(zcu.find_xheep_work())
    files = []
    for p in x["rtl"]:
        if p.endswith((".svh", ".vh")) or p.endswith(DROP):
            continue
        if p.endswith(AXI_PKG):
            s = open(p).read()
            s = s.replace("      typedef shortint unsigned SU;\n", "").replace("return SU'(", "return shortint'(")
            p = os.path.join(out, "axi_pkg.sv")
            open(p, "w").write(s)
        files.append(p)
    files += [os.path.join(ROOT, f) for f in zcu.OUR_RTL]
    args = [f"-D{d}" for d in x["defines"] + ["XSIM"]] + [f"-I{i}" for i in x["incdirs"]]
    return files, args


def fix_verilog(src):
    s = open(src).read()
    # sv2v inlines packed-array localparams as literals and then part-selects them (not Verilog-2005)
    lps = {}
    for name, val in re.findall(r"localparam\s+(?:signed\s+)?\[[^\]]+\]\s+(\w+)\s*=\s*(\d+'s?h[0-9a-fA-F_]+);", s):
        lps.setdefault(val.replace("'sh", "'h").lower(), set()).add(name)
    def lit(m):
        names = lps.get(m.group(1).replace("'sh", "'h").lower(), set())
        if len(names) != 1:
            sys.exit(f"cannot map literal part-select {m.group(0)} to a unique localparam ({names})")
        return next(iter(names)) + "["
    s, n_lit = re.subn(r"(?<![\w'])(\d+'s?h[0-9a-fA-F_]+)\[", lit, s)
    s = re.sub(r"real'\((\w+)\)", r"\1", s)
    s = re.sub(r"(?m)^\s*\$finish\(1\);\n", "", s)
    s = re.sub(r"(?m)^\s*\$display\(.*\);\n", "", s)
    # dla_mem (2 MiB tensor memory) -> black box: keep the header up to the last port declaration
    m = re.search(r"(?ms)^module dla_mem \(.*?^endmodule\n", s)
    body = m.group(0)
    port = re.search(r"output\s+(?:wire|reg)\s*\[63:0\]\s*b_rdata_o;", body)
    head = body[:port.end()]
    s = s[:m.start()] + "(* blackbox *)\n" + head + "\nendmodule\n" + s[m.end():]
    open(src, "w").write(s)
    return n_lit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=("cyclonev", "xcup"), default="cyclonev")
    ap.add_argument("--hier", action="store_true", help="keep hierarchy, print the biggest modules")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    a.out = a.out or os.path.join(ROOT, f"build/fpga/yosys_xheep_{a.family}")
    os.makedirs(a.out, exist_ok=True)

    files, args = file_list(a.out)
    top_v = os.path.join(a.out, "soc_sv2v.v")
    t0 = time.time()
    r = subprocess.run(["sv2v", *args, f"--top={TOP}", "-w", top_v, *files], capture_output=True, text=True)
    open(os.path.join(a.out, "sv2v.log"), "w").write(r.stderr)
    if r.returncode:
        print(r.stderr[-2000:])
        return r.returncode
    n_lit = fix_verilog(top_v)
    n_mod = sum(1 for l in open(top_v) if l.startswith("module "))
    print(f"[sv2v] {len(files)} files -> {n_mod} modules ({n_lit} literal part-selects fixed) in {time.time() - t0:.0f} s")

    nv = [l.strip() for l in open(os.path.join(ROOT, "build/nvdla/nv_small_verilator.f"))]
    nv_opts = " ".join(("-I" + l[8:]) if l.startswith("+incdir+") else ("-D" + l[8:]) for l in nv
                       if l.startswith(("+incdir+", "+define+")) and "NO_PLI" not in l)
    nv_top = [l.strip() for l in open(os.path.join(ROOT, "build/nvdla/nv_small_files.txt"))
              if l.strip().endswith("/NV_nvdla.v")][0]
    synth = (f"synth_intel_alm -family cyclonev -top {TOP}" if a.family == "cyclonev"
             else f"synth_xilinx -family xcup -top {TOP} -flatten -noiopad -noclkbuf")
    if a.hier:
        synth += " -noflatten" if a.family == "cyclonev" else ""
        synth = synth.replace(" -flatten", "")
    stat = os.path.join(a.out, "xheep.stat")
    ys = os.path.join(a.out, "xheep.ys")
    with open(ys, "w") as f:
        f.write(f"read_verilog -sv -defer -overwrite {top_v}\n")
        f.write(f"read_verilog -sv -lib {ROOT}/hw/fpga/zcu104/lint/xilinx_stubs.sv\n")
        f.write(f"read_verilog -lib {nv_opts} {nv_top}\n")
        f.write(f"hierarchy -top {TOP}\n{synth}\n")
        f.write(f"tee -o {stat}.txt stat\ntee -q -o {stat}.json stat -json\n")
    t0 = time.time()
    r = subprocess.run(["yosys", "-q", "-l", os.path.join(a.out, "xheep.log"), ys], cwd=a.out)
    print(f"[yosys] rc={r.returncode} in {time.time() - t0:.0f} s")
    if r.returncode:
        return r.returncode
    d = json.load(open(stat + ".json"))
    mods = d["modules"]
    norm = lambda n: n if n in mods else ("\\" + n if "\\" + n in mods else None)

    @functools.lru_cache(None)
    def total(m):
        t = {}
        for k, v in mods[m].get("num_cells_by_type", {}).items():
            sub = norm(k)
            for kk, vv in (total(sub).items() if sub else [(k, 1)]):
                t[kk] = t.get(kk, 0) + vv * v
        return t

    cells = total(norm(TOP))
    if a.family == "cyclonev":
        summary = cyclonev_summary(cells)
    else:
        summary = {"LUT": sum(v for k, v in cells.items() if re.fullmatch(r"LUT[1-6]", k)),
                   "FF": sum(v for k, v in cells.items() if re.fullmatch(r"FD[CPRSE]E?", k)),
                   "LUTRAM cells": sum(v for k, v in cells.items() if k.startswith("RAM") and not k.startswith("RAMB")),
                   "DSP48E2": cells.get("DSP48E2", 0), "RAMB36E2": cells.get("RAMB36E2", 0)}
    json.dump(summary, open(os.path.join(a.out, "xheep.summary.json"), "w"), indent=1)
    for k, v in summary.items():
        print(f"  {k:24s} {v}")
    if a.hier:
        key = "ALM estimate (high)" if a.family == "cyclonev" else "LUT"
        rows = []
        for m in mods:
            t = total(m)
            s = cyclonev_summary(t) if a.family == "cyclonev" else {"LUT": sum(
                v for k, v in t.items() if re.fullmatch(r"LUT[1-6]", k))}
            if s[key] >= 800:
                rows.append((s[key], m))
        print(f"\n  biggest modules ({key}, hierarchical, includes submodules):")
        for v, m in sorted(rows, reverse=True)[:30]:
            print(f"  {v:8d}  {m[:100]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
