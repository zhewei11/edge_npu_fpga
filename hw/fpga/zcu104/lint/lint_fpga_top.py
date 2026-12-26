#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Elaborate the ZCU104 top with Verilator using exactly the Vivado source set.

    python3 hw/fpga/zcu104/lint/lint_fpga_top.py [build/fpga/zcu104/create_project.tcl]

Reads the generated create_project.tcl (files, defines, include dirs, top), adds port-compatible
stubs for the Xilinx primitives/IP (xilinx_stubs.sv) and runs 'verilator --lint-only'. Catches
missing modules/ports, wrong parameter or port widths and FPGA-only `ifdef paths before a Vivado
run. It does not replace Vivado synthesis (no timing, no resource mapping).
"""
import os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../.."))


def main():
    tcl = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build/fpga/zcu104/create_project.tcl")
    src = open(tcl).read().replace("$ROOT", ROOT)
    files = re.findall(r'^(?:read_verilog(?: -sv)?|add_files -norecurse) "([^"]+)"', src, re.M)
    defines = re.search(r"verilog_define \{([^}]*)\}", src).group(1).split()
    incdirs = re.findall(r'"([^"]+)"', re.search(r"include_dirs \[list ([^\]]*)\]", src).group(1))
    top = re.search(r"set_property top (\S+)", src).group(1)
    out = os.path.join(ROOT, "build/fpga/zcu104/lint")
    os.makedirs(out, exist_ok=True)
    f = os.path.join(out, "fpga_top.f")
    with open(f, "w") as fh:
        for d in defines:
            fh.write(f"+define+{d}\n")
        for d in incdirs:
            fh.write(f"+incdir+{d}\n")
        fh.write(os.path.join(HERE, "xilinx_stubs.sv") + "\n")
        fh.write(os.path.join(HERE, "translate_off_stubs.sv") + "\n")
        for p in files:
            fh.write(p + "\n")
    cmd = ["verilator", "--lint-only", "--no-timing", "-Wno-fatal", "-Wno-lint", "-Wno-style",
           "-Wno-MODDUP", "-Wno-MULTIDRIVEN", "-Wno-TIMESCALEMOD", "-Wno-PINMISSING", "-Wno-IMPLICIT",
           "-Wno-STMTDLY", "-Wno-UNOPTFLAT", "-Wno-SELRANGE", "--top-module", top, "-f", f]
    print(f"[lint] {len(files)} files, {len(defines)} defines, top {top}")
    r = subprocess.run(cmd, cwd=out, capture_output=True, text=True)
    log = r.stdout + r.stderr
    open(os.path.join(out, "lint.log"), "w").write(log)
    errs = [l for l in log.splitlines() if l.startswith("%Error")]
    warns = [l for l in log.splitlines() if l.startswith("%Warning")]
    for l in errs[:40]:
        print(l)
    print(f"[lint] {len(errs)} errors, {len(warns)} warnings (full log: {out}/lint.log)")
    return 1 if errs or r.returncode else 0


if __name__ == "__main__":
    sys.exit(main())
