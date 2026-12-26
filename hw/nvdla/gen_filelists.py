#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate NVDLA nv_small file lists for Verilator and Vivado.

    python3 hw/nvdla/gen_filelists.py [--vmod third_party/nvdla-hw/outdir/nv_small/vmod]

Writes (in build/nvdla/):
  nv_small_verilator.f  : -y search dirs + -v libraries + defines (Verilator resolves modules)
  nv_small_files.txt    : the exact file set NV_nvdla elaborates (from Verilator --MMD),
                          consumed by the Vivado/FuseSoC flow
  nv_small_defines.txt  : macro list shared by all tools
"""
import argparse, os, subprocess, sys, re

DEFINES = ["SYNTHESIS", "DESIGNWARE_NOEXIST", "VLIB_BYPASS_POWER_CG", "NV_FPGA_FIFOGEN",
           "FIFOGEN_MASTER_CLK_GATING_DISABLED", "FPGA", "DISABLE_TESTPOINTS"]
SIM_DEFINES = ["NO_PLI", "NO_PLI_OR_EMU"]
UNITS = ["top", "glb", "cdma", "csc", "cmac", "cacc", "sdp", "pdp", "cdp", "cbuf", "car",
         "csb_master", "nocif", "retiming", "cfgrom", "bdma", "rubik", "apb2csb"]

def main():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument("--vmod", default=os.path.join(root, "third_party/nvdla-hw/outdir/nv_small/vmod"))
    ap.add_argument("--out", default=os.path.join(root, "build/nvdla"))
    a = ap.parse_args()
    vmod = os.path.abspath(a.vmod)
    os.makedirs(a.out, exist_ok=True)
    lines = []
    for u in UNITS:
        d = os.path.join(vmod, "nvdla", u)
        if os.path.isdir(d):
            lines += [f"-y {d}", f"+incdir+{d}"]
    for d in ["rams/fpga/model", "vlibs", "include", "fifos"]:
        lines += [f"-y {os.path.join(vmod, d)}", f"+incdir+{os.path.join(vmod, d)}"]
    libs = ["vlibs/RANDFUNC.vlib", "vlibs/nv_assert_no_x.vlib", "nvdla/nocif/NV_NVDLA_XXIF_libs.v"]
    # fifos/*.v hold modules whose names differ from the file name: pass them as libraries
    libs += sorted("fifos/" + f for f in os.listdir(os.path.join(vmod, "fifos")) if f.endswith(".v"))
    for f in libs:
        lines.append(f"-v {os.path.join(vmod, f)}")
    lines += ["+libext+.v+.sv+.vlib"]
    lines += [f"+define+{d}" for d in DEFINES + SIM_DEFINES]
    vf = os.path.join(a.out, "nv_small_verilator.f")
    open(vf, "w").write("\n".join(lines) + "\n")
    open(os.path.join(a.out, "nv_small_defines.txt"), "w").write("\n".join(DEFINES) + "\n")
    # resolve the exact file set with Verilator (--MMD dependency output)
    mdir = os.path.join(a.out, "deps")
    cmd = ["verilator", "--cc", "--MMD", "--Mdir", mdir, "-Wno-fatal", "-Wno-lint", "-Wno-style",
           "-Wno-MODDUP", "--top-module", "NV_nvdla", "-f", vf,
           os.path.join(vmod, "nvdla/top/NV_nvdla.v")]
    print(" ".join(cmd[:8]), "...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-4000:]); sys.exit(r.returncode)
    dep = open(os.path.join(mdir, "VNV_nvdla__ver.d")).read()
    files = sorted({f for f in re.split(r"\s+", dep.split(":", 1)[1].replace("\\\n", " "))
                    if f.startswith(vmod) and (f.endswith(".v") or f.endswith(".vlib") or f.endswith(".sv"))})
    open(os.path.join(a.out, "nv_small_files.txt"), "w").write("\n".join(files) + "\n")
    print(f"{len(files)} NVDLA source files -> {a.out}/nv_small_files.txt")

if __name__ == "__main__":
    main()
