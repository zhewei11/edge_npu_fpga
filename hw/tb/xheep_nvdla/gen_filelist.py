#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""File lists for the full-SoC Verilator simulation (X-HEEP + NVDLA).

X-HEEP side: the .vc FuseSoC writes during `make mcu-gen` (target sim, tool verilator),
with relative paths made absolute and X-HEEP's own testbench (testharness, tb_top.cpp,
JTAG DPI) removed.
NVDLA side: build/nvdla/nv_small_verilator.f with SYNTHESIS replaced by SYNTH_LEVEL1_COMPILE + PRAND_OFF.
X-HEEP's simulation needs SYNTHESIS *undefined* (soc_ctrl's testbench exit-loop hook),
while NVDLA only needs to skip its sim-only code ($RollPLI calls, clock-gate monitors), which its own SYNTH_LEVEL1_COMPILE guard does. Remaining NVDLA
delay statements are ignored by --no-timing.
"""
import glob
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
XHEEP_BUILD = os.path.join(ROOT, "third_party/x-heep/build")
OUT = os.path.join(ROOT, "build/sim/xheep_nvdla")

DROP_SUFFIX = ("tb_top.cpp", "XHEEP_CmdLineOptions.cpp", "sim_jtag.c", "remote_bitbang.c",
               "/SimJTAG.sv", "/testharness.sv")  # SimJTAG.sv imports jtag_tick() from sim_jtag.c
DROP_EXACT = {"--Mdir .", "--cc", "--exe", "--top-module testharness"}


def main():
    vcs = glob.glob(os.path.join(XHEEP_BUILD, "openhwgroup.org_systems_core-v-mini-mcu_*/sim-verilator/*.vc"))
    if not vcs:
        sys.exit("X-HEEP sim file list not found: run `make xheep-gen` (mcu-gen) first")
    vc = vcs[0]
    base = os.path.dirname(vc)
    os.makedirs(OUT, exist_ok=True)

    def absol(p):
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

    out = []
    for line in open(vc):
        line = line.strip()
        if not line or line in DROP_EXACT or line.startswith("-G") or line.endswith(DROP_SUFFIX):
            continue
        if line.startswith("+incdir+"):
            out.append("+incdir+" + absol(line[len("+incdir+"):]))
        elif line.startswith("-CFLAGS -I"):
            out.append("-CFLAGS -I" + absol(line[len("-CFLAGS -I"):]))
        elif line.startswith("-"):
            out.append(line)
        else:
            out.append(absol(line))
    open(os.path.join(OUT, "xheep.vc"), "w").write("\n".join(out) + "\n")

    nv = open(os.path.join(ROOT, "build/nvdla/nv_small_verilator.f")).read().splitlines()
    nv = [l for l in nv if l.strip() != "+define+SYNTHESIS"] + ["+define+SYNTH_LEVEL1_COMPILE", "+define+PRAND_OFF", "+define+DISABLE_ASSERT_NO_X"]
    open(os.path.join(OUT, "nvdla_sim.f"), "w").write("\n".join(nv) + "\n")
    print(f"[gen] {len(out)} X-HEEP entries, {len(nv)} NVDLA entries -> {OUT}")


if __name__ == "__main__":
    main()
