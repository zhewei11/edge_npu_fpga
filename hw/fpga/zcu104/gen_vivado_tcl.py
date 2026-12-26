#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the Vivado project script for X-HEEP + NVDLA nv_small on the ZCU104.

    python3 hw/fpga/zcu104/gen_vivado_tcl.py [--xheep-work DIR] [--out build/fpga/zcu104]

Run on the machine that runs Vivado, after:
  make xheep-gen         X-HEEP mcu-gen with configs/xheep_nvdla.py
  make xheep-fpga-setup  X-HEEP FuseSoC 'zcu104' target, --setup only: writes X-HEEP's Vivado tcl
                         (the X-HEEP file list) and the generated prim packages
  make nvdla-filelists   build/nvdla/nv_small_{files.txt,verilator.f}

Writes <out>/create_project.tcl. Every path in it is relative to $ROOT (the repository root,
derived from the script location), so the generated script can be copied together with the tree.

What it takes from X-HEEP's generated tcl: the RTL list (minus X-HEEP's own top-level wrapper),
verilog defines, include dirs, the SRAM IP script (xilinx_mem_gen_8192 for sram_wrapper) and
the XDC files (pin_assign.xdc is reused unchanged: our wrapper keeps X-HEEP's port names).
It drops X-HEEP's clocking-wizard IP: our wrapper instantiates an MMCME4 directly.
"""
import argparse
import glob
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
XHEEP = os.path.join(ROOT, "third_party/x-heep")

OUR_RTL = [
    "hw/rtl/dla_sync_fifo.sv",
    "hw/rtl/dla_mem.sv",
    "hw/rtl/nvdla_dbb_slave.sv",
    "hw/rtl/nvdla_reg2csb.sv",
    "hw/rtl/dla_obi_cdc_port.sv",
    "hw/rtl/nvdla_subsystem.sv",
    "hw/rtl/dla_rstgen.sv",
    "hw/rtl/nvdla_xheep_glue.sv",
    "hw/fpga/zcu104/xilinx_xheep_nvdla_wrapper.sv",
]
OUR_XDC = ["hw/fpga/zcu104/xheep_nvdla.xdc"]
OUR_SYNTH_XDC = ["hw/fpga/zcu104/xheep_nvdla_synth.xdc"]
TOP = "xilinx_xheep_nvdla_wrapper"
PROJECT = "xheep_nvdla_zcu104"
DROP_XHEEP_RTL = ("hw/fpga/xilinx_core_v_mini_mcu_wrapper.sv",)
DROP_XHEEP_SOURCES = ("xilinx_generate_clk_wizard.tcl",)


def find_xheep_work():
    cands = [d for d in glob.glob(os.path.join(XHEEP, "build", "openhwgroup.org_systems_core-v-mini-mcu_*",
                                               "zcu104-vivado")) if os.path.isdir(d)]
    if not cands:
        sys.exit("X-HEEP zcu104 FuseSoC setup not found: run 'make xheep-fpga-setup' first")
    return sorted(cands)[-1]


def reroot(path):
    """Map an absolute path written on another machine (file lists) onto this checkout."""
    if os.path.exists(path):
        return os.path.abspath(path)
    m = re.search(r"/(third_party/.*|hw/.*|build/.*)$", path)
    if m and os.path.exists(os.path.join(ROOT, m.group(1))):
        return os.path.join(ROOT, m.group(1))
    sys.exit(f"missing source: {path}")


def rel(path):
    r = os.path.relpath(os.path.abspath(path), ROOT)
    if r.startswith(".."):
        sys.exit(f"{path} is outside the repository")
    return r


def tcl_path(path):
    return f'"$ROOT/{rel(path)}"'


def parse_xheep(work):
    tcls = [f for f in glob.glob(os.path.join(work, "*.tcl"))
            if not re.search(r"_(run|synth|pgm|netlist)\.tcl$", f)]
    if len(tcls) != 1:
        sys.exit(f"expected one FuseSoC project tcl in {work}, found {tcls}")
    src = open(tcls[0]).read()
    res = lambda p: os.path.normpath(os.path.join(work, p))
    rtl = [res(p) for p in re.findall(r"^read_verilog(?: -sv)? \{([^}]+)\}", src, re.M)]
    rtl = [p for p in rtl if not p.endswith(DROP_XHEEP_RTL)]
    sources = [res(p) for p in re.findall(r"^source \{([^}]+)\}", src, re.M)]
    sources = [p for p in sources if not p.endswith(DROP_XHEEP_SOURCES)]
    xdc = [res(p) for p in re.findall(r"^read_xdc \{([^}]+)\}", src, re.M)]
    m = re.search(r"verilog_define \{([^}]*)\}", src)
    defines = m.group(1).split() if m else []
    m = re.search(r"include_dirs \[list ([^\]]*)\]", src)
    incdirs = [res(p) for p in m.group(1).split()] if m else []
    m = re.search(r"set_param board.repoPaths \{([^}]*)\}", src)
    boards = [res(p) for p in m.group(1).split()] if m else []
    m = re.search(r"set_property part (\S+)", src)
    part = m.group(1) if m else "xczu7ev-ffvc1156-2-e"
    m = re.search(r"set_property board_part (\S+)", src)
    board_part = m.group(1) if m else None
    return dict(rtl=rtl, sources=sources, xdc=xdc, defines=defines, incdirs=incdirs, boards=boards,
                part=part, board_part=board_part)


def parse_nvdla(files_txt, vf):
    # The .vlib files (RANDFUNC, nv_assert_no_x) are simulation libraries: never instantiated
    # under SYNTHESIS, and RANDFUNC.vlib uses SystemVerilog casts Vivado rejects in a Verilog file.
    files = [reroot(l.strip()) for l in open(files_txt) if l.strip() and not l.strip().endswith(".vlib")]
    incdirs, defines = [], []
    for l in open(vf):
        l = l.strip()
        if l.startswith("+incdir+"):
            incdirs.append(reroot(l[len("+incdir+"):]))
        elif l.startswith("+define+"):
            d = l[len("+define+"):]
            if d not in ("NO_PLI", "NO_PLI_OR_EMU"):  # simulation-only (Verilator) macros
                defines.append(d)
    return files, incdirs, defines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xheep-work", help="X-HEEP FuseSoC zcu104-vivado work dir (default: auto)")
    ap.add_argument("--nvdla-files", default=os.path.join(ROOT, "build/nvdla/nv_small_files.txt"))
    ap.add_argument("--nvdla-f", default=os.path.join(ROOT, "build/nvdla/nv_small_verilator.f"))
    ap.add_argument("--out", default=os.path.join(ROOT, "build/fpga/zcu104"))
    a = ap.parse_args()

    xh = parse_xheep(os.path.abspath(a.xheep_work) if a.xheep_work else find_xheep_work())
    nv_files, nv_inc, nv_def = parse_nvdla(a.nvdla_files, a.nvdla_f)
    ours = [os.path.join(ROOT, f) for f in OUR_RTL]
    for f in ours + [os.path.join(ROOT, f) for f in OUR_XDC + OUR_SYNTH_XDC] + xh["rtl"] + xh["xdc"] + xh["sources"]:
        if not os.path.exists(f):
            sys.exit(f"missing: {f}")

    defines, seen = [], set()
    for d in xh["defines"] + nv_def:  # dedupe by macro name (X-HEEP: SYNTHESIS=1, NVDLA: SYNTHESIS)
        if d.split("=")[0] not in seen:
            seen.add(d.split("=")[0])
            defines.append(d)
    incdirs = list(dict.fromkeys(xh["incdirs"] + nv_inc))
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    up = os.path.relpath(ROOT, out)

    L = []
    w = L.append
    w("# Generated by hw/fpga/zcu104/gen_vivado_tcl.py -- do not edit.")
    w("# X-HEEP (cv32e40p) + NVDLA nv_small on ZCU104. Usage (from the repository root):")
    w(f"#   vivado -mode batch -source {rel(out)}/create_project.tcl")
    w(f"#   vivado -mode batch -source hw/fpga/zcu104/build_bitstream.tcl")
    w(f"set ROOT [file normalize [file join [file dirname [file normalize [info script]]] {up}]]")
    w(f"set PROJ_DIR \"$ROOT/{rel(out)}/vivado\"")
    if xh["boards"]:
        w("set_param board.repoPaths [list " + " ".join(tcl_path(b) for b in xh["boards"]) + "]")
    w(f"create_project {PROJECT} $PROJ_DIR -part {xh['part']} -force")
    if xh["board_part"]:
        w(f"if {{[catch {{set_property board_part {xh['board_part']} [current_project]}}]}} {{")
        w("  puts \"WARNING: ZCU104 board files not found; continuing with the bare part (no board IP is used)\"")
        w("}")
    w("set_property source_mgmt_mode None [current_project]")
    w("set_property verilog_define {" + " ".join(defines) + "} [get_filesets sources_1]")
    w("")
    w(f"# ---- X-HEEP ({len(xh['rtl'])} files, from the FuseSoC zcu104 target)")
    for f in xh["rtl"]:
        w(f"read_verilog -sv {tcl_path(f)}")
    w("")
    w(f"# ---- NVDLA nv_small ({len(nv_files)} files, Verilog-2001)")
    for f in nv_files:
        w(f"read_verilog {tcl_path(f)}")
    w("")
    w("# ---- edge_npu_fpga integration RTL")
    for f in ours:
        w(f"read_verilog -sv {tcl_path(f)}")
    w("")
    w("# ---- IP: X-HEEP SRAM banks (xilinx_mem_gen_8192 used by sram_wrapper under FPGA_XILINX)")
    for f in xh["sources"]:
        w(f"source {tcl_path(f)}")
    w("")
    w("# ---- constraints: X-HEEP pins/CDC + ours (clocks, NVDLA clock groups)")
    for f in xh["xdc"] + [os.path.join(ROOT, x) for x in OUR_XDC]:
        w(f"read_xdc {tcl_path(f)}")
    for f in [os.path.join(ROOT, x) for x in OUR_SYNTH_XDC]:
        w(f"read_xdc {tcl_path(f)}")
        w(f"set_property USED_IN_IMPLEMENTATION false [get_files {tcl_path(f)}]")
    w("")
    w("set_property include_dirs [list " + " ".join(tcl_path(d) for d in incdirs) + "] [get_filesets sources_1]")
    w(f"set_property top {TOP} [current_fileset]")
    w("set_property STEPS.WRITE_BITSTREAM.ARGS.BIN_FILE true [get_runs impl_1]")
    w("# Retiming helps the NVDLA datapath at 100 MHz; keep hierarchy for readable utilisation reports.")
    w("set_property STEPS.SYNTH_DESIGN.ARGS.RETIMING true [get_runs synth_1]")
    w("set_property STEPS.SYNTH_DESIGN.ARGS.FLATTEN_HIERARCHY rebuilt [get_runs synth_1]")
    w(f"puts \"project {PROJECT} created in $PROJ_DIR\"")

    path = os.path.join(out, "create_project.tcl")
    open(path, "w").write("\n".join(L) + "\n")
    print(f"wrote {path}: {len(xh['rtl'])} X-HEEP + {len(nv_files)} NVDLA + {len(ours)} project files, "
          f"{len(defines)} defines, {len(incdirs)} include dirs")


if __name__ == "__main__":
    main()
