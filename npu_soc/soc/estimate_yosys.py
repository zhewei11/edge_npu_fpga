#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Resource estimate of the VexRiscv + NPU SoC with Yosys (no vendor tool needed).

The bulk memory (npu_ram_tdp) is a black box: Yosys has no true-dual-port M10K/URAM mapping, so its
blocks and the read multiplexers behind them are added analytically. Everything else is synthesised.
Yosys does not place, route or time anything; Quartus/Vivado reports are the final numbers.

  python npu_soc/soc/estimate_yosys.py [--tcm-kb 896]
  python npu_soc/soc/estimate_yosys.py --cop [N=16,CORES=4,KB=256,XB=16 ...] [--depth]
                                                    the stand-alone coprocessor (rtl/cop) in these sizes instead, for ZCU102 / ZCU104
                                                    --depth: also its longest paths, for sizes with one engine (netlist_depth.py)
Needs (without --cop) build/npu/soc (npu_soc.py) and build/npu/quartus_sdram (npu_soc.py --target cv5cea9 --sdram).
"""
import argparse
import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/fpga"))
from estimate_nvdla_yosys import cyclonev_summary  # noqa: E402
import netlist_depth  # noqa: E402

RTL = ROOT / "npu_soc/rtl"
STUB = """(* blackbox *) module npu_ram_tdp #(parameter DEPTH=1024, parameter AW=10, parameter INIT_BASE="", parameter IDX=0)
(input clk, a_en, a_we, input [AW-1:0] a_addr, input [7:0] a_d, output [7:0] a_q,
 input b_en, b_we, input [AW-1:0] b_addr, input [7:0] b_d, output [7:0] b_q); endmodule
"""
# I/O cells and PLL of the Quartus netlist: no logic cells
VENDOR = """(* blackbox *) module ALTDDIO_OUT #(parameter WIDTH=1)(input datain_h, datain_l, outclock, output dataout); endmodule
(* blackbox *) module ALTDDIO_IN #(parameter WIDTH=1)(input datain, inclock, output dataout_h, dataout_l); endmodule
(* blackbox *) module DFF(input clk, clrn, d, prn, output q); endmodule
(* blackbox *) module DFFE(input clk, clrn, d, ena, prn, output q); endmodule
(* blackbox *) module ALTPLL #(parameter BANDWIDTH_TYPE="", CLK0_DIVIDE_BY=1, CLK0_DUTY_CYCLE=1, CLK0_MULTIPLY_BY=1, CLK0_PHASE_SHIFT=0,
 CLK1_DIVIDE_BY=1, CLK1_DUTY_CYCLE=1, CLK1_MULTIPLY_BY=1, CLK1_PHASE_SHIFT=0, COMPENSATE_CLOCK="", INCLK0_INPUT_FREQUENCY=1, OPERATION_MODE="")
 (input ARESET, FBIN, INCLK, PFDENA, PLLENA, input [4:0] CLKENA, input [3:0] EXTCLKENA, output [4:0] CLK, output LOCKED); endmodule
"""
DEV = {"cyclonev": dict(ALM=113560, FF=454240, M10K=1220, DSP=342),
       "xcup": dict(LUT=230400, FF=460800, BRAM=312, DSP=1728)}   # 5CEFA9F23I7N, ZCU104 (XCZU7EV)
ZU9EG = dict(LUT=274080, FF=548160, BRAM=912, DSP=2520)            # ZCU102


def synth(job):
    name, family, soc, out = job
    top = name.replace("_sdram", "")
    d = out / f"{name}_{family}"
    d.mkdir(parents=True, exist_ok=True)
    tcm = (RTL / "npu_tcm.v").read_text()
    (d / "tcm_bb.v").write_text(tcm[:tcm.index("// Quartus/Vivado true-dual-port")] + STUB + VENDOR)
    src = [str(RTL / "npu_core.v"), str(RTL / "npu_requant.v")]
    if top == "npu_soc":
        qsf = (soc / "gateware/npu_soc.qsf").read_text()
        cpu = next(w.strip('"') for w in qsf.replace("{", " ").replace("}", " ").split() if "VexRiscv" in w)
        src += [str(soc / "gateware/npu_soc.v"), cpu, str(d / "tcm_bb.v")]
    cmd = "synth_intel_alm -family cyclonev" if family == "cyclonev" else "synth_xilinx -family xcup -noiopad"
    (d / "run.ys").write_text(f"read_verilog -sv {' '.join(src)}\n{cmd} -top {top} -flatten\ntee -q -o {d}/stat.json stat -json\n"
                              if family == "xcup" else
                              f"read_verilog -sv {' '.join(src)}\n{cmd} -top {top}\nflatten\ntee -q -o {d}/stat.json stat -json\n")
    r = subprocess.run(["yosys", "-q", "-l", str(d / "yosys.log"), str(d / "run.ys")], cwd=soc / "gateware" if top == "npu_soc" else d, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{name}/{family}: yosys failed\n{r.stderr[-1500:]}")
    cells = json.loads((d / "stat.json").read_text())["design"]["num_cells_by_type"]
    return name, family, cells


def cop(size, out, depth):
    """The coprocessor with the parameters `size` (dict); its local buffers' RAMs are black boxes, added as KB / 4 BRAM36 per engine."""
    d = out / ("cop_" + "".join(f"{k.lower()}{v}" for k, v in size.items()))
    d.mkdir(parents=True, exist_ok=True)
    buf = (RTL / "cop/npu_lbuf.v").read_text()
    (d / "lbuf_bb.v").write_text(buf[:buf.index("// One byte lane of one bank")] + """(* blackbox *) module npu_ram_rw_r #(parameter AW = 14)
(input clk, a_en, a_we, b_en, input [AW-1:0] a_addr, b_addr, input [7:0] a_d, output [7:0] a_q, b_q); endmodule
""")
    src = [str(f) for f in sorted((RTL / "cop").glob("*.v")) if f.name != "npu_lbuf.v"] + [str(RTL / "npu_requant.v"), str(d / "lbuf_bb.v")]
    chp = " ".join(f"-set {k} {v}" for k, v in size.items())
    # hierarchical: an engine is synthesised once, however many there are
    (d / "run.ys").write_text(f"read_verilog -sv -defer {' '.join(src)}\nchparam {chp} npu_cop\nsynth_xilinx -family xcup -noiopad -top npu_cop\n"
                              f"flatten\ntee -q -o {d}/stat.json stat -json\n" + (f"write_json {d}/net.json\n" if depth else ""))
    r = subprocess.run(["yosys", "-q", "-l", str(d / "yosys.log"), str(d / "run.ys")], cwd=d, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{size}: yosys failed\n{r.stderr[-1500:]}")
    paths = netlist_depth.analyse(d / "net.json") if depth else None
    return size, summarize("npu_cop", "xcup", json.loads((d / "stat.json").read_text())["design"]["num_cells_by_type"], size["KB"] * size["CORES"]), paths


def summarize(top, family, cells, kb):
    soc = top != "npu_core"
    if family == "cyclonev":
        s = cyclonev_summary(cells)
        dsp = s["MUL27X27"] + -(-s["MUL18X18"] // 2) + -(-s["MUL9X9"] // 3)
        # 8K x 1 blocks: kb/8 deep per byte lane; an N:1 mux is about N/3 6-input LUTs per bit, 2 ports x 64 bits
        mux = round(128 * (kb / 64) / 3) if soc else 0
        extra = mux + 10 * -(-s["MLAB"] // 20)      # an MLAB (32 x 20 bit) uses a whole LAB = 10 ALMs
        return {"ALM low": s["ALM estimate (low)"] + extra, "ALM high": s["ALM estimate (high)"] + extra, "FF": s["FF"],
                "M10K": s["M10K"] + (kb if soc else 0), "MLAB": s["MLAB"], "DSP": dsp, "of which bulk-memory read mux (ALM)": mux}
    g = lambda *k: sum(cells.get(x, 0) for x in k)
    lut = g(*[f"LUT{i}" for i in range(1, 7)]) + g("RAM32X1D", "RAM64X1D", "SRL16E", "SRLC32E") + 8 * g("RAM32M16", "RAM64M8") + 4 * g("RAM32M", "RAM64M")
    return {"LUT": lut, "FF": g("FDRE", "FDSE", "FDCE", "FDPE"), "BRAM36": g("RAMB36E2") + g("RAMB18E2") / 2 + (-(-kb // 4) if soc else 0),
            "DSP": g("DSP48E2")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tcm-kb", type=int, default=896)
    ap.add_argument("--soc", type=pathlib.Path, default=ROOT / "build/npu/soc")
    ap.add_argument("--soc-sdram", type=pathlib.Path, default=ROOT / "build/npu/quartus_sdram")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "build/npu/yosys")
    ap.add_argument("--cop", nargs="*", metavar="N=..,CORES=..")
    ap.add_argument("--depth", action="store_true")
    ap.add_argument("--families", nargs="+", default=["cyclonev", "xcup"])
    a = ap.parse_args()
    if a.cop is not None:
        sizes = []
        for text in a.cop or ["N=8", "N=16,KB=512,XB=16", "N=16,CORES=4,KB=256,XB=16"]:
            p = {k: int(v) for k, v in (x.split("=") for x in text.split(","))}
            n = p.get("N", 8)
            sizes.append(dict(dict(N=n, CORES=1, RQ=n, KB=512, WAW=10 if n == 8 else 9, XB=8), **p))
        res = []
        with ThreadPoolExecutor(5) as ex:
            for size, r, paths in ex.map(lambda z: cop(z, a.out.resolve(), a.depth and z["CORES"] == 1), sizes):
                print(" ".join(f"{k}={v}" for k, v in size.items()) + f": {size['CORES'] * size['N'] ** 2} MACs, " + ", ".join(f"{k} {v:g}" for k, v in r.items()))
                for board, d in (("ZCU102", ZU9EG), ("ZCU104", DEV["xcup"])):
                    print(f"    {board}: " + ", ".join(f"{k} {100 * v / d[k.replace('BRAM36', 'BRAM')]:.0f}%" for k, v in r.items()), flush=True)
                if paths:
                    netlist_depth.show(paths[0][:3], paths[1], "    ")
                res.append(dict(size=size, cells=r))
        (a.out / "summary_cop.json").write_text(json.dumps(res, indent=1))
        return
    jobs = [(t, f, a.soc.resolve(), a.out.resolve()) for f in a.families for t in ("npu_core", "npu_soc")]
    if "cyclonev" in a.families:
        jobs.append(("npu_soc_sdram", "cyclonev", a.soc_sdram.resolve(), a.out.resolve()))
    res = {}
    with ThreadPoolExecutor(4) as ex:
        for top, fam, cells in ex.map(synth, jobs):
            res[f"{top}/{fam}"] = r = summarize(top, fam, cells, a.tcm_kb)
            d = DEV[fam]
            pct = lambda k, v: f" ({100 * v / d[k]:.0f}%)" if k in d else ""
            print(f"{top:13s} {fam:9s} " + ", ".join(f"{k} {v}{pct(k.split()[0].replace('BRAM36', 'BRAM'), v)}" for k, v in r.items()))
    (a.out / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
