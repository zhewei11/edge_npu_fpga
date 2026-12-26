#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run NVIDIA's own nv_small trace tests on the NVDLA RTL used in this repo, with Verilator.

The tests, their expected CRCs, the converter and the C++ test bench all come from nvdla/hw
(verif/tests/trace_tests/nv_small, verif/verilator, verif/tools); nothing in third_party is modified.
Two lines are corrected in copies: the test bench read a std::map entry after erasing it, which skipped the
CRC check and still printed PASS; the converter rejected traces that name the memory "pri_mem" instead of 1.
A test counts as passed only if its CRC was really compared. Tests of the SDP EW unit are reported as "N/A"
when spec/defs says this configuration is built without that unit.

  python3 tools/sim/nvdla_official_tests.py [--jobs 8] [--filter dc_] [--corrupt]
--corrupt changes one expected CRC per test: every test must then fail (checks the checker).
"""
import argparse
import os
import pathlib
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
HW = ROOT / "third_party/nvdla-hw"
TESTS = HW / "verif/tests/trace_tests/nv_small"
OUT = ROOT / "build/sim/nvdla_official"
FLIST = ROOT / "build/nvdla/nv_small_verilator.f"
BIN = OUT / "obj/VNV_nvdla"


BUG = """					syncpts.erase(it);
					
					return it->first;"""
FIX = """					uint32_t id = it->first;
					syncpts.erase(it);
					return id;"""


CONV_BUG = 'assert toks[2] == "1" # memory_type'
CONV_FIX = 'assert toks[0] == "CHECK_NOTHING" or toks[2].upper() in ("1", "PRI_MEM")'


def has_ew():
    return "#define NVDLA_SDP_EW_ENABLE" in (HW / "outdir/nv_small/spec/defs/project.h").read_text()


def build(jobs):
    (OUT / "obj").mkdir(parents=True, exist_ok=True)
    tb = (HW / "verif/verilator/nvdla.cpp").read_text()
    assert tb.count(BUG) == 1, "nvdla.cpp has changed: check the correction"
    tb = tb.replace(BUG, FIX)
    if not (OUT / "nvdla.cpp").exists() or (OUT / "nvdla.cpp").read_text() != tb:
        (OUT / "nvdla.cpp").write_text(tb)
    conv = (HW / "verif/verilator/new_trace_to_verilator.py").read_text()
    assert conv.count(CONV_BUG) == 1, "new_trace_to_verilator.py has changed: check the correction"
    (OUT / "new_trace_to_verilator.py").write_text(conv.replace(CONV_BUG, CONV_FIX))
    cmd = ["verilator", "--cc", "--exe", "--build", "-j", str(jobs), "-O3", "--x-assign", "fast", "--x-initial", "fast", "--noassert",
           "-Wno-fatal", "-Wno-lint", "-Wno-style", "-Wno-MODDUP", "-Wno-TIMESCALEMOD", "-Wno-MULTIDRIVEN", "--top-module", "NV_nvdla",
           "-f", str(FLIST), "-CFLAGS", f"-O2 -w -I{HW}/outdir/nv_small/vmod", "--Mdir", str(OUT / "obj"),
           str(HW / "outdir/nv_small/vmod/nvdla/top/NV_nvdla.v"), str(OUT / "nvdla.cpp"), "-o", "VNV_nvdla"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    (OUT / "build.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f"build failed, see {OUT / 'build.log'}\n{r.stderr[-1500:]}")


def run(name, corrupt):
    d = OUT / "tests" / name
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(HW / "outdir/nv_small/spec/manual"), PYTHONDONTWRITEBYTECODE="1")
    cfg = next((TESTS / name).glob("*.cfg"))
    for c in ([sys.executable, HW / "verif/tools/nvdla_trace_parser.py", "--file_path", cfg],):
        r = subprocess.run([str(x) for x in c], cwd=d, env=env, capture_output=True, text=True)
        if r.returncode:
            return name, "ERROR", 0, 0, "trace parser: " + r.stderr[-200:]
    checks = d / "trace_parser_cmd_result_checker_command.log"
    if corrupt:
        lines = [ln.split() for ln in checks.read_text().splitlines()]
        for t in lines:
            if t[0] == "CHECK_CRC":
                t[5] = "%X" % (int(t[5], 16) ^ 1)
                break
        checks.write_text("\n".join(" ".join(t) for t in lines) + "\n")
    r = subprocess.run([sys.executable, str(OUT / "new_trace_to_verilator.py"), str(d), str(d / "trace.bin")],
                       cwd=d, env=env, capture_output=True, text=True)
    if r.returncode:
        return name, "ERROR", 0, 0, "converter: " + r.stderr[-200:]
    # the test bench prints every bus beat: keep only the results
    p = subprocess.run(f"set -o pipefail; '{BIN}' trace.bin | grep -aE 'CRC (matched|mismatch)|PASS|FAIL|ERROR|done at|mismatch'", shell=True,
                       executable="/bin/bash", cwd=d, capture_output=True, text=True, timeout=1500)
    (d / "result.log").write_text(p.stdout + p.stderr)
    (d / "trace.bin").unlink()
    crc = len(re.findall(r"CRC matched", p.stdout))
    ticks = re.search(r"done at (\d+)", p.stdout)
    ok = p.returncode == 0 and "*** PASS" in p.stdout and "FAIL" not in p.stdout and "ERROR" not in p.stdout and crc > 0
    if not ok and "_ew_" in name and not has_ew():
        return name, "N/A", crc, 0, "needs the SDP EW unit, which nv_small does not have"
    return name, "PASS" if ok else "FAIL", crc, int(ticks[1]) // 2 if ticks else 0, "" if ok else (p.stdout + p.stderr)[-300:].strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--filter", default="")
    ap.add_argument("--corrupt", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    build(a.jobs)
    print(f"[nvdla] test bench built in {time.time() - t0:.0f} s", flush=True)
    names = sorted(p.name for p in TESTS.iterdir() if p.is_dir() and a.filter in p.name)
    names.sort(key=lambda n: -sum(f.stat().st_size for f in (TESTS / n).iterdir()))      # long ones first
    res = []
    with ThreadPoolExecutor(a.jobs) as ex:
        for r in ex.map(lambda n: run(n, a.corrupt), names):
            res.append(r)
            if r[1] not in ("PASS", "N/A"):
                print(f"{r[1]:5s} {r[0]}  {r[4]}", flush=True)
    res.sort()
    (OUT / "summary.txt").write_text("".join(f"{s:5s} {n:45s} CRC checks {c}  cycles {t}\n" for n, s, c, t, _ in res))
    groups = {}
    for n, s, c, _, _ in res:
        g = groups.setdefault(n.split("_")[0], [0, 0, 0, 0])
        g[0] += s == "PASS"; g[1] += s != "N/A"; g[2] += c; g[3] += s == "N/A"
    for g, (p, t, c, x) in sorted(groups.items()):
        print(f"  {g:4s} {p}/{t} passed, {c} CRC checks" + (f", {x} not applicable (no SDP EW unit in nv_small)" if x else ""))
    p = sum(r[1] == "PASS" for r in res)
    na = sum(r[1] == "N/A" for r in res)
    print(f"[nvdla] {p}/{len(res) - na} applicable official nv_small tests passed, {sum(r[2] for r in res)} CRC checks, "
          f"{time.time() - t0:.0f} s")
    sys.exit(p != (0 if a.corrupt else len(res) - na))


if __name__ == "__main__":
    main()
