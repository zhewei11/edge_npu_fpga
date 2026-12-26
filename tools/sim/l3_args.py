#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Print the L3 testbench plusargs that preload one network's input and dump its outputs.

    tools/sim/l3_args.py --net pnet_s5 [--cases build/sim/cases] [--dump-dir .]

Addresses come from build/dla_image/dla_image.json, so the dumps are directly comparable with
the L2 outputs (build/sim/out/<net>.<tensor>.bin).
"""
import argparse, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--net", required=True)
    ap.add_argument("--image-json", default=os.path.join(ROOT, "build/dla_image/dla_image.json"))
    ap.add_argument("--cases", default=os.path.join(ROOT, "build/sim/cases"))
    ap.add_argument("--dump-dir", default=".")
    a = ap.parse_args()
    nets = {n["name"]: n for n in json.load(open(a.image_json))["networks"]}
    args = []
    for t in nets[a.net]["tensors"]:
        if t["kind"] == "input":
            args.append(f"+load={os.path.join(a.cases, a.net + '.in.bin')}@{t['addr']:x}")
        elif t["kind"] == "output":
            args.append(f"+dump={t['addr']:x}:{t['size']}:{os.path.join(a.dump_dir, a.net + '.' + t['name'] + '.bin')}")
    print(" ".join(args))


if __name__ == "__main__":
    main()
