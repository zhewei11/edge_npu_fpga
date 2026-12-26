#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pack NVDLA loadables into a bare-metal memory image for X-HEEP.

On Linux, the NVDLA UMD runtime parses the loadable at run time, allocates DMA
buffers, copies weights/descriptors into them and hands the KMD an address
list. X-HEEP has neither an MMU nor the memory for that, so this tool does the
UMD's job *offline*:

  * every memory-list entry of every network gets a fixed address in the
    NVDLA tensor memory (default 0xC000_0000, 2 MiB):
        - SET entries (weights, descriptors)  -> persistent area, de-duplicated
          across networks (the 6 P-Net scales share one weight pool)
        - ALLOC / INPUT / OUTPUT entries      -> scratch area, overlaid between
          networks (only one network runs at a time)
  * the per-task address list is resolved to absolute addresses
  * a pristine copy of every dependency graph is kept, because the firmware
    mutates it while running (the UMD reloads it before each submit)

Outputs (in --out):
  dla_image.bin   persistent-area bytes, to be placed at --base
  dla_nets.h/.c   C tables consumed by sw/nvdla_bm (address lists, tensors, ...)
  dla_image.json  same information for the Python / testbench tools

    python tools/nvdla/pack.py --manifest build/models/mtcnn/manifest.json \
        --loadables build/loadables --out build/dla_image --reserve frame:230400
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loadable import Loadable, DLA_SUB_IF, PIXEL_FMT_FEATURE_X8  # noqa: E402

FLAG_SET, FLAG_INPUT, FLAG_OUTPUT = 2, 4, 8
CPU_ONLY_SUBIF = {"NETWORK_DESC", "DEP_GRAPH", "OP_LIST", "SURF_LIST", "LUT_LIST"}


def align(x, a):
    return (x + a - 1) // a * a


def c_ident(s):
    return "".join(ch if ch.isalnum() else "_" for ch in s)


class Packer:
    def __init__(self, base, size, hw_align, cpu_align):
        self.base, self.size = base, size
        self.hw_align, self.cpu_align = hw_align, cpu_align
        self.persist = bytearray()
        self.dedupe = {}  # content hash -> offset
        self.nets = []
        self.reserved = []

    def _alloc_persist(self, size, al, data=None):
        off = align(len(self.persist), al)
        self.persist.extend(b"\0" * (off + size - len(self.persist)))
        if data:
            self.persist[off:off + len(data)] = data
        return off

    def add_network(self, name, L: Loadable, meta: dict):
        if len(L.tasks) != 1 or L.tasks[0].interface != 1:
            raise SystemExit(f"{name}: only single-DLA-task loadables are supported "
                             f"(got {[t.interface for t in L.tasks]}); remove CPU (EMU) layers")
        mem_off = {}       # mem id -> ('p', off) persistent | ('s', off) scratch
        scratch = 0
        dep_graph = None
        for m in L.memory:
            sub = None
            if m.contents and len(m.contents) == 1 and m.contents[0] in L.blobs:
                sub = DLA_SUB_IF.get(L.blobs[m.contents[0]].sub_interface)
            al = self.cpu_align if sub in CPU_ONLY_SUBIF else min(max(m.alignment, 8), self.hw_align)
            if m.flags & FLAG_SET:
                img = bytearray(m.size)
                for cname, coff in zip(m.contents, m.offsets):
                    b = L.blobs[cname]
                    img[coff:coff + len(b.data)] = b.data
                key = None
                if sub not in ("DEP_GRAPH",):  # dep graphs are mutated per run: never shared
                    key = hashlib.sha1(bytes(img) + al.to_bytes(4, "little")).hexdigest()
                if key and key in self.dedupe:
                    off = self.dedupe[key]
                else:
                    off = self._alloc_persist(m.size, al, img)
                    if key:
                        self.dedupe[key] = off
                mem_off[m.id] = ("p", off)
                if sub == "DEP_GRAPH":
                    pristine = self._alloc_persist(m.size, 8, img)
                    dep_graph = dict(mem=m.id, size=m.size, pristine=pristine)
            else:
                scratch = align(scratch, al)
                mem_off[m.id] = ("s", scratch)
                scratch += m.size
        if dep_graph is None:
            raise SystemExit(f"{name}: no dependency graph blob found")
        self.nets.append(dict(name=name, L=L, meta=meta, mem_off=mem_off,
                              scratch_size=align(scratch, self.hw_align), dep_graph=dep_graph))

    def reserve(self, name, size):
        self.reserved.append((name, size))

    def finalize(self):
        persist_size = align(len(self.persist), self.hw_align)
        self.persist.extend(b"\0" * (persist_size - len(self.persist)))
        off = persist_size
        res = {}
        for name, size in self.reserved:
            off = align(off, self.hw_align)
            res[name] = dict(addr=self.base + off, size=size)
            off += size
        scratch_base = align(off, self.hw_align)
        scratch_max = max(n["scratch_size"] for n in self.nets)
        total = scratch_base + scratch_max
        if total > self.size:
            raise SystemExit(f"tensor memory overflow: need {total} B, have {self.size} B")

        def absaddr(n, mid):
            kind, o = n["mem_off"][mid]
            return self.base + (o if kind == "p" else scratch_base + o)

        out_nets = []
        for n in self.nets:
            L = n["L"]
            task = L.tasks[0]
            addr_by_id = {a.id: a for a in L.addresses}
            alist = [absaddr(n, addr_by_id[i].mem_id) + addr_by_id[i].offset for i in task.address_list]
            tensors = []
            for t in L.tensors:
                mem = next(m for m in L.memory if m.id == t.mem_id)
                kind = "input" if mem.flags & FLAG_INPUT else ("output" if mem.flags & FLAG_OUTPUT else "other")
                if t.pixel_format != PIXEL_FMT_FEATURE_X8:
                    raise SystemExit(f"{n['name']}: tensor {t.name} pixel format {t.pixel_format} "
                                     "unsupported (expected FEATURE_X8)")
                tensors.append(dict(name=t.name, kind=kind, addr=absaddr(n, t.mem_id) + t.offset, size=t.size,
                                    n=t.n, c=t.c, h=t.h, w=t.w, line_stride=t.strides[1],
                                    surf_stride=t.strides[2], scale=n["meta"].get("output_scales", {}).get(t.name,
                                    n["meta"].get("input_scale", 1.0))))
            dg = n["dep_graph"]
            out_nets.append(dict(
                name=n["name"], addresses=alist,
                dep_graph=dict(addr=absaddr(n, dg["mem"]), size=dg["size"], pristine=self.base + dg["pristine"]),
                tensors=tensors, scratch_size=n["scratch_size"], meta=n["meta"]))
        self.layout = dict(base=self.base, size=self.size, persist_size=persist_size, reserved=res,
                           scratch_base=self.base + scratch_base, scratch_size=scratch_max, total=total,
                           networks=out_nets)
        return self.layout


def write_c(layout, out_dir):
    nets = layout["networks"]
    h = ["/* Generated by tools/nvdla/pack.py - do not edit. */",
         "#ifndef DLA_NETS_H_", "#define DLA_NETS_H_", "", '#include "nvdla_bm.h"', "",
         f"#define DLA_MEM_BASE        0x{layout['base']:08X}u",
         f"#define DLA_MEM_SIZE        0x{layout['size']:08X}u",
         f"#define DLA_IMAGE_SIZE      0x{layout['persist_size']:08X}u  /* dla_image.bin */",
         f"#define DLA_SCRATCH_BASE    0x{layout['scratch_base']:08X}u",
         f"#define DLA_SCRATCH_SIZE    0x{layout['scratch_size']:08X}u"]
    for name, r in layout["reserved"].items():
        h.append(f"#define DLA_BUF_{c_ident(name).upper()}_ADDR 0x{r['addr']:08X}u")
        h.append(f"#define DLA_BUF_{c_ident(name).upper()}_SIZE 0x{r['size']:08X}u")
    h += ["", f"#define DLA_NUM_NETS {len(nets)}"]
    for i, n in enumerate(nets):
        h.append(f"#define DLA_NET_{c_ident(n['name']).upper()} {i}")
    # application metadata (MTCNN manifest)
    man = layout.get("manifest", {})
    if man:
        h += ["", "/* model metadata (from the model manifest) */"]
        if "frame" in man:
            h += [f"#define DLA_FRAME_W {man['frame'][0]}", f"#define DLA_FRAME_H {man['frame'][1]}"]
        if "min_size" in man:
            h.append(f"#define DLA_MIN_SIZE {man['min_size']}")
        for i, t in enumerate(man.get("thresholds", [])):
            h.append(f"#define DLA_THRESHOLD_{i} {t:.6g}f")
    pyr = [(i, n) for i, n in enumerate(nets) if "scale" in n["meta"]]
    if pyr:
        h += ["", "typedef struct { uint8_t net; float scale; uint16_t h, w; } dla_pyramid_t;",
              f"#define DLA_NUM_PYRAMID {len(pyr)}", "extern const dla_pyramid_t dla_pyramid[DLA_NUM_PYRAMID];"]
    h += ["", "extern const nvdla_net_t dla_nets[DLA_NUM_NETS];", "", "#endif", ""]
    c = ["/* Generated by tools/nvdla/pack.py - do not edit. */", '#include "dla_nets.h"', ""]
    for n in nets:
        cid = c_ident(n["name"])
        c.append(f"static const uint32_t {cid}_addr[{len(n['addresses'])}] = {{")
        c += ["    " + ", ".join(f"0x{a:08X}u" for a in n["addresses"][i:i + 6]) + ","
              for i in range(0, len(n["addresses"]), 6)]
        c.append("};")
        c.append(f"static const nvdla_tensor_t {cid}_tensors[{len(n['tensors'])}] = {{")
        for t in n["tensors"]:
            kind = {"input": "NVDLA_TENSOR_INPUT", "output": "NVDLA_TENSOR_OUTPUT"}.get(t["kind"], "0")
            c.append(f'    {{"{t["name"]}", {kind}, 0x{t["addr"]:08X}u, {t["size"]}u, {t["c"]}, {t["h"]}, '
                     f'{t["w"]}, {t["line_stride"]}u, {t["surf_stride"]}u, {t["scale"]:.9g}f}},')
        c.append("};")
    c.append("const nvdla_net_t dla_nets[DLA_NUM_NETS] = {")
    for n in nets:
        cid = c_ident(n["name"])
        dg = n["dep_graph"]
        c.append(f'    {{"{n["name"]}", {len(n["addresses"])}, {cid}_addr, 0x{dg["addr"]:08X}u, '
                 f'0x{dg["pristine"]:08X}u, {dg["size"]}u, {len(n["tensors"])}, {cid}_tensors}},')
    c.append("};")
    if pyr:
        c.append("const dla_pyramid_t dla_pyramid[DLA_NUM_PYRAMID] = {")
        for i, n in pyr:
            hs, ws = n["meta"]["image_hw"]
            c.append(f"    {{{i}, {n['meta']['scale']:.9g}f, {hs}, {ws}}},")
        c.append("};")
    open(os.path.join(out_dir, "dla_nets.h"), "w").write("\n".join(h))
    open(os.path.join(out_dir, "dla_nets.c"), "w").write("\n".join(c) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--loadables", required=True, help="dir with <net>/<net>.nvdla")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", type=lambda x: int(x, 0), default=0xC0000000)
    ap.add_argument("--size", type=lambda x: int(x, 0), default=2 * 1024 * 1024)
    ap.add_argument("--hw-align", type=lambda x: int(x, 0), default=256,
                    help="alignment of NVDLA-accessed pools (compiler asks 4096; 256 is enough for nv_small)")
    ap.add_argument("--cpu-align", type=lambda x: int(x, 0), default=8)
    ap.add_argument("--reserve", action="append", default=[], help="name:bytes app buffer in tensor memory")
    a = ap.parse_args()

    man = json.load(open(a.manifest))
    p = Packer(a.base, a.size, a.hw_align, a.cpu_align)
    for n in man["networks"]:
        meta = dict(n)
        meta["input_scale"] = man.get("input_scale", 1.0)
        p.add_network(n["name"], Loadable.from_file(os.path.join(a.loadables, n["name"], n["name"] + ".nvdla")), meta)
    for r in a.reserve:
        name, size = r.split(":")
        p.reserve(name, int(size, 0))
    lay = p.finalize()
    lay["manifest"] = {k: v for k, v in man.items() if k != "networks"}
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "dla_image.bin"), "wb").write(p.persist)
    write_c(lay, a.out)
    js = dict(lay)
    json.dump(js, open(os.path.join(a.out, "dla_image.json"), "w"), indent=1)
    kb = lambda x: f"{x / 1024:.1f} KiB"
    print(f"persistent image : {kb(lay['persist_size'])} @ 0x{lay['base']:08X}")
    for k, r in lay["reserved"].items():
        print(f"reserved {k:8s}: {kb(r['size'])} @ 0x{r['addr']:08X}")
    print(f"scratch overlay  : {kb(lay['scratch_size'])} @ 0x{lay['scratch_base']:08X}")
    print(f"total            : {kb(lay['total'])} of {kb(lay['size'])}")


if __name__ == "__main__":
    main()
