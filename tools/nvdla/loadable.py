# SPDX-License-Identifier: Apache-2.0
"""Reader for NVDLA loadables (flatbuffer, schema nvdla/sw umd/core/src/common/loadable.fbs v0.7).

Hand-written on top of the `flatbuffers` runtime so no `flatc` is needed.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import flatbuffers
from flatbuffers import number_types as N
from flatbuffers.table import Table

# enums (loadable.fbs)
IFACE = {0: "NONE", 1: "DLA1", 2: "EMU1"}
MEM_FLAGS = {1: "ALLOC", 2: "SET", 4: "INPUT", 8: "OUTPUT"}
DATA_TYPE = {0: "UNKNOWN", 1: "FLOAT", 2: "HALF", 3: "INT16", 4: "INT8"}
DATA_FMT = {0: "UNKNOWN", 1: "NCHW", 2: "NHWC"}
DATA_CAT = {0: "IMAGE", 1: "WEIGHT", 2: "FEATURE", 3: "PLANAR", 4: "BIAS"}
PIXEL_FMT_FEATURE = 36
PIXEL_FMT_FEATURE_X8 = 37

# sub_interface values used by the compiler for DLA1 blobs (umd/core/include/priv/Loadable.h)
DLA_SUB_IF = {
    1: "NETWORK_DESC",      # dla_network_desc
    2: "DEP_GRAPH",         # dla_common_op_desc[]
    3: "OP_LIST",           # dla_operation_container[]
    4: "SURF_LIST",         # dla_surface_container[]
    5: "LUT_LIST",          # dla_lut_param[]
}


def _flags(v):
    return "|".join(n for b, n in MEM_FLAGS.items() if v & b) or "NONE"


class _T:
    """Thin accessor around a flatbuffers Table."""

    def __init__(self, buf, pos):
        self.t = Table(buf, pos)

    def _off(self, slot):
        return self.t.Offset(4 + 2 * slot)

    def scalar(self, slot, flags, default=0):
        o = self._off(slot)
        return self.t.Get(flags, o + self.t.Pos) if o else default

    def string(self, slot):
        o = self._off(slot)
        return self.t.String(o + self.t.Pos).decode() if o else ""

    def vec_len(self, slot):
        o = self._off(slot)
        return self.t.VectorLen(o) if o else 0

    def vec_scalars(self, slot, flags, size):
        o = self._off(slot)
        if not o:
            return []
        n = self.t.VectorLen(o)
        a = self.t.Vector(o)
        return [self.t.Get(flags, a + i * size) for i in range(n)]

    def vec_bytes(self, slot) -> bytes:
        o = self._off(slot)
        if not o:
            return b""
        n = self.t.VectorLen(o)
        a = self.t.Vector(o)
        return bytes(self.t.Bytes[a:a + n])

    def vec_strings(self, slot):
        o = self._off(slot)
        if not o:
            return []
        n = self.t.VectorLen(o)
        a = self.t.Vector(o)
        return [self.t.String(a + i * 4).decode() for i in range(n)]

    def vec_tables(self, slot):
        o = self._off(slot)
        if not o:
            return []
        n = self.t.VectorLen(o)
        a = self.t.Vector(o)
        return [_T(self.t.Bytes, self.t.Indirect(a + i * 4)) for i in range(n)]

    def struct_bytes(self, slot, size):
        o = self._off(slot)
        if not o:
            return None
        p = self.t.Pos + o
        return bytes(self.t.Bytes[p:p + size])


@dataclass
class MemoryEntry:
    id: int
    domain: int
    flags: int
    size: int
    alignment: int
    contents: list
    offsets: list
    bind_id: int
    tensor_desc_id: int

    @property
    def flag_str(self):
        return _flags(self.flags)


@dataclass
class AddressEntry:
    id: int
    mem_id: int
    offset: int
    size: int


@dataclass
class TaskEntry:
    id: int
    interface: int
    instance: int
    address_list: list
    pre_actions: list
    post_actions: list


@dataclass
class Blob:
    name: str
    size: int
    interface: int
    sub_interface: int
    version: tuple
    data: bytes


@dataclass
class TensorDesc:
    name: str
    id: int
    mem_id: int
    size: int
    offset: int
    data_format: int
    data_type: int
    data_category: int
    pixel_format: int
    pixel_mapping: int
    n: int
    c: int
    h: int
    w: int
    strides: list


@dataclass
class Loadable:
    version: tuple
    tasks: list = field(default_factory=list)
    memory: list = field(default_factory=list)
    addresses: list = field(default_factory=list)
    events: list = field(default_factory=list)
    blobs: dict = field(default_factory=dict)
    tensors: list = field(default_factory=list)
    relocs: list = field(default_factory=list)
    submits: list = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str) -> "Loadable":
        with open(path, "rb") as f:
            return cls.from_bytes(bytearray(f.read()))

    @classmethod
    def from_bytes(cls, buf: bytearray) -> "Loadable":
        root = _T(buf, flatbuffers.encode.Get(N.UOffsetTFlags.packer_type, buf, 0))
        ver = root.struct_bytes(0, 3)
        L = cls(version=tuple(ver) if ver else (0, 0, 0))
        for t in root.vec_tables(1):
            L.tasks.append(TaskEntry(
                id=t.scalar(0, N.Uint16Flags), interface=t.scalar(1, N.Uint32Flags),
                instance=t.scalar(2, N.Int16Flags),
                address_list=t.vec_scalars(3, N.Uint16Flags, 2),
                pre_actions=t.vec_scalars(4, N.Uint16Flags, 2),
                post_actions=t.vec_scalars(5, N.Uint16Flags, 2)))
        for t in root.vec_tables(2):
            L.memory.append(MemoryEntry(
                id=t.scalar(0, N.Uint16Flags), domain=t.scalar(1, N.Uint8Flags),
                flags=t.scalar(2, N.Uint16Flags), size=t.scalar(3, N.Uint64Flags),
                alignment=t.scalar(4, N.Uint32Flags), contents=t.vec_strings(5),
                offsets=t.vec_scalars(6, N.Uint64Flags, 8), bind_id=t.scalar(7, N.Uint16Flags),
                tensor_desc_id=t.scalar(8, N.Uint16Flags)))
        for t in root.vec_tables(3):
            L.addresses.append(AddressEntry(
                id=t.scalar(0, N.Uint16Flags), mem_id=t.scalar(1, N.Uint16Flags),
                offset=t.scalar(2, N.Uint64Flags), size=t.scalar(3, N.Uint64Flags)))
        for t in root.vec_tables(4):
            L.events.append(dict(id=t.scalar(0, N.Uint16Flags), type=t.scalar(1, N.Uint8Flags),
                                 target=t.scalar(2, N.Uint16Flags), val=t.scalar(3, N.Uint32Flags),
                                 op=t.scalar(4, N.Uint8Flags)))
        for t in root.vec_tables(5):
            b = Blob(name=t.string(0), size=t.scalar(1, N.Uint64Flags), interface=t.scalar(2, N.Uint32Flags),
                     sub_interface=t.scalar(3, N.Uint32Flags), version=tuple(t.struct_bytes(4, 3) or (0, 0, 0)),
                     data=t.vec_bytes(5))
            L.blobs[b.name] = b
        for t in root.vec_tables(6):
            L.tensors.append(TensorDesc(
                name=t.string(0), id=t.scalar(1, N.Uint16Flags), mem_id=t.scalar(2, N.Uint16Flags),
                size=t.scalar(3, N.Uint64Flags), offset=t.scalar(4, N.Uint64Flags),
                data_format=t.scalar(5, N.Uint8Flags), data_type=t.scalar(6, N.Uint8Flags),
                data_category=t.scalar(7, N.Uint8Flags), pixel_format=t.scalar(8, N.Uint8Flags),
                pixel_mapping=t.scalar(9, N.Uint8Flags),
                n=t.scalar(10, N.Int32Flags), c=t.scalar(11, N.Int32Flags),
                h=t.scalar(12, N.Int32Flags), w=t.scalar(13, N.Int32Flags),
                strides=[t.scalar(14 + i, N.Uint32Flags) for i in range(8)]))
        for t in root.vec_tables(7):
            L.relocs.append(dict(address_id=t.scalar(0, N.Uint16Flags), write_id=t.scalar(1, N.Uint16Flags),
                                 offset=t.scalar(2, N.Uint64Flags), interface=t.scalar(3, N.Uint32Flags),
                                 sub_interface=t.scalar(4, N.Uint32Flags), reloc_type=t.scalar(5, N.Uint8Flags)))
        for t in root.vec_tables(8):
            L.submits.append(dict(id=t.scalar(0, N.Uint16Flags), task_ids=t.vec_scalars(1, N.Uint16Flags, 2)))
        return L

    # ------------------------------------------------------------------
    def dump(self) -> str:
        o = [f"loadable version {self.version}"]
        o.append(f"tasks ({len(self.tasks)}):")
        for t in self.tasks:
            o.append(f"  task {t.id} if={IFACE.get(t.interface)} inst={t.instance} addr_list={t.address_list}"
                     f" pre={t.pre_actions} post={t.post_actions}")
        o.append(f"submits: {self.submits}")
        o.append(f"memory ({len(self.memory)}):")
        for m in self.memory:
            o.append(f"  mem {m.id} dom={m.domain} flags={m.flag_str} size={m.size} align={m.alignment}"
                     f" bind={m.bind_id} td={m.tensor_desc_id} contents={list(zip(m.contents, m.offsets))}")
        o.append(f"addresses ({len(self.addresses)}):")
        for a in self.addresses:
            o.append(f"  addr {a.id} mem={a.mem_id} off={a.offset} size={a.size}")
        o.append(f"blobs ({len(self.blobs)}):")
        for b in self.blobs.values():
            o.append(f"  {b.name} size={b.size} if={IFACE.get(b.interface)}"
                     f" sub={DLA_SUB_IF.get(b.sub_interface, b.sub_interface)} ver={b.version}")
        o.append(f"tensors ({len(self.tensors)}):")
        for t in self.tensors:
            o.append(f"  td {t.id} '{t.name}' mem={t.mem_id} off={t.offset} size={t.size}"
                     f" fmt={DATA_FMT.get(t.data_format)} type={DATA_TYPE.get(t.data_type)}"
                     f" cat={DATA_CAT.get(t.data_category)} pix={t.pixel_format} nchw=({t.n},{t.c},{t.h},{t.w})"
                     f" strides={t.strides}")
        o.append(f"relocs ({len(self.relocs)}): {self.relocs[:8]}{' ...' if len(self.relocs) > 8 else ''}")
        o.append(f"events: {self.events}")
        return "\n".join(o)


if __name__ == "__main__":
    import sys
    print(Loadable.from_file(sys.argv[1]).dump())
