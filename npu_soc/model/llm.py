#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Llama-architecture models for npu_soc/sw/llm.c.

  llm.py export model.bin tokenizer.bin out.llm [--prompt TEXT]   llama2.c checkpoint -> INT8 model file
  llm.py prompt model.bin tokenizer.bin out.raw --prompt TEXT      UART command that starts a generation
  llm.py send   model.bin tokenizer.bin /dev/ttyUSB0 --prompt TEXT [--load out.llm]     talk to the board
  llm.py check  model.bin tokenizer.bin output.txt                compare a run ("tokens:" line) with the float model

Quantisation: weights INT8, symmetric, one scale per matrix row. The remaining tables are fixed point,
so the device needs no floating-point maths functions and the PC build gives identical results.
"""
import argparse
import struct

import numpy as np

MAGIC = 0x314D4C54  # "TLM1"


def load(path):
    raw = open(path, "rb").read()
    dim, hidden, layers, heads, kv_heads, vocab, ctx = struct.unpack("<7i", raw[:28])
    data, pos = np.frombuffer(raw, np.float32, offset=28), 0

    def take(*shape):
        nonlocal pos
        n = int(np.prod(shape))
        pos += n
        return data[pos - n:pos].reshape(shape)
    kv = dim // heads * kv_heads
    c = dict(dim=dim, hidden=hidden, layers=layers, heads=heads, kv_heads=kv_heads, vocab=abs(vocab), ctx=ctx, hs=dim // heads, kv=kv)
    w = dict(emb=take(c["vocab"], dim), n1=take(layers, dim), q=take(layers, dim, dim), k=take(layers, kv, dim), v=take(layers, kv, dim),
             o=take(layers, dim, dim), n2=take(layers, dim), w1=take(layers, hidden, dim), w2=take(layers, dim, hidden),
             w3=take(layers, hidden, dim), nf=take(dim))
    pos += ctx * c["hs"]
    w["cls"] = w["emb"] if vocab > 0 else take(c["vocab"], dim)
    return c, w


def load_vocab(path, n):
    raw, pos, vocab = open(path, "rb").read(), 4, []
    for _ in range(n):
        score, size = struct.unpack_from("<fi", raw, pos)
        vocab.append((raw[pos + 8:pos + 8 + size], score))
        pos += 8 + size
    return vocab


def encode(vocab, text):
    """BOS + byte-pair encoding, as in llama2.c."""
    index = {p: i for i, (p, _) in enumerate(vocab)}
    toks = [1]
    for ch in (" " + text if text else ""):
        b = ch.encode()
        toks += [index[b]] if b in index else [x + 3 for x in b]
    while True:
        best = max(((vocab[index[m]][1], -i, index[m]) for i in range(1, len(toks) - 1)
                    if (m := vocab[toks[i]][0] + vocab[toks[i + 1]][0]) in index), default=None)
        if best is None:
            return toks
        toks[-best[1]:-best[1] + 2] = [best[2]]


def piece(p):
    return bytes([int(p[3:5], 16)]) if len(p) == 6 and p.startswith(b"<0x") else p


def export(a):
    c, w = load(a.model)
    vocab = load_vocab(a.tokenizer, c["vocab"])
    prompt = encode(vocab, a.prompt)
    blob = bytearray(4 * 32)

    def add(data):
        blob.extend(bytes(-len(blob) % 8))
        at = len(blob)
        blob.extend(data)
        return at

    def mantissa(s):  # floats -> Q31 mantissas with one shared exponent
        e = int(np.frexp(np.abs(s).max())[1])
        return np.clip(np.round(s.astype(np.float64) * 2.0 ** (31 - e)), -2**31, 2**31 - 1).astype("<i4"), e

    mats = []

    def matrix(m):
        s = np.maximum(np.abs(m).max(axis=1), 1e-9) / 127
        stride = (m.shape[1] + 7) & ~7
        q = np.zeros((m.shape[0], stride), np.int8)
        q[:, :m.shape[1]] = np.round(m / s[:, None])
        mant, e = mantissa(s)
        mats.append((q, mant, (m.shape[0], m.shape[1], stride, e)))

    # in the order of use, so that the device can stream them
    for l in range(c["layers"]):
        for n in ("q", "k", "v", "o", "w1", "w3", "w2"):
            matrix(w[n][l])
    matrix(w["cls"])
    if w["cls"] is not w["emb"]:
        matrix(w["emb"])
    offs = [add(q.tobytes()) for q, _, _ in mats]
    table = b"".join(struct.pack("<6i", o, add(mant.tobytes()), *shape) for o, (_, mant, shape) in zip(offs, mats))
    norms = b""
    for n in [x for l in range(c["layers"]) for x in (w["n1"][l], w["n2"][l])] + [w["nf"]]:
        mant, e = mantissa(n)
        norms += struct.pack("<i", e) + mant.tobytes()
    ang = np.outer(np.arange(c["ctx"]), 10000.0 ** (-np.arange(0, c["hs"], 2) / c["hs"]))
    rope = np.clip(np.round(np.stack([np.cos(ang), np.sin(ang)], -1) * 32768), -32768, 32767).astype("<i2")
    x = np.arange(513) / 32 - 8
    pieces = [piece(p) for p, _ in vocab]
    head = [MAGIC, 0, c["dim"], c["hidden"], c["layers"], c["heads"], c["kv_heads"], c["vocab"], c["ctx"], len(mats),
            add(table), add(norms), add(rope.tobytes()),
            add(np.round(2.0 ** (20 - (np.arange(256) + .5) / 256)).astype("<i4").tobytes()),             # 2^-f, Q20
            add(np.round(x / (1 + np.exp(-x)) * 65536).astype("<i4").tobytes()),                          # SiLU on [-8, 8], Q16
            add(np.cumsum([0] + [len(p) for p in pieces]).astype("<u4").tobytes()), add(b"".join(pieces)),
            len(prompt), add(np.array(prompt, "<i4").tobytes())]
    blob.extend(bytes(-len(blob) % 8))
    head[1] = len(blob)
    struct.pack_into(f"<{len(head)}i", blob, 0, *head)
    open(a.out, "wb").write(blob)
    print(f"{a.out}: {len(blob)} bytes, {c}, prompt {prompt}")


def command(a):
    toks = encode(load_vocab(a.tokenizer, load(a.model)[0]["vocab"]), a.prompt)
    return b"P" + struct.pack(f"<I{len(toks)}i", len(toks), *toks)


def prompt(a):
    open(a.out, "wb").write(command(a))


def send(a):
    import serial
    port = serial.Serial(a.port, a.baud, timeout=120)
    if a.load:
        data = open(a.load, "rb").read()
        print(f"loading {len(data)} bytes, about {len(data) * 10 / a.baud:.0f} s")
        port.write(b"L" + struct.pack("<I", len(data)) + data)
        while not (l := port.readline()).startswith(b"done"):
            print(l.decode(errors="replace") if l else "no answer from the board", end="")
            if not l:
                return
    port.write(command(a))
    line = b""
    while line != b"done":
        c = port.read(1)
        if not c:
            return print("\nno answer from the board")
        line = b"" if c == b"\n" else line + c.strip(b"\r")
        print(c.decode(errors="replace"), end="", flush=True)
    print()


class Float:
    """Reference forward pass in float32."""

    def __init__(self, c, w):
        self.c, self.w = c, w
        self.k = np.zeros((c["layers"], c["ctx"], c["kv_heads"], c["hs"]), np.float32)
        self.v = np.zeros_like(self.k)

    def __call__(self, tok, pos):
        c, w = self.c, self.w
        norm = lambda x, g: x * g / np.sqrt((x * x).mean() + 1e-5)
        ang = pos * 10000.0 ** (-np.arange(0, c["hs"], 2) / c["hs"])
        cs, sn = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

        def rot(x):
            y = np.empty_like(x)
            y[:, ::2], y[:, 1::2] = x[:, ::2] * cs - x[:, 1::2] * sn, x[:, ::2] * sn + x[:, 1::2] * cs
            return y
        x, rep = w["emb"][tok].copy(), c["heads"] // c["kv_heads"]
        for l in range(c["layers"]):
            n = norm(x, w["n1"][l])
            q = rot((w["q"][l] @ n).reshape(c["heads"], -1))
            self.k[l, pos], self.v[l, pos] = rot((w["k"][l] @ n).reshape(-1, c["hs"])), (w["v"][l] @ n).reshape(-1, c["hs"])
            K, V = (np.repeat(z[l, :pos + 1], rep, 1) for z in (self.k, self.v))
            s = np.einsum("hd,thd->ht", q, K) / np.sqrt(c["hs"])
            s = np.exp(s - s.max(1, keepdims=True))
            x = x + w["o"][l] @ np.einsum("ht,thd->hd", s / s.sum(1, keepdims=True), V).ravel()
            n = norm(x, w["n2"][l])
            a = w["w1"][l] @ n
            x = x + w["w2"][l] @ (a / (1 + np.exp(-a)) * (w["w3"][l] @ n))
        return w["cls"] @ norm(x, w["nf"])


def check(a):
    c, w = load(a.model)
    vocab = load_vocab(a.tokenizer, c["vocab"])
    line = next(l for l in open(a.output, errors="replace") if l.startswith("tokens:"))
    n_prompt, *toks = map(int, line.split()[1:])
    net, same, nll, best = Float(c, w), 0, 0.0, 0.0
    for i, t in enumerate(toks[:-1]):
        logits = net(t, i).astype(np.float64)
        if i >= n_prompt - 1:
            lp = logits - logits.max()
            lp -= np.log(np.exp(lp).sum())
            same += int(lp.argmax()) == toks[i + 1]
            nll -= lp[toks[i + 1]]
            best -= lp.max()
    n = len(toks) - n_prompt
    print(f"{same}/{n} generated tokens equal the float model's choice; mean loss {nll / n:.3f} (float greedy at the same positions {best / n:.3f})")
    # free-running float text for reading side by side
    net, seq = Float(c, w), toks[:n_prompt]
    for i in range(len(toks) - 1):
        nxt = int(net(seq[i], i).argmax())
        if i + 1 >= n_prompt:
            seq.append(nxt)
    print("float text:", b"".join(piece(vocab[t][0]) for t in seq[1:]).decode(errors="replace").strip())


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(required=True)
for name, fn, last in (("export", export, "out"), ("prompt", prompt, "out"), ("send", send, "port"), ("check", check, "output")):
    p = sub.add_parser(name)
    p.set_defaults(fn=fn)
    for x in ("model", "tokenizer", last):
        p.add_argument(x)
    if name != "check":
        p.add_argument("--prompt", default="Once upon a time")
    if name == "send":
        p.add_argument("--load")
        p.add_argument("--baud", type=int, default=1_000_000)
if __name__ == "__main__":
    args = ap.parse_args()
    args.fn(args)
