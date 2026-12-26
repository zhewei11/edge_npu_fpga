#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""MIT-BIH records -> inputs, labels and float answers of the ECG networks of the qtrobot project.

Uses that project's own preprocessing (integration/ybc_model.py) and network code (ybc/utils/inference.py); only reads it.
Needs numpy, scipy, torch:   python -B ecg_data.py <.../qt_ai_assistant/ecg/src> <dir with *.hea *.dat *.atr> <out.npz>
Beats are taken at the annotated positions, so the classifier is measured on its own, without the R-peak detector.
"""
import glob, importlib.util, os, re, sys
import numpy as np
import torch

SRC, DB, OUT = sys.argv[1:4]
torch.set_num_threads(2)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pre, net = load("pre", SRC + "/integration/ybc_model.py"), load("net", SRC + "/ybc/utils/inference.py")
weights = SRC + "/ybc/weight/"
CLASS = {**{c: 0 for c in (1, 2, 3, 34, 11)}, **{c: 1 for c in (8, 4, 7, 9)}, **{c: 2 for c in (5, 10)}, 6: 3, 12: 4, 13: 4, 38: 4}   # AAMI N S V F Q


def record(base):
    head = open(base + ".hea").read().split("\n")
    n = int(head[0].split()[3])
    lead = next(i for i, l in enumerate(head[1:3]) if "MLII" in l)
    gain = float(re.match(r"[\d.]+", head[1 + lead].split()[2])[0])
    b = np.fromfile(base + ".dat", np.uint8)[:3 * n].reshape(-1, 3).astype(int)                  # format 212
    v = b[:, 0] | (b[:, 1] & 15) << 8 if lead == 0 else b[:, 2] | (b[:, 1] >> 4) << 8
    x = (np.where(v > 2047, v - 4096, v) - 1024) / gain
    a, i, t, beats = np.fromfile(base + ".atr", "<u2").astype(int), 0, 0, []
    while i < len(a) and a[i]:
        code, step = a[i] >> 10, a[i] & 1023
        i += 1
        if code == 59:
            t += (a[i] << 16) + a[i + 1]
            i += 2
        elif code == 63:
            i += (step + 1) // 2
        elif code < 59:
            t += step
            if code in CLASS:
                beats.append((t, CLASS[code]))
    return x, np.array(beats)


class Plain(torch.nn.Module):
    """A Conv1d as windows times kernel: the same result; PyTorch's own is very slow for dilated or grouped ones on some CPUs."""
    def __init__(self, c):
        super().__init__()
        self.c, t = c, c.dilation[0] * (c.kernel_size[0] - 1)
        self.pad, self.span = (t // 2, t - t // 2), t + 1

    def forward(self, x):
        c = self.c
        v = torch.nn.functional.pad(x, self.pad).unfold(2, self.span, 1)[..., ::c.dilation[0]]                 # batch, channel, place, tap
        y = torch.einsum("bclk,ck->bcl", v, c.weight[:, 0]) if c.groups > 1 else torch.einsum("bclk,ock->bol", v, c.weight)
        return y if c.bias is None else y + c.bias[:, None]


def faster(m, some):
    want = m.eval()(some)
    for parent in list(m.modules()):
        for name, c in list(parent.named_children()):
            if isinstance(c, torch.nn.Conv1d):
                setattr(parent, name, Plain(c))
    assert (m(some) - want).abs().max() < 1e-4
    return m


def rpeak_net():
    """ECG_UNet_Figure cut out of main_unet.py, which cannot be imported (it runs on import)."""
    text = open(SRC + "/ybc/main_unet.py").read()
    space = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional}
    exec(text[text.index("class ConvBlock"):text.index("# Initialize Environment")].rsplit("# ===", 1)[0], space)
    m = space["ECG_UNet_Figure"]()
    m.load_state_dict(torch.load(weights + "icentia_unet_rpeak_wo_skip.pt", map_location="cpu", weights_only=True))
    return m.eval()


def repvgg_net():
    """The small RepVGG classifier: in inference.py it is there as a comment."""
    text = open(SRC + "/ybc/utils/inference.py").read()
    text = text[text.index("# class LightweightBlock1D"):text.index("# Inference Wrapper")].rsplit("# ===", 1)[0]
    space = {"torch": torch, "nn": torch.nn}
    exec("\n".join(l[2:] if l.startswith("# ") else l[1:] for l in text.split("\n")), space)
    return space["SmallCNN"](3)


def chunks(x, band, size=1800, stride=720):
    """As main_unet.py: raw signal, flat or saturated seconds set to zero, 5 s chunks scaled to 0 .. 1."""
    x = x.copy()
    for s in range(0, len(x), 360):
        if not .1 <= np.ptp(band[s:s + 360]) <= 3:
            x[s:s + 360] = 0
    x = np.pad(x, (0, -(len(x) - size) % stride))
    c = np.lib.stride_tricks.sliding_window_view(x, size)[::stride].astype(np.float32)
    lo, d = c.min(1, keepdims=True), np.ptp(c, 1, keepdims=True)
    return (c - lo) / np.where(d == 0, 1, d)


out = {k: [] for k in ("x", "y", "record", "chunk", "chunk_record")}
for f in sorted(glob.glob(DB + "/*.dat")):
    name = int(os.path.basename(f)[:-4])
    x, beats = record(f[:-4])
    band = pre._bandpass_filter(x)
    for i, (p, c) in enumerate(beats):
        rr = pre._relative_rr_channel(beats[:, 0], i)
        if rr is not None and 180 <= p <= len(x) - 180:
            out["x"].append(np.stack([pre._zscore(band[p - 180:p + 180] * 1000), np.full(360, rr)]).astype(np.float32))
            out["y"].append(c), out["record"].append(name)
    c = chunks(x, band)
    out["chunk"].append(c), out["chunk_record"].append(np.full(len(c), name))
    out[f"band_{name}"], out[f"peaks_{name}"] = band.astype(np.float32), beats[:, 0]
for f in glob.glob(weights + "*.pt"):                                             # the weights for make_ecg.py, next to the output
    np.savez(os.path.join(os.path.dirname(os.path.abspath(OUT)), os.path.basename(f)[:-3] + ".npz"),
             **{k: v.numpy() for k, v in torch.load(f, map_location="cpu", weights_only=True).items()})
x, chunk = np.array(out["x"]), np.concatenate(out["chunk"])
out.update(x=x, chunk=chunk, chunk_record=np.concatenate(out["chunk_record"]))
with torch.no_grad():
    for key, file in (("cnn", "icentia_mitbih_ds1_finetuned_73_93"), ("cnn_pre", "icentia_only_171431"), ("cnn_repvgg", "icentia_repvgg_8771")):
        m = repvgg_net() if key == "cnn_repvgg" else net.SmallCNN(3)
        m.load_state_dict(torch.load(weights + file + ".pt", map_location="cpu", weights_only=True))
        m = faster(m, torch.from_numpy(x[::len(x) // 64]))
        out[key] = torch.cat([m(b) for b in torch.from_numpy(x).split(2048)]).numpy()
    m = faster(rpeak_net(), torch.from_numpy(chunk[::len(chunk) // 32, None]))
    out["unet"] = torch.cat([m(b) for b in torch.from_numpy(chunk[:, None]).split(256)]).numpy()[:, 0]
np.savez(OUT, **{k: np.asarray(v) for k, v in out.items()})
y = np.array(out["y"])
print(len(x), "beats, N S V F Q =", np.bincount(y, minlength=5), len(chunk), "chunks")
for key in ("cnn", "cnn_pre", "cnn_repvgg"):
    p, k = out[key].argmax(1), y < 3
    print(key, "accuracy on N S V %.4f" % (p[k] == y[k]).mean(), "sensitivity", [round(float((p[y == c] == c).mean()), 4) for c in range(3)],
          "precision", [round(float((y[k & (p == c)] == c).mean()), 4) for c in range(3)])
