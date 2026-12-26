#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""QP, MLP and MLP + one QP step on recordings the MLP has not seen, with the hand project's own measures.

    python -B retarget_eval.py <copy of the project> <dir of retarget_teacher.py's .npz> <retarget_*_test.npz> [frames per recording]
"""
import glob, os, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[v] = "1"
import multiprocessing as mp
import numpy as np
H, DATA, MLP = sys.argv[1:4]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
sys.path.insert(0, H + "/tools/hx5_bringup")
import soft_contact_replay as replay, signed_gap as sg, relative_retarget as rr, relative_replay as rl
TEST = ("20261118_173421", "20261223_180705", "20261223_204017", "20261224_131933", "20261224_190616", "20261217_144402")
USED = [i for i in range(20) if i not in (4, 8, 12, 16)]
KEYS = ("pinch_touching_pct", "pinch_within_5mm_pct", "nearest_finger_agrees_pct", "overlap_gt1_pct", "depth_max_mm", "finger_dev_mean_mm", "thumb_cmc_flipped_pct")


def one(job):
    file, offset = job
    d = np.load(file)
    n = min(LIMIT, len(d["q"]))
    d = {k: d[k][:n].astype(float) for k in ("dt", "targets", "q_ref", "q_request", "local_points", "ref_points", "q", "reset")}
    guess = d["q_ref"].copy()
    guess[:, USED] += np.load(MLP)["correction"][offset:offset + n]
    guess[:, [4, 8, 12, 16]] = 0
    frames = [{k: d[k][i] for k in ("dt", "targets", "q_ref", "q_request", "local_points", "ref_points")} for i in range(n)]
    model = sg.SignedGap(cache_dir=replay.ROOT / ".cache" / "signed_gap")
    model.warm(range(1, 21))
    import hx5_core
    core = (hx5_core.CoreGap(model), hx5_core.CoreQP())
    gaps, out = rl.gap_function(model, core), {}
    lim = rr.JOINT_LIMITS

    def run(start, steps):
        pol = rr.RelativePolicy(model, rr.RelativeConfig(name="x", **{**rl.LIVE, "substeps": steps}), core)
        qs, ms = [], []
        for i, f in enumerate(frames):
            if d["reset"][i]:
                pol.reset()
            t = time.perf_counter()
            if start is not None:
                pol.q = np.clip(start[i], lim[:, 0], lim[:, 1])
            qs.append(pol.frame_step(f))
            ms.append(1e3 * (time.perf_counter() - t))
        return np.array(qs), ms
    def at60():
        """The same motion at 60 frames per second: a frame in between by interpolation; one QP step per frame."""
        pol = rr.RelativePolicy(model, rr.RelativeConfig(name="x", **{**rl.LIVE, "substeps": 1}), core)
        qs, ms = [], []
        for i, f in enumerate(frames):
            if d["reset"][i]:
                pol.reset()
            half = [{**f, "dt": f["dt"] / 2}]
            if i and not d["reset"][i]:
                half.insert(0, {k: (f[k] + frames[i - 1][k]) / 2 for k in f} | {"dt": f["dt"] / 2})
            for g in half:
                t = time.perf_counter()
                q = pol.frame_step(g)
                ms.append(1e3 * (time.perf_counter() - t))
            qs.append(q)
        return np.array(qs), ms
    for name, (qs, ms) in {"QP, 3 steps (now)": (d["q"], [np.nan]), "QP, 1 step": run(None, 1), "QP, 1 step, 60 FPS": at60(), "MLP": (np.clip(guess, lim[:, 0], lim[:, 1]), [np.nan]),
                           "MLP + 1 QP step": run(guess, 1)}.items():
        m = rr.mapping_metrics(qs, frames, gaps)
        tips = np.array([np.linalg.norm(rr.hand_fk(a)[0] - rr.hand_fk(b)[0], axis=1) for a, b in zip(qs, d["q"])]) * 1000
        speed = np.abs(np.diff(qs, axis=0)).max(1)[d["reset"][1:] == 0] / d["dt"][1:][d["reset"][1:] == 0]
        out[name] = [n, tips[:, 0].mean(), np.percentile(tips[:, 0], 95), tips[:, 1:].mean(), np.percentile(speed, 99), np.median(ms)] + [np.nan if m[k] is None else m[k] for k in KEYS] + [m["pinch_any_frames"]]
    return os.path.basename(file)[:-4], out


if __name__ == "__main__":
    jobs, at = [], 0
    for f in sorted(glob.glob(DATA + "/*.npz")):
        if any(t in f for t in TEST):
            jobs.append((f, at))
            at += len(np.load(f)["dt"])
    with mp.Pool(5) as pool:
        res = pool.map(one, jobs, chunksize=1)
    print("%-18s frames  thumb tip vs QP mean/p95 mm  fingers mm  speed p99 rad/s  QP ms |" % "", " ".join(KEYS))
    for name in res[0][1]:
        r = np.array([o[name] for _, o in res], float)
        w, p = r[:, 0], r[:, -1]
        avg = lambda c, w: np.nansum(r[:, c] * w) / w[~np.isnan(r[:, c])].sum() if (~np.isnan(r[:, c])).any() else np.nan
        print("%-18s %6d  %5.1f %5.1f  %5.1f  %6.1f  %5.1f |" % (name, w.sum(), avg(1, w), avg(2, w), avg(3, w), avg(4, w), avg(5, w)),
              " ".join("%7.2f" % (r[:, 6 + i].max() if k == "depth_max_mm" else avg(6 + i, p if k.startswith("pinch") else w)) for i, k in enumerate(KEYS)), " pinch frames", int(p.sum()))
