#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What the hand project's own QP (relative_retarget.py, live settings) answers for every frame of one recording.

Pure computation: replays logged landmarks, never talks to the hand. The tools write caches next to themselves, so give it
a COPY of the hand project (without runs, reports, data).
    python -B retarget_teacher.py <copy of the project> <run directory> <out.npz> [first n rows]
"""
import os,sys,json,time
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[v]='1'
import numpy as np
H,run,out=sys.argv[1:4]; limit=int(sys.argv[4]) if len(sys.argv)>4 else 0
sys.path.insert(0,H+'/tools/hx5_bringup')
import soft_contact_replay as replay, signed_gap as sg, relative_retarget as rr, relative_replay as rl
rows=[json.loads(l) for l in open(run+'/metrics.jsonl')]
if limit: rows=rows[:limit]
frames=replay.replay_controller(rows)
model=sg.SignedGap(cache_dir=replay.ROOT/'.cache'/'signed_gap'); model.warm(range(1,21))
import hx5_core
core=(hx5_core.CoreGap(model),hx5_core.CoreQP())
cfg=rr.RelativeConfig(name='live',**rl.LIVE); pol=rr.RelativePolicy(model,cfg,core)
J=[]
keys=('t','dt','targets','q_ref','q_request','local_points','ref_points'); rec={k:[] for k in keys}; rec.update(q=[],reset=[],rel=[],w=[]); ms=[]; first=True
for f in frames:
    if f.get('reset'): pol.reset(); first=True
    if 'targets' not in f: continue
    t0=time.perf_counter()
    try: q=pol.frame_step(f)
    except ValueError: first=True; continue
    ms.append(1e3*(time.perf_counter()-t0))
    for k in keys: rec[k].append(np.asarray(f[k]))
    rec['q'].append(q.copy()); rec['reset'].append(first); first=False
    J.append(replay.tip_task(q)[1]); rec['rel'].append(pol.relative[0]); rec['w'].append(pol.relative[1])
if ms:
    np.savez_compressed(out,**{k:np.asarray(v,dtype=np.float32 if k!='t' else np.float64) for k,v in rec.items()},ms=np.asarray(ms),J=np.asarray(J,np.float32))
    print(os.path.basename(run),len(ms),'frames, QP ms p50 %.1f p99 %.1f max %.1f'%tuple(np.percentile(ms,[50,99,100])),'failed',pol.failed,'not conv',pol.not_converged,flush=True)
else: print(os.path.basename(run),'no calibrated frames',flush=True)
