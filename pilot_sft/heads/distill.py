"""R30 (docs/HEADS_PLAN.md): one path generator trained to copy R26's 7-model ensemble (distillation), so that a single
model, the product (R28), keeps what the ensemble gained.

    python pilot_sft/heads/distill.py teacher --out <dir>     # the ensemble's paths on every training row (GPU)
    python pilot_sft/heads/distill.py queue                   # the GPU job: teacher, student, its navdev paths

**Teacher:** R26's members (``r26_pick.SEEDS``), each predicting its deterministic 2-step path for every row of the
stored training features, in one pass over the features. Per row, each seed's members are averaged first, then the
three seeds (as R26). Written as ``teacher_paths.npy`` [rows, 8, 2] in the train split's row order, with
``teacher.json``.
**Student:** seed 2's R22 member (``avg_13000_15000``) trained on those paths with its own supervised loss
(``train_head.py --init --targets``): 4 epochs, batch 256, lr 2e-5 (200 warm-up steps, cosine to 0), weight decay 0.01,
seed 0. Its R28 candidate is the last epoch, the end of the schedule.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402
import features  # noqa: E402
import r26_pick  # noqa: E402
from predict_head import load_head  # noqa: E402
from train_head import batches, to_torch  # noqa: E402

DIR = "distill"  # in heads/: the teacher's paths and record
STUDENT = "c-r152-l12-18-24-s2-distill"
START = ("c-r152-l12-18-24-s2-rlfull6", "avg_13000_15000")  # seed 2's R22 member
EPOCHS, LR, WARMUP, BATCH = 4, 2e-5, 200, 256


def member_files(heads: str) -> Dict[int, List[str]]:
    return {s: [os.path.join(heads, r, f"{w}.pt") for r, w in ms] for s, ms in r26_pick.SEEDS.items()}


def teacher_paths(store, heads_by_seed: Dict[int, list], device: str, batch: int = 512) -> np.ndarray:
    """Per row: each seed's heads' deterministic paths averaged, then the seeds' means averaged. One read of the
    features serves every head."""
    out = np.zeros((store.rows, 8, 2), dtype=np.float32)
    rows = list(range(store.rows))
    g = torch.Generator(device=device).manual_seed(0)
    pos = 0
    for b in batches(store, rows, batch, 4):
        t = to_torch(b, device)
        n = len(t["ego"])
        seed_means = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            for hs in heads_by_seed.values():
                paths = [h.generate(t["feats"], t["mask"], t["ego"], k=1, steps=2, temperature=0.0, generator=g)[0]
                         .float()[:, 0] for h in hs]
                seed_means.append(torch.stack(paths).mean(0))
        out[pos : pos + n] = torch.stack(seed_means).mean(0).cpu().numpy()
        pos += n
    if pos != store.rows:
        raise RuntimeError(f"teacher covered {pos} of {store.rows} rows")
    return out


def teacher(out_dir: str, cache: str, device: str) -> dict:
    files = member_files(driver.P["heads"])
    heads = {s: [load_head(f, device) for f in fs] for s, fs in files.items()}
    layers = sorted({tuple(h.cfg.layers) for hs in heads.values() for h in hs})
    if len(layers) != 1:
        raise SystemExit(f"members read different layers: {layers}")
    store = features.Store(cache, list(layers[0]))
    arr = teacher_paths(store, heads, device)
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "teacher_paths.npy.part.npy"), arr)
    os.replace(os.path.join(out_dir, "teacher_paths.npy.part.npy"), os.path.join(out_dir, "teacher_paths.npy"))
    logged = store.target_xy if store.has_targets else None
    rec = {"rule": "docs/HEADS_PLAN.md R30", "rows": int(store.rows), "cache": cache,
           "members": {s: [os.path.relpath(f, driver.P["heads"]) for f in fs] for s, fs in files.items()},
           "sha256": hashlib.sha256(arr.tobytes()).hexdigest(),
           "mean_end_distance_to_logged_m": (round(float(np.linalg.norm(arr[:, -1] - logged[:, -1], axis=-1).mean()), 3)
                                              if logged is not None else None),
           "made": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"}
    driver.write_json(os.path.join(out_dir, "teacher.json"), rec)
    print(json.dumps(rec))
    return rec


def job_body() -> str:
    """One GPU job: the teacher's paths, the student's training, and the student's navdev paths."""
    return f"""H=$HOME/navsim_workspace/exp/heads; C=$HOME/navsim_workspace/head_cache/h1_l12-18-24; D=$H/{DIR}
[ -f $D/teacher_paths.npy ] || taskset -c 16-31 $PY pilot_sft/heads/distill.py teacher --out $D || exit 1
[ -f $H/{STUDENT}/epoch_{EPOCHS}.pt ] || taskset -c 16-31 $PY pilot_sft/heads/train_head.py --cache $C --kind flow \\
  --init $H/{START[0]}/{START[1]}.pt --targets $D/teacher_paths.npy --epochs {EPOCHS} --batch {BATCH} --lr {LR:g} \\
  --warmup {WARMUP} --seed 0 --out $H/{STUDENT} --resume || exit 1
[ -f $H/{STUDENT}/navdev_epoch_{EPOCHS}/timing.json ] || taskset -c 16-31 $PY pilot_sft/heads/predict_head.py \\
  --run $H/{STUDENT} --weights epoch_{EPOCHS} --split navdev --cache $C/dev --steps 2 --k 0
"""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=("teacher", "queue"))
    p.add_argument("--out", default=None)
    p.add_argument("--cache", default=os.path.expanduser("~/navsim_workspace/head_cache/h1_l12-18-24/train"))
    a = p.parse_args()
    if a.cmd == "teacher":
        teacher(a.out or os.path.join(driver.P["heads"], DIR), a.cache, "cuda" if torch.cuda.is_available() else "cpu")
    else:
        driver.queue_job(f"504a_r30_distill_{STUDENT}",
                         f"R30: distil R26's 7-model ensemble into seed 2's member ({EPOCHS} epochs on its paths)",
                         job_body())


if __name__ == "__main__":
    main()
