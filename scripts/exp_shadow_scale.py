"""Does donor-level leakage fade with cohort size, or was the calibrated attack too weak to see it?

Shadow-model attack at 20, 50, 100 (both datasets) and 200 donors (OneK1K only: AIDA has no donors
left outside the 200-donor split). Targets are the existing Phase 4 models, via saved per-cell losses.
Five shadows per (dataset, nd, trial, config) with the target's config, rate, size, and early stopping.
The null is matched: see src/shadow_eval.py. This replaces the 20-donor null of exp_lira.py, which
trained 10 epochs and used full-config shadows only. Shadows 0-3 at 20 donors reuse exp_lira's files.

Usage: exp_shadow_scale.py --nd 50 --datasets ok aida
Outputs: scores/shadow/*.npz (local), results/shadow_scale.csv (aggregates).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, f"{REPO}/src"]
import analyze_phase4 as a4  # noqa: E402
import exp_lira as el  # noqa: E402
import phase1_pilot as p1  # noqa: E402
import run_sweep as rs  # noqa: E402
import shadow_eval as se  # noqa: E402
from lora import apply_config  # noqa: E402

TRIALS, N, CONFIGS = [1, 2, 3], 5, ["head", "last2", "full"]
OUT_DIR, CSV = f"{REPO}/scores/shadow", f"{REPO}/results/shadow_scale.csv"


def shadow(data, c, config, s):
    path = f"{OUT_DIR}/{data.name}_{c.nd}d_t{c.trial}_{config}_s{s}.npz"
    ids = np.array(c.eval_ids)
    if os.path.exists(path):
        z = np.load(path)
        assert np.array_equal(z["cell"], ids)
        return z["loss"]
    old = f"{el.OUT_DIR}/{data.name}_{c.nd}d_t{c.trial}_{config}.npz"
    if c.nd == 20 and s < el.N_SHADOW and os.path.exists(old):
        z = np.load(old)
        assert np.array_equal(z["cell"], ids)
        return z["loss"][s]
    pool = el.shadow_pool(data, c.split, c)
    assert len(pool) >= c.nd, f"only {len(pool)} shadow donors"
    rng = np.random.default_rng([rs.SEED, c.nd, c.trial, 500 + s])
    fit = []
    for d in rng.choice(pool, c.nd, replace=False):
        fit.extend(rng.permutation(np.flatnonzero(data.donors == d))[:p1.CELL_CAP].tolist())
    assert not set(fit) & set(c.eval_ids)
    seqs = {**c.seqs, **data.tokenize(np.array([x for x in fit if x not in c.seqs]))}
    model = rs.fresh()
    apply_config(model, config, None)
    print(f"shadow {data.name} {c.nd}d t{c.trial} {config} #{s}: {len(fit)} cells", flush=True)
    p1.train(model, seqs, fit, p1.flat(c.cells["validation"]), data.tok, lr=rs.LR["default"],
             epochs=rs.MAX_EPOCHS, patience=rs.PATIENCE, seed=rs.SEED + 1 + s)
    l = p1.cell_losses(model, c.seqs, c.eval_ids, data.tok)
    loss = np.array([l[x] for x in c.eval_ids], dtype=np.float32)
    np.savez_compressed(path, cell=ids, loss=loss)
    del model, seqs
    torch.cuda.empty_cache()
    return loss


def append(rows):
    d = pd.DataFrame(rows)
    if os.path.exists(CSV):
        d = pd.concat([pd.read_csv(CSV), d])
    d = d.drop_duplicates(["dataset", "nd", "trial", "config", "model_role", "attack", "threat_model"], keep="last")
    d.to_csv(CSV + ".tmp", index=False)
    os.replace(CSV + ".tmp", CSV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nd", type=int, required=True)
    ap.add_argument("--datasets", nargs="+", default=["ok", "aida"])
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in args.datasets:
        data = rs.Data(name)
        strata = a4.donor_strata(name)[1].to_dict()
        for trial in TRIALS:
            c = rs.Cohort(data, args.nd, trial, False)
            ids = np.array(c.eval_ids)
            for config in CONFIGS:
                z = np.load(f"{REPO}/scores/{name}_{args.nd}d_t{trial}_{config}.npz")
                pos = {int(x): i for i, x in enumerate(z["cell"])}
                at = np.array([pos[int(x)] for x in ids])
                sh = np.stack([shadow(data, c, config, s) for s in range(N)])
                append(se.all_rows({"dataset": name, "nd": args.nd, "trial": trial, "config": config},
                                   z["loss"][at], z["base"][at], sh, ids, c.cells, strata, a4.stratified_auc))
            del c
        del data
    print("SHADOW SCALE COMPLETE", args.nd, args.datasets, flush=True)


if __name__ == "__main__":
    main()
