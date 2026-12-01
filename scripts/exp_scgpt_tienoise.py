"""Does scGPT memorize the cells, or the random tie noise our tokenizer fixed into each cell?

Retrain the positive control (10 donors, full, 30 epochs, trials 1-3) and the fixed-30-epoch
50-donor full fine-tune (trial 1), then score members and holdouts on three versions of their tokens:
  original   the tie noise used in training, same evaluation masks as before
  redrawn    new tie noise (two draws, averaged), genes and masks unchanged
  new_masks  original tokens, new evaluation masks (control: how much is mask noise?)
Base losses are recomputed on the same tokens each time. If AUC stays high under redrawn ties, the
model memorized the cells' real expression; if it falls to 0.5, it memorized the noise.
Output: results/scgpt_tienoise.csv. Redraws keep the same gene subset per cell.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, f"{REPO}/src"]
import phase1_pilot as p1  # noqa: E402
import run_scgpt as r6  # noqa: E402
import run_sweep as rs  # noqa: E402
import scgpt_model as sm  # noqa: E402

CSV = f"{REPO}/results/scgpt_tienoise.csv"


def redraw(data, seqs, ids, draw):
    """Same cells and genes, new tie noise."""
    tok, out = data.tok, {}
    ids = np.sort(np.unique(ids))
    for start in range(0, len(ids), 256):
        part = ids[start:start + 256]
        rows = data.matrix[part].toarray()
        for i, cell in enumerate(part):
            counts = rows[i][tok.keep]
            nz = np.flatnonzero(counts > 0)
            x = counts[nz].astype(np.float64)
            bins = np.quantile(x, np.linspace(0, 1, tok.n_bins - 1))
            left, right = np.digitize(x, bins), np.digitize(x, bins, right=True)
            u = np.random.default_rng([7777, draw, int(cell)]).random(len(x))
            dig = np.ceil(u * (right - left) + left).astype(np.int8)
            by_gene = dict(zip(tok.ids[tok.keep[nz]].tolist(), dig.tolist()))
            g, v = seqs[int(cell)]
            new = np.array([0] + [by_gene[int(k)] for k in g[1:]], dtype=np.int8)
            out[int(cell)] = (g, new)
    return out


def losses(model, seqs, ids, pad, mask_seed):
    old = r6.MASK_SEED
    r6.MASK_SEED = mask_seed
    try:
        return r6.cell_losses(model, seqs, ids, pad)
    finally:
        r6.MASK_SEED = old


def run(data, nd, trial):
    c = rs.Cohort(data, nd, trial, False)
    pad, ids = data.tok.pad_id, c.eval_ids
    v = {"original": (c.seqs, r6.MASK_SEED), "redraw1": (redraw(data, c.seqs, ids, 1), r6.MASK_SEED),
         "redraw2": (redraw(data, c.seqs, ids, 2), r6.MASK_SEED), "new_masks": (c.seqs, 4321)}
    same = np.mean([np.mean(v["redraw1"][0][x][1] == c.seqs[x][1]) for x in ids[:2000]])
    print(f"{data.name} {nd}d t{trial}: fraction of tokens unchanged by the redraw {same:.3f}", flush=True)
    model = sm.load_scgpt(r6.DEVICE)
    base = {k: losses(model, s, ids, pad, m) for k, (s, m) in v.items()}
    sm.apply_config(model, "full", None)
    r6.train(model, c.seqs, p1.flat(c.cells["fit"]), p1.flat(c.cells["validation"]), pad, 1e-4, 30, None, rs.SEED)
    ft = {k: losses(model, s, ids, pad, m) for k, (s, m) in v.items()}
    score = {k: {x: base[k][x] - ft[k][x] for x in ids} for k in v}
    score["redrawn"] = {x: (score["redraw1"][x] + score["redraw2"][x]) / 2 for x in ids}
    rows = []
    for version in ("original", "redrawn", "redraw1", "new_masks"):
        for threat, key in (("seen_cells", "fit"), ("same_donor_unseen_cells", "unseen")):
            mem = {d: x for d, x in c.cells[key].items() if len(x)}
            auc, tpr, _, _ = p1.evaluate(mem, c.cells["holdout"], score[version], c.ctype, "mean")
            rows.append({"dataset": data.name, "nd": nd, "trial": trial, "version": version, "threat_model": threat,
                         "auc": auc, "frac_tokens_unchanged": same,
                         "holdout_mse": np.mean([ft["original" if version in ("original", "new_masks") else "redraw1"][x]
                                                 for x in p1.flat(c.cells["holdout"])])})
    del model, c
    torch.cuda.empty_cache()
    return rows


if __name__ == "__main__":
    rows = []
    for name in ("ok", "aida"):
        data = r6.ScData(name)
        for nd, trial in ((10, 1), (10, 2), (10, 3), (50, 1)):
            rows += run(data, nd, trial)
            pd.DataFrame(rows).to_csv(CSV, index=False)
            print(pd.DataFrame(rows[-8:]).to_string(), flush=True)
    print("TIE NOISE COMPLETE", flush=True)
