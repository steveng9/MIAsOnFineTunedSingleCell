"""Shadow-model attack scoring shared by exp_shadow_scale.py and exp_olmo.py.

N models are trained on other donors. The real target is scored against the first N-1. Each shadow
is then treated as if it were the target and scored against the other N-1. Those models trained on
neither members nor holdouts, with the same config, size, and stopping rule as the target, so their
AUCs are a matched null (N nulls per cohort, from overlapping shadows, so not independent).
"""
import numpy as np

SHRINK = 4


def scores(target, refs, base=None):
    """target: (cells,), refs: (models, cells). Higher = more member-like."""
    mu, sd = refs.mean(0), refs.std(0, ddof=1)
    k = len(refs) - 1
    g2 = float(np.mean(sd ** 2))
    out = {"shadow_mean": mu - target, "lira": (mu - target) / np.sqrt((k * sd ** 2 + SHRINK * g2) / (k + SHRINK))}
    if base is not None:
        out["calibrated_loss"] = base - target
    return out


def donor_auc(score, index, mem, hold, strata_of, stratified_auc):
    """index: cell id -> position in `score`. Returns (pooled, stratified, n_pairs)."""
    vals, member, strata = [], [], []
    for group, flag in ((mem, True), (hold, False)):
        for d, ids in group.items():
            vals.append(np.mean([score[index[int(x)]] for x in ids]))
            member.append(flag)
            strata.append(strata_of.get(d, "NA"))
    vals, member, strata = np.array(vals), np.array(member), np.array(strata)
    pooled = stratified_auc(vals, member, np.zeros(len(vals)))[0]
    strat, pairs = stratified_auc(vals, member, strata)
    return pooled, strat, pairs


def all_rows(meta, target, base, shadows, ids, cells, strata_of, stratified_auc):
    """Rows for the real target (model='target') and each leave-one-out null (model='null_k')."""
    index = {int(x): i for i, x in enumerate(ids)}
    n = len(shadows)
    jobs = [("target", target, shadows[:n - 1])]
    jobs += [(f"null_{j}", shadows[j], np.delete(shadows, j, axis=0)) for j in range(n)]
    rows = []
    for name, t, refs in jobs:
        for attack, s in scores(t, refs, base).items():
            for threat, key in (("seen_cells", "fit"), ("same_donor_unseen_cells", "unseen")):
                mem = {d: v for d, v in cells[key].items() if len(v)}
                p, st, pairs = donor_auc(s, index, mem, cells["holdout"], strata_of, stratified_auc)
                rows.append({**meta, "model_role": name, "attack": attack, "threat_model": threat,
                             "pooled_auc": p, "stratified_auc": st, "n_pairs": pairs})
    return rows
