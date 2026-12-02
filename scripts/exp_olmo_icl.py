"""A fairer in-context-learning baseline for OLMo-2 1B (no training).

exp_olmo.py scored each label by its summed log-probability. Few-shot and zero-shot then fell below
the most-common-class rate (accuracy 0.01-0.10), which points to the scoring, not to ICL itself: long
labels get many tokens and lose. Here, on the same test cells (50-donor cohorts, trials 1-3, first
N_TEST of exp_olmo's 1,000), each prompt type is scored three ways:
  sum         summed log-probability (as before)
  mean        mean log-probability per label token
  calibrated  contextual calibration (Zhao et al. 2021): subtract each label's log-probability after a
              content-free query ("Cell sentence: N/A"), using the same examples in the prompt
Prompt types: zero-shot; 14 random member examples (as before); 8 retrieved examples, the member fit
cells whose top-50 gene sets overlap the query most (Jaccard). Baselines without a language model:
the most common member label, and a kNN vote of the same 8 retrieved cells.
Output: results/olmo_icl.csv (+ predicted-label counts in results/olmo_icl_predictions.csv).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, f"{REPO}/src"]
import exp_olmo as eo  # noqa: E402
import phase1_pilot as p1  # noqa: E402

N_TEST, K_RETRIEVE, ND = 500, 8, 50
CSV, PRED = f"{REPO}/results/olmo_icl.csv", f"{REPO}/results/olmo_icl_predictions.csv"


@torch.no_grad()
def label_scores(model, data, prompts):
    """(len(prompts), n_labels, 2): summed and mean log-probability of ' label\\n'."""
    resp = [eo.example(data.tok, "x", l)[1] for l in data.labels]
    out = np.zeros((len(prompts), len(resp), 2))
    jobs = [(i, j) for i in range(len(prompts)) for j in range(len(resp))]
    bs = 8 if max(map(len, prompts)) > 1000 else eo.EVAL_BATCH
    for s in range(0, len(jobs), bs):
        part = jobs[s:s + bs]
        x, att, ans = eo.batch_of([(prompts[i], resp[j]) for i, j in part], data.tok.pad_token_id)
        a = ans[:, 1:].float()
        lp = -(eo.token_nll(model, x, att) * a)
        tot, n = lp.sum(1).tolist(), a.sum(1).tolist()
        for (i, j), t, k in zip(part, tot, n):
            out[i, j] = (t, t / k)
    return out


def run(data, model, trial):
    split = p1.load_split(data.name, ND, trial)
    cells = p1.select_cells(data.donors, split, np.random.default_rng([eo.SEED, ND, trial]), p1.CELL_CAP,
                            p1.VAL_CELL_CAP)
    fit, hold = p1.flat(cells["fit"]), p1.flat(cells["holdout"])
    rng = np.random.default_rng([eo.SEED, ND, trial, 41])
    test = rng.permutation(hold)[:eo.N_EVAL].tolist()[:N_TEST]  # same draw as exp_olmo
    genes = data.top_genes(fit + test)
    truth = [data.ctypes[c] for c in test]
    ex = {c: eo.example(data.tok, data.prompt(genes[c], False), data.ctypes[c]) for c in fit + test}
    null = data.tok(data.prompt(np.array([], dtype=int), False).replace(": \n", ": N/A\n"),
                    add_special_tokens=False).input_ids
    # Same random shots as exp_olmo (its rng continues after drawing the test cells).
    order = rng.permutation(fit)
    top = pd.Series(data.ctypes[fit]).value_counts().index[:eo.N_SHOTS]
    shots = [next(int(c) for c in order if data.ctypes[c] == t) for t in top]
    rand_ctx = [t for c in shots for t in ex[c][0] + ex[c][1]]
    sets = {c: set(genes[c].tolist()) for c in fit + test}
    fit_arr = np.array(fit)
    retrieved = {}
    for q in test:
        jac = np.array([len(sets[q] & sets[c]) / len(sets[q] | sets[c]) for c in fit])
        retrieved[q] = fit_arr[np.argsort(-jac, kind="stable")[:K_RETRIEVE]][::-1].tolist()  # most similar last
    rows, preds = [], []

    def record(method, scoring, labels):
        rows.append({"dataset": data.name, "nd": ND, "trial": trial, "method": method, "scoring": scoring,
                     "macro_f1": f1_score(truth, labels, average="macro"), "accuracy": accuracy_score(truth, labels),
                     "n_test": len(test)})
        for lab, n in pd.Series(labels).value_counts().items():
            preds.append({"dataset": data.name, "trial": trial, "method": method, "scoring": scoring,
                          "label": lab, "count": n})
        print(f"  {data.name} t{trial} {method:>16} {scoring:>10}: F1 {rows[-1]['macro_f1']:.3f} "
              f"acc {rows[-1]['accuracy']:.3f}", flush=True)

    majority = pd.Series(data.ctypes[fit]).value_counts().index[0]
    record("majority_class", "none", [majority] * len(test))
    record("knn_vote_genesets", "none",
           [pd.Series(data.ctypes[retrieved[q]]).value_counts().index[0] for q in test])
    contexts = {"zero_shot": lambda q: [], "few_shot_random": lambda q: rand_ctx,
                "few_shot_retrieved": lambda q: [t for c in retrieved[q] for t in ex[c][0] + ex[c][1]]}
    for method, ctx in contexts.items():
        s = label_scores(model, data, [ctx(q) + ex[q][0] for q in test])
        if method == "few_shot_retrieved":  # the context differs per query, so calibrate per query
            cal = label_scores(model, data, [ctx(q) + null for q in test])
        else:
            cal = np.repeat(label_scores(model, data, [ctx(test[0]) + null]), len(test), axis=0)
        for scoring, v in (("sum", s[..., 0]), ("mean", s[..., 1]), ("calibrated", s[..., 0] - cal[..., 0])):
            record(method, scoring, [data.labels[k] for k in v.argmax(1)])
    return rows, preds


def main():
    tok = AutoTokenizer.from_pretrained(eo.MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = eo.build()
    rows, preds = [], []
    with model.disable_adapter():
        for name in ("aida", "ok"):
            data = eo.Cells(name, tok)
            for trial in eo.TRIALS:
                r, p = run(data, model, trial)
                rows += r
                preds += p
                pd.DataFrame(rows).to_csv(CSV, index=False)
                pd.DataFrame(preds).to_csv(PRED, index=False)
    print("OLMO ICL COMPLETE", flush=True)


if __name__ == "__main__":
    main()
