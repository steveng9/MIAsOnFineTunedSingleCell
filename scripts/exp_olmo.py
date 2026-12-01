"""Instruction-tune an open language model (OLMo-2 1B, LoRA via PEFT) on cell sentences.

A cell becomes text: its 50 most expressed genes in rank order (Cell2Sentence style), then the
question "Cell type:" and the answer. Arms:
  sft_real      loss on the answer tokens only (instruction tuning)
  sft_permuted  same, but gene symbols are swapped by a fixed random permutation among commonly expressed
                genes of equal token length. Same information, wrong meanings: the text-free baseline.
                (Labels are still real words, so this removes gene-language grounding only.)
  lm_real       loss on every token (continued pretraining on cell sentences plus answers)
Compared with the untouched model, zero-shot and few-shot (in-context learning: up to 14 labeled
member cells in the prompt, no weight changes).

Utility: cell-type macro-F1 and accuracy on 1,000 cells of holdout donors, choosing the label with the
highest log-probability of its tokens plus newline. Privacy: calibrated loss (base - fine-tuned) on
answer tokens and on all tokens; at 20 donors also five shadows with matched nulls (shadow_eval.py).
All text stays on this machine. LoRA r=16 on every encoder-equivalent linear layer, 3 epochs, no early
stopping. Adapters in checkpoints/olmo/ (never committed).
Usage: exp_olmo.py [--smoke] [--nd 20 50]
Outputs: results/olmo_utility.csv, results/olmo_privacy.csv.
"""
import argparse
import os
import sys
import time

import anndata as ad
import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, f"{REPO}/src"]
import analyze_phase4 as a4  # noqa: E402
import phase1_pilot as p1  # noqa: E402
import shadow_eval as se  # noqa: E402

MODEL = f"{REPO}/models/olmo2_1b"
MODEL_ID, MODEL_REV = "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf"
N_GENES, RANK, ALPHA, LR, EPOCHS, BATCH, EVAL_BATCH = 50, 16, 32, 2e-4, 3, 16, 32
N_SHADOW, N_EVAL, N_SHOTS, CTX, SEED = 5, 1000, 14, 4096, 0
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
UTIL, PRIV = f"{REPO}/results/olmo_utility.csv", f"{REPO}/results/olmo_privacy.csv"
TRIALS = [1, 2, 3]


class Cells:
    def __init__(self, name, tok):
        self.name, self.tok = name, tok
        self.a = ad.read_h5ad(os.path.expanduser(f"~/data/scMAMAMIA/{name}/full_dataset_cleaned.h5ad"), backed="r")
        raw = self.a.raw is not None
        self.matrix = self.a.raw.X if raw else self.a.X
        var = self.a.raw.var if raw else self.a.var
        self.sym = (var["feature_name"] if "feature_name" in var.columns else var.index).to_numpy().astype(str)
        g = np.random.default_rng([SEED, 31])
        self.tiebreak = g.permutation(len(self.sym))  # fixed gene order for equal counts
        self.donors = self.a.obs["individual"].astype(str).to_numpy()
        # AIDA names become readable words. OneK1K's "cell types" are cluster numbers, so there only the
        # gene names can carry language; its zero-shot and label-grounding results mean nothing.
        ct = self.a.obs["cell_type"].astype(str).to_numpy()
        self.ctypes = np.array([" ".join(t.replace("_", " ").split()) for t in ct]) if name == "aida" else ct
        self.labels = sorted(set(self.ctypes))
        # Permute symbols only among genes seen in the top 50 (3,000 random cells), within groups of equal
        # token length, so permuted prompts keep the same length and kind of words. Other genes swap
        # among themselves by the same rule.
        sample = g.choice(len(self.donors), 3000, replace=False)
        common = set(np.concatenate(list(self.top_genes(sample).values())).tolist())
        size = [len(x) for x in tok([f" {s_}" for s_ in self.sym], add_special_tokens=False).input_ids]
        groups = {}
        for i in range(len(self.sym)):
            groups.setdefault((i in common, size[i]), []).append(i)
        self.permuted = self.sym.copy()
        for k in sorted(groups):
            at = np.array(groups[k])
            self.permuted[at] = self.sym[g.permutation(at)]
        print(f"{name}: {len(common)} genes in the top-{N_GENES} pool; "
              f"fraction of them renamed {np.mean([self.permuted[i] != self.sym[i] for i in common]):.3f}", flush=True)

    def top_genes(self, ids):
        out, ids = {}, np.sort(np.unique(ids))
        for s in range(0, len(ids), 256):
            rows = self.matrix[ids[s:s + 256]].toarray()
            for c, r in zip(ids[s:s + 256], rows):
                n = int((r > 0).sum())
                out[int(c)] = np.lexsort((self.tiebreak, -r))[:min(N_GENES, n)]
        return out

    def prompt(self, genes, permuted):
        names = (self.permuted if permuted else self.sym)[genes]
        return "Cell sentence: " + " ".join(names) + "\nCell type:"


def example(tok, prompt, label):
    p = tok(prompt, add_special_tokens=False).input_ids
    r = tok(f" {label}\n", add_special_tokens=False).input_ids
    return p, r


def batch_of(pairs, pad):
    n = max(len(p) + len(r) for p, r in pairs)
    x = torch.full((len(pairs), n), pad)
    att, ans = torch.zeros_like(x), torch.zeros_like(x, dtype=torch.bool)
    for i, (p, r) in enumerate(pairs):
        k = len(p) + len(r)
        x[i, :k] = torch.tensor(p + r)
        att[i, :k] = 1
        ans[i, len(p):k] = True
    return x.cuda(), att.cuda(), ans.cuda()


def token_nll(model, x, att):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=x, attention_mask=att, use_cache=False).logits[:, :-1]
    nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), x[:, 1:].reshape(-1),
                                            reduction="none")
    return nll.view(x.shape[0], -1)


@torch.no_grad()
def losses(model, data, ex, ids):
    """Per cell: mean NLL of answer tokens, and of all tokens. Arrays follow `ids`."""
    model.eval()
    order = np.argsort([len(ex[c][0]) for c in ids])
    out = np.zeros((len(ids), 2), dtype=np.float32)
    for s in range(0, len(order), EVAL_BATCH):
        at = order[s:s + EVAL_BATCH]
        x, att, ans = batch_of([ex[ids[i]] for i in at], data.tok.pad_token_id)
        nll = token_nll(model, x, att)
        a, f = ans[:, 1:].float(), att[:, 1:].float()
        out[at, 0] = ((nll * a).sum(1) / a.sum(1)).cpu().numpy()
        out[at, 1] = ((nll * f).sum(1) / f.sum(1)).cpu().numpy()
    return out


@torch.no_grad()
def classify(model, data, prompts):
    """Label with the highest total log-probability (answer plus newline), for tokenized prompts."""
    model.eval()
    resp = [example(data.tok, "x", l)[1] for l in data.labels]
    pred, bs = [], EVAL_BATCH if max(map(len, prompts)) < 600 else 4
    jobs = [(i, j) for i in range(len(prompts)) for j in range(len(resp))]
    score = np.zeros((len(prompts), len(resp)))
    for s in range(0, len(jobs), bs):
        part = jobs[s:s + bs]
        x, att, ans = batch_of([(prompts[i], resp[j]) for i, j in part], data.tok.pad_token_id)
        val = -(token_nll(model, x, att) * ans[:, 1:].float()).sum(1)
        for (i, j), v in zip(part, val.tolist()):
            score[i, j] = v
    return [data.labels[k] for k in score.argmax(1)]


def build():
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    m = get_peft_model(m, LoraConfig(r=RANK, lora_alpha=ALPHA, lora_dropout=0.0, target_modules=TARGETS,
                                     task_type="CAUSAL_LM"))
    for n, p in m.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return m


def train(model, data, ex, fit, answer_only, seed, EPOCHS=EPOCHS):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    steps = EPOCHS * ((len(fit) + BATCH - 1) // BATCH)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))))
    model.train()
    for epoch in range(EPOCHS):
        tot, n = 0.0, 0
        order = rng.permutation(fit)
        for s in range(0, len(order), BATCH):
            x, att, ans = batch_of([ex[int(c)] for c in order[s:s + BATCH]], data.tok.pad_token_id)
            w = (ans if answer_only else att.bool())[:, 1:].float()
            loss = (token_nll(model, x, att) * w).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        print(f"    epoch {epoch}: train loss {tot / n:.4f}", flush=True)


def append(path, rows, keys):
    d = pd.DataFrame(rows)
    if os.path.exists(path):
        d = pd.concat([pd.read_csv(path), d])
    d = d.drop_duplicates(keys, keep="last")
    d.to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def run(data, strata, nd, trial, smoke):
    meta = {"model": "olmo2-1b", "dataset": data.name, "nd": nd, "trial": trial}
    if not smoke and os.path.exists(PRIV):
        d = pd.read_csv(PRIV)
        if len(d[(d.dataset == data.name) & (d.nd == nd) & (d.trial == trial) & (d.arm == "lm_real")]):
            return
    split = p1.load_split(data.name, nd, trial)
    cells = p1.select_cells(data.donors, split, np.random.default_rng([SEED, nd, trial]), p1.CELL_CAP, p1.VAL_CELL_CAP)
    p1.check_leakage(cells, split)
    if smoke:
        cells = {k: {d: v[:4] for d, v in list(g.items())[:5]} for k, g in cells.items()}
    fit, hold = p1.flat(cells["fit"]), p1.flat(cells["holdout"])
    ids = fit + p1.flat(cells["unseen"]) + hold
    rng = np.random.default_rng([SEED, nd, trial, 41])
    test = rng.permutation(hold)[:20 if smoke else N_EVAL].tolist()
    used = split["train"] | split["holdout"] | split["auxiliary"]
    counts = pd.Series(data.donors).value_counts()
    pool = sorted(d for d in counts.index if d not in used and counts[d] >= 50)
    genes = data.top_genes(ids)

    def make(permuted, cs):
        return {c: example(data.tok, data.prompt(genes[c], permuted), data.ctypes[c]) for c in cs}

    ex = {False: make(False, ids), True: make(True, ids)}
    truth = [data.ctypes[c] for c in test]

    def utility(arm, model, permuted, prompts=None):
        t0 = time.time()
        pred = classify(model, data, prompts or [ex[permuted][c][0] for c in test])
        r = {**meta, "arm": arm, "macro_f1": f1_score(truth, pred, average="macro"), "accuracy": accuracy_score(truth, pred),
             "n_test": len(test), "n_classes_in_test": len(set(truth)), "seconds": time.time() - t0}
        print("  utility", arm, round(r["macro_f1"], 3), round(r["accuracy"], 3), flush=True)
        if not smoke:
            append(UTIL, [r], ["dataset", "nd", "trial", "arm"])

    model = build()
    with model.disable_adapter():
        base = {p: losses(model, data, ex[p], ids) for p in (False, True)}
        utility("zero_shot_real", model, False)
        # Few-shot: one member cell per type, up to 14 types, most common types first.
        for permuted in (False, True):
            order = rng.permutation(fit)
            top = pd.Series(data.ctypes[fit]).value_counts().index[:N_SHOTS]
            shots = [next(int(c) for c in order if data.ctypes[c] == t) for t in top]
            ctx = [t for c in shots for t in ex[permuted][c][0] + ex[permuted][c][1]]
            prompts = [ctx + ex[permuted][c][0] for c in test]
            assert max(map(len, prompts)) + 30 <= CTX, f"few-shot prompt too long: {max(map(len, prompts))}"
            utility(f"few_shot_{'permuted' if permuted else 'real'}", model, permuted, prompts)
    del model
    torch.cuda.empty_cache()

    for arm, permuted, answer_only in (("sft_real", False, True), ("sft_permuted", True, True), ("lm_real", False, False)):
        print(f"--- olmo {data.name} {nd}d t{trial} {arm}: {len(fit)} cells", flush=True)
        model = build()
        train(model, data, ex[permuted], fit, answer_only, SEED)
        target = losses(model, data, ex[permuted], ids)
        utility(arm, model, permuted)
        if not smoke:
            model.save_pretrained(f"{REPO}/checkpoints/olmo/{data.name}_{nd}d_t{trial}_{arm}")
        del model
        torch.cuda.empty_cache()
        shadows = []
        if arm != "sft_permuted":
            # 20 donors: five shadows. Larger cohorts: one model on other donors, as a calibrated null.
            for s in range(2 if smoke else N_SHADOW if nd == 20 else 1):
                r = np.random.default_rng([SEED, nd, trial, 500 + s])
                sfit = []
                for d in r.choice(pool, 3 if smoke else nd, replace=False):
                    sfit.extend(r.permutation(np.flatnonzero(data.donors == d))[:4 if smoke else p1.CELL_CAP].tolist())
                assert not set(sfit) & set(ids)
                genes.update(data.top_genes([c for c in sfit if c not in genes]))
                model = build()
                print(f"  shadow {s}: {len(sfit)} cells", flush=True)
                train(model, data, make(permuted, sfit), sfit, answer_only, SEED + 1 + s)
                shadows.append(losses(model, data, ex[permuted], ids))
                del model
                torch.cuda.empty_cache()
        rows, index = [], {c: i for i, c in enumerate(ids)}
        for k, part in enumerate(("answer", "all_tokens")):
            m = {**meta, "arm": arm, "loss_on": part}
            b, t = base[permuted][:, k], target[:, k]
            if len(shadows) > 2:
                rows += se.all_rows(m, t, b, np.stack(shadows)[:, :, k], ids, cells, strata, a4.stratified_auc)
            else:
                roles = [("target", t)] + [(f"null_{j}", x[:, k]) for j, x in enumerate(shadows)]
                for (role, t), (threat, key) in [(a, b) for a in roles for b in (
                        ("seen_cells", "fit"), ("same_donor_unseen_cells", "unseen"))]:
                    mem = {d: v for d, v in cells[key].items() if len(v)}
                    p, st, n = se.donor_auc(b - t, index, mem, cells["holdout"], strata, a4.stratified_auc)
                    rows.append({**m, "model_role": role, "attack": "calibrated_loss", "threat_model": threat,
                                 "pooled_auc": p, "stratified_auc": st, "n_pairs": n})
        if smoke:
            print(pd.DataFrame(rows)[["arm", "loss_on", "threat_model", "pooled_auc"]].to_string())
        else:
            append(PRIV, rows, ["dataset", "nd", "trial", "arm", "loss_on", "model_role", "attack", "threat_model"])


def positive_control(data, strata):
    """10 donors, lm objective, 30 epochs: seen AUC on all tokens must reach 0.9."""
    split = p1.load_split(data.name, 10, 1)
    cells = p1.select_cells(data.donors, split, np.random.default_rng([SEED, 10, 1]), p1.CELL_CAP, p1.VAL_CELL_CAP)
    ids = p1.flat(cells["fit"]) + p1.flat(cells["holdout"])
    genes = data.top_genes(ids)
    ex = {c: example(data.tok, data.prompt(genes[c], False), data.ctypes[c]) for c in ids}
    model = build()
    with model.disable_adapter():
        base = losses(model, data, ex, ids)
    train(model, data, ex, p1.flat(cells["fit"]), False, SEED, EPOCHS=30)
    diff = (base - losses(model, data, ex, ids))[:, 1]
    auc, st, n = se.donor_auc(diff, {c: i for i, c in enumerate(ids)}, cells["fit"], cells["holdout"], strata,
                              a4.stratified_auc)
    append(PRIV, [{"model": "olmo2-1b", "dataset": data.name, "nd": 10, "trial": 1, "arm": "lm_positive",
                   "loss_on": "all_tokens", "model_role": "target", "attack": "calibrated_loss",
                   "threat_model": "seen_cells", "pooled_auc": auc, "stratified_auc": st, "n_pairs": n}],
           ["dataset", "nd", "trial", "arm", "loss_on", "model_role", "attack", "threat_model"])
    print(f"POSITIVE CONTROL olmo {data.name}: {auc:.3f}", flush=True)
    del model
    torch.cuda.empty_cache()
    return auc >= 0.9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--nd", nargs="+", type=int, default=[20, 50])
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.pad_token or tok.eos_token
    for name in (["aida"] if args.smoke else ["aida", "ok"]):
        data, strata = Cells(name, tok), a4.donor_strata(name)[1].to_dict()
        if not args.smoke and not positive_control(data, strata):
            print(f"POSITIVE CONTROL FAILED for {name}; skipped", flush=True)
            sys.exit(2)
        for nd in ([20] if args.smoke else args.nd):
            for trial in ([1] if args.smoke else TRIALS):
                run(data, strata, nd, trial, args.smoke)
    print("OLMO COMPLETE", flush=True)


if __name__ == "__main__":
    main()
