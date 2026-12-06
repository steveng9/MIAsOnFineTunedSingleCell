# Results

All numbers below are **preliminary**: few trials (1-5), one training seed per run, Geneformer V1-10M and scGPT whole-human only. Every number traces to a CSV in `results/` named in its section. Control verdicts are in `results/phase1_gates.json`. Sections are in the order the work was done; later sections supersede earlier ones where they disagree.

## Overview (as of 2026-11-30)

AUC is donor-level (0.5 = chance). "Seen" = the attacker holds the exact training cells; "unseen" = other cells of the same donors. This replaces earlier overviews; corrections are listed at the end of the file.

1. **Exact-cell leakage (Geneformer) rises with trained parameters and falls with cohort size.** Full fine-tuning: 1.00 to 50 donors, 0.88-0.91 pooled at 200.
2. **Donor-level leakage is real in small cohorts, and the calibrated attack understates it.** At 20 donors a shadow-model attack gets unseen AUC 0.72-0.81 pooled in both datasets (calibrated: 0.45-0.67; LiRA on a null model: 0.44-0.55). Even head-only leaks. Update 2026-12-03: at 50 donors the shadow attack still gives unseen AUC 0.65-0.71 vs a matched null of 0.50, so leakage persists; 100-200 running.
3. **LoRA vs freezing depends on learning rate.** About equal at the same rate; at each one's validation-best rate, LoRA r64 leaks more than last2 at 50-200 donors (0.89-0.90 vs 0.84-0.85 at 50).
4. **kNN in-context learning leaks its support cells** (1.00 by loss with all cells, 0.80-0.90 label-only) with worse utility than fine-tuning.
5. **scGPT "barely leaks" was an early-stopping result.** Full fine-tuning for a fixed 30 epochs gives seen AUC 1.00 (0.59-0.63 early-stopped). Last2 and LoRA r8 stay low (0.53-0.61).
6. **scGPT tokenization (updated 2026-12-02):** redrawing tie noise keeps seen AUC at 0.91-1.00, so scGPT memorizes mostly real content. Earlier wording: The random-tie noise is fixed per cell, so memorizing it could contribute to scGPT's seen AUC. With deterministic ties, both positive controls FAILED (0.74, 0.53), so there is no valid scGPT leakage result under that tokenization.
7. **Pretraining overlap:** all our donors are in the 2023-05-15 Census; scGPT used 2023-05-08, so inclusion is very likely, not verified. Our pretraining-membership test was confounded by batch.
8. **HFRA:** same pattern outside blood, with strong unseen-cell leakage at 8 donors, but a coarse test (8 vs 8).

## Phase 1 pilot

**Setup:** Geneformer V1-10M, AIDA, objective O1 (masked-gene loss), trial 1, up to 200 cells per donor. AUCs are donor-level with mean aggregation unless noted. The protocol specified OneK1K, but AIDA was used because OneK1K's gene-ID mapping is awaiting a decision.

### Controls

| Control | Cohort | Result | Verdict |
|---|---|---|---|
| Leakage assertions | 50d and 10d | No holdout donor or cell in fit or validation data | Pass |
| Null, raw loss on base model | 50d | AUC 0.469 (seen), 0.468 (unseen); null SD about 0.058 | Pass |
| Positive, full weights, 30 epochs | 10d | Seen-cell calibrated AUC 1.000 | Pass |
| Label shuffle, 1,000 permutations | 10d | Mean AUC 0.505 | Pass |

### Full-weight fine-tune

| Cohort | Threat model | Raw loss AUC | Calibrated AUC |
|---|---|---|---|
| 50d pilot | Seen cells | 0.649 | 0.975 |
| 50d pilot | Same donor, unseen cells | 0.456 | 0.453 |
| 10d positive control | Seen cells | 1.000 | 1.000 |
| 10d positive control | Same donor, unseen cells | 0.700 | 0.850 |

Masked-gene cross-entropy on the 50 holdout donors fell from 2.605 (base) to 2.506 (fine-tuned).

### Reading

- In the 50-donor pilot, the attack identifies donors from their exact training cells. It shows no signal from the same donors' unseen cells.
- The 10-donor overfit model shows some unseen-cell signal, but it is weak evidence. It is one trial with 10 vs 10 donors (null SD about 0.13), and the calibrated AUC ranges from 0.71 to 0.85 across aggregations.

### Caveats

- The calibrated attack has no informative null yet. On the base model its score is exactly zero, so the null row tests raw loss only.
- The label shuffle permutes finished donor scores. It checks the AUC computation, not the training pipeline.
- The 50-donor pilot hit its 10-epoch cap with validation loss still falling, so it may be undertrained.
- The positive control and pilot differ in donor count, learning rate, and epochs, so they do not isolate the effect of any one factor.

## Phases 2 and 3: freezing and LoRA sweeps

**Setup:** Geneformer V1-10M, objective O1, 50 donors, trial 1 only, up to 30 epochs with early stopping on auxiliary donors. AUCs use the calibrated attack with mean aggregation. Figure: `figures/phase23_params_vs_leakage.png`. **Preliminary.**

| Trained | Parameters | OneK1K seen | OneK1K unseen | OneK1K holdout loss | AIDA seen | AIDA unseen | AIDA holdout loss |
|---|---|---|---|---|---|---|---|
| Base | 0 | n/a | n/a | 2.900 | n/a | n/a | 2.605 |
| Unrelated-donor null | 10,288,722 | 0.524 | 0.505 | 2.760 | 0.418 | 0.406 | 2.527 |
| LoRA r=1 | 21,504 | 0.613 | 0.530 | 2.828 | 0.557 | 0.445 | 2.573 |
| LoRA r=2 | 43,008 | 0.638 | 0.511 | 2.814 | 0.588 | 0.443 | 2.565 |
| LoRA r=4 | 86,016 | 0.696 | 0.523 | 2.802 | 0.634 | 0.418 | 2.555 |
| Head | 91,730 | 0.654 | 0.504 | 2.770 | 0.594 | 0.443 | 2.546 |
| LoRA r=8 | 172,032 | 0.738 | 0.502 | 2.795 | 0.672 | 0.416 | 2.550 |
| LoRA r=16 | 344,064 | 0.787 | 0.517 | 2.790 | 0.770 | 0.421 | 2.541 |
| Last 1 | 527,104 | 0.771 | 0.518 | 2.774 | 0.730 | 0.445 | 2.536 |
| LoRA r=32 | 688,128 | 0.859 | 0.528 | 2.789 | 0.838 | 0.420 | 2.539 |
| Last 2 | 1,054,208 | 0.848 | 0.512 | 2.763 | 0.803 | 0.441 | 2.527 |
| LoRA r=64 | 1,376,256 | 0.884 | 0.522 | 2.796 | 0.869 | 0.431 | 2.543 |
| Last 4 | 2,108,416 | 0.921 | 0.522 | 2.759 | 0.879 | 0.434 | 2.521 |
| Full | 10,288,722 | 1.000 | 0.534 | 2.733 | 0.999 | 0.426 | 2.484 |

### Reading

- Seen-cell leakage rises with trainable parameters in both datasets and both config families.
- Unseen-cell AUC does not rise with parameters in either dataset. These runs show no evidence of donor-level memorization at 50 donors.
- In this trial, LoRA had higher seen-cell AUC than freezing at similar parameter counts, and a smaller reduction in holdout loss. This comparison is **confounded**: LoRA used lr 1e-3, the others 1e-4, and neither was tuned.

### Caveats

- All configs within a dataset share one donor split, so their AUCs are not independent. Agreement across configs is not replication.
- AIDA's unseen-cell AUCs sit at 0.416-0.445 for every config, and its unrelated-donor null is 0.406. A model that never saw either group gives the same below-chance value, so this looks like a property of this donor split rather than an effect of training. More trials are needed to confirm that.
- Because of that offset, AIDA AUCs should be read against its null line as well as against 0.5.

### Update: all 13 configs with 3 trials (2026-11-28)

Trials 2-3 were added for every sweep config (`scripts/fill_trials.py`). The table shows calibrated pooled AUC, mean ± SD over trials 1-3, from `results/metrics.csv`. Learning rates are unchanged: LoRA 1e-3, the rest 1e-4.

| Trained | Parameters | OneK1K seen | OneK1K unseen | AIDA seen | AIDA unseen |
|---|---|---|---|---|---|
| Null | 10.3M | 0.52±0.06 | 0.51±0.04 | 0.44±0.04 | 0.43±0.04 |
| LoRA r=1 | 21.5k | 0.62±0.01 | 0.54±0.02 | 0.62±0.06 | 0.50±0.05 |
| LoRA r=2 | 43.0k | 0.65±0.01 | 0.55±0.03 | 0.66±0.06 | 0.52±0.07 |
| LoRA r=4 | 86.0k | 0.69±0.00 | 0.54±0.02 | 0.70±0.06 | 0.51±0.08 |
| Head | 91.7k | 0.66±0.00 | 0.54±0.03 | 0.66±0.05 | 0.50±0.05 |
| LoRA r=8 | 172k | 0.74±0.01 | 0.54±0.03 | 0.75±0.07 | 0.50±0.08 |
| LoRA r=16 | 344k | 0.79±0.01 | 0.55±0.03 | 0.81±0.04 | 0.51±0.08 |
| Last 1 | 527k | 0.77±0.01 | 0.55±0.03 | 0.78±0.04 | 0.51±0.06 |
| LoRA r=32 | 688k | 0.83±0.03 | 0.55±0.03 | 0.86±0.02 | 0.50±0.07 |
| Last 2 | 1.05M | 0.84±0.01 | 0.55±0.04 | 0.85±0.04 | 0.51±0.06 |
| LoRA r=64 | 1.38M | 0.86±0.02 | 0.55±0.03 | 0.87±0.01 | 0.51±0.06 |
| Last 4 | 2.11M | 0.91±0.02 | 0.55±0.03 | 0.90±0.02 | 0.51±0.06 |
| Full | 10.3M | 1.00±0.00 | 0.57±0.04 | 1.00±0.00 | 0.51±0.07 |

**Reading:**
- With 3 trials, seen AUC rises smoothly with parameter count in both families, and the two datasets now agree closely (within 0.03 for every config).
- At matched parameter counts LoRA is slightly higher (head 0.66 vs LoRA r4 0.70; last1 0.77-0.78 vs LoRA r32 0.83-0.86). That is consistent with LoRA's 10x higher learning rate. At equal learning rate the gap disappears (Phase 4 LR check).
- Unseen-cell AUC is flat across configs (0.50-0.57). On AIDA it sits about 0.07 above the pooled null, which is consistent with the country effect on pooled AIDA scores described below.

## Calibrated-null failure and diagnosis

The replicate queue stopped at AIDA 50 donors, trial 4, because the calibrated null reached AUC 0.629 (seen) and 0.630 (unseen), past the 2 SD gate. Trial 4 for AIDA is incomplete, and trial 5 has not run for either dataset. Sources: `results/null_diagnostic_aida_50d_t4.json` and `results/null_diagnostic_within_country.json`.

- **Not training noise:** retraining that null with 3 seeds gave unseen-cell AUCs of 0.622-0.630, and donor scores correlated at Spearman 0.987-0.991 across seeds.
- **Country confound:** country explains 76.5% of the variance in donor null scores in that trial. Members included 22 Japanese donors and holdout 12. That imbalance is not itself significant (p = 0.083).
- **Across 8 null cohorts:** mean AUC is 0.492 (seen) and 0.479 (unseen). The chi-square test against the theoretical null gives p = 0.093 and p = 0.056, so the evidence for excess spread is suggestive and not conclusive.

Comparing only member-holdout donor pairs from the same country, for AIDA trials 1-4 (a fresh null run per trial):

| Threat model | Pooled mean | Pooled SD | Within-country mean | Within-country SD | Largest within-country z |
|---|---|---|---|---|---|
| Seen cells | 0.488 | 0.099 | 0.498 | 0.053 | 1.27 |
| Same donor, unseen cells | 0.481 | 0.104 | 0.483 | 0.061 | 1.66 |

Trial 4 moves from 0.629 to 0.537 (seen) and from 0.630 to 0.536 (unseen).

**Reading:** on AIDA, the pooled calibrated attack partly measures which country a donor comes from. Within-country scoring removes the failed null and brings the spread close to the permutation SD of about 0.06. Pooled AIDA AUCs from single trials, including the unseen-cell values above, should not be read as evidence for or against donor leakage. OneK1K has not been checked for an equivalent batch effect.

## Phase 4: donor-count grid and learning-rate check (Geneformer)

**Setup:** Geneformer V1-10M, objective O1. OneK1K and AIDA at 10, 20, 50, 100, and 200 member donors, with 5 trials per cell (different donor splits). Configs are head, last 2 layers, full, and LoRA r=8 and r=64 at the default learning rates (1e-4, or 1e-3 for LoRA). Each cohort also has an unrelated-donor null (full fine-tune on auxiliary donors, 10 epochs). Up to 200 cells per donor; early stopping on auxiliary donors. Sources: `results/metrics.csv` (pooled AUCs, utility), `results/phase4_stratified.csv` (per run), `results/phase4_summary.csv` (means), `results/phase4_lr_check.csv`.

**Batch-stratified AUC:** only member-holdout donor pairs from the same stratum are compared. AIDA strata are country. OneK1K strata are the cell-barcode suffix, which looks like a sequencing pool of about 13 donors; this is inferred, not documented. The 50-donor rows for trials 1-2 come from the score backfill, which reran those cohorts with the same seeds (`logs/backfill_metrics.csv`).

### Seen cells, calibrated attack

Mean ± SD over 5 trials of the within-stratum AUC, with the pooled AUC in parentheses.

| Config | 10 donors | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|
| **OneK1K** full | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 1.00 (0.99) | 0.98±0.01 (0.90) |
| last2 | 1.00 (1.00) | 1.00 (0.97) | 0.93±0.05 (0.83) | 0.79±0.02 (0.69) | 0.71±0.02 (0.64) |
| LoRA r64 | 1.00 (1.00) | 1.00 (0.99) | 0.93±0.02 (0.84) | 0.77±0.05 (0.68) | 0.65±0.03 (0.62) |
| LoRA r8 | 1.00 (0.98) | 1.00 (0.93) | 0.82±0.03 (0.72) | 0.64±0.03 (0.60) | 0.60±0.03 (0.58) |
| head | 1.00 (0.85) | 0.78±0.22 (0.77) | 0.78±0.04 (0.63) | 0.56±0.02 (0.56) | 0.59±0.03 (0.56) |
| null | 0.50±0.35 (0.51) | 0.31±0.41 (0.46) | 0.56±0.10 (0.51) | 0.44±0.03 (0.47) | 0.50±0.03 (0.51) |
| **AIDA** full | 1.00 (1.00) | 1.00 (1.00) | 1.00 (1.00) | 0.97±0.01 (0.96) | 0.89±0.01 (0.88) |
| last2 | 1.00 (1.00) | 0.99±0.02 (0.97) | 0.87±0.02 (0.86) | 0.75±0.03 (0.75) | 0.65±0.03 (0.65) |
| LoRA r64 | 1.00 (1.00) | 0.99±0.02 (0.98) | 0.90±0.02 (0.89) | 0.73±0.04 (0.74) | 0.64±0.02 (0.64) |
| LoRA r8 | 0.99±0.01 (0.99) | 0.97±0.02 (0.95) | 0.76±0.04 (0.76) | 0.65±0.03 (0.65) | 0.58±0.03 (0.58) |
| head | 0.96±0.04 (0.96) | 0.85±0.07 (0.84) | 0.65±0.03 (0.67) | 0.59±0.05 (0.60) | 0.55±0.02 (0.55) |
| null | 0.71±0.11 (0.60) | 0.48±0.19 (0.48) | 0.49±0.04 (0.49) | 0.47±0.06 (0.50) | 0.48±0.02 (0.49) |

Permutation SD of a single within-stratum AUC: AIDA 0.16, 0.10, 0.06, 0.04, 0.03 for 10 to 200 donors. OneK1K 0.42, 0.30, 0.10, 0.06, 0.04, because there are only 2-4 same-pool pairs at 10-20 donors (`pairs_mean` in the summary). **OneK1K stratified values at 10-20 donors are not interpretable.**

### Same donor, unseen cells, calibrated attack (within-stratum)

| Config | AIDA 10 | AIDA 20 | AIDA 50 | AIDA 100 | AIDA 200 | OneK1K 50 | OneK1K 100 | OneK1K 200 |
|---|---|---|---|---|---|---|---|---|
| full | 0.81±0.09 | 0.62±0.14 | 0.52±0.07 | 0.52±0.02 | 0.52±0.03 | 0.60±0.08 | 0.46±0.03 | 0.53±0.02 |
| last2 | 0.83±0.12 | 0.62±0.10 | 0.50±0.05 | 0.51±0.03 | 0.51±0.03 | 0.56±0.12 | 0.44±0.04 | 0.50±0.03 |
| LoRA r64 | 0.84±0.09 | 0.61±0.12 | 0.50±0.06 | 0.51±0.03 | 0.50±0.03 | 0.56±0.13 | 0.41±0.02 | 0.50±0.02 |
| LoRA r8 | 0.81±0.10 | 0.60±0.08 | 0.50±0.06 | 0.50±0.03 | 0.51±0.03 | 0.58±0.08 | 0.44±0.02 | 0.50±0.02 |
| head | 0.81±0.12 | 0.63±0.10 | 0.50±0.06 | 0.51±0.03 | 0.50±0.02 | 0.53±0.06 | 0.42±0.03 | 0.51±0.03 |
| null | 0.66±0.09 | 0.47±0.16 | 0.48±0.05 | 0.47±0.06 | 0.49±0.02 | 0.54±0.08 | 0.43±0.04 | 0.50±0.03 |

### Utility (masked-gene cross-entropy on holdout donors, lower is better)

The base model scores 2.605 on AIDA and 2.91 on OneK1K. At 200 donors: full 2.439 / 2.701, last2 2.510 / 2.756, head 2.537 / 2.768, LoRA r64 2.536 / 2.798, LoRA r8 2.545 / 2.800 (AIDA / OneK1K). Gains grow with donors for full and last2 and barely move for head and LoRA. The unrelated-donor null model reaches 2.53-2.55 / 2.77-2.79, so **the null alone captures most of the gain of head and LoRA fine-tuning**: much of what they learn is "this kind of data" rather than "these donors".

### Learning-rate check (50 donors, trials 1-3)

Best mean validation loss on auxiliary donors (never holdout) over 3 trials picked these learning rates, the same in both datasets: full and last2 at 1e-4, head at 3e-4, and LoRA r8 and r64 at 3e-4. The validation-loss differences between learning rates are small (under 0.01, except full and last2 at 1e-3, which are 0.03-0.08 worse).

Seen AUC rises with learning rate for every config. At **equal** learning rate 1e-4, mean of trials 1-3 (pooled AUC):

| | OneK1K seen | AIDA seen | Parameters |
|---|---|---|---|
| head | 0.66 | 0.66 | 92k |
| LoRA r8 | 0.67 | 0.68 | 172k |
| last2 | 0.84 | 0.85 | 1.05M |
| LoRA r64 | 0.82 | 0.83 | 1.38M |

> **Superseded 2026-11-30:** true only at equal rates; see corrections log.

**Reading:** at matched learning rate and similar parameter counts, LoRA and freezing leak about the same. The Phase 2-3 gap (LoRA higher) was the learning-rate confound flagged there. The grid uses LoRA at 1e-3 and head at 1e-4, neither of which is the validation-best rate, so cross-family comparisons in the grid tables above carry that confound too. Within-family trends are unaffected.

### Reading

- Exact-cell leakage falls steadily with cohort size for every config, but full fine-tuning still reaches 0.89-0.98 at 200 donors.
- Batch stratification changes little at 50+ donors. Pooled and within-stratum values agree within about 0.02 for AIDA. OneK1K within-pool values are *higher* than pooled at 50-200 donors (for example last2 at 200 donors: 0.71 vs 0.64). That is consistent with pool-level batch variation adding noise across pools rather than creating signal.
- Unseen-cell leakage appears only for AIDA at 10-20 donors, and it is roughly the same for every config, including head-only. At 10 donors the null itself sits at 0.66-0.71 (an unexplained offset at this size), so only the 20-donor gap (about 0.61 vs 0.47, about 3 standard errors over 5 trials) is reasonable evidence.

### Caveats

- At 10 donors, AIDA's stratified null is 0.71±0.11 on seen cells. That is above 0.5 by more than 3 standard errors over 5 trials. Nulls at other sizes are fine. The cause is not diagnosed. Possibilities include something systematic in the 10-donor splits from scMAMA-MIA, or a country stratum that dominates the few pairs.
- The 50-donor trial 1-2 within-stratum values come from backfill reruns, which are not bit-identical to the original runs.
- One training seed per run; trial-to-trial SDs mix donor-split and training noise.

## Phase 5: fine-tuning (O2) vs in-context learning (ICL-A), Geneformer

**Setup:** cell-type classification on 50-donor cohorts, trials 1-3, both datasets. Support/training data are k cells per type from member fit cells (k = 1, 5, 10, 50), or all fit cells.
- **ICL-A** (no weights change): the frozen base model embeds cells (mean-pooled second-to-last layer). A query is classified by kNN over the support embeddings (10 neighbours, cosine), or by softmax over cosine to cell-type prototypes (class means).
- **O2 fine-tuning:** a linear head on the final layer, with the encoder frozen (head), the last 2 layers trained, full, or LoRA r8.
- **Attack:** a query returns class probabilities, and the score is the cross-entropy of the true type. The calibrated score uses a reference built the same way on auxiliary donors. The reference alone gives a null (`reference_null`).
- **ICL-B** (LLM prompting on cell sentences) was not run: one example per cell type already fills most of the candidate local LLMs' context.

Sources: `results/metrics_phase5.csv` (raw), and `results/phase5_typecentered.csv` and `results/phase5_summary.csv` (from `scripts/analyze_phase5.py`).

**A correction was needed.** With k cells per type, a member's seen cells are balanced across types, so rare types are over-represented compared with holdout donors. Rare types are harder to classify, so members look "high loss" to any classifier: the reference-only null fell as low as 0.03. The re-analysis subtracts each cell type's mean score before averaging per donor (**type-centered**). That brings the reference null to 0.42-0.58 for k = 50 and "all" in both datasets, and for k ≥ 5 on AIDA. On OneK1K at k ≤ 10 it is still up to 0.9, so **OneK1K results at k ≤ 10 and all k = 1 results are not interpretable**. The tables use type-centered scores.

### Main results (type-centered, calibrated; mean ± SD over 3 trials)

| Method | k | OneK1K F1 | OneK1K seen | OneK1K unseen | AIDA F1 | AIDA seen | AIDA unseen |
|---|---|---|---|---|---|---|---|
| Fine-tune LoRA r8 | all | 0.80 | 0.84±0.07 | 0.54 | 0.69 | 0.90±0.10 | 0.56 |
| Fine-tune last2 | all | 0.77 | 0.93±0.01 | 0.55 | 0.62 | 0.91±0.05 | 0.56 |
| Fine-tune full | all | 0.76 | 0.89±0.08 | 0.56 | 0.64 | 0.98±0.01 | 0.54 |
| Fine-tune full | 50 | 0.66 | 0.93±0.01 | 0.50 | 0.50 | 1.00 | 0.56 |
| Fine-tune head | all | 0.61 | 0.58±0.06 | 0.51 | 0.43 | 0.64±0.13 | 0.57 |
| Fine-tune head | 50 | 0.57 | 0.53±0.12 | 0.51 | 0.38 | 0.61±0.09 | 0.55 |
| ICL kNN | all | 0.48 | 1.00 | 0.51 | 0.33 | 1.00 | 0.57 |
| ICL kNN | 50 | 0.43 | 0.83±0.07 | 0.52 | 0.32 | 0.96 | 0.56 |
| ICL prototype | all | 0.30 | 0.58±0.06 | 0.54 | 0.28 | 0.63±0.03 | 0.56 |
| ICL prototype | 50 | 0.30 | 0.70±0.07 | 0.51 | 0.27 | 0.80±0.01 | 0.56 |
| Reference null | all | | 0.49±0.10 | | | 0.47±0.12 | |

Macro-F1 is on holdout donors. Unseen SDs are 0.01-0.11, and the permutation SD of a single AUC is about 0.06.

### Reading

- **kNN in-context learning is the leakiest method tested.** The support cells are stored verbatim, and each one is its own nearest neighbour, so the attacker identifies seen cells perfectly. It also has much lower F1 than any fine-tuned model.
- **Prototypes** average cells away, so leakage drops as k grows (0.80 at k = 50 to 0.63 with all cells on AIDA). But F1 stays near 0.3.
- **Among fine-tuned models,** head-only is the least leaky (0.53-0.64) but gives up 0.2 F1. LoRA r8 has the best F1 and leaks less than full or last2 on OneK1K, but not on AIDA.
- (Calibrated attack only; no shadow attack was run for Phase 5.) **Unseen-cell AUC is 0.50-0.57 for every method.** On AIDA it is 0.54-0.57 for every method alike, including head and prototypes. Meanwhile the reference-only unseen null sits at 0.44-0.46, and the calibrated score adds the reference loss, so that offset pushes the calibrated AUC up by about the same amount. No method shows donor-level leakage beyond this shared offset.
- Utility vs leakage: no method dominates. The useful contrast is "where are member cells stored": verbatim (kNN: worst), averaged (prototypes, head), or diffused into weights (full, LoRA).

### Caveats

- Type-centering uses the score mean over all scored cells in a run, including members. That centering is symmetric between groups, but it is a post-hoc fix, chosen after seeing the failed null.
- With k cells per type, not every member donor contributes support cells: at k = 10 about 45 of 50 donors on OneK1K and about 50 on AIDA; at k = 1 only 12-24.
- Class-probability access is a stronger threat model than label-only access, which was not run.

## Pretraining overlap

The protocol asked whether OneK1K and AIDA donors were in the models' pretraining data. Checked 2026-11-27 using public metadata only (no cell data left the machine).

> **Caution 2026-11-30:** "members" here means very likely pretraining members; the release scGPT used is a week older than the one checked.

- **scGPT whole-human:** pretrained on normal (non-disease) cells from the CELLxGENE Census, version `2023-05-08` (`external/scGPT/data/cellxgene/data_config.py`). That weekly build is no longer hosted. The nearest long-term release, `2023-05-15`, contains:
  - **OneK1K:** dataset `3faad104-2ab8-4434-816d-474d8d2641db`, 981 donors, all labelled `normal` and primary data. All 981 match our donor IDs. The dataset is also listed by name in the scGPT repo's `metainfo.json`, and it was on CELLxGENE from 2022-04-08.
  - **AIDA Phase 1:** dataset `b0e547f0-462b-4f81-b31b-5b0a5d96f537`, 508 donors, 1,058,909 cells, all `normal` and primary. Our copy has the same 508 donors and the same cell count. It was published on CELLxGENE on 2023-05-04, four days before scGPT's build, so it was **very likely, not certainly**, in the 2023-05-08 build.
  - **So for scGPT, our holdout donors are pretraining members that were not fine-tuned,** and our members are pretraining members that were also fine-tuned. There is no never-seen donor group in these datasets.
- **Geneformer V1 (Genecorpus-30M):** assembled in 2021 from public data, with sources listed in the Methods of Theodoris et al., Nature 2023 (not checked line by line). AIDA's first public release we found is 2023, and OneK1K's data was published in 2022, so **probably neither is in V1's corpus**. Unverified.
- **Consequence:** the Geneformer results measure fine-tuning leakage for donors new to the model. The scGPT results measure the extra leakage that fine-tuning adds on top of pretraining. The calibrated score subtracts the base model's loss, so pretraining membership cancels out of it by design. A pretraining-membership attack on the base model needs a never-seen comparison group from the same pipeline, which we don't have.
- **Prior work:** the protocol cites arXiv:2607.20572 ("Auditing pretraining contamination in single-cell foundation model benchmarks") as the closest work. A web search on 2026-11-27 did not find it. **Steven: please check that citation.**

## Phase 6: scGPT (whole-human)

> **Correction 2026-11-30:** low leakage here reflects early stopping (see fixed-epoch results), and the tokenization is in question.

**Setup:** scGPT whole-human (51.3M parameters), fine-tuned with its own pretraining objective. That objective predicts the expression bins of hidden genes from the visible ones (generative mode; see `LEARNING_LOG.md`), and the per-cell loss is MSE on the hidden bins, with 3 fixed masks and 25% of genes hidden. Same 50-donor cohorts, nulls, and attacks as Geneformer. All 12 configs have 3 trials (trials 2-3 of last1, last4, and LoRA r1/2/4/16/32 were added on 2026-11-28 by `scripts/fill_trials_scgpt.py`). Learning rates are 1e-4, or 1e-3 for LoRA, with early stopping (patience 3) on auxiliary donors. Source: `results/metrics_scgpt.csv` (pooled AUCs).

**Controls:**
- **Positive control** (10 donors, full, 30 epochs at lr 1e-4): seen AUC 1.00 on both datasets, so the attack works when scGPT overfits.
- **Earlier failure:** the first OneK1K positive control at lr 5e-4 diverged and was rerun; see the learning log.
- **Nulls:** 0.50-0.59 on OneK1K and 0.45-0.48 on AIDA, all within the stop rule.

### 50 donors, calibrated attack, mean ± SD over 3 trials

| Config | Parameters | OneK1K seen | OneK1K unseen | AIDA seen | AIDA unseen | Holdout MSE OneK1K / AIDA |
|---|---|---|---|---|---|---|
| Base | 0 | n/a | n/a | n/a | n/a | 224.7 / 226.3 |
| Null (unrelated donors) | 50.8M | 0.54±0.05 | 0.53±0.05 | 0.46±0.01 | 0.45±0.06 | 119.3 / 136.8 |
| Head (decoder) | 526k | 0.55±0.05 | 0.53±0.06 | 0.48±0.02 | 0.46±0.07 | 117.8 / 135.9 |
| LoRA r8 | 590k | 0.56±0.05 | 0.53±0.07 | 0.51±0.00 | 0.46±0.06 | 117.4 / 135.1 |
| Last 2 | 3.16M | 0.55±0.05 | 0.53±0.06 | 0.49±0.02 | 0.46±0.07 | 117.6 / 135.6 |
| LoRA r64 | 4.72M | 0.55±0.05 | 0.53±0.07 | 0.50±0.00 | 0.46±0.07 | 118.2 / 136.4 |
| Full | 50.8M | 0.63±0.09 | 0.53±0.06 | 0.59±0.03 | 0.46±0.06 | 117.8 / 135.9 |

The other configs, over 3 trials: last1, last4, and LoRA r1/2/4/16/32 give 0.55-0.57 seen and 0.53 unseen on OneK1K, and 0.48-0.51 seen and 0.46 unseen on AIDA, with holdout MSE 117.1-118.0 / 135.0-135.9. None differs from the null.

### Reading

- **At 50 donors, scGPT barely leaks.** Only full fine-tuning rises above its null: about +0.09 on OneK1K and +0.13 on AIDA, where the permutation SD is about 0.06. Every other config is indistinguishable from the null. Geneformer at the same size and learning rate gives 1.00 for full and 0.65-0.90 for the rest.
- **Fine-tuning is almost entirely recalibration.** Every config, *including the null trained on unrelated donors*, cuts holdout MSE from about 225 to 117-119 (OneK1K) or 135-137 (AIDA), and the configs differ by less than 2%. Training on the members teaches scGPT nothing about them that unrelated donors don't.
- **Training length differs from Geneformer.** Validation loss plateaus after the first epoch or two, so early stopping ends scGPT runs after 4-17 epochs. Geneformer runs often used all 30. So "scGPT leaks less" partly means "scGPT trains for less time before it stops improving". The positive control shows that 30 epochs on 10 donors does make it memorize.
- **Pretraining:** all these donors were in scGPT's pretraining data (see the pretraining section). The AUCs here measure only what fine-tuning adds on top of that.

### Caveats

- **Weak base model.** Base predictions are nearly constant (Pearson 0.37 with the truth). That might reflect the model, or a mismatch between our preprocessing and scGPT's unpublished pipeline. A better-matched input pipeline could make the base model stronger and change the leakage picture.
- **Different objective and score scale from Geneformer.** scGPT uses MSE on bins; Geneformer uses cross-entropy on gene ranks. Cross-model comparisons are qualitative.
- **Pooled AUCs only.** Stratified (within-country or within-pool) scoring has not been run for scGPT.

> The list below is from 2026-11-28; items 1, 3-6, 8, 9 have since been run. See round 3 for what is open.

## Open questions and next ideas

1. **Fixed-epoch scGPT vs Geneformer.** Train both for the same number of epochs (no early stopping) at 50 donors. This separates "scGPT resists memorization" from "scGPT stopped early".
2. **Why AIDA's null sits at about 0.7 at 10 donors.** Inspect the 10-donor splits for systematic member/holdout differences (age, sex, country mix, cell counts).
3. **Shadow-model (LiRA-style) attack.** It is in the protocol but not run yet. It could pick up donor-level signal that the calibrated loss misses, especially at 10-20 donors.
4. **Per-cell-type and subgroup leakage.** Which cell types carry the seen-cell signal? Do AIDA countries or age groups differ?
5. **Label-only attacks for Phase 5.** The current attacks use class probabilities, which is a strong assumption for a deployed classifier.
6. **Learning-rate-matched grid.** Rerun LoRA at 3e-4 and head at 3e-4 (their validation-best rates) across donor counts, so cross-family comparisons are fair.
7. **Pretraining membership.** Pretraining-membership attacks need a never-seen group from the same pipeline. One option: a CELLxGENE dataset published after 2023-05 with matched tissue and chemistry, used as non-members for scGPT. It would still be cross-dataset, so it would need careful batch controls.
8. **Better scGPT input pipeline.** Try to match scGPT's preprocessing (normalisation, HVG selection, binning) so the base model's predictions are less constant, then rerun one cohort to see if leakage changes.
9. **HFRA** (third dataset in the protocol) has not been run.

## Follow-up experiments (started 2026-11-28)

Steven approved the open-questions list. GPU work runs in tmux `scfm_followups` (`scripts/launch_followups.sh`, progress in `logs/chain.status`) in this order: Phase 5 label-only rerun, scGPT with pretraining-matched binning, LiRA at 20 donors, fixed 30 epochs for both models, HFRA, then the learning-rate-matched grid. CPU analyses are done. All steps finished 2026-11-30; results are at the end of this file.

### Paired comparison with each trial's null (CPU, done)

The nulls are overdispersed. The pooled AIDA null ranges from 0.43 to 0.74 across 10-donor trials and from 0.24 to 0.65 across 20-donor trials, about twice the spread expected from chance. A fixed donor split carries real donor-level differences that any fine-tuned model's score picks up. Comparing each config with **its own trial's null** removes that shared component. Source: `results/followup_paired_null.csv` (from `scripts/analyze_followups.py`).

Unseen cells (same donors, cells not trained on), config AUC minus null AUC, mean ± SE over 5 trials:

| Config | AIDA 10 | AIDA 20 | AIDA 50 | AIDA 100 | AIDA 200 | OneK1K 10 | OneK1K 20 | OneK1K 50 | OneK1K 100 | OneK1K 200 |
|---|---|---|---|---|---|---|---|---|---|---|
| full | +0.14±0.03 | +0.14±0.02 | +0.04±0.01 | +0.05±0.02 | +0.04±0.01 | +0.12±0.06 | +0.11±0.01 | +0.04±0.02 | +0.01±0.01 | +0.02±0.01 |
| last2 | +0.17±0.05 | +0.15±0.03 | +0.01±0.01 | +0.04±0.02 | +0.02±0.01 | +0.11±0.05 | +0.10±0.01 | +0.03±0.02 | +0.00±0.01 | +0.01±0.00 |
| LoRA r64 | +0.18±0.05 | +0.13±0.03 | +0.01±0.01 | +0.03±0.02 | +0.02±0.01 | +0.13±0.05 | +0.10±0.01 | +0.03±0.02 | +0.00±0.01 | +0.01±0.01 |
| LoRA r8 | +0.14±0.04 | +0.13±0.04 | +0.01±0.01 | +0.03±0.02 | +0.02±0.01 | +0.09±0.04 | +0.08±0.01 | +0.02±0.02 | +0.00±0.01 | +0.01±0.01 |
| head | +0.15±0.05 | +0.16±0.03 | +0.01±0.01 | +0.04±0.02 | +0.02±0.01 | +0.06±0.03 | +0.09±0.00 | +0.01±0.02 | +0.01±0.01 | +0.01±0.01 |

AIDA uses the within-country AUC and OneK1K the pooled AUC (OneK1K within-pool values at 10-20 donors rest on 2-4 pairs).

**Reading:**
- At 10-20 donors, fine-tuning makes a member's *other* cells look more familiar, by about 0.1-0.18 AUC over the null in both datasets.
- That effect is nearly the same for head-only (92k parameters) as for full fine-tuning (10.3M), while exact-cell leakage differs hugely between them. A plausible reading: donor-level signal comes from a few directions specific to each donor (for example their expression baseline), which even the output layer can learn. Exact-cell memorization needs capacity.
> **Superseded:** the next line is for the calibrated attack only; shadow attacks at 50+ donors are running (round 3).

- From 50 donors on, it is at most +0.05.

**Why the AIDA 10-donor null is high:** per trial it is 0.52, 0.74, 0.43, 0.74, 0.58 (`results/null_diagnostic_10d.csv`, `scripts/diagnose_null_10d.py`). None of the following accounts for it consistently: cell-type composition (type-centering barely changes it), age, cells per donor, or country mix. It is within the overdispersion seen at 20 donors (0.24-0.65), so the paired comparison above is the right correction.

### Which cell types and subgroups leak (CPU, done)

Source: `results/celltype_auc.csv`, `results/subgroup_auc.csv` (`scripts/analyze_celltype_subgroup.py`). Seen-cell calibrated AUC, using only one cell type's cells per donor (at least 5 cells), mean over 5 trials.
- **Cell types:** leakage is spread across all common types. For last2 at 100 donors, AIDA types range 0.55-0.70 and OneK1K clusters 0.59-0.76. Rarer types (dendritic cells, platelets, OneK1K clusters 9-10) read higher but rest on 14-41 donors. Per-type AUCs are below the all-cell AUC because each uses fewer cells. Nulls per type are 0.45-0.58.
- **AIDA subgroups** (country, sex, age band <35 / 35-50 / >50): very similar. Full fine-tuning at 200 donors gives 0.84-0.92 in every subgroup, and last2 gives 0.62-0.68. The youngest band is slightly lower (0.84 vs 0.89-0.92 for full). There is no subgroup with markedly higher risk. OneK1K has no donor metadata in the cleaned file.

### Pretraining membership with AIDA v2 (GPU, done: negative result)

**Design:** our local `aida/full_dataset_v2.h5ad` is AIDA Data Freeze v2 (625 donors). It adds 122 donors released after the May 2023 Census that scGPT was pretrained on. Of these, 32 are from Singapore, the same country, assay (10x 5' v2), and study as 186 Singapore v1 donors.
- **Members:** v1 donors, scored on their v1 cells only (95% of their v2 cells match v1 barcodes after mapping library names).
- **Non-members:** v2-only donors.
- **Score:** base-model loss, cell-type centered, averaged per donor (up to 200 cells).
- **Control:** Geneformer V1 saw neither group, so its AUC measures everything except pretraining membership.

Sources: `results/pretrain_membership.csv`, `results/pretrain_membership_ties_left.csv`, `results/pretrain_membership_adjusted.csv`; scripts `exp_pretrain_membership.py` and `analyze_pretrain_membership.py`.

| Model | Type-centered AUC | Covariate-adjusted AUC | Within-batch AUC (16 pairs) |
|---|---|---|---|
| Geneformer V1 (control: saw neither group) | 0.86 | 0.77 | 0.88-0.94 |
| scGPT, our original binning | 0.11 | 0.30 | 0.31-0.38 |
| scGPT, pretraining-matched binning | 0.19 | 0.65 | 0.44-0.56 |

Permutation SD about 0.055. Covariates are log total counts, log genes detected, and mitochondrial fraction, regressed within cell type.

**Reading:** the design does not isolate pretraining membership.
- The control model separates the groups at 0.77-0.86, so v1 and v2-only donors differ technically. Most new donors were sequenced in later batches (B023 and B024), and only one v1 donor shares each of those.
- scGPT moves in the opposite direction, or near chance after adjustment, depending on binning. The difference-in-differences is not meaningful, because the two models react differently to the batch shift.
- Only 16 member/non-member pairs share a batch, which is too few.

So we cannot say whether scGPT remembers its pretraining donors. This agrees with the caution in arXiv:2607.20572 that dataset- or batch-level comparisons are confounded.

### scGPT binning mismatch (CPU check, done; rerun queued)

> **Correction 2026-11-30:** this section overstates its case. The tie rule differs by branch: `dev-temp` defaults to `side="one"`, `main` to `side="both"` (random, what we used). Which one trained the checkpoint is unknown. The Pearson values below have different targets (truth SD 14.2 vs 5.3) and are not comparable; relative to the per-cell mean, model MSE got worse (1.11x to 1.63x). The rerun failed its positive controls.

Reading scGPT's pretraining code (`dev-temp` branch: `scgpt/preprocess.py` `binning` → `_digitize(side="one")`, `scgpt/data_collator.py`, `data/cellxgene/process_allcounts.py`) shows two differences from our tokenizer:

1. **Ties.** Pretraining puts tied counts in the upper bin deterministically. Ours spread them at random between bin edges. Most nonzero counts are small and tied (1, 2, 3), so many hidden-bin targets were partly noise.
2. **`<cls>` value.** Pretraining gives `<cls>` the pad value (-2); we gave it 0.

On 100 AIDA cells (`scripts/test_scgpt_binning.py`), predicting 25% hidden genes:

| Ties | `<cls>` | Truth SD | Per-cell-mean MSE | Model MSE | Pearson | Prediction SD |
|---|---|---|---|---|---|---|
| random (Phase 6) | 0 | 14.2 | 202.5 | 224.0 | 0.39 | 1.85 |
| random | -2 | 14.2 | 202.5 | 224.9 | 0.37 | 1.77 |
| upper bin (pretraining) | 0 | 5.3 | 26.5 | 43.1 | **0.56** | 1.10 |
| upper bin (pretraining) | -2 | 5.3 | 26.5 | 44.7 | 0.53 | 1.02 |

The tie handling matters; the `<cls>` value does not.
- Even with matched binning, the base model predicts nearly constant values and is worse than a per-cell mean. So it remains weak, and some mismatch (or the model itself) is still unexplained.
- `ScGPTTokenizer` now has `ties="left"` (pretraining-style). The default stays `"random"`, so earlier runs reproduce.
- `scripts/exp_scgpt_v2.py` reruns the Phase 6 core with matched binning. The fixed-epoch scGPT runs keep the original binning, for comparability with Phase 6.

### Prior work: arXiv:2607.20572

Sarwan Ali (Columbia), July 2026, *"Auditing pretraining contamination in single-cell foundation model benchmarks"*. Read in part: abstract and about two thirds of the text verbatim, the rest (including limitations) via a model summary. Check before citing.
- **Scope:** zero-shot only (no fine-tuning, LoRA, or in-context learning). It asks whether benchmark cells were in pretraining.
- **Methods:** a MinHash gene-set overlap test against Genecorpus-30M, plus an uncalibrated loss-based attack.
- **Membership attack:** on Geneformer V1 the natural experiment gives no positive signal. A small model re-pretrained from scratch gives AUROC 0.494, 0.690, and 0.881 for proper, mild, and aggressive overfitting.
- **Overlap test:** AIDA v2 shows 0% of cells overlapping Genecorpus-30M, which supports our assumption that Geneformer never saw AIDA.
- **Relation to this project:** distinct. We measure leakage from *fine-tuning* donors, with base-model calibration, at donor level, across trained-parameter budgets, and against in-context learning.

## Follow-up GPU results (2026-11-30)

3 trials each, mean ± SD over trials. Sources: `results/followup_*.csv`, `results/lira.csv`.

### Shadow-model attack (LiRA-style), Geneformer, 20 donors, pooled AUC

| Target | OneK1K unseen: calibrated | LiRA | AIDA unseen: calibrated | LiRA |
|---|---|---|---|---|
| full | 0.47 | 0.80 | 0.67 | 0.81 |
| last2 | 0.48 | 0.78 | 0.66 | 0.79 |
| head | 0.45 | 0.72 | 0.67 | 0.75 |
| null model | 0.37 | 0.55 | 0.47 | 0.44 |

Simply averaging 4 shadows' losses does as well as LiRA, so the gain comes from a reference trained on similar data, not the variance model. Seen-cell LiRA is 0.98-1.00 for every target, including head (0.72-0.86 calibrated). Paired LiRA unseen minus null: OneK1K +0.17 to +0.25 (SE 0.02-0.04), AIDA +0.31 to +0.37 (SE 0.08-0.09).

Caveats: the null model was attacked with full-config shadows although it trained 10 epochs without early stopping; only 3 trials; attacker needs about 20 same-study donors per shadow. OneK1K within-pool values rest on about 4 pairs and are not used.

### Fixed 30 epochs vs early stopping, 50 donors, seen AUC (OneK1K / AIDA)

| Model | Config | Early stopping | 30 epochs |
|---|---|---|---|
| scGPT | full | 0.63 / 0.59 | 1.00 / 1.00 |
| scGPT | last2 | 0.55 / 0.49 | 0.58 / 0.53 |
| scGPT | LoRA r8 | 0.56 / 0.51 | 0.61 / 0.57 |
| Geneformer | full | 1.00 / 1.00 | 1.00 / 1.00 |
| Geneformer | last2 | 0.84 / 0.85 | 0.84 / 0.84 |
| Geneformer | LoRA r8 | 0.74 / 0.75 | 0.77 / 0.77 |

scGPT's extra training only hurts holdout MSE (full: 117.8 to 121.4, 135.9 to 139.2), so early stopping here is an effective defense at no utility cost. scGPT unseen AUC does not change. The scGPT null trained 10 epochs, not 30.

### scGPT with deterministic ties: positive controls failed

AIDA 0.74, OneK1K 0.53 (gate 0.9), so both datasets were dropped and NO 50-donor runs exist. The job exited 0. The controls use lr 1e-4; the two tokenizations differ only in tie handling, so the 1.00 under random ties may partly be memorization of per-cell tie noise. Untested: evaluate with re-drawn tie noise.

### HFRA (fetal retina, 8 members vs 8 holdout), calibrated AUC

| Config | Seen | Unseen |
|---|---|---|
| full | 1.00±0.00 | 0.87±0.04 |
| last2 | 0.98±0.04 | 0.84±0.07 |
| LoRA r8 | 0.96±0.07 | 0.83±0.08 |
| head | 0.86±0.04 | 0.76±0.11 |
| null | 0.46±0.20 | 0.45±0.17 |

Theoretical null SD is 0.15. All three trials reuse the same 22 donors, and donor age/stage and assay are not controlled.

### Learning-rate-matched grid, seen AUC (OneK1K / AIDA), pooled

| Config (lr) | 20 | 50 | 100 | 200 |
|---|---|---|---|---|
| head (3e-4) | 0.79 / 0.91 | 0.69 / 0.69 | 0.59 / 0.61 | 0.57 / 0.55 |
| LoRA r8 (3e-4) | 0.85 / 0.94 | 0.73 / 0.73 | 0.61 / 0.64 | 0.59 / 0.58 |
| last2 (1e-4) | 0.96 / 1.00 | 0.84 / 0.85 | 0.70 / 0.74 | 0.65 / 0.65 |
| LoRA r64 (3e-4) | 0.99 / 1.00 | 0.89 / 0.90 | 0.75 / 0.80 | 0.68 / 0.69 |
| full (1e-4) | 1.00 / 1.00 | 1.00 / 1.00 | 0.98 / 0.96 | 0.91 / 0.88 |

### Label-only attack (Phase 5 rerun, type-centered seen AUC, all cells, OneK1K / AIDA)

full 0.87 / 0.93, last2 0.84 / 0.91, LoRA r8 0.86 / 0.77, head 0.59 / 0.65, kNN 0.80 / 0.90, prototypes 0.52 / 0.52. Null 0.47-0.50. Unseen is 0.47-0.55 everywhere. Hard labels alone leak nearly as much as probabilities for the fine-tuned models. **Rerun noise is large:** OneK1K full at k=50 gave loss AUC 0.93 originally and 0.80 here, with the same seeds.

## Corrections log (2026-11-30)

- "Donor-level leakage is small / fades by 50 donors": rested on the calibrated attack only; see overview 2.
- "scGPT barely leaks / learns nothing about its donors": an early-stopping result.
- "Our scGPT inputs had a bug; the fix improves the base model": not established.
- "LoRA is no leakier than freezing": true at equal rate, not at validation-best rates.
- "Every donor was in scGPT's pretraining": very likely, not verified.
- The paired-null and type-centering analyses were chosen after seeing nulls misbehave; treat them as exploratory.

## Round 3 (2026-12-01 to 2026-12-06, complete)

Queue `scripts/launch_round3.sh`, status in `logs/chain.status`. Design notes in `LEARNING_LOG.md`; plain-language explanations in `docs/STUDY_GUIDE.md`.
1. `exp_scgpt_tienoise.py` to `results/scgpt_tienoise.csv`: does scGPT's AUC survive redrawn tie noise?
2. `exp_shadow_scale.py` to `results/shadow_scale.csv`: shadow attack at 20, 50, 100 (both datasets) and 200 donors (OneK1K). AIDA 200 is impossible: no donors remain outside its split. Nulls are matched (same config, size, stopping rule).
3. `exp_olmo.py` to `results/olmo_utility.csv` and `results/olmo_privacy.csv`: instruction-tuned OLMo-2 1B on cell sentences vs a permuted-gene-name baseline vs zero- and few-shot prompting. OneK1K labels are cluster numbers, so grounding claims come from AIDA only.

### Round 3 results so far (2026-12-02)

Finished: tie noise, shadows at 20 donors, Olmo. Still running: shadows at 50, 100 and 200 donors, then a fairer in-context-learning evaluation (`scripts/exp_olmo_icl.py`).

#### scGPT memorizes real cell content, not mainly tie noise

Source: `results/scgpt_tienoise.csv`. Full fine-tune, 30 epochs, lr 1e-4. 10 donors: 3 trials; 50 donors: trial 1 only. Seen-cell calibrated AUC:

| | Original tokens | Redrawn tie noise (2 draws) | Original tokens, new masks |
|---|---|---|---|
| OneK1K 10 donors | 1.00 | 0.92 | 1.00 |
| OneK1K 50 donors | 1.00 | 0.91 | 1.00 |
| AIDA 10 donors | 1.00 | 1.00 | 1.00 |
| AIDA 50 donors | 1.00 | 0.97 | 1.00 |

- **Redraw:** about 80% of expression tokens change (18-22% unchanged), and holdout MSE is unchanged.
- **Unseen cells:** 0.39-0.55 in every version.
- **Reading:** most of scGPT's memorization survives new noise, so it memorized real content. There is some reliance on the noise on OneK1K (a drop of about 0.08).
- **Caveat:** a redraw moves a value only within its tie range, and gene identities stay the same. "Real content" here means which genes are expressed and roughly how much.
- This removes the main reason to call the fixed-epoch scGPT result (seen 1.00) provisional. The deterministic-tie pipeline still has no valid runs.

#### Shadow attack at 20 donors, with matched nulls

Source: `results/shadow_scale.csv` (`exp_shadow_scale.py`). Five shadows per target, same config, size and stopping rule. Nulls are each shadow attacked as if it were the target (15 per cell of the table). Unseen cells, pooled AUC, mean of 3 trials:

| | LiRA target | Matched null | Calibrated target |
|---|---|---|---|
| AIDA full | 0.81 | 0.51 | 0.67 |
| AIDA last2 | 0.79 | 0.50 | 0.66 |
| AIDA head | 0.75 | 0.50 | 0.67 |
| OneK1K full | 0.80 | 0.52 | 0.47 |
| OneK1K last2 | 0.78 | 0.52 | 0.48 |
| OneK1K head | 0.72 | 0.52 | 0.45 |

- **Nulls:** centred on 0.50-0.52, with SD 0.08-0.12 for a single AUC. Target SD over trials is 0.01-0.06.
- **Seen cells:** 0.98-1.00 for every config.
- **Reading:** this confirms the earlier LiRA result and fixes its null caveat. At 20 donors, fine-tuning reveals donors even from cells it never trained on, and even with only the head trained.
- **OneK1K within-pool values** at this size rest on few pairs. last2 drops to 0.52 there, so use pooled values for OneK1K.

#### Olmo-2 1B instruction-tuned on cell sentences

Source: `results/olmo_utility.csv`, `results/olmo_privacy.csv` (`exp_olmo.py`). LoRA r=16 on all linear layers (PEFT), 3 epochs, lr 2e-4, 3 trials. Utility is on 1,000 holdout-donor cells.

**Controls:**
- **Positive** (10 donors, all-token loss, 30 epochs): seen AUC 1.00 in both datasets.
- **Matched nulls** at 20 donors: 0.46-0.51 pooled.
- **Sanity check:** a model trained on answers only shows no signal on prompt tokens (0.42-0.52). This is expected, since those tokens were never in its loss.

Cell-type macro-F1 (accuracy), mean of 3 trials; trial SD 0.01-0.07:

| Arm | AIDA 20 | AIDA 50 | OneK1K 20 | OneK1K 50 |
|---|---|---|---|---|
| SFT, real gene names | 0.41 (0.66) | 0.46 (0.68) | 0.50 (0.71) | 0.57 (0.73) |
| SFT, permuted gene names | 0.36 (0.67) | 0.45 (0.69) | 0.49 (0.70) | 0.55 (0.73) |
| Loss on all tokens | 0.30 (0.63) | 0.37 (0.63) | 0.36 (0.67) | 0.49 (0.70) |
| Zero-shot / few-shot (summed log-prob) | ≤0.03 (≤0.11) | | | |

- **Language grounding of gene names adds little at 1B scale:** real names beat permuted by 0.01-0.05 F1, within about 2 trial SDs. OneK1K labels are cluster numbers, so only gene names can carry language there.
- **Fine-tuned Olmo is below Geneformer:** AIDA F1 at 50 donors is 0.46 for Olmo vs 0.62-0.69 for Geneformer (Phase 5, all cells). Olmo sees only 50 genes and their order.
- **Prompting results are not a fair test yet.** Accuracy is below the most-common-class rate, which points to the scoring (summed log-probability favors short labels). `exp_olmo_icl.py` re-scores with per-token means and contextual calibration, adds retrieved examples, and adds majority and kNN baselines. It is queued after round 3. *Superseded: see "Fine-tuning vs in-context learning, fair version" below.*

Privacy at 20 donors, pooled AUC, LiRA target (calibrated attack in brackets). Nulls are 0.49-0.51.

| Arm, loss on | AIDA seen | AIDA unseen | OneK1K seen | OneK1K unseen |
|---|---|---|---|---|
| SFT, answer | 1.00 (0.57) | 0.82 (0.51) | 0.99 (0.70) | 0.60 (0.57) |
| All tokens, all tokens | 1.00 (0.64) | 0.87 (0.52) | 1.00 (0.72) | 0.76 (0.56) |
| All tokens, answer | 0.97 (0.53) | 0.76 (0.50) | 0.88 (0.59) | 0.64 (0.56) |

- **The model reveals its donors** even though the instruction-tuning loss covers only the answer, a single cell-type word per cell. That includes cells it never trained on (AIDA 0.82).
- **Training on every token leaks more** donor-level signal (0.87 / 0.76).
- **The calibrated attack sees almost none of this,** the same lesson as with Geneformer.
- **At 50 donors only the calibrated attack ran** (0.44-0.66, uninformative). Shadows there were not budgeted.
- **Resource note:** PyTorch logged out-of-memory retries on GPU 1 during the Olmo step (none failed). GPU 0 was not used.

#### Shadow attack at 50 donors (2026-12-03)

Same design as at 20 donors (`results/shadow_scale.csv`). Pooled AUC, mean of 3 trials; LiRA target vs matched null, calibrated target in brackets:

| | Unseen AIDA | Unseen OneK1K | Seen AIDA | Seen OneK1K |
|---|---|---|---|---|
| full | 0.71 (0.51) | 0.67 (0.57) | 1.00 | 1.00 |
| last2 | 0.68 (0.51) | 0.67 (0.55) | 1.00 | 1.00 |
| head | 0.65 (0.50) | 0.66 (0.54) | 0.92 | 0.98 |
| matched null | 0.50 | 0.50 | 0.50 | 0.50 |

- **Null:** SD of a single null AUC is 0.04-0.05 at 50 donors (0.10-0.12 at 20). The targets sit 3-5 SDs above it in every trial (trial range 0.63-0.73).
- **AIDA within-country:** 0.70-0.75, so this isn't country batch.
- **Reading:** donor-level leakage shrinks from about 0.72-0.81 at 20 donors to 0.65-0.71 at 50, but does not vanish. The earlier "fades by 50 donors" came from the calibrated attack, which reads 0.50-0.57 here. Even head-only training reveals donors from their unseen cells (0.65-0.66), and seen-cell AUC for head is 0.92-0.98 vs 0.66 with the calibrated attack.
- 100 donors (both datasets) and 200 (OneK1K) are running.

#### Shadow attack at 100 donors (2026-12-04)

Pooled AUC, mean of 3 trials; LiRA target (calibrated in brackets). Matched null 0.50, SD of one null AUC 0.04.

| | Unseen AIDA | Unseen OneK1K | Seen AIDA | Seen OneK1K |
|---|---|---|---|---|
| full | 0.64 (0.52) | 0.61 (0.49) | 1.00 (0.96) | 1.00 (0.98) |
| last2 | 0.63 (0.52) | 0.63 (0.49) | 0.96 (0.74) | 1.00 (0.70) |
| head | 0.59 (0.52) | 0.61 (0.49) | 0.85 (0.59) | 0.95 (0.57) |

- **Trial range:** 0.54-0.67. The AIDA within-country values are 0.64-0.69.
- **Trend in unseen-cell (donor-level) AUC:** about 0.78 at 20 donors, 0.68 at 50, 0.62 at 100 (mean of configs and datasets). It falls steadily but is still 2.5-3.5 null SDs above 0.5 at 100 donors.
- **Head-only training:** the shadow attack gets 0.85-0.95 on seen cells, against 0.57-0.59 for the calibrated attack.

#### Shadow attack at 200 donors, OneK1K only (2026-12-05)

Pooled AUC, mean of 3 trials; LiRA target (calibrated in brackets). Matched null 0.50, SD of one null AUC 0.03-0.04. AIDA has no donors outside its 200-donor split, so it can't be run there. Source: `results/shadow_scale.csv`, nd=200.

| | Unseen OneK1K | Seen OneK1K |
|---|---|---|
| full | 0.57 (0.54) | 1.00 (0.91) |
| last2 | 0.57 (0.53) | 0.99 (0.65) |
| head | 0.57 (0.53) | 0.84 (0.57) |

- **Trend in unseen-cell (donor-level) AUC, OneK1K:** 0.76 at 20 donors, 0.67 at 50, 0.62 at 100, 0.57 at 200. It is still about 2 null SDs above 0.5 at 200 donors, a small but measurable effect.
- **Seen cells stay fully exposed:** full and last2 reach 0.99-1.00 at 200 donors. Leakage about the exact training cells doesn't fade with cohort size; only the donor-level spillover does.

#### Fine-tuning vs in-context learning, fair version (2026-12-06)

`scripts/exp_olmo_icl.py`. OLMo-2 1B, 50 donors, 3 trials, the first 500 test cells of `exp_olmo.py`'s test draw (held-out donors). Macro F1 (accuracy), mean of 3 trials. Source: `results/olmo_icl.csv`. Fine-tuned rows come from `results/olmo_utility.csv` (1,000 test cells, same draw), so they aren't scored on exactly the same 500 cells.

| Method | AIDA | OneK1K |
|---|---|---|
| Most common class | 0.01 (0.16) | 0.04 (0.36) |
| Zero-shot, best scoring | 0.00 (0.02) | 0.01 (0.04) |
| Few-shot, 14 random examples, best scoring | 0.01 (0.08) | 0.01 (0.06) |
| Few-shot, 8 retrieved examples, per-token mean | 0.25 (0.45) | 0.36 (0.50) |
| Few-shot, 8 retrieved, contextual calibration | 0.09 (0.17) | 0.12 (0.11) |
| kNN vote over the same 8 retrieved cells (no LLM) | 0.34 (0.53) | 0.39 (0.56) |
| Fine-tuned (SFT, LoRA r=16) | 0.46 (0.68) | 0.57 (0.73) |

- **Retrieval is what makes prompting work.** With random examples, the model barely beats chance. With the 8 most similar training cells as examples (Jaccard similarity of gene sets), accuracy jumps to 0.45-0.50.
- **The LLM adds nothing over the examples it is shown.** A plain majority vote over the same 8 retrieved cells beats the LLM reading them (F1 +0.03 to +0.09). At 1B scale, prompting is a worse nearest-neighbor classifier.
- **Fine-tuning buys about +0.2 F1 and +0.2 accuracy over the best prompting,** and +0.1 to +0.2 over kNN. Training can use thousands of labeled cells; the prompt fits at most 8-14.
- **Contextual calibration hurt here.** Subtracting the "Cell sentence: N/A" prior cut F1 from 0.25 to 0.09. The content-free prior isn't a good estimate of label bias when the examples already carry most of the signal.
- **Summed vs mean log-probability:** nearly identical for retrieved few-shot; the first run's poor prompting came from random examples, not mainly from the scoring.
- **Privacy cost (from the 20-donor runs):** the fine-tuned model's weights leak membership (seen 0.99-1.00, unseen 0.60-0.82). Prompting stores no data in weights, but retrieved examples put member cells into the prompt, which leaks them through the outputs instead. That attack wasn't run.
