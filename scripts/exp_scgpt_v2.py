"""scGPT with deterministic tie binning (ties in the upper bin, the dev-temp branch default).

It is unknown which tie rule the checkpoint was trained with, and comparing base-model Pearson across
rules compares different targets. Both positive controls FAILED under this rule (AIDA 0.74, OneK1K 0.53),
so no 50-donor runs exist. Rows: results/metrics_scgpt_v2.csv.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_scgpt as r6  # noqa: E402

r6.TIES = "left"
r6.OUT_TAG = "scgpt_v2"
CSV = os.path.join(os.path.dirname(HERE), "results", "metrics_scgpt_v2.csv")

if __name__ == "__main__":
    active = [d for d in (r6.ScData(n) for n in r6.DATASETS) if r6.positive_control(d, CSV)]
    for trial in (1, 2, 3):
        active = [d for d in active if r6.run_cohort(d, trial, r6.CORE_CONFIGS, CSV)]
        print(f"SCGPT V2 TRIAL {trial} COMPLETE", flush=True)
    print("SCGPT V2 COMPLETE", flush=True)
