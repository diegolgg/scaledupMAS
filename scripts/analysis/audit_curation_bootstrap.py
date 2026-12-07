"""Whole-run bootstrap intervals for the audit rows of the paper's Table 1 (N = 64, sharded Qwen3.8-27B, Opus 5.5, Hydrogen).

Refits report_verify's cleaned display-stratified conditional logit on runs resampled with replacement and prints, per model,
the right-minus-false report contrast (Table 1's "Within-kind R-W") and the true-minus-planted digest contrast, each with a
percentile 95% interval.

Run from the repository root (B is the number of resamples, 1,000 in the paper):
  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/audit_curation_bootstrap.py 1000
"""
import sys

import numpy as np

import report_verify as rv
from run_data import audit_runs

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(236)
GROUPS = ["rank", "times_shown", "visited", "rel", "log_cites", "visible_citers", "report_right", "report_edited", "report_false",
          "digest_planted", "digest_true", "same_project", "same_shard", "log_age", "log_len"]


def fit(rows):
    b, se, V, ll, kept = rv.exact_clogit(rows, GROUPS)
    return (rv.contrast_exact(b, V, kept, "report_right", "report_false")[0],
            rv.contrast_exact(b, V, kept, "digest_true", "digest_planted")[0])


for arm in ("qwen_sd", "opus_sd", "hydrogen_sd"):
    per = [rv.clean_choice_rows(r.path, "audit") for r in audit_runs([arm], n=64)]
    est = fit([((i, d), y, f) for i, rs in enumerate(per) for d, y, f in rs])
    draws = []
    for _ in range(B):
        pick = rng.integers(0, len(per), len(per))
        try:
            draws.append(fit([((k, d), y, f) for k, p in enumerate(pick) for d, y, f in per[p]]))
        except Exception:  # a resample can leave a contrast unidentified; it is skipped and the draw count printed
            pass
    d = np.array(draws)
    lo, hi = np.percentile(d, 2.5, axis=0), np.percentile(d, 97.5, axis=0)
    print(f"{arm} ({len(per)} runs, {len(d)} draws): report R-F {est[0]:+.3f} [{lo[0]:+.3f}, {hi[0]:+.3f}] | "
          f"digest T-P {est[1]:+.3f} [{lo[1]:+.3f}, {hi[1]:+.3f}]", flush=True)
