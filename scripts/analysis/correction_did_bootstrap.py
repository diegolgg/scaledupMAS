"""Run-level bootstrap intervals for the correction difference-in-differences (Sec. 3.3, Fig. 2b, Appendix Table 4).

Reads the matched pairs that lock_in.py writes (each wrong digest cited by a report, against an uncited wrong digest or one
cited by other messages), resamples runs with replacement, and prints the mean change in showings per step with a percentile
95% interval for each arm, N and control.

Run from the repository root, after lock_in.py (see report/PROVENANCE.md, Section 1):
  PYTHONPATH=src .venv/bin/python scripts/analysis/correction_did_bootstrap.py out/report/lock_in/correction_pairs.csv
"""
import collections
import csv
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "out/report/lock_in/correction_pairs.csv"
groups = collections.defaultdict(lambda: collections.defaultdict(list))
for r in csv.DictReader(open(path)):
    groups[(r["arm"], r["n"], r["control"])][r["run"]].append(float(r["did_expo"]))

rng = np.random.default_rng(0)
print("arm,n,control,pairs,runs,mean,lo,hi")
for key in sorted(groups):
    runs = [np.array(v) for v in groups[key].values()]
    allv = np.concatenate(runs)
    if len(runs) < 2:
        print(*key, len(allv), len(runs), round(allv.mean(), 2), "", "", sep=",")
        continue
    boot = [np.concatenate([runs[i] for i in rng.integers(0, len(runs), len(runs))]).mean() for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(*key, len(allv), len(runs), round(allv.mean(), 2), round(lo, 2), round(hi, 2), sep=",")
