"""Are a few agents exceptional curators? Higher Criticism over agents' curation scores (Lectures 2 to 4; T31).

T27 found no consistent spread in how often agents of one model cite right over wrong. Its spread test (mean z^2) has
power against many agents differing a little (a dense signal). Lectures 2 to 4 are about the opposite case, a rare and
weak signal: a few agents that curate unusually well (or badly) among many that do not. Higher Criticism is built for
it. With each agent's score z_a from T27 (the efficient score for an agent-specific right-over-wrong term, net of the
T13 choice model), we take p-values

  upper    p_a = 1 - Phi(z_a)          (a few unusually good curators),
  two-sided p_a = 2 (1 - Phi(|z_a|))   (a few unusual curators either way),

and compute HC+ (Lec 2, slide 20; alpha0 = 1/2; src/analysis/hc.py). Two calibrations:
  - the textbook null, p independent Uniform(0, 1) (hc_null_sample), and
  - the permutation null of T27 (the informative displays reassigned to agents at random within a run, 500 draws).
Most agents have one or two informative displays, so z_a is discrete and its normal p-value is not uniform even with
no signal; the permutation null keeps that discreteness and is the one to trust (the same point as hc.py's note on
exact binomial counts).

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/curation_hc.py
"""
from __future__ import annotations

import csv
import re
import warnings

import numpy as np
from scipy.stats import norm

from analysis.hc import hc_null_sample, higher_criticism
from run_data import HUB, OUT, audit_runs, savefig
from citation_choice import GROUPS_AUDIT, GROUPS_SILO
from curation_trait import AUDIT, SILO, agent_z, collect, display_scores, fit_probs, permute

warnings.filterwarnings("ignore")
NPERM = 500


def hc_of(z, side):
    zs = np.array(list(z.values()))
    p = norm.sf(zs) if side == "upper" else 2 * norm.sf(np.abs(zs))
    p = np.clip(p, 1e-300, 1)
    r = higher_criticism(p)
    return r.hc, r.k, len(zs)


def main():
    import matplotlib.pyplot as plt
    groups = []
    for arm, N in AUDIT:
        rows = collect([r.path for r in audit_runs([arm], n=N)], "audit")
        groups.append((f"audit {arm.replace('_sd', '')} N={N}", rows, GROUPS_AUDIT))
    for exp, mdl in SILO.items():
        paths = []
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if mt and int(mt.group(2)) in (50, 100) and (d / "eval.json").exists():
                paths.append(d)
        groups.append((f"Silo-Bench {mdl}", collect(paths, "silo"), GROUPS_SILO))
    out, plot = [], []
    print("Higher Criticism over agents' right-over-wrong scores: are a few agents exceptional curators?")
    for name, rows, gr in groups:
        g, y, p = fit_probs(rows, gr)
        ds = display_scores(rows, g, y, p)
        z, _, _ = agent_z(ds)
        line = f"\n  {name}: {len(z)} agents"
        res = dict(group=name, agents=len(z))
        for side in ("upper", "two-sided"):
            hc, k, n = hc_of(z, side)
            uni = hc_null_sample(n, 2000, seed=31)
            perm = np.array([hc_of(agent_z(ds, permute(ds))[0], side)[0] for _ in range(NPERM)])
            p_uni = (1 + np.sum(uni >= hc)) / (1 + len(uni))
            p_perm = (1 + np.sum(perm >= hc)) / (1 + len(perm))
            line += (f"\n    {side}: HC+ {hc:.2f} at k = {k} agents; uniform-null 95th pct {np.percentile(uni, 95):.2f}, "
                     f"p = {p_uni:.3f}; permutation-null 95th pct {np.percentile(perm, 95):.2f}, p = {p_perm:.3f}")
            res.update({f"{side}_hc": hc, f"{side}_k": k, f"{side}_p_uniform": p_uni, f"{side}_p_perm": p_perm,
                        f"{side}_perm95": np.percentile(perm, 95), f"{side}_uni95": np.percentile(uni, 95)})
            if side == "upper":
                plot.append((name, hc, perm, np.percentile(uni, 95)))
        print(line)
        out.append(res)
    with open(OUT / "curation_hc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (name, hc, perm, u95) in enumerate(plot):
        ax.violinplot([perm[np.isfinite(perm)]], [i], showextrema=False, widths=0.7)
        ax.plot(i, hc, "o", color="k")
        ax.plot([i - 0.35, i + 0.35], [u95, u95], color="#c62828", lw=1)
    ax.set_xticks(range(len(plot)), [p[0].replace(" N=", "\nN=").replace("Silo-Bench ", "Silo\n") for p in plot],
                  fontsize=7)
    ax.set_ylabel("HC+ (upper tail: unusually good curators)")
    ax.set_title("Observed HC+ (dots) against the permutation null (violins) and the uniform null's 95th pct (red)",
                 fontsize=9)
    fig.tight_layout()
    savefig(fig, "a31_curation_hc")


if __name__ == "__main__":
    main()
