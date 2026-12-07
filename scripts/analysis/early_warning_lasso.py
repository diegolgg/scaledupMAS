"""Early warning with the lasso (Lecture 17): which early features, if any, are selected? (T30).

T29 asked whether the first part of a run's network predicts how the run ends beyond its setting, with ridge
regression. Here the same question is put as a sparse regression, as in Lecture 17:

  y_r - b_r = sum_j beta_j x_rj + e_r,   beta_hat = argmin (1/2n) ||y - b - X beta||^2 + lambda ||beta||_1,

where y_r is the run's outcome, b_r the setting baseline of T29 (mean outcome of the other runs of the same setting),
and x_rj the standardised early features (first 20% of steps; label-free and oracle). The penalty lambda is chosen by
10-fold cross-validation, and scored by an outer 10-fold cross-validation repeated 20 times, as in T29.

Lecture 17's points about the lasso are checked directly:
  - the solution path: the order in which features enter as lambda falls;
  - model selection: how often each feature is selected across the outer folds (lasso selection is consistent only
    under the irrepresentable condition, which fails when features are strongly correlated);
  - the largest correlation of each feature with the others, which says where the condition is likely to fail.

Features are read from T29's cache (out/analysis/early_warning_features.pkl; run scripts/analysis/early_warning.py first).

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/early_warning_lasso.py
"""
from __future__ import annotations

import csv
import pickle
import warnings
from collections import Counter

import numpy as np
from sklearn.linear_model import LassoCV, lasso_path
from sklearn.model_selection import KFold

from run_data import OUT, savefig
from early_warning import FREE_AUDIT, FREE_SILO, ORACLE_AUDIT, ORACLE_SILO, baseline

warnings.filterwarnings("ignore")
FRAC = 0.2


def loo_baseline(rows):
    return np.array([baseline(rows[:k] + rows[k + 1:], [rows[k]])[0] for k in range(len(rows))])


def run(rows, feats, reps=20):
    y = np.array([r["y"] for r in rows])
    X = np.nan_to_num(np.array([[r["fs"][FRAC][f] for f in feats] for r in rows], float))
    sel = Counter()
    sse_b = sse_f = 0.0
    nfit = 0
    for rep in range(reps):
        for tr, te in KFold(10, shuffle=True, random_state=rep).split(X):
            trr = [rows[i] for i in tr]
            btr = loo_baseline(trr)
            bte = baseline(trr, [rows[i] for i in te])
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            m = LassoCV(cv=10, alphas=60, random_state=rep).fit((X[tr] - mu) / sd, y[tr] - btr)
            pred = bte + m.predict((X[te] - mu) / sd)
            sse_b += ((y[te] - bte) ** 2).sum()
            sse_f += ((y[te] - pred) ** 2).sum()
            for f, b in zip(feats, m.coef_):
                sel[f] += abs(b) > 1e-10
            nfit += 1
    # full-data fit, path and correlations
    b_all = loo_baseline(rows)
    Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
    full = LassoCV(cv=10, alphas=60, random_state=0).fit(Z, y - b_all)
    alphas, coefs, _ = lasso_path(Z, y - b_all, n_alphas=100)
    enter = {}
    for j, f in enumerate(feats):
        nz = np.flatnonzero(np.abs(coefs[j]) > 1e-10)
        enter[f] = alphas[nz[0]] if len(nz) else 0.0
    C = np.corrcoef(Z.T)
    np.fill_diagonal(C, 0)
    maxcorr = {f: (feats[int(np.argmax(np.abs(C[j])))], C[j, int(np.argmax(np.abs(C[j])))]) for j, f in enumerate(feats)}
    return dict(within=1 - sse_f / sse_b, sel={f: sel[f] / nfit for f in feats}, coef=dict(zip(feats, full.coef_)),
                lam=full.alpha_, enter=enter, maxcorr=maxcorr, alphas=alphas, coefs=coefs)


def main():
    import matplotlib.pyplot as plt
    data = pickle.load(open(OUT / "early_warning_features.pkl", "rb"))
    out = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    print("Early warning with the lasso (Lecture 17), first 20% of steps, outcome minus the setting baseline")
    for ax, (task, free, oracle) in zip(axes, (("silo", FREE_SILO, ORACLE_SILO), ("audit", FREE_AUDIT, ORACLE_AUDIT))):
        rows = data[task]
        for label, feats in (("label-free", free), ("label-free + oracle", free + oracle)):
            r = run(rows, feats)
            print(f"\n  {'Silo-Bench' if task == 'silo' else 'Audit'} ({len(rows)} runs), {label}: cross-validated "
                  f"within-setting R^2 {r['within']:+.3f}; lambda (full data) {r['lam']:.4f}")
            order = sorted(feats, key=lambda f: -r["enter"][f])
            print("    feature: selected in % of outer fits | coefficient at the CV lambda (full data) | lambda at entry "
                  "on the path | most correlated other feature")
            for f in order:
                mc = r["maxcorr"][f]
                tag = " (oracle)" if f in oracle else ""
                print(f"    {f}{tag}: {r['sel'][f]:.0%} | {r['coef'][f]:+.4f} | {r['enter'][f]:.4f} | {mc[0]} "
                      f"{mc[1]:+.2f}")
                out.append(dict(task=task, features=label, feature=f, selected=r["sel"][f], coef=r["coef"][f],
                                entry_lambda=r["enter"][f], max_corr_with=mc[0], max_corr=mc[1],
                                within_r2=r["within"]))
            if label == "label-free + oracle":
                for j, f in enumerate(feats):
                    ax.plot(np.log10(r["alphas"]), r["coefs"][j], lw=1.6 if f in oracle else 0.9,
                            ls="--" if f in oracle else "-", label=f)
                ax.axvline(np.log10(r["lam"]), color="grey", lw=0.6, ls=":")
                ax.invert_xaxis()
                ax.set_xlabel("log10 lambda (right: smaller penalty)")
                ax.set_ylabel("coefficient (outcome per s.d.)")
                ax.set_title(f"Lasso path, {'Silo-Bench' if task == 'silo' else 'audit'} (dotted: CV choice)", fontsize=9)
                ax.legend(fontsize=6, ncol=2)
    with open(OUT / "early_warning_lasso.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    fig.tight_layout()
    savefig(fig, "a30_early_warning_lasso")


if __name__ == "__main__":
    main()
