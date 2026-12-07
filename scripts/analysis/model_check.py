"""Checks on T11's model comparison (T25).

T11 chose a model for each agent network by held-out log-loss. Four checks:

1. AUC beside log-loss. Log-loss rewards calibrated probabilities; AUC (Lec 11's link-prediction measure) only asks
   whether linked held-out pairs are ranked above unlinked ones. If both pick the same models, the ranking does not
   depend on the measure.
2. Model-free benchmarks (Lec 11): common neighbours, Adamic-Adar (shared neighbours weighted by 1 / log degree) and
   Katz (all paths, weighted beta^length, beta = 0.5 / largest eigenvalue), computed on the training graph and scored by
   AUC on the same held-out pairs. If one beats the models, they miss local (friend-of-friend) structure.
3. SgnQ (Jin, Ke and Luo; Lec 10 supplement): the test of one degree-heterogeneous community against several, on the
   directed citation counts W, with the null distribution simulated from W_ab ~ Poisson(u_a v_b)
   (analysis.sgnq.sgnq_directed_test, 300 draws). It asks directly whether the frontier "core" is a community.
4. Intervals over runs (bootstrap, 1,000 draws) for each model's skill and for the gaps that T11's conclusions rest on.

Same networks, folds (five, over pairs of agents) and models as T11 (scripts/analysis/model_fit.py).

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/model_check.py
"""
from __future__ import annotations

import csv
import warnings
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from analysis.sgnq import sgnq_directed_test
from run_data import MODEL_COLOR, MODEL_NAME, OUT, savefig
from model_fit import MODELS, core_labels, design, logit_fit, loglik, networks, rdpg_probs

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(2)
SIMS = ["common neighbours", "Adamic-Adar", "Katz"]


def similarity(A_tr):
    n = len(A_tr)
    deg = A_tr.sum(1)
    cn = A_tr @ A_tr
    inv = np.where(deg > 1, 1 / np.log(np.maximum(deg, 2)), 0.0)
    aa = (A_tr * inv[None, :]) @ A_tr
    lam = np.max(np.abs(np.linalg.eigvalsh(A_tr))) if A_tr.any() else 1.0
    beta = 0.5 / max(lam, 1e-9)
    katz = np.linalg.inv(np.eye(n) - beta * A_tr) - np.eye(n)
    return {"common neighbours": cn, "Adamic-Adar": aa, "Katz": katz}


def check_network(W, g, folds=5):
    n = len(W)
    A = ((W + W.T) > 0).astype(int)
    np.fill_diagonal(A, 0)
    I, J = np.triu_indices(n, 1)
    y = A[I, J]
    if y.sum() < 10 or y.sum() > len(y) - 10:
        return None
    fold = RNG.permutation(len(y)) % folds
    ll = defaultdict(float)
    pred = {k: np.zeros(len(y)) for k in MODELS + SIMS}
    names = [m for m in MODELS if g is not None or m not in ("SBM-design", "DCBM-design")]
    for f in range(folds):
        tr, te = fold != f, fold == f
        A_tr = np.zeros((n, n))
        A_tr[I[tr], J[tr]] = y[tr]
        A_tr += A_tr.T
        core = core_labels(A_tr, tr)
        for name in names:
            if name == "RDPG-2":
                p = rdpg_probs(A_tr / tr.mean())[I[te], J[te]]
            else:
                X = design(name, n, I, J, g if g is not None else np.zeros(n, int), core)
                m = logit_fit(X[tr], y[tr])
                p = np.full(te.sum(), y[tr].mean()) if m is None else m.predict_proba(X[te])[:, 1]
            ll[name] += loglik(p, y[te])
            pred[name][te] = p
        for k, S in similarity(A_tr).items():
            pred[k][te] = S[I[te], J[te]] + 1e-9 * RNG.random(te.sum())
    out = {}
    for name in names:
        out[f"skill_{name}"] = 1 - ll[name] / ll["ER"]
    for k in names + SIMS:
        if k != "ER":
            out[f"auc_{k}"] = roc_auc_score(y, pred[k])
    return out


def main():
    import matplotlib.pyplot as plt
    rows = []
    for net in networks():
        if net["task"] == "silo" and net["n"] < 50:
            continue
        r = check_network(net["W"], net["g"])
        if r is None:
            continue
        try:
            s = sgnq_directed_test(net["W"], n_sim=300, seed=0)
            r.update(sgnq_psi=s.psi, sgnq_p=s.p_value)
        except ValueError:  # too sparse for the SgnQ normalisation
            r.update(sgnq_psi=np.nan, sgnq_p=np.nan)
        rows.append({k: v for k, v in net.items() if k not in ("W", "g")} | r)
    with open(OUT / "model_check_runs.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    groups = []
    for grp, N in (("qwen_sd", 32), ("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("qwen_sd_alpha0", 128),
                   ("qwen_d", 64), ("opus_sd", 64), ("hydrogen_sd", 64), ("sonnet_sd", 64)):
        groups.append((f"{grp} N={N}", grp.split("_")[0], [r for r in rows if r["group"] == grp and r["n"] == N]))
    for case in ("I-01", "I-03", "II-11", "III-21", "III-23"):
        for mdl in ("qwen", "opus", "gptoss", "hydrogen"):
            groups.append((f"Silo {case} {MODEL_NAME[mdl]}", mdl,
                           [r for r in rows if r["task"] == "silo" and r["case"] == case and r["model"] == mdl]))
    table, plot = [], []
    print("Per network type: skill (log-loss) and AUC per model with 95% intervals over runs; Lec 11 similarity "
          "benchmarks (AUC); SgnQ (share of runs rejecting one community at 5%)")
    for label, mdl, sel in groups:
        if len(sel) < 2:
            continue
        models = [m for m in MODELS if m != "ER" and np.isfinite(sel[0].get(f"skill_{m}", np.nan))]

        def boot(key):
            v = np.array([r[key] for r in sel], float)
            bs = [v[RNG.integers(0, len(v), len(v))].mean() for _ in range(1000)]
            return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

        def boot_diff(k1, k2):
            v = np.array([r[k1] - r[k2] for r in sel], float)
            bs = [v[RNG.integers(0, len(v), len(v))].mean() for _ in range(1000)]
            return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)

        sk = {m: boot(f"skill_{m}") for m in models}
        au = {m: boot(f"auc_{m}") for m in models + SIMS}
        best_ll = max(models, key=lambda m: sk[m][0])
        best_auc = max(models, key=lambda m: au[m][0])
        best_any = max(models + SIMS, key=lambda m: au[m][0])
        gaps = {}
        for a_, b_ in (("DCBM-design", "degree"), ("DCBM-core", "degree"), ("latent-1D", "degree"), ("degree", "ER")):
            if a_ in models and (b_ in models or b_ == "ER"):
                gaps[f"{a_} - {b_}"] = boot_diff(f"skill_{a_}", f"skill_{b_}") if b_ != "ER" else sk[a_]
        pv = np.array([r["sgnq_p"] for r in sel], float)
        rej = float(np.mean(pv[np.isfinite(pv)] < 0.05)) if np.isfinite(pv).any() else np.nan
        psi = float(np.nanmedian([r["sgnq_psi"] for r in sel])) if np.isfinite(pv).any() else np.nan
        n_untestable = int((~np.isfinite(pv)).sum())
        print(f"\n  {label} ({len(sel)} runs): best by log-loss {best_ll}, by AUC {best_auc}; best AUC overall {best_any} "
              f"({au[best_any][0]:.3f}) | SgnQ rejects one community in {rej:.0%} of testable runs (median psi {psi:+.1f}; "
              f"{n_untestable} too sparse)")
        print("    skill: " + ", ".join(f"{m} {sk[m][0]:+.3f} [{sk[m][1]:+.3f}, {sk[m][2]:+.3f}]" for m in models))
        print("    AUC:   " + ", ".join(f"{m} {au[m][0]:.3f}" for m in models + SIMS))
        print("    gaps in skill: " + ", ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in gaps.items()))
        row = dict(group=label, runs=len(sel), best_logloss=best_ll, best_auc=best_auc, best_auc_any=best_any,
                   sgnq_reject=rej, sgnq_psi=psi)
        for m in models:
            row[f"skill {m}"], row[f"skill {m} lo"], row[f"skill {m} hi"] = sk[m]
        for m in models + SIMS:
            row[f"auc {m}"] = au[m][0]
        for k, v in gaps.items():
            row[f"gap {k}"], row[f"gap {k} lo"], row[f"gap {k} hi"] = v
        table.append(row)
        plot.append((label, mdl, au, rej))
    keys = list(dict.fromkeys(k for r in table for k in r))
    with open(OUT / "model_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    show = ["degree", "DCBM-design", "DCBM-core", "latent-1D", "RDPG-2", "common neighbours", "Adamic-Adar", "Katz"]
    cols = ["#90a4ae", "#2e7d32", "#0d47a1", "#6a1b9a", "#795548", "#ffb74d", "#ff8f00", "#e65100"]
    for k, (m, c) in enumerate(zip(show, cols)):
        xs = [i for i, p in enumerate(plot) if m in p[2]]
        ax.scatter([x + (k - 3.5) * 0.08 for x in xs], [plot[i][2][m][0] for i in xs], color=c, s=18,
                   marker="o" if k < 5 else "^", label=m)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(len(plot)), [p[0] for p in plot], rotation=90, fontsize=6.5)
    ax.set_ylabel("held-out AUC")
    ax.set_title("Models (circles) and Lec 11 similarity scores (triangles) on held-out pairs", fontsize=10)
    ax.legend(fontsize=6.5, ncol=2)
    ax = axes[1]
    ax.barh(range(len(plot)), [p[3] for p in plot], color=[MODEL_COLOR[p[1]] for p in plot])
    ax.set_yticks(range(len(plot)), [p[0] for p in plot], fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(0.05, color="k", lw=0.6, ls=":")
    ax.set_xlabel("share of runs where SgnQ rejects one community (5%)")
    ax.set_title("SgnQ, directed counts, simulated null", fontsize=10)
    fig.tight_layout()
    savefig(fig, "a25_model_check")


if __name__ == "__main__":
    main()
