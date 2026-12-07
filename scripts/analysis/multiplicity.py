"""Which of our tests survive multiplicity control? Benjamini-Hochberg across the result tables (Lecture 2; T33).

T12 to T32 report many estimates with standard errors or p-values. Lecture 2 frames this as multiple testing: with
many nulls tested at 0.05, some small p-values are expected by chance. Here every test that the result tables let us
recompute is put in a family, and the Benjamini-Hochberg procedure (FDR q = 0.05) is applied within each family and
across all of them together. Because the tests within a family are dependent (shared runs, overlapping models), the
Benjamini-Yekutieli version, valid under any dependence, is reported too.

Families and their p-values (two-sided normal p from estimate / s.e. unless the table holds a p-value):
  T12/T16 exposure     effect of being shown at the cut and of one place higher, every arm and bandwidth;
  T13 choice           every coefficient of the conditional logit, every group; plus the right - wrong contrasts
                       (s.e. from the two s.e.s, ignoring their covariance: approximate);
  T14 checkability     difference in the right - wrong gap between claims the citer can and cannot check;
  T27 trait            split-half, spread and same-shard permutation p-values;
  T28 citing           conditional-logit coefficients of the agents' measures;
  T29 early            rank correlations of single early features with the within-setting outcome (recomputed);
  T31 HC curators      permutation p-values;
  T32 HC text          permutation p-values (bounded below by 1/201).

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/multiplicity.py
"""
from __future__ import annotations

import csv
import pickle
from collections import defaultdict

import numpy as np
from scipy.stats import norm, spearmanr

from run_data import OUT, savefig
from early_warning import FREE_AUDIT, FREE_SILO, ORACLE_AUDIT, ORACLE_SILO

Q = 0.05


def read(name):
    with open(OUT / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


def pz(est, se):
    return 2 * norm.sf(abs(est / se)) if se and np.isfinite(se) and se > 0 and np.isfinite(est) else np.nan


def bh(p, q=Q, by=False):
    p = np.asarray(p, float)
    m = len(p)
    c = np.sum(1.0 / np.arange(1, m + 1)) if by else 1.0
    o = np.argsort(p)
    thr = q * np.arange(1, m + 1) / (m * c)
    ok = p[o] <= thr
    k = np.max(np.flatnonzero(ok)) + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[o[:k]] = True
    return rej


def tests():
    T = []
    for r in read("position_causal"):
        for part in ("cut", "page"):
            p = pz(fl(r[f"{part}_effect"]), fl(r[f"{part}_se"]))
            T.append(("T12/T16 exposure", f"{r['arm']} N={r['n']} h={r['band']} {part}", fl(r[f"{part}_effect"]), p,
                      part == "cut" and r["band"] == "0.01"))
    for r in read("silo_position_attachment"):
        for part in ("cut", "page"):
            T.append(("T12/T16 exposure", f"Silo {r['group']} {part}", fl(r[part]), pz(fl(r[part]), fl(r[f'{part}_se'])),
                      part == "cut"))
    cc = read("citation_choice")
    by = defaultdict(dict)
    for r in cc:
        if r["feature"].startswith("importance_") or not r["se"]:
            continue
        T.append(("T13 choice", f"{r['task']} {r['group']} {r['feature']}", fl(r["coef"]), pz(fl(r["coef"]), fl(r["se"])),
                  False))
        by[(r["task"], r["group"])][r["feature"]] = (fl(r["coef"]), fl(r["se"]))
    for (task, g), fz in by.items():
        pairs = [("report_right", "report_false"), ("digest_true", "digest_planted")] if task == "audit" else \
            [("combined_right", "combined_wrong")]
        for a, b in pairs:
            if a in fz and b in fz:
                d = fz[a][0] - fz[b][0]
                T.append(("T13 quality contrasts", f"{task} {g} {a} - {b}", d, pz(d, np.hypot(fz[a][1], fz[b][1])), True))
    for r in read("checkability"):
        T.append(("T14 checkability", f"{r['task']} {r['group']} {r['subset']}", fl(r["diff"]),
                  pz(fl(r["diff"]), fl(r["se_diff"])), r["task"] == "silo"))
    for r in read("curation_trait"):
        for k in ("p_split_half", "p_spread", "p_role"):
            if r.get(k):
                T.append(("T27 trait", f"{r['group']} {k[2:]}", np.nan, fl(r[k]), "N=128" in r["group"]))
    for r in read("citing_helps"):
        for k, v in r.items():
            if k.startswith("clogit_") and not k.endswith("_se") and not k.startswith("clogit_copy_") and v:
                T.append(("T28 citing", f"{r['group']} {k[7:]}", fl(v), pz(fl(v), fl(r.get(k + "_se"))),
                          k == "clogit_shown"))
    data = pickle.load(open(OUT / "early_warning_features.pkl", "rb"))
    for task, feats in (("silo", FREE_SILO + ORACLE_SILO), ("audit", FREE_AUDIT + ORACLE_AUDIT)):
        rows = data[task]
        cells = defaultdict(list)
        for r in rows:
            cells[r["cell"]].append(r)
        cells = [v for v in cells.values() if len(v) >= 2]
        for f in feats:
            xs, ys = [], []
            for v in cells:
                ym = np.mean([r["y"] for r in v])
                xm = np.mean([r["fs"][0.2][f] for r in v])
                ys += [r["y"] - ym for r in v]
                xs += [r["fs"][0.2][f] - xm for r in v]
            rho, p = spearmanr(xs, ys)
            T.append(("T29 early", f"{task} {f}", rho, p, f in ("wrong_share", "refs_per_msg")))
    for r in read("curation_hc"):
        for side in ("upper", "two-sided"):
            T.append(("T31 HC curators", f"{r['group']} {side}", fl(r[f"{side}_hc"]), fl(r[f"{side}_p_perm"]),
                      "N=128" in r["group"]))
    for r in read("text_hc"):
        T.append(("T32 HC text", r["comparison"], fl(r["hc"]), fl(r["p_hc"]), "Silo" in r["comparison"]))
    return [t for t in T if np.isfinite(t[3])]


def main():
    import matplotlib.pyplot as plt
    T = tests()
    p_all = np.array([t[3] for t in T])
    g_bh, g_by = bh(p_all), bh(p_all, by=True)
    fams = list(dict.fromkeys(t[0] for t in T))
    out, summary = [], []
    print(f"Benjamini-Hochberg (q = {Q}) over {len(T)} tests in {len(fams)} families; also Benjamini-Yekutieli (any "
          f"dependence)")
    for fam in fams:
        idx = [i for i, t in enumerate(T) if t[0] == fam]
        p = p_all[idx]
        f_bh, f_by = bh(p), bh(p, by=True)
        nom = int((p < 0.05).sum())
        summary.append((fam, len(idx), nom, int(f_bh.sum()), int(f_by.sum()), int(g_bh[idx].sum())))
        print(f"\n  {fam}: {len(idx)} tests; p < 0.05: {nom}; BH within family: {int(f_bh.sum())}; BY within family: "
              f"{int(f_by.sum())}; BH across all families: {int(g_bh[idx].sum())}")
        for j, i in enumerate(idx):
            t = T[i]
            out.append(dict(family=fam, test=t[1], estimate=t[2], p=t[3], nominal=t[3] < 0.05, bh_family=bool(f_bh[j]),
                            by_family=bool(f_by[j]), bh_all=bool(g_bh[i]), by_all=bool(g_by[i]), headline=t[4]))
            if t[4] or (t[3] < 0.05 and not f_bh[j]):
                tag = ("survives BH" + (" and BY" if f_by[j] else ", not BY")) if f_bh[j] else \
                    ("nominal only, lost to BH" if t[3] < 0.05 else "not significant")
                est = f"{t[2]:+.3f}" if np.isfinite(t[2]) else ""
                print(f"    {'*' if t[4] else ' '} {t[1]}: {est} p = {t[3]:.2g} -> {tag}")
    print(f"\n  All families: {len(T)} tests; p < 0.05: {int((p_all < 0.05).sum())}; BH: {int(g_bh.sum())}; "
          f"BY: {int(g_by.sum())}.  (* = a test behind a headline statement)")
    with open(OUT / "multiplicity.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(summary))
    ax.bar(x - 0.3, [s[1] for s in summary], 0.2, color="#e0e0e0", label="tests")
    ax.bar(x - 0.1, [s[2] for s in summary], 0.2, color="#90a4ae", label="p < 0.05")
    ax.bar(x + 0.1, [s[3] for s in summary], 0.2, color="#1b6ca8", label="BH within family")
    ax.bar(x + 0.3, [s[4] for s in summary], 0.2, color="#0d3b66", label="BY within family")
    ax.set_xticks(x, [s[0] for s in summary], fontsize=7, rotation=20)
    ax.set_ylabel("number of tests")
    ax.set_title("Multiplicity control across the result tables (Benjamini-Hochberg and -Yekutieli, q = 0.05)",
                 fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a33_multiplicity")


if __name__ == "__main__":
    main()
