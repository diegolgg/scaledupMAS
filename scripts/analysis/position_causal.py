"""Is position on the results page causal? (T12).

T2 found that Qwen cites a message shown at rank 1 three to five times as often as at rank 8, even comparing the same
message across showings. That rules out the message's own appeal but not that a message ranked higher matched that
agent's query better. Every search in the record logs the 8 messages shown, the 8 runners-up just below the cut (not
shown), and each one's weight w and normalized relevance rel; the ranking score is w + rel (rel alone with the boost
off), and these scores reproduce every logged order exactly. Two designs use them.

1. Near-ties within one search (a regression-discontinuity design). Take two messages adjacent in one search's ranking
   whose scores differ by less than a bandwidth h. Which of them is above is then decided by a tiny score difference,
   so they are comparable in everything the score measures (relevance to this query, current weight), they were shown
   to the same agent at the same moment, and the comparison removes the agent, the query and the time. The outcome is
   whether the searching agent cites the message at any later step (pairs the agent had already cited are dropped).
     - At the cut (rank 8, shown, against rank 9, not shown): the effect of being shown at all.
     - Within the page (rank k against k + 1, k = 1..7): the effect of one place higher.
   Shrinking h shows whether the effect is stable as the two messages become more alike (the RD logic). The estimate is
   local: it applies to near-ties, which are common here (a third to a half of searches have a gap < 0.01 at the cut).
2. Rank with the message's own score held fixed: a linear probability model of the same outcome on rank, a cubic in the
   message's own score, and message fixed effects. Rank then varies only with the competitors' scores.

Standard errors are over pairs (design 1) and heteroskedasticity-robust (design 2); a run contributes many pairs, so
they understate the uncertainty somewhat.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/position_causal.py
"""
from __future__ import annotations

import csv
import gzip
import json

import numpy as np

from run_data import MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig

ARMS = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("qwen_sd_alpha0", 128), ("opus_sd", 64),
        ("opus_sd_alpha0", 64), ("hydrogen_sd", 64), ("sonnet_sd", 64)]
BANDS = [0.002, 0.005, 0.01, 0.02, 0.05, 10.0]


def ops(path):
    p = path / "ops.jsonl.gz"
    f = gzip.open(p, "rt", encoding="utf-8") if p.exists() else open(path / "ops.jsonl", encoding="utf-8")
    for line in f:
        yield json.loads(line)


def run_pairs(ref):
    """Rows (kind, upper rank, gap, cited_upper, cited_lower) for adjacent pairs, and showing rows for design 2."""
    rec = load_run(ref)
    alpha = rec.manifest["config"].get("alpha", 0.3)
    author = {m["msg_id"]: m["author"] for m in rec.messages}
    first = {}
    for m in rec.messages:
        for r in msg_refs(m):
            if author.get(r, m["author"]) != m["author"]:
                k = (m["author"], r)
                first[k] = min(first.get(k, 10 ** 9), m["step"])
    pairs, shows = [], []
    for d in ops(ref.path):
        if d.get("op") != "search" or not d.get("shown"):
            continue
        a, t = d["agent"], d["step"]
        ids = list(d["shown"]) + list(d["runners_up"])
        w, rel = np.array(d["w"]), np.array(d["rel"])
        score = rel if alpha == 0 else w + rel

        def outcome(j):
            f = first.get((a, j))
            if f is not None and f <= t:
                return None  # already cited: no new citation possible
            return int(f is not None)

        ok = [author.get(j, a) != a for j in ids]
        ys = [outcome(j) if ok[i] else None for i, j in enumerate(ids)]
        for i in range(min(len(ids), 9) - 1):  # pairs (i, i+1) for i = 0..7; i = 7 is the cut
            if ys[i] is None or ys[i + 1] is None:
                continue
            pairs.append(("cut" if i == 7 else "page", i + 1, score[i] - score[i + 1], ys[i], ys[i + 1]))
        for i in range(min(8, len(d["shown"]))):
            if ys[i] is not None:
                shows.append((ids[i], i + 1, score[i], ys[i]))
    return pairs, shows


def paired(P, kind, h, ranks=None):
    sel = [p for p in P if p[0] == kind and p[2] < h and (ranks is None or p[1] in ranks)]
    if len(sel) < 20:
        return np.nan, np.nan, len(sel), np.nan, np.nan
    d = np.array([p[3] - p[4] for p in sel], float)
    up, lo = np.mean([p[3] for p in sel]), np.mean([p[4] for p in sel])
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d), up, lo


def fe_rank(S):
    """y on rank + cubic(own score), message fixed effects (within transformation), robust s.e. of the rank slope."""
    if len(S) < 200:
        return np.nan, np.nan
    msg = np.array([s[0] for s in S])
    rank = np.array([s[1] for s in S], float)
    sc = np.array([s[2] for s in S], float)
    y = np.array([s[3] for s in S], float)
    X = np.column_stack([rank, sc, sc ** 2, sc ** 3])
    _, inv, cnt = np.unique(msg, return_inverse=True, return_counts=True)
    keep = cnt[inv] > 1
    X, y, inv = X[keep], y[keep], inv[keep]

    def demean(v):
        s = np.zeros((inv.max() + 1,) + v.shape[1:])
        np.add.at(s, inv, v)
        c = np.bincount(inv).reshape((-1,) + (1,) * (v.ndim - 1))
        return v - (s / np.maximum(c, 1))[inv]
    Xd, yd = demean(X), demean(y)
    b, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    e = yd - Xd @ b
    XtX = np.linalg.pinv(Xd.T @ Xd)
    V = XtX @ (Xd.T * e ** 2) @ Xd @ XtX
    return b[0], np.sqrt(V[0, 0])


def main():
    import matplotlib.pyplot as plt
    rows, res = [], {}
    for arm, N in ARMS:
        refs = audit_runs([arm], n=N)
        if not refs:
            continue
        P, S = [], []
        for ref in refs:
            p, s = run_pairs(ref)
            P += p
            S += s
        res[(arm, N)] = (P, S, len(refs))
        print(f"\n{arm} N={N} ({len(refs)} runs): {len(P)} adjacent pairs, {len(S)} showings")
        for h in BANDS:
            c = paired(P, "cut", h)
            g = paired(P, "page", h)
            gt = paired(P, "page", h, ranks={1, 2, 3})
            hl = "all" if h > 1 else f"{h:g}"
            print(f"  gap < {hl:5s}: shown (rank 8) - not shown (rank 9) {c[0]:+.4f} ({c[1]:.4f}, n={c[2]}; "
                  f"{c[3]:.3f} vs {c[4]:.3f}) | one place higher {g[0]:+.4f} ({g[1]:.4f}, n={g[2]}; {g[3]:.3f} vs "
                  f"{g[4]:.3f}) | at ranks 1-3 {gt[0]:+.4f} ({gt[1]:.4f})")
            rows.append(dict(arm=arm, n=N, runs=len(refs), band=hl, cut_effect=c[0], cut_se=c[1], cut_pairs=c[2],
                             cut_upper=c[3], cut_lower=c[4], page_effect=g[0], page_se=g[1], page_pairs=g[2],
                             page_upper=g[3], page_lower=g[4]))
        b, se = fe_rank(S)
        print(f"  rank slope with own score and message fixed effects: {b:+.4f} per place ({se:.4f})")
        rows[-1]["fe_rank_slope"], rows[-1]["fe_rank_se"] = b, se
    with open(OUT / "position_causal.csv", "w", newline="") as f:
        w = csv.DictWriter(f, sorted({k for r in rows for k in r}, key=lambda k: (k not in ("arm", "n", "band"), k)))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for (arm, N), (P, S, k) in res.items():
        if N != 64:
            continue
        mdl = arm.split("_")[0]
        ls = "--" if "alpha0" in arm else "-"
        lab = f"{MODEL_NAME[mdl]}{', boost off' if 'alpha0' in arm else ''}"
        for ax, kind in ((axes[0], "cut"), (axes[1], "page")):
            pts = [(h, *paired(P, kind, h)[:2]) for h in BANDS[:-1]]
            pts = [p for p in pts if np.isfinite(p[1])]
            if pts:
                x, y, e = map(np.array, zip(*pts))
                ax.errorbar(x, y, yerr=1.96 * e, marker="o", ls=ls, color=MODEL_COLOR[mdl], label=lab, capsize=2, ms=4)
    for ax, t in ((axes[0], "Being shown at all: rank 8 (shown) minus rank 9 (not shown)"),
                  (axes[1], "One place higher on the page: rank k minus rank k + 1")):
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(BANDS[:-1], [f"{h:g}" for h in BANDS[:-1]])
        ax.set_xlabel("bandwidth: score gap between the two messages below")
        ax.set_ylabel("difference in P(the agent later cites it)")
        ax.set_title(t, fontsize=10)
    axes[0].legend(fontsize=7)
    fig.suptitle("Near-ties within one search, audit N = 64 (95% intervals over pairs)", fontsize=10)
    fig.tight_layout()
    savefig(fig, "a12_position_causal")


if __name__ == "__main__":
    main()
