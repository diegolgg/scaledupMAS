"""T2: rank on the page, and the attention economy.

Treat each search as a page of 8 results and each citation as a click. A showing is a row of exposures.csv with op
"search" whose message is by another agent; a citation of message j by agent a at step t is the click of a's most
recent search showing of j before t (citations need an exposure at an earlier step, docs/system.md, Section 1). Then:

1. P(cited | rank) by model, with the ranking of cited messages on (alpha = 0.3) and off (alpha = 0, rank is BM25
   relevance alone).
2. The position effect within a message: a linear probability model of a click on rank dummies with message fixed
   effects, so the same message shown at different ranks to different agents identifies the effect of rank with the
   message's content held fixed.
3. Higher Criticism (Lectures 3-4; src/analysis/hc.py) of citations per showing: is every message cited at one rate once
   the ranks it was shown at are accounted for (scale = its mean rank propensity), and within its kind (strata = report
   or digest)? HC thresholding flags the messages cited above that rate, and we ask whether they are right.

  PYTHONPATH=src .venv/bin/python scripts/analysis/rank_on_page.py
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from run_data import MODEL_COLOR, MODEL_NAME, OUT, audit_runs, gini, load_run, msg_refs, savefig

sys_hc = None
K = 8
ARMS = [("qwen_sd", 0.3), ("qwen_sd_alpha0", 0.0), ("opus_sd", 0.3), ("opus_sd_alpha0", 0.0), ("hydrogen_sd", 0.3),
        ("sonnet_sd", 0.3)]
RIGHT = {"report": True, "original": True, "report_edited": False, "false_report": False, "edit": False}


def kind_of(m) -> str:
    L = m["labels"]
    return "report" if (L.get("reported_pairs") or L.get("claim") in ("report", "report_edited", "false_report")) else "digest"


def showings(ref):
    """One row per search showing to a non-author: (msg, pos, clicked), plus per-message labels."""
    rec = load_run(ref)
    msgs = {m["msg_id"]: m for m in rec.messages}
    E = rec.exposures
    sel = E.op == "search"
    ag, ms, st, ps = E.agent[sel], E.msg[sel], E.step[sel], E.pos[sel]
    auth = np.array([msgs[int(j)]["author"] if int(j) in msgs else -1 for j in ms])
    keep = (auth != ag) & (ps < K)
    ag, ms, st, ps = ag[keep], ms[keep], st[keep], ps[keep]
    clicked = np.zeros(len(ms), bool)
    idx = defaultdict(list)  # (agent, msg) -> showing indices in step order
    for i in np.argsort(st, kind="stable"):
        idx[(int(ag[i]), int(ms[i]))].append(i)
    for m in rec.messages:
        for r in msg_refs(m):
            lst = idx.get((m["author"], r))
            if not lst:
                continue
            prior = [i for i in lst if st[i] < m["step"]]
            if prior:
                clicked[prior[-1]] = True
    return ms, ps, clicked, msgs


def within_message_effect(ms, ps, clicked):
    """Rank coefficients (rank 0 is the baseline) of a linear probability model with message fixed effects."""
    D = np.zeros((len(ps), K - 1))
    D[np.arange(len(ps)), np.clip(ps, 0, K - 1) - 1] = (ps > 0)
    y = clicked.astype(float)
    # within transformation: subtract message means
    _, inv = np.unique(ms, return_inverse=True)
    cnt = np.bincount(inv)
    multi = cnt[inv] > 1
    def demean(x):
        means = np.zeros((cnt.size,) + x.shape[1:])
        np.add.at(means, inv, x)
        means /= cnt.reshape((-1,) + (1,) * (x.ndim - 1))
        return x - means[inv]
    Dd, yd = demean(D)[multi], demean(y)[multi]
    beta, *_ = np.linalg.lstsq(Dd, yd, rcond=None)
    resid = yd - Dd @ beta
    # cluster-robust (by message) standard errors
    g = inv[multi]
    meat = np.zeros((K - 1, K - 1))
    for gi in np.unique(g):
        s = Dd[g == gi].T @ resid[g == gi]
        meat += np.outer(s, s)
    bread = np.linalg.pinv(Dd.T @ Dd)
    se = np.sqrt(np.diag(bread @ meat @ bread))
    return np.r_[0.0, beta], np.r_[0.0, se], int(multi.sum())


def main():
    import matplotlib.pyplot as plt
    from analysis.hc import citation_hc_test

    OUT.mkdir(parents=True, exist_ok=True)
    pooled = {}
    hc_rows = []
    for arm, alpha in ARMS:
        refs = audit_runs([arm], n=64)
        if not refs:
            continue
        MS, PS, CL, RUN = [], [], [], []
        per_run = []
        for k, ref in enumerate(refs):
            ms, ps, cl, msgs = showings(ref)
            MS.append(ms + 10_000_000 * k), PS.append(ps), CL.append(cl)
            per_run.append((ref, ms, ps, cl, msgs))
        ms, ps, cl = np.concatenate(MS), np.concatenate(PS), np.concatenate(CL)
        curve = np.array([cl[ps == p].mean() for p in range(K)])
        nshow = np.array([(ps == p).sum() for p in range(K)])
        beta, se, nused = within_message_effect(ms, ps, cl)
        # citations per showing, per message
        _, inv = np.unique(ms, return_inverse=True)
        e = np.bincount(inv)
        d = np.bincount(inv, weights=cl)
        rate = d[e >= 5] / e[e >= 5]
        pooled[arm] = dict(alpha=alpha, runs=len(refs), curve=curve, n=nshow, beta=beta, se=se, nused=nused,
                           gini_rate=gini(rate), top_ratio=curve[0] / max(curve[-1], 1e-9))
        print(f"{arm:16s} ({len(refs)} runs, {len(ps)} showings, {int(cl.sum())} clicks): P(cited|rank 1..8) "
              + " ".join(f"{c:.3f}" for c in curve)
              + f" | rank 1/rank 8 = {curve[0]/max(curve[-1],1e-9):.1f}"
              + f" | within-message rank-8 effect {beta[-1]:+.3f} ({se[-1]:.3f}), on {nused} showings"
              + f" | Gini of citations per showing (messages shown >= 5 times) {gini(rate):.2f}")
        # Higher Criticism per run, position-adjusted, with and without kind strata
        prop = curve / curve.mean()
        for ref, ms_r, ps_r, cl_r, msgs in per_run:
            ids, inv_r = np.unique(ms_r, return_inverse=True)
            e_r = np.bincount(inv_r)
            d_r = np.bincount(inv_r, weights=cl_r)
            scale = np.bincount(inv_r, weights=prop[ps_r]) / e_r
            kinds = np.array([kind_of(msgs[int(j)]) for j in ids])
            rights = [RIGHT.get(msgs[int(j)]["labels"].get("claim")) for j in ids]
            for strat_name, strata in (("none", None), ("kind", kinds)):
                try:
                    res = citation_hc_test(d_r, e_r, alternative="greater", scale=scale, strata=strata, n_null=500,
                                           seed=ref.seed)
                except ValueError as err:
                    print(f"   {ref.label}: HC skipped ({err})")
                    continue
                fl = res.used[res.flagged]
                fl_right = [rights[i] for i in fl if rights[i] is not None]
                fl_kind = [kinds[i] for i in fl]
                hc_rows.append(dict(arm=arm, alpha=alpha, model=ref.model, seed=ref.seed, strata=strat_name,
                                    hc=round(res.hc, 2), p=res.p_value, n_used=len(res.used), n_flagged=len(fl),
                                    flagged_reports=sum(k == "report" for k in fl_kind),
                                    flagged_judged=len(fl_right), flagged_right=sum(fl_right)))
    with open(OUT / "rank_on_page_hc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(hc_rows[0]))
        w.writeheader()
        w.writerows(hc_rows)
    print("\nHigher Criticism of citations per showing, position-adjusted (per run): HC, p, flagged (reports, right/judged)")
    for r in hc_rows:
        print(f"  {r['arm']:16s} s{r['seed']} strata={r['strata']:4s} HC {r['hc']:6.2f} p {r['p']:.3f} "
              f"flagged {r['n_flagged']:3d} of {r['n_used']:4d} (reports {r['flagged_reports']}, right {r['flagged_right']}/{r['flagged_judged']})")

    # ---- figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(1, K + 1)
    for arm, P in pooled.items():
        mdl = arm.split("_")[0]
        ls = "-" if P["alpha"] > 0 else "--"
        lab = f"{MODEL_NAME[mdl]}, ranking {'on' if P['alpha'] > 0 else 'off'} ({P['runs']})"
        axes[0].plot(x, P["curve"], ls, marker="o", ms=3, color=MODEL_COLOR[mdl], label=lab)
        axes[1].errorbar(x + (0.08 if P["alpha"] == 0 else 0), P["beta"], yerr=1.96 * P["se"], fmt=ls, marker="o", ms=3,
                         color=MODEL_COLOR[mdl], capsize=2, label=lab)
    axes[0].set_xlabel("rank on the page of 8")
    axes[0].set_ylabel("P(cited by the agent shown it)")
    axes[0].set_title("Position bias (audit, sharded, N = 64)")
    axes[0].legend(fontsize=7)
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_xlabel("rank on the page of 8")
    axes[1].set_ylabel("change in P(cited) against rank 1")
    axes[1].set_title("Same message, different rank (message fixed effects)")
    ax = axes[2]
    arms = list(pooled)
    for i, arm in enumerate(arms):
        sel = [r for r in hc_rows if r["arm"] == arm and r["strata"] == "kind"]
        mdl = arm.split("_")[0]
        ax.scatter([i] * len(sel), [-np.log10(max(r["p"], 1 / 501)) for r in sel], color=MODEL_COLOR[mdl],
                   marker="o" if pooled[arm]["alpha"] > 0 else "s")
    ax.axhline(-np.log10(0.05), color="k", ls=":", lw=0.8)
    ax.set_xticks(range(len(arms)), [a.replace("_sd", "").replace("_alpha0", "\nα=0") for a in arms], fontsize=8)
    ax.set_ylabel("−log10 p, Higher Criticism")
    ax.set_title("Messages cited beyond their rank and kind (HC, Lec. 3–4)")
    fig.tight_layout()
    savefig(fig, "a2_rank_on_page")


if __name__ == "__main__":
    main()
