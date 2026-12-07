"""T6: preferential attachment, split into shown and chosen.

Lecture 8 explains power-law degrees by preferential attachment (Barabasi and Albert 1999): a new link goes to a node
with probability proportional to its degree, A(k) ~ k. We measure the attachment kernel of the message network directly
(Jeong, Neda and Barabasi 2003), using the record's time stamps:

  A(k)               citations made at step t to messages of in-degree k (counted before t), per message of in-degree k
                     available at t (published before t), summed over steps;
  P(shown | k)       search showings at step t of messages of in-degree k, per available message of in-degree k;
  P(cited | shown,k) clicks per showing at in-degree k (a click is a citation of the citer's latest showing, as in T2).

so that A(k) is (up to the clicks that came from visits) the product of what the ranking shows and what agents choose.
We fit A(k) ~ (k + 1)^beta on log scales (beta = 1 is linear preferential attachment) with the ranking on and off: with
it off, P(shown | k) should be flat, and what remains is the agents' own preference.

Lecture 8's consequence, power-law degrees, is checked on the final in-degrees of messages: the discrete power-law
exponent by maximum likelihood above k_min = 2 (Clauset, Shalizi and Newman 2009), against the linear model's 3.

Lecture 11's local similarity scores for link prediction are compared at the agent level: preferential attachment
S_xy = k_x k_y, common neighbours, Jaccard and Adamic-Adar, fitted on the agent network of the first half of a run's
citations and scored by AUC on the agent pairs that first link in the second half.

  PYTHONPATH=src .venv/bin/python scripts/analysis/preferential_attachment.py
"""
from __future__ import annotations

import csv

import numpy as np

from run_data import MODEL_COLOR, MODEL_NAME, OUT, audit_runs, citation_edges, load_run, savefig, search_showings

ARMS = [("qwen_sd", 0.3), ("qwen_sd_alpha0", 0.0), ("opus_sd", 0.3), ("opus_sd_alpha0", 0.0), ("hydrogen_sd", 0.3)]
BINS = [0, 1, 2, 3, 5, 9, 17, 33, 10 ** 6]  # k in [BINS[i], BINS[i+1])
BIN_LABEL = ["0", "1", "2", "3-4", "5-8", "9-16", "17-32", "33+"]


def kernel_counts(rec):
    msgs = sorted(rec.messages, key=lambda m: m["msg_id"])
    ids = np.array([m["msg_id"] for m in msgs])
    pos = {j: i for i, j in enumerate(ids)}
    pub = np.array([m["step"] for m in msgs])
    E = citation_edges(msgs)  # citing, cited, citing author, cited author, step
    ag, ms, st, ps, clicked = search_showings(rec)
    T = int(max(pub.max(), E[:, 4].max() if len(E) else 0, st.max() if len(st) else 0)) + 1
    nb = len(BINS) - 1
    avail, cites, shown, clicks = (np.zeros(nb) for _ in range(4))
    sh_msg, sh_k, sh_click = [], [], []
    indeg = np.zeros(len(ids))
    cite_by_step = [E[E[:, 4] == t] for t in range(T)]
    order = np.argsort(st, kind="stable")
    st_o, ms_o, cl_o = st[order], ms[order], clicked[order]
    bounds = np.searchsorted(st_o, np.arange(T + 1))
    for t in range(T):
        live = pub < t
        b = np.digitize(indeg, BINS) - 1
        avail += np.bincount(b[live], minlength=nb)[:nb]
        ct = cite_by_step[t]
        if len(ct):
            cb = b[[pos[j] for j in ct[:, 1]]]
            cites += np.bincount(cb, minlength=nb)[:nb]
        lo, hi = bounds[t], bounds[t + 1]
        if hi > lo:
            sb = b[[pos[int(j)] for j in ms_o[lo:hi]]]
            shown += np.bincount(sb, minlength=nb)[:nb]
            clicks += np.bincount(sb, weights=cl_o[lo:hi], minlength=nb)[:nb]
            sh_msg.append(ms_o[lo:hi]), sh_k.append(indeg[[pos[int(j)] for j in ms_o[lo:hi]]]), sh_click.append(cl_o[lo:hi])
        if len(ct):
            np.add.at(indeg, [pos[j] for j in ct[:, 1]], 1)
    within = (np.concatenate(sh_msg), np.concatenate(sh_k), np.concatenate(sh_click)) if sh_msg else None
    return avail, cites, shown, clicks, indeg, within


def within_message_slope(ms, k, y):
    """Slope of P(click) on log(k + 1) with message fixed effects, standard error clustered by message."""
    x = np.log1p(k)
    _, inv = np.unique(ms, return_inverse=True)
    cnt = np.bincount(inv)
    xm = np.bincount(inv, weights=x) / cnt
    ym = np.bincount(inv, weights=y) / cnt
    xd, yd = x - xm[inv], y - ym[inv]
    sxx = (xd ** 2).sum()
    if sxx == 0:
        return np.nan, np.nan
    b = (xd * yd).sum() / sxx
    e = yd - b * xd
    se = np.sqrt((np.bincount(inv, weights=xd * e) ** 2).sum()) / sxx
    return b, se


def powerlaw_alpha(k, kmin=2):
    """Discrete power-law exponent by maximum likelihood (Clauset et al. 2009, eq. 3.7 approximation)."""
    x = np.asarray(k, float)
    x = x[x >= kmin]
    if len(x) < 10:
        return np.nan, len(x)
    return 1 + len(x) / np.log(x / (kmin - 0.5)).sum(), len(x)


def link_prediction(rec):
    """AUC of Lecture 11's local scores for the agent pairs that first link in the second half of the citations."""
    n = rec.manifest["config"]["num_agents"]
    E = citation_edges(rec.messages)
    if len(E) < 20:
        return None
    cut = np.median(E[:, 4])
    A0 = np.zeros((n, n), bool)
    for _, _, a, b, t in E[E[:, 4] <= cut]:
        A0[a, b] = A0[b, a] = True
    A1 = np.zeros((n, n), bool)
    for _, _, a, b, t in E[E[:, 4] > cut]:
        A1[a, b] = A1[b, a] = True
    np.fill_diagonal(A0, False)
    deg = A0.sum(1).astype(float)
    Af = A0.astype(float)
    cn = Af @ Af
    union = deg[:, None] + deg[None, :] - cn
    jac = np.divide(cn, union, out=np.zeros_like(cn), where=union > 0)
    w = np.where(deg > 1, 1 / np.log(np.maximum(deg, 2)), 0.0)
    aa = (Af * w) @ Af
    pa = np.outer(deg, deg)
    iu = np.triu_indices(n, 1)
    cand = ~A0[iu]
    y = (A1 & ~A0)[iu][cand]
    if y.sum() < 3 or (~y).sum() < 3:
        return None
    out = {}
    from scipy.stats import rankdata
    for nm, S in (("preferential attachment", pa), ("common neighbours", cn), ("Jaccard", jac), ("Adamic-Adar", aa)):
        s = S[iu][cand]
        r = rankdata(s)
        out[nm] = (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
    return out


def main():
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    res, lp_rows, pl_rows = {}, [], []
    for arm, alpha in ARMS:
        refs = audit_runs([arm], n=64)
        if not refs:
            continue
        tot = [np.zeros(len(BINS) - 1) for _ in range(4)]
        W_ms, W_k, W_y = [], [], []
        for ref in refs:
            rec = load_run(ref)
            *c, indeg, within = kernel_counts(rec)
            if within is not None:
                W_ms.append(within[0] + 10_000_000 * ref.seed), W_k.append(within[1]), W_y.append(within[2].astype(float))
            for a, b in zip(tot, c):
                a += b
            al, m = powerlaw_alpha(indeg)
            pl_rows.append(dict(arm=arm, seed=ref.seed, alpha_hat=al, n_tail=m, max_indeg=int(indeg.max())))
            lp = link_prediction(rec)
            if lp:
                lp_rows.append(dict(arm=arm, seed=ref.seed, **lp))
        avail, cites, shown, clicks = tot
        ok = avail > 0
        A = np.where(ok, cites / np.maximum(avail, 1), np.nan)
        Ps = np.where(ok, shown / np.maximum(avail, 1), np.nan)
        Pc = np.where(shown > 0, clicks / np.maximum(shown, 1), np.nan)
        kmid = np.array([(BINS[i] + min(BINS[i + 1], 64) - 1) / 2 for i in range(len(BINS) - 1)])
        fit = {}
        for nm, y in (("A", A), ("shown", Ps), ("chosen", Pc)):
            g = np.isfinite(y) & (y > 0) & (cites >= 5)
            fit[nm] = np.polyfit(np.log(kmid[g] + 1), np.log(y[g]), 1)[0] if g.sum() >= 3 else np.nan
        wb, wse = within_message_slope(np.concatenate(W_ms), np.concatenate(W_k), np.concatenate(W_y))
        pooled_b, _ = within_message_slope(np.zeros(sum(len(a) for a in W_ms)), np.concatenate(W_k), np.concatenate(W_y))
        res[arm] = dict(alpha=alpha, runs=len(refs), A=A, Ps=Ps, Pc=Pc, kmid=kmid, fit=fit, cites=cites, wb=wb, wse=wse,
                        pooled_b=pooled_b)
        print(f"{arm:15s} ({len(refs)} runs): beta A(k) {fit['A']:.2f} = shown {fit['shown']:.2f} + chosen {fit['chosen']:.2f}"
              f" | A(k) by bin " + " ".join(f"{BIN_LABEL[i]}:{A[i]:.3f}" for i in range(len(A)) if np.isfinite(A[i]))
              + " | P(cited|shown) by bin " + " ".join(f"{BIN_LABEL[i]}:{Pc[i]:.3f}" for i in range(len(Pc)) if np.isfinite(Pc[i])))
    print("\nP(cited | shown) on log(k + 1): across messages against within a message (message fixed effects)")
    for arm, R in res.items():
        print(f"  {arm:15s}: across {R['pooled_b']:+.4f}   within {R['wb']:+.4f} ({R['wse']:.4f})")
    print("\nPower-law exponent of final message in-degree (MLE, k >= 2; Barabasi-Albert predicts 3)")
    for arm in res:
        sel = [r for r in pl_rows if r["arm"] == arm]
        print(f"  {arm:15s}: " + ", ".join(f"{r['alpha_hat']:.2f} (tail {r['n_tail']}, max {r['max_indeg']})" for r in sel))
    print("\nLink prediction of new agent pairs, AUC (Lecture 11's local scores), mean over runs")
    names = ["preferential attachment", "common neighbours", "Jaccard", "Adamic-Adar"]
    for arm in res:
        sel = [r for r in lp_rows if r["arm"] == arm]
        if sel:
            print(f"  {arm:15s} ({len(sel)}): " + "  ".join(f"{nm} {np.mean([r[nm] for r in sel]):.2f}" for nm in names))
    with open(OUT / "preferential_attachment_linkpred.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["arm", "seed"] + names)
        w.writeheader()
        w.writerows(lp_rows)

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
    for arm, R in res.items():
        mdl = arm.split("_")[0]
        ls = "-" if R["alpha"] > 0 else "--"
        lab = f"{MODEL_NAME[mdl]}, ranking {'on' if R['alpha'] > 0 else 'off'} ({R['runs']})"
        g = R["cites"] >= 5
        for ax, key in zip(axes[:3], ("A", "Ps", "Pc")):
            ax.plot(R["kmid"][g] + 1, R[key][g], ls, marker="o", ms=3, color=MODEL_COLOR[mdl], label=lab)
    k = np.array([1, 40])
    axes[0].plot(k, 0.004 * k, color="k", lw=0.8, ls=":", label="linear (Barabási–Albert)")
    for ax, t in zip(axes[:3], ("Attachment kernel A(k)", "P(shown | k): what the ranking does",
                                "P(cited | shown, k): what agents choose")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("in-degree k + 1 when the citation was made")
        ax.set_title(t, fontsize=10)
    axes[0].set_ylabel("citations per available message per step")
    axes[1].set_ylabel("showings per available message per step")
    axes[2].set_ylabel("clicks per showing")
    axes[0].legend(fontsize=7)
    ax = axes[3]
    arms = [a for a in res if any(r["arm"] == a for r in lp_rows)]
    wdt = 0.2
    for i, nm in enumerate(names):
        ax.bar(np.arange(len(arms)) + (i - 1.5) * wdt, [np.mean([r[nm] for r in lp_rows if r["arm"] == a]) for a in arms],
               wdt, label=nm)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(len(arms)), [a.replace("_sd", "").replace("_alpha0", "\nα=0") for a in arms], fontsize=8)
    ax.set_ylim(0.3, 0.8)
    ax.set_ylabel("AUC, new agent links in the second half")
    ax.set_title("Link prediction with Lecture 11's scores", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a6_preferential_attachment")


if __name__ == "__main__":
    main()
