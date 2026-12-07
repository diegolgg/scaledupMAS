"""Messages as hyperedges: what collapsing citations to pairs of agents loses (T22).

A message by agent a that cites messages of agents b, c, d is one hyperedge {a, b, c, d}. The agent network W keeps only
the pairs a->b, a->c, a->d: it cannot tell one consolidating message from three separate citations, and it drops the
fact that b, c and d were combined. Four questions:

A. How much of each pairwise network is consolidation? The share of W's weight that comes from messages citing two or
   more other agents, and the distribution of hyperedge orders.
B. Does the hypergraph carry more of the shard partition than the pairs? Lecture 11's hDCBM-SCORE uses a Tucker
   decomposition of the adjacency tensor of a uniform hypergraph. Ours are not uniform (orders 2 to 10+), so we use the
   standard non-uniform version, the clique expansion with each hyperedge's pairs weighted 1 / (order - 1) (Zhou, Huang
   and Schoelkopf 2006), whose leading eigenvectors play the role of the HOSVD factors. Shard recovery as in T20
   (AngleMin, 30% revealed, 200 reveals, kappa over a shuffled-label null), on: the pairwise network W + W'; the
   clique expansion; and only the co-cited pairs (agents combined in one message, author left out).
C. Are agents combined by shard beyond their pairwise links? For each author, the share of co-cited pairs (two agents
   cited in one message) in the same shard, against a null that reshuffles the author's cited agents across its
   consolidating messages (keeping each message's order and the author's citation counts per agent; 200 shuffles). If
   co-citation only reflected each pairwise link, observed and null would match.
D. Silo-Bench: are wider combined claims more often right? Within case and N, AUC that a right combined claim combines
   more distinct agents than a wrong one.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/hypergraph.py
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from itertools import combinations

import numpy as np

from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, agent_matrix, audit_runs, load_run, msg_refs, savefig
from shard_recovery import predict

RNG = np.random.default_rng(0)
AUDIT = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("opus_sd", 64), ("hydrogen_sd", 64)]
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}


def hyperedges(rec):
    msgs = {m["msg_id"]: m for m in rec.messages}
    out = []
    for m in rec.messages:
        cited = sorted({msgs[r]["author"] for r in msg_refs(m) if r in msgs and msgs[r]["author"] != m["author"]})
        if cited:
            out.append((m["author"], cited, m))
    return out


def expansions(H, n):
    clique, cocite = np.zeros((n, n)), np.zeros((n, n))
    for a, cited, _ in H:
        mem = [a] + cited
        w = 1 / (len(mem) - 1)
        for i, j in combinations(mem, 2):
            clique[i, j] += w
            clique[j, i] += w
        if len(cited) >= 2:
            w2 = 1 / (len(cited) - 1)
            for i, j in combinations(cited, 2):
                cocite[i, j] += w2
                cocite[j, i] += w2
    return clique, cocite


def kappa(A, y, K, reps=200):
    n = len(A)
    acc = np.zeros((reps, 2))
    for r in range(reps):
        lab = np.zeros(n, bool)
        lab[RNG.choice(n, int(round(0.3 * n)), replace=False)] = True
        acc[r, 0] = predict(A, y, lab, K)[0]
        acc[r, 1] = predict(A, RNG.permutation(y), lab, K)[0]
    a, a0 = acc.mean(0)
    return (a - a0) / (1 - a0)


def cocite_test(H, shard, sims=200):
    by_author = defaultdict(list)
    for a, cited, _ in H:
        if len(cited) >= 2:
            by_author[a].append(cited)

    def same_share(groups):
        s = t = 0
        for cited in groups:
            for i, j in combinations(cited, 2):
                if i != j:
                    t += 1
                    s += shard[i] == shard[j]
        return s, t

    obs = sum(np.array(same_share(g)) for g in by_author.values()) if by_author else np.zeros(2)
    null = []
    for _ in range(sims):
        tot = np.zeros(2)
        for g in by_author.values():
            slots = np.concatenate(g)
            RNG.shuffle(slots)
            parts, k = [], 0
            for c in g:
                parts.append(list(slots[k:k + len(c)]))
                k += len(c)
            tot += same_share(parts)
        null.append(tot[0] / max(1, tot[1]))
    return obs[0] / max(1, obs[1]), float(np.mean(null)), float(np.std(null)), int(obs[1])


def main():
    import matplotlib.pyplot as plt
    rows = []
    print("A-C. Audit (N = 64; Qwen also 128): consolidation share; shard recovery (kappa) by pairs, clique expansion, "
          "co-cited pairs; same-shard share of co-cited pairs against the shuffled null")
    for arm, N in AUDIT:
        R = defaultdict(list)
        for ref in audit_runs([arm], n=N):
            rec = load_run(ref)
            n = rec.manifest["config"]["num_agents"]
            K = rec.manifest["task"]["metadata"]["shards"]["num_shards"]
            shard = np.arange(n) % K
            H = hyperedges(rec)
            W = agent_matrix(rec.messages, n)
            orders = np.array([1 + len(c) for _, c, _ in H])
            wc = sum(len(c) for _, c, _ in H if len(c) >= 2)
            R["consol_share"].append(wc / max(1, sum(len(c) for _, c, _ in H)))
            R["share_ge3"].append(float((orders >= 3).mean()) if len(orders) else np.nan)
            R["mean_order"].append(float(orders.mean()) if len(orders) else np.nan)
            clique, cocite = expansions(H, n)
            R["k_pairs"].append(kappa(W + W.T, shard, K))
            R["k_clique"].append(kappa(clique, shard, K))
            R["k_cocite"].append(kappa(cocite, shard, K))
            o, nm, ns, npairs = cocite_test(H, shard)
            R["same_obs"].append(o), R["same_null"].append(nm), R["z"].append((o - nm) / (ns + 1e-9)), R["npairs"].append(npairs)
        m = {k: float(np.nanmean(v)) for k, v in R.items()}
        label = f"{MODEL_NAME[arm.split('_')[0]]}{' boost off' if 'alpha0' in arm else ''} audit N={N}"
        print(f"  {label:30s}: citing messages with order >= 3 {m['share_ge3']:.0%} (mean order {m['mean_order']:.2f}); "
              f"share of pairwise weight from consolidating messages {m['consol_share']:.0%} | kappa: pairs "
              f"{m['k_pairs']:.2f}, clique expansion {m['k_clique']:.2f}, co-cited only {m['k_cocite']:.2f} | co-cited "
              f"same shard {m['same_obs']:.3f} vs null {m['same_null']:.3f} (z {m['z']:+.1f}; {m['npairs']:.0f} pairs a run)")
        rows.append(dict(task="audit", group=label, model=arm.split("_")[0], **m))
    print("\nA, D. Silo-Bench (N = 20 to 100): consolidation share; right vs wrong combined claims by width")
    for exp, mdl in SILO.items():
        R = defaultdict(list)
        strata = defaultdict(lambda: ([], []))
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if not mt or int(mt.group(2)) not in (20, 50, 100) or not (d / "eval.json").exists():
                continue
            rec = load_run(d)
            H = hyperedges(rec)
            if not H:
                continue
            orders = np.array([1 + len(c) for _, c, _ in H])
            R["share_ge3"].append(float((orders >= 3).mean()))
            R["mean_order"].append(float(orders.mean()))
            R["consol_share"].append(sum(len(c) for _, c, _ in H if len(c) >= 2) / sum(len(c) for _, c, _ in H))
            for a, cited, msg in H:
                L = msg["labels"]
                if L.get("domain") == "combined" and L.get("right") is not None:
                    strata[(mt.group(1), mt.group(2))][0 if L["right"] else 1].append(len(cited))
        num = den = 0.0
        wr, ww = [], []
        for Rt, Wr in strata.values():
            wr += Rt
            ww += Wr
            if Rt and Wr:
                Rt, Wr = np.array(Rt), np.array(Wr)
                num += (Rt[:, None] > Wr[None, :]).sum() + 0.5 * (Rt[:, None] == Wr[None, :]).sum()
                den += len(Rt) * len(Wr)
        m = {k: float(np.nanmean(v)) for k, v in R.items()}
        m.update(auc_width=num / den if den else np.nan, width_right=float(np.mean(wr)) if wr else np.nan,
                 width_wrong=float(np.mean(ww)) if ww else np.nan, n_wrong=len(ww), n_right=len(wr))
        print(f"  {MODEL_NAME[mdl]:14s}: citing messages with order >= 3 {m['share_ge3']:.0%} (mean order "
              f"{m['mean_order']:.2f}); pairwise weight from consolidating messages {m['consol_share']:.0%} | combined "
              f"claims: agents combined, right {m['width_right']:.2f} (n={len(wr)}) vs wrong {m['width_wrong']:.2f} "
              f"(n={len(ww)}); AUC right wider {m['auc_width']:.2f}")
        rows.append(dict(task="silo", group=f"{MODEL_NAME[mdl]} Silo", model=mdl, **m))
    with open(OUT / "hypergraph.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("task", "group", "model"), k))
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1.3, 1.2, 1]})
    ax = axes[0]
    for i, r in enumerate(rows):
        ax.bar(i, 100 * r["consol_share"], color=MODEL_COLOR[r["model"]], alpha=0.5 if r["task"] == "audit" else 1)
    ax.set_xticks(range(len(rows)), [r["group"].replace(" audit", "\naudit").replace(" Silo", "\nSilo") for r in rows],
                  fontsize=6.5, rotation=90)
    ax.set_ylabel("% of pairwise citation weight\nfrom messages citing 2+ agents")
    ax.set_title("How much of the agent network is consolidation", fontsize=10)
    ax = axes[1]
    aud = [r for r in rows if r["task"] == "audit"]
    for k, (key, lab, c) in enumerate((("k_pairs", "pairs (W + W')", "#0d47a1"), ("k_clique", "clique expansion", "#2e7d32"),
                                       ("k_cocite", "co-cited pairs only", "#ff8f00"))):
        ax.bar(np.arange(len(aud)) + (k - 1) * 0.27, [r[key] for r in aud], 0.27, color=c, label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(aud)), [r["group"].replace(" audit", "\n") for r in aud], fontsize=6.5)
    ax.set_ylabel("kappa, shard recovery (AngleMin)")
    ax.set_title("Audit: shards recovered from pairs or hyperedges", fontsize=10)
    ax.legend(fontsize=7)
    ax = axes[2]
    for i, r in enumerate(aud):
        ax.scatter(i, r["same_obs"], color=MODEL_COLOR[r["model"]], s=40, label="observed" if i == 0 else None)
        ax.scatter(i, r["same_null"], facecolor="white", edgecolor=MODEL_COLOR[r["model"]], marker="s", s=40,
                   label="shuffled within author" if i == 0 else None)
    ax.set_xticks(range(len(aud)), [r["group"].replace(" audit", "\n") for r in aud], fontsize=6.5)
    ax.set_ylabel("share of co-cited agent pairs in one shard")
    ax.set_title("Audit: are combined agents from one shard?", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a22_hypergraph")


if __name__ == "__main__":
    main()
