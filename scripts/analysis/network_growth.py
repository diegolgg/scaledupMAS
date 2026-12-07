"""T5: how the network grows over time.

Every citation has a step, so the agent network can be rebuilt at any moment. Following MADStat's dynamic network
analysis (Lecture 10 supplement: SCORE and Mixed-SCORE on successive snapshots of a citation network, dynamic-SCORE
trajectories), we take ten snapshots of each sharded audit run (citations up to 10%, 20%, ..., 100% of the run's steps)
and follow:

  concentration    the share of all citations so far held by the top 1% of messages and by the 5 most cited;
  the core         sigma_1^2 / sum sigma^2 of the cumulative W (one core cited by everyone is near rank one), and the
                   stability of SCORE's K = 2 core: the share of the final core already in the core at each snapshot;
  the shard groups the share of the citations made in each window that stay within a shard (chance 1/8), and SCORE's
                   K = 8 recovery of the shards on the cumulative network (ARI, Lecture 9), i.e. whether Qwen's groups
                   by document are there from the start or grow;
  trajectories     each agent's SCORE ratio r_i(t) = xi_2(i) / xi_1(i) of the cumulative W + W' (dynamic-SCORE), whose
                   spread over agents and drift between snapshots say whether positions settle early.

A second figure draws the agent network of one run of each model at three snapshots.

  PYTHONPATH=src .venv/bin/python scripts/analysis/network_growth.py
"""
from __future__ import annotations

import numpy as np

from run_data import MODEL_COLOR, MODEL_NAME, OUT, audit_runs, citation_edges, load_run, savefig

ARMS = ["qwen_sd", "opus_sd", "hydrogen_sd", "sonnet_sd"]
FRACS = np.linspace(0.1, 1.0, 10)


def snapshots(ref):
    from analysis.network import adjusted_rand_index
    from analysis.score import score

    rec = load_run(ref)
    n = rec.manifest["config"]["num_agents"]
    S = rec.manifest["task"]["metadata"]["shards"]["num_shards"]
    shard = np.arange(n) % S
    msgs = rec.messages
    E = citation_edges(msgs)
    T = max(m["step"] for m in msgs) + 1
    out = {k: [] for k in ("top1", "top5", "rank1", "within", "ari", "core_kept", "ratio_drift", "cites")}
    cores, ratios = [], []
    prev = 0
    for f in FRACS:
        t = f * T
        sel = E[:, 4] < t
        Es = E[sel]
        W = np.zeros((n, n))
        np.add.at(W, (Es[:, 2], Es[:, 3]), 1)
        out["cites"].append(len(Es))
        if len(Es) < 10:
            for k in ("top1", "top5", "rank1", "ari", "within"):
                out[k].append(np.nan)
            cores.append(None), ratios.append(None)
            prev = t
            continue
        mc = np.bincount(Es[:, 1])
        mc = np.sort(mc[mc > 0])[::-1]
        nmsg = sum(1 for m in msgs if m["step"] < t)
        out["top1"].append(mc[: max(1, nmsg // 100)].sum() / len(Es))
        out["top5"].append(mc[:5].sum() / len(Es))
        sv = np.linalg.svd(W, compute_uv=False)
        out["rank1"].append(sv[0] ** 2 / (sv ** 2).sum())
        win = E[(E[:, 4] >= prev) & (E[:, 4] < t)]
        out["within"].append((shard[win[:, 2]] == shard[win[:, 3]]).mean() if len(win) else np.nan)
        prev = t
        A = W + W.T
        try:
            f8 = score(A, S)
            ok = f8.labels >= 0
            out["ari"].append(adjusted_rand_index(f8.labels[ok], shard[ok]))
        except ValueError:
            out["ari"].append(np.nan)
        try:
            f2 = score(A, 2)
            indeg = W.sum(0)
            per = [indeg[f2.labels == c].mean() if (f2.labels == c).any() else -1 for c in (0, 1)]
            cores.append(f2.labels == int(np.argmax(per)))
            r = np.full(n, np.nan)
            r[f2.nodes] = f2.ratios[:, 0]
            ratios.append(r)
        except ValueError:
            cores.append(None), ratios.append(None)
    final_core = cores[-1]
    for c in cores:
        out["core_kept"].append(np.nan if c is None or final_core is None or final_core.sum() == 0
                                else (c & final_core).sum() / final_core.sum())
    for a, b in zip(ratios[:-1], ratios[1:]):
        if a is None or b is None:
            out["ratio_drift"].append(np.nan)
            continue
        ok = np.isfinite(a) & np.isfinite(b)
        # SCORE's eigenvector sign is arbitrary: align the two snapshots before comparing
        sgn = np.sign(np.nansum(a[ok] * b[ok])) or 1
        out["ratio_drift"].append(np.corrcoef(a[ok], sgn * b[ok])[0, 1] if ok.sum() > 3 else np.nan)
    return {k: np.array(v, float) for k, v in out.items()}, (E, n, shard, T)


def draw_network(ax, E, n, shard, t, title, color):
    import networkx as nx
    Es = E[E[:, 4] < t]
    W = np.zeros((n, n))
    np.add.at(W, (Es[:, 2], Es[:, 3]), 1)
    A = W + W.T
    G = nx.Graph()
    for i, j in zip(*np.nonzero(np.triu(A, 1))):
        G.add_edge(int(i), int(j), weight=A[i, j])
    iso = n - G.number_of_nodes()
    if G.number_of_nodes() == 0:
        ax.set_axis_off()
        return
    pos = nx.spring_layout(G, seed=1, k=2.0 / np.sqrt(G.number_of_nodes()), iterations=200)
    indeg = W.sum(0)
    nodes = list(G.nodes())
    cmap = __import__("matplotlib").colormaps["tab10"]
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.12, width=0.5)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes, ax=ax, node_size=[10 + 40 * np.sqrt(indeg[v]) for v in nodes],
                           node_color=[cmap(shard[v] % 10) for v in nodes], edgecolors="k", linewidths=0.3)
    ax.set_title(f"{title}\n{iso} agents not yet linked", fontsize=9)
    ax.set_axis_off()


def main():
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    res, keep = {}, {}
    for arm in ARMS:
        refs = audit_runs([arm], n=64)
        curves = []
        for ref in refs:
            c, raw = snapshots(ref)
            curves.append(c)
            if ref.seed == min(r.seed for r in refs):
                keep[arm] = raw
        res[arm] = {k: np.nanmean([c[k] for c in curves], axis=0) for k in curves[0]}
        res[arm]["runs"] = len(refs)
        R = res[arm]
        print(f"{arm:12s} ({len(refs)} runs) at 10/20/30/50/100% of steps:")
        for k, lab in (("top1", "top 1% share"), ("top5", "top-5 share"), ("rank1", "rank-one share"),
                       ("within", "within-shard share of new citations"), ("ari", "SCORE K=8 ARI vs shards"),
                       ("core_kept", "share of final core already in core")):
            v = R[k]
            print(f"    {lab:38s} " + " ".join(f"{v[i]:.2f}" for i in (0, 1, 2, 4, 9)))
        print(f"    {'SCORE-ratio correlation, consecutive':38s} " + " ".join(f"{x:.2f}" for x in R["ratio_drift"]))

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    x = FRACS * 100
    for arm in ARMS:
        mdl = arm.split("_")[0]
        kw = dict(marker="o", ms=3, color=MODEL_COLOR[mdl], label=f"{MODEL_NAME[mdl]} ({res[arm]['runs']})")
        axes[0].plot(x, res[arm]["top1"], **kw)
        axes[1].plot(x, res[arm]["rank1"], **kw)
        axes[2].plot(x, res[arm]["within"], **kw)
        axes[3].plot(x, res[arm]["ari"], **kw)
    axes[2].axhline(1 / 8, color="k", ls=":", lw=0.8)
    for ax, t, yl in ((axes[0], "Hubs: top 1% of messages' share of citations", "share of citations so far"),
                      (axes[1], "One core: σ₁²/Σσ² of the cumulative W", "rank-one share"),
                      (axes[2], "Shard groups: new citations within a shard", "share (chance 1/8 dotted)"),
                      (axes[3], "SCORE (K = 8) recovery of the shards, Lec. 9", "ARI against the shards")):
        ax.set_xlabel("% of the run's steps")
        ax.set_title(t, fontsize=10)
        ax.set_ylabel(yl)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "a5_network_growth")

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    for i, arm in enumerate(["qwen_sd", "opus_sd", "hydrogen_sd"]):
        E, n, shard, T = keep[arm]
        mdl = arm.split("_")[0]
        for j, f in enumerate((0.2, 0.5, 1.0)):
            draw_network(axes[i, j], E, n, shard, f * T, f"{MODEL_NAME[mdl]}, {int(f*100)}% of steps "
                         f"({int((E[:, 4] < f * T).sum())} citations)", MODEL_COLOR[mdl])
    fig.suptitle("Agent citation networks as they grow (N = 64, one seed; colour = shard, size = citations received)",
                 fontsize=11)
    fig.tight_layout()
    savefig(fig, "a5_network_snapshots")


if __name__ == "__main__":
    main()
