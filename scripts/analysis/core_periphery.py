"""T3: core and periphery, and directed roles, instead of communities.

W[i, j] counts citations from agent i's messages to agent j's (scripts/analysis/run_data.py). For each audit run:

Course methods
  * degree heterogeneity: the DCBM degree parameter theta, estimated by the leading eigenvector of W + W' (Lec 8-9;
    under the DCBM xi_1 is proportional to theta within a community), and the Gini of in-degree;
  * SCORE with K = 2 (Lec 9) on W + W': the cluster receiving more citations per agent is the core; we report its share
    of agents, its share of citations received, and the share of the periphery's citations that go to the core;
  * the SVD of the directed W (Lec 6, spectral methods): the leading left singular vector u_1 scores agents as hubs
    (who cite), the right one v_1 as authorities (who are cited), and sigma_1^2 / sum sigma^2 says how close W is to
    rank one, i.e. one core cited by everyone.

Outside the course
  * k-core decomposition of the undirected binary network: the innermost core's size;
  * the rich-club coefficient at the top quarter of degrees, normalized by degree-preserving rewiring (Colizza et al.
    2006): above 1 means the most connected agents link to each other more than their degrees imply.

  PYTHONPATH=src .venv/bin/python scripts/analysis/core_periphery.py
"""
from __future__ import annotations

import csv

import numpy as np

from run_data import MODEL_COLOR, MODEL_NAME, OUT, agent_matrix, audit_runs, gini, load_run, savefig

ARMS = ["qwen_sd", "opus_sd", "hydrogen_sd", "sonnet_sd", "haiku_sd", "qwen_d", "qwen_sd_alpha0", "opus_sd_alpha0"]


def rich_club_norm(G, k, n_rand=20, seed=0):
    import networkx as nx
    def phi(H):
        nodes = [v for v, d in H.degree() if d > k]
        if len(nodes) < 2:
            return np.nan
        sub = H.subgraph(nodes)
        return 2 * sub.number_of_edges() / (len(nodes) * (len(nodes) - 1))
    obs = phi(G)
    rng = np.random.default_rng(seed)
    rand = []
    for _ in range(n_rand):
        R = G.copy()
        try:
            nx.double_edge_swap(R, nswap=4 * R.number_of_edges(), max_tries=100 * R.number_of_edges(),
                                seed=int(rng.integers(1 << 30)))
        except nx.NetworkXException:
            pass
        rand.append(phi(R))
    return obs / np.nanmean(rand) if np.nanmean(rand) > 0 else np.nan


def analyse(ref):
    import networkx as nx
    from analysis.score import score

    rec = load_run(ref)
    n = rec.manifest["config"]["num_agents"]
    W = agent_matrix(rec.messages, n)
    tot = W.sum()
    row = dict(arm=ref.arm, model=ref.model, n=n, seed=ref.seed, citations=int(tot))
    if tot < 10:
        return row, None
    indeg, outdeg = W.sum(0), W.sum(1)
    A = W + W.T
    lam, vec = np.linalg.eigh(A)
    o = np.argsort(-np.abs(lam))
    theta = np.abs(vec[:, o[0]])
    row.update(gini_in=gini(indeg), gini_out=gini(outdeg), gini_theta=gini(theta), lam2_lam1=abs(lam[o[1]] / lam[o[0]]))
    # SCORE, K = 2: core = the cluster cited more per agent
    try:
        fit = score(A, 2)
        lab = fit.labels
        ok = lab >= 0
        per = [indeg[lab == c].mean() if (lab == c).any() else -1 for c in (0, 1)]
        core = lab == int(np.argmax(per))
        per_cite = W[~core & ok][:, core].sum() / max(1, W[~core & ok].sum())
        row.update(core_share=core.sum() / n, core_cites_share=indeg[core].sum() / tot, periphery_to_core=per_cite,
                   core_to_core=W[core][:, core].sum() / max(1, W[core].sum()))
    except ValueError:
        core = None
    # SVD of the directed W: hubs u_1, authorities v_1
    U, s, Vt = np.linalg.svd(W)
    u1, v1 = np.abs(U[:, 0]), np.abs(Vt[0])
    row.update(rank1_share=s[0] ** 2 / (s ** 2).sum(), hub_auth_corr=float(np.corrcoef(u1, v1)[0, 1]),
               gini_hub=gini(u1), gini_auth=gini(v1), inout_spearman=float(
                   np.corrcoef(np.argsort(np.argsort(indeg)), np.argsort(np.argsort(outdeg)))[0, 1]))
    # k-core and rich club on the undirected binary network
    G = nx.Graph()
    G.add_nodes_from(range(n))
    ii, jj = np.nonzero(np.triu(A, 1))
    G.add_edges_from(zip(ii.tolist(), jj.tolist()))
    G.remove_edges_from(nx.selfloop_edges(G))
    cn = nx.core_number(G)
    kmax = max(cn.values())
    deg = np.array([d for _, d in G.degree()])
    row.update(kmax=kmax, kcore_share=sum(v == kmax for v in cn.values()) / n,
               rich_club=rich_club_norm(G, int(np.quantile(deg, 0.75)), seed=ref.seed))
    md = rec.manifest["task"]["metadata"]
    shard = np.array([a % md["shards"]["num_shards"] for a in range(n)]) if md.get("shards") else np.zeros(n, int)
    return row, dict(u1=u1, v1=v1, indeg=indeg, outdeg=outdeg, core=core, shard=shard)


def main():
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    rows, detail = [], {}
    for ref in audit_runs(ARMS):
        r, d = analyse(ref)
        rows.append(r)
        if d is not None:
            detail[(ref.arm, ref.n, ref.seed)] = d
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("arm", "model", "n", "seed"), k))
    with open(OUT / "core_periphery.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    cols = ["core_share", "core_cites_share", "periphery_to_core", "core_to_core", "rank1_share", "lam2_lam1",
            "gini_in", "gini_theta", "hub_auth_corr", "inout_spearman", "kcore_share", "kmax", "rich_club"]
    print("arm/N (runs): " + "  ".join(cols))
    groups = sorted({(r["arm"], r["n"]) for r in rows if "gini_in" in r}, key=lambda t: (ARMS.index(t[0]), t[1]))
    summ = {}
    for arm, N in groups:
        sel = [r for r in rows if r["arm"] == arm and r["n"] == N and "gini_in" in r]
        vals = {c: np.nanmean([r.get(c, np.nan) for r in sel]) for c in cols}
        summ[(arm, N)] = (len(sel), vals)
        print(f"  {arm:15s} N={N:3d} ({len(sel)}): " + "  ".join(f"{c}={vals[c]:.2f}" for c in cols))

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
    for mdl, arm in (("qwen", "qwen_sd"), ("opus", "opus_sd"), ("hydrogen", "hydrogen_sd"), ("sonnet", "sonnet_sd"),
                     ("haiku", "haiku_sd")):
        pts = sorted((N, v) for (a, N), (k, v) in summ.items() if a == arm)
        if not pts:
            continue
        Ns = [p[0] for p in pts]
        kw = dict(marker="o", color=MODEL_COLOR[mdl], label=MODEL_NAME[mdl])
        axes[0].plot(Ns, [p[1]["core_share"] for p in pts], **kw)
        axes[1].plot(Ns, [p[1]["core_cites_share"] for p in pts], **kw)
        axes[2].plot(Ns, [p[1]["rich_club"] for p in pts], **kw)
    for ax, t, yl in ((axes[0], "SCORE (K = 2) core: share of agents", "share of agents in the core"),
                      (axes[1], "...and its share of citations received", "share of citations"),
                      (axes[2], "Rich club among the top quarter of degrees", "normalized rich-club coefficient")):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("number of agents")
        ax.set_title(t, fontsize=10)
        ax.set_ylabel(yl)
    axes[2].axhline(1, color="k", lw=0.6, ls=":")
    axes[0].legend(fontsize=8)
    ax = axes[3]
    for mdl, arm, mk in (("qwen", "qwen_sd", "o"), ("opus", "opus_sd", "^")):
        d = detail.get((arm, 64, 0)) or next((v for (a, N, s), v in detail.items() if a == arm and N == 64), None)
        if d is None:
            continue
        ax.scatter(d["outdeg"], d["indeg"], s=14, marker=mk, color=MODEL_COLOR[mdl], alpha=0.7,
                   label=f"{MODEL_NAME[mdl]}, one run")
    ax.set_xlabel("citations given (hub role)")
    ax.set_ylabel("citations received (authority role)")
    ax.set_title("Directed roles, N = 64 (one seed each)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "a3_core_periphery")


if __name__ == "__main__":
    main()
