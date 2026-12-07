"""T4: a PCA of whole runs.

Each run with a shared store becomes one row of network statistics, and PCA (Lecture 1; Lecture 7's PCA step) is run on
the standardized rows across the three tasks: the contradiction audit (every arm with a store), Silo-Bench (shared-store
runs with N >= 5 of every model, II-17 left out as docs/data.md, Section 3, explains), and PhantomWiki (the store-on runs).

Then (i) spectral clustering of runs, i.e. k-means on the leading principal components (Lecture 6), is compared with
model and task by the adjusted Rand index, and (ii) each lever's share of each component's variance (eta squared of a
one-way ANOVA: model, task family, log N, ranking boost) says which lever moves the network most.

Statistics per run (agents: W from scripts/analysis/run_data.py; messages: the citation DAG):
  density, reciprocity          share of ordered agent pairs linked; share of links returned
  gini_in                       Gini of citations received by agents
  top1_msg_share                share of citations taken by the top 1% of messages
  cites_per_msg, citing_share   message citations per message; share of messages citing another message
  cites_per_showing             citations per search showing of another agent's message
  log_depth                     log of the longest chain of messages citing one another
  rank1_share, lam2_lam1        sigma_1^2 / sum sigma^2 of W; second over first eigenvalue of W + W'
  clustering                    global clustering coefficient of the undirected agent graph
  audience                      distinct agents shown each message (mean)
  msgs_per_agent, searches_per_agent

  PYTHONPATH=src .venv/bin/python scripts/analysis/run_pca.py
"""
from __future__ import annotations

import csv
import re

import numpy as np

from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, agent_matrix, audit_runs, gini, load_run, msg_refs, savefig

SILO = {"silo_qwen27b_medium": "qwen", "silo_gptoss": "gptoss", "silo_qwen": "qwen9b", "silo_opus_medium": "opus",
        "silo_hydrogen_medium": "hydrogen", "silo_qwen27b_medium_alpha0": "qwen"}
PW = {"pw_on_qwen27": "qwen", "pw_on_opus": "opus"}
FEATS = ["density", "reciprocity", "gini_in", "top1_msg_share", "cites_per_msg", "citing_share", "cites_per_showing",
         "log_depth", "rank1_share", "lam2_lam1", "clustering", "audience", "msgs_per_agent", "searches_per_agent"]


def stats(path):
    rec = load_run(path)
    n = rec.manifest["config"]["num_agents"]
    msgs = rec.messages
    if len(msgs) < 5:
        return None
    W = agent_matrix(msgs, n)
    B = (W > 0).astype(float)
    tot = W.sum()
    author = {m["msg_id"]: m["author"] for m in msgs}
    indeg_msg = {}
    depth = {}
    citing = 0
    for m in sorted(msgs, key=lambda m: m["msg_id"]):
        refs = [r for r in msg_refs(m) if r in author]
        depth[m["msg_id"]] = 1 + max((depth.get(r, 1) for r in refs), default=0)
        if any(author[r] != m["author"] for r in refs):
            citing += 1
        for r in refs:
            if author[r] != m["author"]:
                indeg_msg[r] = indeg_msg.get(r, 0) + 1
    mi = np.array(sorted(indeg_msg.values(), reverse=True)) if indeg_msg else np.zeros(1)
    E = rec.exposures
    s = E.op == "search"
    auth_arr = np.array([author.get(int(j), -1) for j in E.msg[s]])
    showings = int((auth_arr != E.agent[s]).sum())
    aud = {}
    for a, j in zip(E.agent[E.op != "publish"].tolist(), E.msg[E.op != "publish"].tolist()):
        if author.get(j, a) != a:
            aud.setdefault(j, set()).add(a)
    A = W + W.T
    lam = np.sort(np.abs(np.linalg.eigvalsh(A)))[::-1]
    sv = np.linalg.svd(W, compute_uv=False)
    Bs = ((A > 0) & ~np.eye(n, dtype=bool)).astype(float)
    tri = np.trace(Bs @ Bs @ Bs)
    deg = Bs.sum(1)
    wedges = (deg * (deg - 1)).sum()
    nsearch = sum(1 for o in rec.ops if o.get("op") == "search")
    return dict(
        density=B.sum() / (n * (n - 1)), reciprocity=(B * B.T).sum() / max(1, B.sum()),
        gini_in=gini(W.sum(0)) if tot else np.nan,
        top1_msg_share=mi[: max(1, len(msgs) // 100)].sum() / max(1, mi.sum()),
        cites_per_msg=tot / len(msgs), citing_share=citing / len(msgs),
        cites_per_showing=tot / max(1, showings), log_depth=np.log(max(depth.values())),
        rank1_share=(sv[0] ** 2 / (sv ** 2).sum()) if tot else np.nan,
        lam2_lam1=(lam[1] / lam[0]) if tot else np.nan,
        clustering=tri / wedges if wedges else 0.0,
        audience=np.mean([len(v) for v in aud.values()]) if aud else 0.0,
        msgs_per_agent=len(msgs) / n, searches_per_agent=nsearch / n,
        alpha=rec.manifest["ranker"].get("alpha", np.nan), n=n)


def collect():
    rows = []
    for ref in audit_runs():
        if ref.arm.endswith("_off"):
            continue  # no store
        st = stats(ref.path)
        if st:
            rows.append(dict(task="audit", case=ref.arm, model=ref.model, seed=ref.seed, run=ref.path.name, **st))
    for exp, mdl in {**SILO, **PW}.items():
        for d in sorted((HUB / exp).glob("*_shared_*")):
            if not (d / "eval.json").exists():
                continue
            if exp in SILO:
                m = re.match(r"silo_(.+?)_N(\d+)_", d.name)
                case, N = m.group(1), int(m.group(2))
                if case == "II-17" or N < 5:
                    continue
                task = "silo"
            else:
                case, task = "phantomwiki", "phantomwiki"
            st = stats(d)
            if st:
                rows.append(dict(task=task, case=case, model=mdl, seed=int(d.name.rsplit("_s", 1)[1]), run=f"{exp}/{d.name}", **st))
    return rows


def eta2(y, groups):
    groups = np.asarray(groups)
    tot = ((y - y.mean()) ** 2).sum()
    within = sum(((y[groups == g] - y[groups == g].mean()) ** 2).sum() for g in np.unique(groups))
    return 1 - within / tot


def main():
    import matplotlib.pyplot as plt
    from analysis.network import adjusted_rand_index
    from analysis.score import kmeans

    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / "run_stats.csv"
    if cache.exists():
        rows = list(csv.DictReader(open(cache)))
        for r in rows:
            for k in FEATS + ["alpha", "n", "seed"]:
                r[k] = float(r[k])
    else:
        rows = collect()
        with open(cache, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    X = np.array([[r[k] for k in FEATS] for r in rows], float)
    keep = ~np.isnan(X).any(1)
    rows = [r for r, k in zip(rows, keep) if k]
    X = X[keep]
    Z = (X - X.mean(0)) / X.std(0)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    var = s ** 2 / (s ** 2).sum()
    pcs = U * s
    print(f"{len(rows)} runs: audit {sum(r['task']=='audit' for r in rows)}, Silo-Bench {sum(r['task']=='silo' for r in rows)},"
          f" PhantomWiki {sum(r['task']=='phantomwiki' for r in rows)}")
    print("variance explained by PC1..5: " + " ".join(f"{v:.2f}" for v in var[:5]))
    for c in range(3):
        o = np.argsort(-np.abs(Vt[c]))
        print(f"PC{c+1} loadings: " + ", ".join(f"{FEATS[j]} {Vt[c, j]:+.2f}" for j in o[:6]))
    model = np.array([r["model"] for r in rows])
    task = np.array([r["task"] for r in rows])
    logn = np.array([f"N{int(r['n'])}" for r in rows])
    boost = np.array(["on" if r["alpha"] > 0 else "off" for r in rows])
    print("\nShare of each component's variance explained by one lever at a time (eta^2)")
    for c in range(3):
        print(f"  PC{c+1}: " + "  ".join(f"{nm} {eta2(pcs[:, c], g):.2f}" for nm, g in
                                       (("model", model), ("task", task), ("N", logn), ("boost", boost))))
    for name, sel in (("Silo-Bench only", task == "silo"), ("audit only", task == "audit")):
        print(f"  {name}, PC1: " + "  ".join(f"{nm} {eta2(pcs[sel, 0], g[sel]):.2f}" for nm, g in
                                              (("model", model), ("case", np.array([r['case'] for r in rows])),
                                               ("N", logn), ("boost", boost))))
    for K, truth, nm in ((3, task, "task"), (len(set(model)), model, "model")):
        lab, _ = kmeans(pcs[:, :3], K, seed=0, n_init=20)
        print(f"Spectral clustering (k-means on PC1-3, K = {K}) against {nm}: ARI {adjusted_rand_index(lab, truth):.2f}")
    # size-adjusted PCA: remove log N and its square from every statistic within each task family, then PCA again
    ln = np.log2([r["n"] for r in rows])
    R = np.empty_like(Z)
    for t in np.unique(task):
        sel = task == t
        D = np.c_[np.ones(sel.sum()), ln[sel], ln[sel] ** 2]
        beta, *_ = np.linalg.lstsq(D, Z[sel], rcond=None)
        R[sel] = Z[sel] - D @ beta
    R = R / R.std(0)
    Ur, sr, Vtr = np.linalg.svd(R, full_matrices=False)
    varr = sr ** 2 / (sr ** 2).sum()
    pcr = Ur * sr
    print("\nSize-adjusted PCA (log N and its square removed within each task): variance PC1..3 "
          + " ".join(f"{v:.2f}" for v in varr[:3]))
    for c in range(2):
        o = np.argsort(-np.abs(Vtr[c]))
        print(f"  PC{c+1} loadings: " + ", ".join(f"{FEATS[j]} {Vtr[c, j]:+.2f}" for j in o[:6]))
        print(f"  PC{c+1} eta^2: " + "  ".join(f"{nm} {eta2(pcr[:, c], g):.2f}" for nm, g in
                                            (("model", model), ("task", task), ("boost", boost))))
    for name, sel in (("Silo-Bench", task == "silo"), ("audit", task == "audit")):
        print(f"  {name} only, size-adjusted PC1 eta^2: " + "  ".join(
            f"{nm} {eta2(pcr[sel, 0], g[sel]):.2f}" for nm, g in
            (("model", model), ("case", np.array([r['case'] for r in rows])), ("boost", boost))))
    lab, _ = kmeans(pcr[:, :3], len(set(model)), seed=0, n_init=20)
    print(f"  spectral clustering on size-adjusted PC1-3 against model: ARI {adjusted_rand_index(lab, model):.2f}")
    print("  mean size-adjusted PC1 by model: " + "  ".join(
        f"{MODEL_NAME[m]} {pcr[model == m, 0].mean():+.2f}" for m in sorted(set(model))))

    with open(OUT / "run_pca_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "case", "model", "n", "alpha", "seed", "run", "PC1", "PC2", "PC3"])
        for r, p in zip(rows, pcs):
            w.writerow([r["task"], r["case"], r["model"], int(r["n"]), r["alpha"], int(r["seed"]), r["run"], *np.round(p[:3], 4)])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    markers = {"audit": "o", "silo": "^", "phantomwiki": "*"}
    for mdl in sorted(set(model)):
        for t in markers:
            sel = (model == mdl) & (task == t)
            if sel.any():
                ax.scatter(pcs[sel, 0], pcs[sel, 1], s=60 if t == "phantomwiki" else 16, marker=markers[t],
                           color=MODEL_COLOR[mdl], alpha=0.75, edgecolor="k" if t == "phantomwiki" else "none", lw=0.5)
    sc = np.abs(pcs[:, :2]).max() * 0.9
    for j, f in enumerate(FEATS):
        ax.arrow(0, 0, Vt[0, j] * sc, Vt[1, j] * sc, color="#444", width=0.004, head_width=0.08, alpha=0.6)
        ax.text(Vt[0, j] * sc * 1.08, Vt[1, j] * sc * 1.08, f, fontsize=7, color="#222", ha="center")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=MODEL_COLOR[m], label=MODEL_NAME[m]) for m in sorted(set(model))]
    h += [Line2D([], [], marker=mk, ls="", color="grey", label={"audit": "audit", "silo": "Silo-Bench",
                                                                  "phantomwiki": "PhantomWiki"}[t]) for t, mk in markers.items()]
    ax.legend(handles=h, fontsize=8, loc="best")
    ax.set_xlabel(f"PC1 ({var[0]:.0%})")
    ax.set_ylabel(f"PC2 ({var[1]:.0%})")
    ax.set_title(f"PCA of {len(rows)} runs by their network statistics (biplot)")
    ax = axes[1]
    levers = (("model", model), ("task", task), ("N", logn), ("boost", boost))
    M = np.array([[eta2(pcs[:, c], g) for nm, g in levers] for c in range(3)])
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(len(levers)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10, color="k" if M[i, j] < 0.6 else "w")
    ax.set_xticks(range(len(levers)), [nm for nm, _ in levers])
    ax.set_yticks(range(3), [f"PC{c+1} ({var[c]:.0%})" for c in range(3)])
    ax.set_title("Which lever moves each component (η², one lever at a time)")
    fig.tight_layout()
    savefig(fig, "a4_run_pca")


if __name__ == "__main__":
    main()
