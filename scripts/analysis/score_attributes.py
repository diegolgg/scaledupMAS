"""Do what agents write and whom they cite carry the same groups? SCORE with node attributes (Ji and Jin 2016; Lec 11).
(T21).

C5 found, at the level of messages, that subject lives in the text and the shard structure in the citations. This asks the
same question at the level of agents, and combines the two sources as the lecture's method does. Per audit run (N = 64;
Qwen also at 128), with K = 8, the number of shards:

  citations       SCORE on A = W + W' (giant component);
  text            k-means on the leading K left singular vectors of X, each agent's pooled word counts (sub_task + artifact
                  of all its messages; stopwords out, words in at least two agents, the 1,500 most frequent; rows scaled
                  to proportions). Two versions: all words, and with snippet and message ids and every number removed,
                  since the ids name the documents an agent read and so its shard directly;
  combined        SCORE with node attributes, k-means on [R, tau H] (analysis.score.score_with_attributes; tau sets the two
                  blocks to equal variance), with the id-free text.

Each clustering is compared, by adjusted Rand index (ARI; 0 = chance, 1 = identical), with the design's shards (agent a
holds shard a mod 8) and with each agent's main project (the project most of its single-project messages are about; a
weak label, since an agent's main project covers only about a third of its messages), and the citation and text
clusterings are compared with each other. Qwen's unsharded runs, scored against a mod 8, are a placebo.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/score_attributes.py
"""
from __future__ import annotations

import csv
import re
from collections import Counter

import numpy as np

from analysis.network import _text_counts, adjusted_rand_index
from analysis.score import kmeans, score, score_with_attributes
from run_data import MODEL_NAME, OUT, agent_matrix, audit_runs, load_run, savefig

ARMS = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("qwen_d", 64), ("opus_sd", 64), ("hydrogen_sd", 64),
        ("sonnet_sd", 64)]
K = 8
IDS = re.compile(r"\b(snippet|message|msg)[\s_#-]*\d+\b|\d+", re.I)


def ari_on(lab, truth):
    ok = lab >= 0
    return adjusted_rand_index(lab[ok], truth[ok]) if ok.sum() > K else np.nan


def text_clusters(X):
    P = X / np.maximum(X.sum(1, keepdims=True), 1)
    U, _, _ = np.linalg.svd(P, full_matrices=False)
    lab, _ = kmeans(U[:, :K], K, seed=0, n_init=10)
    return lab


def one_run(rec):
    n = rec.manifest["config"]["num_agents"]
    sh = rec.manifest["task"]["metadata"].get("shards")
    shard = np.arange(n) % (sh["num_shards"] if sh else 8)
    docs, docs_clean, proj = [""] * n, [""] * n, np.full(n, -1)
    pc = [Counter() for _ in range(n)]
    for m in rec.messages:
        t = f"{m.get('sub_task') or ''} {m.get('artifact') or ''}"
        docs[m["author"]] += " " + t
        docs_clean[m["author"]] += " " + IDS.sub(" ", t)
        d = m["labels"].get("domain")
        if d not in (None, "mixed"):
            pc[m["author"]][d] += 1
    names = sorted({d for c in pc for d in c})
    for a in range(n):
        if pc[a]:
            proj[a] = names.index(pc[a].most_common(1)[0][0])
    A = agent_matrix(rec.messages, n)
    A = A + A.T
    _, X = _text_counts(docs, max_vocab=1500, min_df=2)
    _, Xc = _text_counts(docs_clean, max_vocab=1500, min_df=2)
    out = {}
    try:
        f = score(A, K)
        cite = f.labels
        out["giant"] = len(f.nodes) / n
    except ValueError:
        cite = np.full(n, -1)
        out["giant"] = np.nan
    text = text_clusters(X)
    textc = text_clusters(Xc)
    try:
        comb = score_with_attributes(A, Xc / np.maximum(Xc.sum(1, keepdims=True), 1), K).labels
    except ValueError:
        comb = np.full(n, -1)
    for name, lab in (("citations", cite), ("text, all words", text), ("text, ids removed", textc), ("combined", comb)):
        out[f"{name}|shard"] = ari_on(lab, shard)
        pm = proj >= 0
        out[f"{name}|project"] = ari_on(np.where(pm, lab, -1), np.where(pm, proj, -1))
    both = cite >= 0
    out["citations vs text"] = adjusted_rand_index(cite[both], textc[both]) if both.sum() > K else np.nan
    out["main_project_share"] = float(np.mean([max(c.values()) / sum(c.values()) for c in pc if c]))
    return out


def main():
    import matplotlib.pyplot as plt
    rows = []
    METHODS = ["citations", "text, all words", "text, ids removed", "combined"]
    print("ARI of agent clusterings (K = 8) with the shards and with each agent's main project; mean over runs (s.d.)")
    for arm, N in ARMS:
        R = [one_run(load_run(ref)) for ref in audit_runs([arm], n=N)]
        if not R:
            continue
        mean = lambda k: (float(np.nanmean([r[k] for r in R])), float(np.nanstd([r[k] for r in R])))  # noqa: E731
        label = (f"{MODEL_NAME[arm.split('_')[0]]}{' boost off' if 'alpha0' in arm else ''}"
                 f"{' unsharded (placebo)' if arm == 'qwen_d' else ''} N={N}")
        row = dict(group=label, arm=arm, N=N, runs=len(R), giant=mean("giant")[0],
                   main_project_share=mean("main_project_share")[0], cite_vs_text=mean("citations vs text")[0])
        parts = []
        for m in METHODS:
            s, p = mean(f"{m}|shard"), mean(f"{m}|project")
            row[f"{m} shard"], row[f"{m} shard sd"], row[f"{m} project"] = s[0], s[1], p[0]
            parts.append(f"{m}: shard {s[0]:.2f} ({s[1]:.2f}), project {p[0]:.2f}")
        print(f"  {label:34s} ({len(R)} runs; giant component {row['giant']:.0%}): " + " | ".join(parts)
              + f" | citations vs id-free text {row['cite_vs_text']:.2f}")
        rows.append(row)
    with open(OUT / "score_attributes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3), sharey=True)
    cols = dict(zip(METHODS, ["#0d47a1", "#bdbdbd", "#ff8f00", "#2e7d32"]))
    for ax, tgt in ((axes[0], "shard"), (axes[1], "project")):
        for i, r in enumerate(rows):
            for k, m in enumerate(METHODS):
                ax.bar(i + (k - 1.5) * 0.2, r[f"{m} {tgt}"], 0.2, color=cols[m], label=m if i == 0 else None)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(rows)), [r["group"].replace(" N=", "\nN=") for r in rows], fontsize=6.5)
        ax.set_title(f"Agent clusters (K = 8) against the {'design shards' if tgt == 'shard' else 'agents’ main project'}",
                     fontsize=10)
    axes[0].set_ylabel("adjusted Rand index")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a21_score_attributes")


if __name__ == "__main__":
    main()
