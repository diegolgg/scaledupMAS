"""How much of the information partition can be read off the citation network? Semi-supervised shard recovery with
AngleMin (Jiang and Ke 2023; Lec 11). (T20).

On the sharded audit, agent a holds shard a mod 8. The question "do citations follow the shards?" was answered before
with separate tests per model (C-series, T11). This puts every model on one scale, a prediction accuracy: reveal the shard
of 30% of the agents at random, and predict the rest from the citation network alone.

  AngleMin      for an unlabelled agent i and shard k, the angle between A_i (its row of the agent network) and the sum of
                the rows of the labelled agents in shard k; predict the shard with the smallest angle. A = W + W' (citation
                counts, both directions; the rows have length n, so unlabelled agents' links are used too). An agent
                with no links, or whose row is orthogonal to every shard's sum, gets a random guess.
  neighbour vote  as a simpler baseline: the shard that receives the most of i's links to labelled agents.

200 random reveals per run; accuracy on the unlabelled agents. Chance is not exactly 1/8 when some shard has no labelled
agent, so the same is done with the shard labels shuffled across agents (the null), and we report accuracy, the null, and
kappa = (accuracy - null) / (1 - null). Qwen's unsharded runs (qwen_d), scored against a mod 8, are a placebo.
Silo-Bench has no shared partition (every agent holds its own data), so this is an audit-only analysis.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/shard_recovery.py
"""
from __future__ import annotations

import csv

import numpy as np

from run_data import MODEL_COLOR, MODEL_NAME, OUT, agent_matrix, audit_runs, load_run, savefig

RNG = np.random.default_rng(0)
ARMS = [("qwen_sd", (16, 32, 64, 128)), ("qwen_sd_alpha0", (64, 128)), ("qwen_d", (64,)), ("opus_sd", (32, 64)),
        ("hydrogen_sd", (64,)), ("sonnet_sd", (64,))]
REVEAL, REPS = 0.3, 200


def predict(A, y, lab, K):
    n = len(A)
    unl = np.where(~lab)[0]
    S = np.zeros((K, n))
    for k in range(K):
        S[k] = A[lab & (y == k)].sum(0)
    norms_s = np.linalg.norm(S, axis=1)
    R = A[unl]
    norms_r = np.linalg.norm(R, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (R @ S.T) / (norms_r[:, None] * norms_s[None, :])
    cos[~np.isfinite(cos)] = -2  # a shard with no labelled agent, or an agent with no links
    ang = np.where(cos > -2, np.arccos(np.clip(cos, -1, 1)), np.inf)
    best = ang.min(1)
    guess = RNG.integers(0, K, len(unl))
    p_angle = np.where(np.isfinite(best) & (best < np.pi / 2 - 1e-12), ang.argmin(1), guess)
    # neighbour vote among labelled agents
    V = np.zeros((len(unl), K))
    for k in range(K):
        V[:, k] = A[np.ix_(unl, np.where(lab & (y == k))[0])].sum(1)
    p_vote = np.where(V.max(1) > 0, V.argmax(1), guess)
    return (p_angle == y[unl]).mean(), (p_vote == y[unl]).mean()


def run_scores(W, y, K):
    n = len(W)
    A = W + W.T
    acc = np.zeros((REPS, 4))
    for r in range(REPS):
        lab = np.zeros(n, bool)
        lab[RNG.choice(n, max(1, int(round(REVEAL * n))), replace=False)] = True
        a1, v1 = predict(A, y, lab, K)
        ys = RNG.permutation(y)
        a0, v0 = predict(A, ys, lab, K)
        acc[r] = a1, v1, a0, v0
    return acc.mean(0)


def main():
    import matplotlib.pyplot as plt
    rows = []
    print(f"Shard recovery from the citation network, {int(REVEAL * 100)}% of agents labelled, {REPS} reveals a run "
          "(mean over runs; s.d. over runs in brackets)")
    for arm, Ns in ARMS:
        for N in Ns:
            R = []
            for ref in audit_runs([arm], n=N):
                rec = load_run(ref)
                n = rec.manifest["config"]["num_agents"]
                sh = rec.manifest["task"]["metadata"].get("shards")
                K = sh["num_shards"] if sh else 8
                R.append(run_scores(agent_matrix(rec.messages, n), np.arange(n) % K, K))
            if not R:
                continue
            R = np.array(R)
            m, s = R.mean(0), R.std(0)
            kap = (R[:, 0] - R[:, 2]) / (1 - R[:, 2])
            kv = (R[:, 1] - R[:, 3]) / (1 - R[:, 3])
            label = f"{MODEL_NAME[arm.split('_')[0]]}{' boost off' if 'alpha0' in arm else ''}{' unsharded (placebo)' if arm == 'qwen_d' else ''}"
            print(f"  {label:32s} N={N:3d} ({len(R)} runs): AngleMin {m[0]:.3f} ({s[0]:.3f}), null {m[2]:.3f}, kappa "
                  f"{kap.mean():.2f} ({kap.std():.2f}) | neighbour vote {m[1]:.3f}, null {m[3]:.3f}, kappa {kv.mean():.2f}")
            rows.append(dict(group=label, arm=arm, N=N, runs=len(R), anglemin=m[0], anglemin_sd=s[0], null=m[2],
                             kappa=kap.mean(), kappa_sd=kap.std(), vote=m[1], vote_null=m[3], vote_kappa=kv.mean()))
    with open(OUT / "shard_recovery.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for arm, Ns in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        mdl = arm.split("_")[0]
        ax.errorbar([r["N"] for r in rs], [r["kappa"] for r in rs], yerr=[r["kappa_sd"] for r in rs], marker="o",
                    capsize=3, color=MODEL_COLOR[mdl], ls="--" if "alpha0" in arm else ":" if arm == "qwen_d" else "-",
                    label=rs[0]["group"])
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128], ["16", "32", "64", "128"])
    ax.minorticks_off()
    ax.set_xlabel("N agents")
    ax.set_ylabel("kappa: shard accuracy above the shuffled-label null")
    ax.set_title("Audit: predicting an agent's shard from citations, 30% of shards revealed (AngleMin)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a20_shard_recovery")


if __name__ == "__main__":
    main()
