"""Does Mixed-SCORE on who cites whom recover the agents' known topic memberships? (audit topic mode)

In topic mode (`--audit-topics`) each agent holds one topic block (membership 1 on it) or two (1/2 on each), and
eval.json records that membership. This fits Mixed-SCORE (Lec 10) with K = the number of blocks to the agents'
citation network A = W + W', where W[i, j] counts citations from agent i's messages to agent j's, aligns the
estimated communities to the blocks by the permutation that minimizes the error, and reports:

  - the mean L1 error between estimated and known memberships, against a null that permutes the known memberships
    over agents (the alignment is redone for each draw, so the null pays the same optimism);
  - the mean largest membership of pure agents and of mixed agents (the estimate should be purer for pure agents);
  - the share of citations between agents that share a block, against the share if citing ignored blocks.

  PYTHONPATH=src .venv/bin/python scripts/analysis/topic_memberships.py RUN_DIR [RUN_DIR ...] [--null 1000]
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from analysis import score as score_tools


def load(run: Path) -> tuple[np.ndarray, np.ndarray]:
    ev = json.loads((run / "eval.json").read_text())["evaluation"]
    member = ev["shards"]["agent_membership"]
    n = json.loads((run / "manifest.json").read_text())["config"]["num_agents"]
    truth = np.array([member[f"agent_{a}"] for a in range(n)], dtype=float)
    msgs = [json.loads(line) for line in open(run / "messages.jsonl")]
    author = {m["msg_id"]: m["author"] for m in msgs}
    W = np.zeros((n, n))
    for m in msgs:
        for r in m.get("msg_refs") or []:
            b = author.get(int(str(r).replace("Message", "")))
            if b is not None and b != m["author"]:
                W[m["author"], b] += 1
    return W, truth


def aligned_error(est: np.ndarray, truth: np.ndarray) -> float:
    """Mean L1 error after the best matching of estimated communities to blocks."""
    k = truth.shape[1]
    return min(float(np.abs(est[:, list(p)] - truth).sum(axis=1).mean()) for p in itertools.permutations(range(k)))


def analyse(run: Path, draws: int, rng: np.random.Generator) -> dict:
    W, truth = load(run)
    n, k = truth.shape
    A = W + W.T
    keep = score_tools.giant_component(A)
    sub, t = A[np.ix_(keep, keep)], truth[keep]
    fit = score_tools.mixed_score(sub, k, vertex_method="auto", seed=0, eigen="largest")
    est = fit.memberships
    err = aligned_error(est, t)
    null = np.array([aligned_error(est, t[rng.permutation(len(t))]) for _ in range(draws)])
    pure = t.max(axis=1) == 1.0
    share = (truth @ truth.T > 0).astype(float)
    np.fill_diagonal(share, 0)
    within = float((W * share).sum() / W.sum()) if W.sum() else float("nan")
    expected = float(share.sum() / (n * (n - 1)))
    return {
        "run": str(run),
        "agents": n,
        "in_giant_component": int(len(keep)),
        "citations": int(W.sum()),
        "membership_l1_error": round(err, 3),
        "null_mean": round(float(null.mean()), 3),
        "null_p": round(float((1 + (null <= err).sum()) / (1 + draws)), 4),
        "purity_pure_agents": round(float(est[pure].max(axis=1).mean()), 3),
        "purity_mixed_agents": round(float(est[~pure].max(axis=1).mean()), 3),
        "share_citations_within_shared_block": round(within, 3),
        "share_expected": round(expected, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--null", type=int, default=1000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    for run in args.runs:
        print(json.dumps(analyse(run, args.null, rng)))


if __name__ == "__main__":
    main()
