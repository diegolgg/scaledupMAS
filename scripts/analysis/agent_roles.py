"""Roles, not groups: what SCORE returns on W + W' when the eigenvalues are chosen by size, as the course does.

Under one community with citing unrelated to being cited, W + W' has mean u v' + v u', whose eigenvalue second in size
is negative with eigenvector proportional to u/|u| - v/|v|, an agent's citing minus its being cited. SCORE with the
K = 2 eigenvalues largest in absolute value (Lec 9, slide 39) then splits agents by role, into those who are mostly
cited and those who mostly cite, whereas with the K largest eigenvalues (`eigen="largest"`, the project's rule) it
looks for assortative groups, the slices. For each sharded run this reports, under each rule, the two groups SCORE
returns: their sizes, the share of all citations between agents that the smaller group receives and gives, the share
of right reports it wrote, and the adjusted Rand index of the split against the planted slices.

    PYTHONPATH=src .venv/bin/python scripts/analysis/agent_roles.py --pool POOL [--arms opus_sd hydrogen_sd qwen_sd] --out out/roles
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosstask import inventory, kinds, load_run  # noqa: E402
from directed_structure import ari  # noqa: E402

from analysis.arrays import agent_matrix  # noqa: E402
from analysis.score import giant_component, score  # noqa: E402


def one_run(entry: dict[str, Any]) -> dict[str, Any] | None:
    rec, run = load_run(entry)
    N = run.n_agents
    W = agent_matrix(run.cites, run.author, N)
    np.fill_diagonal(W, 0)
    if W.sum() < 50:
        return None
    S = W + W.T
    keep = giant_component(S)
    given, received = W.sum(1), W.sum(0)
    kind = np.array([k or "" for k in kinds("audit", run)])
    right = run.judged() & run.right if run.right is not None else np.zeros(run.n_messages, dtype=bool)
    reports = np.bincount(run.author[(kind == "report") & right], minlength=N).astype(float)
    slices = (rec.eval["evaluation"].get("shards") or {}).get("agent_shard")
    g = np.array([slices[f"agent_{a}"] for a in range(N)]) if slices else None
    lam = np.linalg.eigvalsh(S)
    by_size = lam[np.argsort(-np.abs(lam))]
    row: dict[str, Any] = {"arm": entry["arm"], "model": entry["model"], "n": N, "seed": entry["seed"],
                           "second_eigenvalue_over_first": round(float(by_size[1] / by_size[0]), 2),
                           "top_tenth_received": round(float(np.sort(received)[::-1][: N // 10].sum() / received.sum()), 3),
                           "top_tenth_given": round(float(np.sort(given)[::-1][: N // 10].sum() / given.sum()), 3)}
    for rule in ("absolute", "largest"):
        labels = np.full(N, -1)
        labels[keep] = score(S[np.ix_(keep, keep)], 2, seed=0, eigen=rule).labels
        a, b = labels == 0, labels == 1
        small = a if a.sum() <= b.sum() else b  # the smaller group
        row.update({
            f"{rule}_small": int(small.sum()), f"{rule}_large": int((labels >= 0).sum() - small.sum()),
            f"{rule}_small_received": round(float(received[small].sum() / received.sum()), 3),
            f"{rule}_small_given": round(float(given[small].sum() / given.sum()), 3),
            f"{rule}_small_reports": round(float(reports[small].sum() / reports.sum()), 3) if reports.sum() else "",
            f"{rule}_ari_slices": round(ari(labels[keep], g[keep]), 3) if g is not None else "",
        })
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--arms", nargs="*", default=["opus_sd", "hydrogen_sd", "qwen_sd"])
    ap.add_argument("--min-n", type=int, default=64)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [r for e in inventory(args.pool, [], []) if e["arm"] in args.arms and e["n"] >= args.min_n and (r := one_run(e)) is not None]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
