"""Detectability of the planted shards in who cites whom, against the signal-to-noise ratio of the course's theory.

In the sharded audit the design plants a partition, the shards, whose effect on citations we can measure. For each
sharded run this fits the directed degree-corrected block model with the shards as its groups (as in
residual_structure.py), takes the symmetric mean Omega = M + M', and reports:

  snr_2 = |lambda_2(Omega)| / sqrt(lambda_1(Omega))   what SgnQ's power depends on (Jin, Ke and Luo);
  snr_K = |lambda_K(Omega)| / sqrt(lambda_1(Omega))   what exact recovery by SCORE needs, K the number of shards;

beside the outcomes: SgnQ's p (the production directed test), SCORE's adjusted Rand index against the shards (K =
number of shards, on W + W' over the giant component) with a permutation p, and the share of citations within a shard.
The fitted Omega uses the true shards, so the SNR is an oracle quantity, the one the theory is stated in.

  PYTHONPATH=src .venv/bin/python scripts/analysis/detectability.py RUN_DIR [RUN_DIR ...] [--out FILE.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from residual_structure import citations, fit_dcbm  # noqa: E402

from analysis import score as score_tools  # noqa: E402
from analysis.network import adjusted_rand_index  # noqa: E402
from analysis.sgnq import sgnq_directed_test  # noqa: E402


def row(run: Path, n_perm: int, rng: np.random.Generator) -> dict | None:
    if not (run / "eval.json").exists():
        return None
    W, shards = citations(run)
    if shards is None:
        return None
    man = json.loads((run / "manifest.json").read_text())
    n, K = W.shape[0], int(shards.max()) + 1
    out: dict = {
        "run": f"{run.parent.name}/{run.name}",
        "model": man["agents"]["model"] if isinstance(man.get("agents"), dict) else "",
        "n": n,
        "shards": K,
        "seed": man["config"]["seed"],
        "citations": int(W.sum()),
        "citations_per_agent": round(float(W.sum() / n), 2),
    }
    Om = fit_dcbm(W, shards)
    Om = Om + Om.T
    ev = np.sort(np.linalg.eigvalsh(Om))[::-1]
    lam = ev[np.argsort(-np.abs(ev))]  # by absolute value, largest first
    out["snr_2"] = round(float(abs(lam[1]) / np.sqrt(abs(lam[0]))), 3)
    out["snr_K"] = round(float(abs(lam[K - 1]) / np.sqrt(abs(lam[0]))), 3) if K <= n else None
    share_same = (shards[:, None] == shards[None, :]) & ~np.eye(n, dtype=bool)
    out["within_shard_share"] = round(float(W[share_same].sum() / W.sum()), 3) if W.sum() else None
    out["within_shard_expected"] = round(float(share_same.sum() / (n * (n - 1))), 3)
    try:
        out["sgnq_p"] = round(sgnq_directed_test(W, n_sim=300, seed=0).p_value, 4)
    except ValueError:
        out["sgnq_p"] = None
    A = W + W.T
    keep = score_tools.giant_component(A)
    out["giant_component"] = int(len(keep))
    if len(keep) > K:
        labels = score_tools.score(A[np.ix_(keep, keep)], K, seed=0, eigen="largest").labels
        truth = shards[keep]
        ari = adjusted_rand_index(labels, truth)
        null = np.array([adjusted_rand_index(labels, rng.permutation(truth)) for _ in range(n_perm)])
        out["score_ari"] = round(float(ari), 3)
        out["score_ari_p"] = round(float((1 + (null >= ari).sum()) / (1 + n_perm)), 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--perm", type=int, default=500)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = [r for run in args.runs if (r := row(run, args.perm, rng)) is not None]
    for r in rows:
        print(json.dumps(r))
    if args.out and rows:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
