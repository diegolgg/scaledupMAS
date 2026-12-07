"""Is there community structure in who cites whom beyond what the design's partition explains?

In the sharded audit the communities SgnQ finds are largely the shards (who holds what), and in topic mode the
holding sets are the topics by construction. Structure the design imposes says little about the agents. This tests
for structure left over once the design is accounted for, by SgnQ with a K-group null in place of its one-community
null (the goodness-of-fit idea behind StGoF, Jin, Ke, Luo and Wang, with the groups given by the design instead of
estimated):

  null    W_ab ~ Poisson(u_a v_b B[g(a), g(b)]) off the diagonal, a directed degree-corrected block model whose
          groups g are the design's (shards, or topic holding sets), fitted by iterative proportional fitting;
  stat    Q, the signed quadrilateral of (W + W') - (M + M'), with M the fitted means;
  p       from networks drawn under the fitted null and refitted, so that the fitting is paid for.

With one group this is the one-community test of `analysis.sgnq.sgnq_directed_test` on W + W', which is reported
beside it (`k1`), so that the drop from k1 to the design's groups shows how much of the structure the design explains.

  PYTHONPATH=src .venv/bin/python scripts/analysis/residual_structure.py RUN_DIR [RUN_DIR ...] [--sim 300]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def citations(run: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """W[a, b] = citations from a's messages to b's (a != b), and each agent's design group, or None if unsharded."""
    n = json.loads((run / "manifest.json").read_text())["config"]["num_agents"]
    msgs = [json.loads(line) for line in open(run / "messages.jsonl")]
    author = {m["msg_id"]: m["author"] for m in msgs}
    W = np.zeros((n, n))
    for m in msgs:
        for r in m.get("msg_refs") or []:
            b = author.get(int(str(r).replace("Message", "")))
            if b is not None and b != m["author"]:
                W[m["author"], b] += 1
    shards = json.loads((run / "eval.json").read_text())["evaluation"].get("shards")
    groups = None if not shards else np.array([shards["agent_shard"][f"agent_{a}"] for a in range(n)])
    return W, groups


def exposures(run: Path, n: int) -> np.ndarray:
    """E[a, b] = times agent a was shown a message of agent b by a search or a visit (a != b)."""
    import csv

    author = {m["msg_id"]: m["author"] for m in map(json.loads, open(run / "messages.jsonl"))}
    E = np.zeros((n, n))
    for row in csv.DictReader(open(run / "exposures.csv")):
        if row["op"] in ("search", "visit"):
            a, b = int(row["agent"]), author.get(int(row["msg"]))
            if b is not None and b != a:
                E[a, b] += 1
    return E


def fit_dcbm(W: np.ndarray, g: np.ndarray, n_iter: int = 300, offset: np.ndarray | None = None) -> np.ndarray:
    """Poisson MLE of u_a v_b B[g(a), g(b)] (times offset[a, b] if given) off the diagonal, by iterative
    proportional fitting. With the exposure offset, a pair never shown to each other has mean zero."""
    n = W.shape[0]
    off = (~np.eye(n, dtype=bool)) * (1.0 if offset is None else offset)
    K = int(g.max()) + 1
    G = np.eye(K)[g]  # n x K indicator
    rows, cols, blocks = W.sum(1), W.sum(0), G.T @ W @ G
    u, v, B = np.ones(n), np.ones(n), np.ones((K, K))
    for _ in range(n_iter):
        Bg = B[g][:, g] * off
        u = rows / np.maximum((Bg * v[None, :]).sum(1), 1e-300)
        v = cols / np.maximum((Bg * u[:, None]).sum(0), 1e-300)
        uv = np.outer(u, v) * off
        B = np.where(blocks > 0, blocks / np.maximum(G.T @ uv @ G, 1e-300), 0.0)
    return np.outer(u, v) * B[g][:, g] * off


def quad(At: np.ndarray) -> float:
    """Sum over distinct i1..i4 of At_i1i2 At_i2i3 At_i3i4 At_i4i1, for a symmetric At (as in analysis.sgnq)."""
    A2 = At @ At
    A3 = A2 @ At
    d = np.diag(At)
    sq = At * At
    return float(
        np.trace(A2 @ A2)
        - 4.0 * float(d @ np.diag(A3))
        + 8.0 * float((d * d) @ np.diag(A2))
        - 6.0 * float((d**4).sum())
        - 2.0 * float((np.diag(A2) ** 2).sum())
        + 2.0 * float(d @ sq @ d)
        + float((sq * sq).sum())
    )


def residual_q(W: np.ndarray, g: np.ndarray) -> float:
    M = fit_dcbm(W, g)
    R = (W + W.T) - (M + M.T)
    np.fill_diagonal(R, 0.0)
    return quad(R)


def test(W: np.ndarray, g: np.ndarray, n_sim: int, rng: np.random.Generator, binary: bool = False) -> dict:
    q = residual_q(W, g)
    M = fit_dcbm(W, g)
    if binary:  # edges 0/1, drawn as Bernoulli with the fitted means capped at 1
        draw = lambda: (rng.random(M.shape) < np.minimum(M, 1.0)).astype(float)  # noqa: E731
    else:
        draw = lambda: rng.poisson(M).astype(float)  # noqa: E731
    null = np.array([residual_q(draw(), g) for _ in range(n_sim)])
    return {
        "groups": int(g.max()) + 1,
        "z": round(float((q - null.mean()) / null.std()), 2),
        "p": round(float((1 + (null >= q).sum()) / (1 + n_sim)), 4),
    }


def test_sgnq(
    W: np.ndarray, g: np.ndarray, n_sim: int, rng: np.random.Generator, offset: np.ndarray | None = None
) -> dict:
    """The production directed SgnQ (`analysis.sgnq.sgnq_directed_test`: psi of sqrt(W o W'), Poisson null), with
    the null widened from one community to the design's groups. With one group it is that test exactly."""
    from analysis.arrays import symmetrize
    from analysis.sgnq import sgnq_statistic

    psi = sgnq_statistic(symmetrize(W, how="geometric"))[0]
    M = fit_dcbm(W, g, offset=offset)
    null = []
    for _ in range(n_sim):
        try:
            null.append(sgnq_statistic(symmetrize(rng.poisson(M).astype(float), how="geometric"))[0])
        except ValueError:
            continue
    null = np.array(null)
    return {
        "groups": int(g.max()) + 1,
        "psi": round(float(psi), 2),
        "z": round(float((psi - null.mean()) / null.std()), 2),
        "p": round(float((1 + (null >= psi).sum()) / (1 + len(null))), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--sim", type=int, default=300)
    ap.add_argument(
        "--exposure",
        action="store_true",
        help="Also test who cites whom given who saw whom: the null's means are multiplied by how often a was shown "
        "b's messages (exposures.csv), so only structure beyond exposure counts. Also tests the exposure network.",
    )
    ap.add_argument("--stat", choices=["sgnq", "residual"], default="sgnq", help="sgnq: the production statistic with "
                    "the design's groups as its null (default); residual: Q of (W + W') minus its fit, which also "
                    "picks up reciprocity and hubs.")
    ap.add_argument(
        "--binary",
        action="store_true",
        help="Count an edge once however often a cites b, with a Bernoulli null. Citation counts are bursty (one agent "
        "citing one hub message many times), which a Poisson null takes for structure.",
    )
    args = ap.parse_args()
    for run in args.runs:
        if not (run / "eval.json").exists():
            continue  # still running
        rng = np.random.default_rng(0)
        W, groups = citations(run)
        if args.binary:
            W = (W > 0).astype(float)
        out = {"run": f"{run.parent.name}/{run.name}", "agents": W.shape[0], "citations": int(W.sum())}
        if args.stat == "sgnq" and not (np.minimum(W, W.T) > 0).any():
            out["too_sparse"] = "no pair of agents cites each other, so sqrt(W o W') has no edges"
            print(json.dumps(out))
            continue
        if args.stat == "sgnq":
            one = np.zeros(W.shape[0], dtype=int)
            out["k1"] = test_sgnq(W, one, args.sim, rng)
            if groups is not None:
                out["design"] = test_sgnq(W, groups, args.sim, rng)
            if args.exposure:
                E = exposures(run, W.shape[0])
                out["exposure_links"] = int((E > 0).sum())
                out["exposure_net_k1"] = test_sgnq(E, one, args.sim, rng)  # structure in who saw whom itself
                out["given_exposure"] = test_sgnq(W, one, args.sim, rng, offset=E)
                if groups is not None:
                    out["given_exposure_and_design"] = test_sgnq(W, groups, args.sim, rng, offset=E)
        else:
            out["k1"] = test(W, np.zeros(W.shape[0], dtype=int), args.sim, rng, args.binary)
            if groups is not None:
                out["design"] = test(W, groups, args.sim, rng, args.binary)
        print(json.dumps(out))


if __name__ == "__main__":
    main()
