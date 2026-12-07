"""Does a directed model recover the planted shards better than SCORE on W + W'?

The course's tools take an undirected network. Ours is directed, and an agent's citing and being cited are nearly
unrelated (Spearman about 0 in the audit, `scripts/analysis/assumption_checks.py`), so W + W' has mean u v' + v u' under one
community, which is not the rank-one theta theta' of the DCMM. The literature's answer is to keep the direction:

  D-SCORE    Ji and Jin (2016, AoAS 10(4), Section 5.1): SVD of the 0/1 matrix A, entrywise ratios of the left and of the
             right singular vectors to the leading one, clipped at log n; k-means on the nodes that have both (N1 and
             N2, the giant components of the citer network AA' and the citee network A'A), nodes with one side only
             placed by the nearest centre in that side's ratios, the rest by the majority of their neighbours.
  D-SCORE-a  Wang, Liang and Ji (2020, JMLR 21(153), Algorithm 3): the same k-means on the nodes that have both, and
             every other node attached to the group it shares most edges with.
  rD-SCORE2  Wang, Liang and Ji (Algorithm 5 with q = 2), which they call "almost the same as" DI-SIM: SVD of the
             regularized L = (O + tau)^-1/2 A (P + tau)^-1/2 with tau the mean degree, rows of the left and of the
             right singular vectors scaled to unit length, k-means on the two side by side.
  DI-SIM     Rohe, Qin and Yu (2016, PNAS 113(45)): the same L and row scaling, but k-means on the 2n stacked rows, so
             that every node gets a sending and a receiving group, which may differ.

Each is run on the 0/1 matrix, as its paper does, and rD-SCORE2 and DI-SIM also on the counts. The yardstick is the
partition the design planted (the shards, or in the topic design the holding sets), by adjusted Rand index over the
agents with any citation between agents; an agent a method cannot place counts as a group of its own. SCORE on W + W'
is the production choice (`findings.py`, `detectability.py`), with the K largest eigenvalues. Three other undirected
networks of the same agents are scored too: sqrt(W o W'), which keeps only pairs that cite each other and is what SgnQ
is run on, and the two co-citation networks of MADStat (`analysis.arrays.cocitation`), in which two agents are linked
when a third cites both (`score_cocited`) or when both cite a third (`score_cociting`).

The script also reports the sign of the eigenvalue of W + W' that is second in magnitude. Under one community with
citing unrelated to being cited that eigenvalue is u'v - |u||v| < 0, so taking the K largest eigenvalues, as
`analysis.score` does with eigen="largest", leaves the asymmetry out of SCORE's eigenvectors.

    PYTHONPATH=src .venv/bin/python scripts/analysis/directed_structure.py --pool POOL --out out/directed
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosstask import inventory, load_run  # noqa: E402

from analysis.score import giant_component, kmeans, score  # noqa: E402


def ari(a: np.ndarray, b: np.ndarray) -> float:
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    t = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(t, (ai, bi), 1)
    c = lambda x: x * (x - 1) / 2  # noqa: E731
    s, sa, sb, n = c(t).sum(), c(t.sum(1)).sum(), c(t.sum(0)).sum(), t.sum()
    e = sa * sb / c(n) if n > 1 else 0.0
    top = (sa + sb) / 2 - e
    return float((s - e) / top) if top else 0.0


def _largest_component(G: np.ndarray) -> np.ndarray:
    """Mask of the largest connected component among the nodes with an edge in G."""
    has = G.sum(1) > 0
    _, lab = connected_components(G > 0, directed=False)
    if not has.any():
        return has
    big = np.bincount(lab[has]).argmax()
    return (lab == big) & has


def _weak_giant(A: np.ndarray) -> np.ndarray:
    _, lab = connected_components((A + A.T) > 0, directed=False)
    return np.flatnonzero(lab == np.bincount(lab).argmax())


def _attach(labels: np.ndarray, A: np.ndarray, K: int) -> np.ndarray:
    """Give each unplaced node the group it shares most edges with (A_ij + A_ji), placed nodes first."""
    S = A + A.T
    labels = labels.copy()
    for _ in range(len(labels)):
        todo = np.flatnonzero(labels < 0)
        if not len(todo):
            break
        votes = np.array([[S[i, labels == c].sum() for c in range(K)] for i in todo])
        best = votes.max(1)
        if best.max() <= 0:
            break
        i = int(np.argmax(best))
        labels[todo[i]] = int(votes[i].argmax())
    return labels


def dscore(W: np.ndarray, K: int, *, attach: bool = False, seed: int = 0) -> np.ndarray:
    """D-SCORE on the 0/1 matrix (Ji and Jin 2016), or with attachment (Wang, Liang and Ji 2020, Algorithm 3)."""
    n_all = W.shape[0]
    keep = _weak_giant((W > 0).astype(float))
    A = (W[np.ix_(keep, keep)] > 0).astype(float)
    n = len(keep)
    U, _, Vt = np.linalg.svd(A)
    U, V = U[:, :K], Vt[:K].T
    N1 = _largest_component(A @ A.T - np.diag(np.diag(A @ A.T)))
    N2 = _largest_component(A.T @ A - np.diag(np.diag(A.T @ A)))
    T = np.log(n)

    def ratios(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        R = np.zeros((n, K - 1))
        ok = mask & (np.abs(X[:, 0]) > 1e-12)
        R[ok] = np.clip(X[ok, 1:] / X[ok, :1], -T, T)
        return R

    Rl, Rr = ratios(U, N1), ratios(V, N2)
    both = N1 & N2
    labels = np.full(n, -1)
    if both.sum() > K:
        lab, _ = kmeans(np.hstack([Rl[both], Rr[both]]), K, seed=seed)
        labels[both] = lab
        if not attach:
            for mask, R in ((N1 & ~N2, Rl), (N2 & ~N1, Rr)):
                cent = np.array([R[both][lab == c].mean(0) if (lab == c).any() else np.full(K - 1, np.inf) for c in range(K)])
                if mask.any():
                    labels[mask] = ((R[mask][:, None, :] - cent[None, :, :]) ** 2).sum(-1).argmin(1)
        labels = _attach(labels, A, K)
    out = np.full(n_all, -1)
    out[keep] = labels
    return out


def _regularized_svd(W: np.ndarray, K: int, binary: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keep = _weak_giant((W > 0).astype(float))
    A = W[np.ix_(keep, keep)].astype(float)
    if binary:
        A = (A > 0).astype(float)
    o, p = A.sum(1), A.sum(0)
    tau = A.sum() / len(keep)
    L = A / np.sqrt(o + tau)[:, None] / np.sqrt(p + tau)[None, :]
    U, _, Vt = np.linalg.svd(L)
    unit = lambda X: X / np.sqrt((X**2).sum(1, keepdims=True) + 1e-10)  # noqa: E731
    return keep, unit(U[:, :K]), unit(Vt[:K].T), o, p


def rdscore2(W: np.ndarray, K: int, *, binary: bool = True, seed: int = 0) -> np.ndarray:
    keep, XL, XR, _, _ = _regularized_svd(W, K, binary)
    out = np.full(W.shape[0], -1)
    out[keep] = kmeans(np.hstack([XL, XR]), K, seed=seed)[0]
    return out


def disim(W: np.ndarray, K: int, *, binary: bool = True, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """DI-SIM's sending and receiving groups; a node that sends nothing has no sending group, and likewise."""
    keep, XL, XR, o, p = _regularized_svd(W, K, binary)
    send, recv = o > 0, p > 0
    lab, _ = kmeans(np.vstack([XL[send], XR[recv]]), K, seed=seed)
    n = W.shape[0]
    s, r = np.full(n, -1), np.full(n, -1)
    s[keep[send]] = lab[: send.sum()]
    r[keep[recv]] = lab[send.sum() :]
    return s, r


def score_sum(W: np.ndarray, K: int, seed: int = 0, S: np.ndarray | None = None) -> np.ndarray:
    """SCORE on W + W', or on another symmetric network S of the same agents."""
    S = W + W.T if S is None else S
    keep = giant_component(S)
    out = np.full(W.shape[0], -1)
    if len(keep) > K:
        out[keep] = score(S[np.ix_(keep, keep)], K, seed=seed, eigen="largest").labels
    return out


def one_run(entry: dict[str, Any]) -> dict[str, Any] | None:
    from analysis.arrays import agent_matrix

    ev = json.loads((entry["path"] / "eval.json").read_text())["evaluation"]
    shards = (ev.get("shards") or {}).get("agent_shard")
    if not shards:
        return None
    _, run = load_run(entry)
    N = run.n_agents
    g = np.array([shards[f"agent_{a}"] for a in range(N)])
    K = int(g.max()) + 1
    W = agent_matrix(run.cites, run.author, N)
    np.fill_diagonal(W, 0)
    if W.sum() < 20:
        return None
    active = (W.sum(0) + W.sum(1)) > 0
    ind, outd = W.sum(0), W.sum(1)
    lam = np.linalg.eigvalsh(W + W.T)
    by_size = lam[np.argsort(-np.abs(lam))]
    u, v = outd, ind
    row: dict[str, Any] = {
        "arm": entry["arm"], "model": entry["model"], "n": N, "seed": entry["seed"], "groups": K, "citations": int(W.sum()),
        "no_out": int((outd == 0).sum()), "no_in": int((ind == 0).sum()),
        "second_eigenvalue_over_first": round(float(by_size[1] / by_size[0]), 3),
        "rank_one_prediction": round(float((u @ v - np.linalg.norm(u) * np.linalg.norm(v)) / (u @ v + np.linalg.norm(u) * np.linalg.norm(v))), 3),
    }
    send, recv = disim(W, K)
    send_c, recv_c = disim(W, K, binary=False)
    from analysis.arrays import cocitation

    methods = {
        "score_sum": score_sum(W, K), "score_mutual": score_sum(W, K, S=np.sqrt(W * W.T)),
        "score_cocited": score_sum(W, K, S=cocitation(run.cites, run.author, N, kind="citee")),
        "score_cociting": score_sum(W, K, S=cocitation(run.cites, run.author, N, kind="citer")),
        "dscore": dscore(W, K), "dscore_attach": dscore(W, K, attach=True),
        "rdscore2": rdscore2(W, K), "rdscore2_counts": rdscore2(W, K, binary=False),
        "disim_send": send, "disim_recv": recv, "disim_send_counts": send_c, "disim_recv_counts": recv_c,
    }
    for name, lab in methods.items():
        lab = lab.copy()
        lab[lab < 0] = -1
        row[name] = round(ari(lab[active], g[active]), 4)
        row[f"{name}_placed"] = round(float((lab[active] >= 0).mean()), 3)
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [r for e in inventory(args.pool, [], []) if (r := one_run(e)) is not None]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = ["score_sum", "score_mutual", "score_cocited", "score_cociting", "dscore", "dscore_attach", "rdscore2", "rdscore2_counts", "disim_send", "disim_recv", "disim_send_counts", "disim_recv_counts"]
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        cells.setdefault((r["arm"], r["n"]), []).append(r)
    print(f"ARI against the planted groups, mean over runs\n{'arm':<18}{'N':>4}{'runs':>5} " + " ".join(f"{x[:13]:>13}" for x in names))
    for (arm, n), xs in sorted(cells.items()):
        print(f"{arm:<18}{n:>4}{len(xs):>5} " + " ".join(f"{np.mean([x[k] for x in xs]):>13.3f}" for k in names))
    print(f"{'all runs':<18}{'':>4}{len(rows):>5} " + " ".join(f"{np.mean([x[k] for x in rows]):>13.3f}" for k in names))
    print("\nAgainst SCORE on W + W', paired over runs")
    base = np.array([r["score_sum"] for r in rows])
    for k in names[1:]:
        d = np.array([r[k] for r in rows]) - base
        print(f"  {k:<20} mean difference {d.mean():+.3f}, better in {(d > 0).sum()} of {len(d)} runs, Wilcoxon p = {wilcoxon(d).pvalue:.4f}")
    big = [r for r in rows if r["arm"] in ("qwen_sd", "qwen_sd_alpha0") and r["n"] == 128]
    if big:
        d = np.array([r["rdscore2_counts"] - r["score_sum"] for r in big])
        print(f"  rdscore2_counts at N = 128 (Qwen, alpha 0.3 and 0): mean difference {d.mean():+.3f}, better in {(d > 0).sum()} of {len(d)}")
    neg = np.array([r["second_eigenvalue_over_first"] for r in rows])
    pred = np.array([r["rank_one_prediction"] for r in rows])
    print(f"\nThe eigenvalue of W + W' second in magnitude is negative in {(neg < 0).sum()} of {len(neg)} runs "
          f"(median ratio to the first {np.median(neg):+.2f}; one community with these degrees predicts {np.median(pred):+.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
