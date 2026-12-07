"""The Signed-Quadrilateral test of one community against several.

Jin, Ke and Luo, "Optimal adaptivity of signed-polygon statistics for network
testing" (equations 1.8, 1.11, 2.19 and 2.20, and Theorem 1.1 for the matrix form).
The course uses it before splitting a network further (Lec 10 supplement, slide 17).

    eta = A 1 / sqrt(1' A 1),   A~ = A - eta eta',
    Q = sum over distinct i1, i2, i3, i4 of A~_i1i2 A~_i2i3 A~_i3i4 A~_i4i1,
    psi = (Q - 2 (||eta||^2 - 1)^2) / sqrt(8 (||eta||^2 - 1)^4),

and psi is N(0, 1) under the null of a DCMM with K = 1, rejecting when it is large.

That limit is for many nodes and independent edges whose variance is their mean. Our
networks have 16 to 256 agents and are built from citation counts, so each test here
can also take its null distribution from simulation under the fitted null:

``sgnq_test``            a symmetric network, edges 0/1 or Poisson counts.
``sgnq_directed_test``   agent-by-agent citation counts W, whose null of one community
                         is W_ab ~ Poisson(u_a v_b), made symmetric as asked.
``sgnq_cocitation_test`` the co-citation networks of ``analysis.arrays.cocitation``,
                         whose null keeps how many agents each message cites and draws
                         which ones in proportion to how often each is cited.

In the rehearsal (``ext_sgnq``, ``ext_who``) the second holds its level and finds two
or four domains among 16 agents. The first, applied to W + W' with its normal
p-value, rejects almost always when there is one community and agents are cited
unequally. The third holds its level on direct draws and not on the scripted store,
where chance overlap in the questions agents write on is enough for it to reject.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse, stats

from analysis.arrays import symmetrize

__all__ = [
    "SgnQResult",
    "sgnq_cocitation_test",
    "sgnq_directed_test",
    "sgnq_statistic",
    "sgnq_test",
    "signed_quadrilateral",
]


@dataclass(frozen=True)
class SgnQResult:
    Q: float
    psi: float
    p_normal: float  # P(N(0, 1) >= psi)
    p_value: float  # from simulation if it was asked for, else p_normal
    n_sim: int
    n_nodes: int


def signed_quadrilateral(A: np.ndarray) -> tuple[float, float]:
    """(Q, ||eta||^2) for a symmetric matrix with a zero diagonal (Theorem 1.1)."""
    A = np.asarray(A, dtype=np.float64)
    total = float(A.sum())
    if total <= 0:
        raise ValueError("the network has no edges")
    eta = A.sum(axis=1) / np.sqrt(total)
    At = A - np.outer(eta, eta)
    A2 = At @ At
    A3 = A2 @ At
    d = np.diag(At)
    sq = At * At
    Q = (
        np.trace(A2 @ A2)
        - 4.0 * float(d @ np.diag(A3))
        + 8.0 * float((d * d) @ np.diag(A2))
        - 6.0 * float((d**4).sum())
        - 2.0 * float((np.diag(A2) ** 2).sum())
        + 2.0 * float(d @ sq @ d)
        + float((sq * sq).sum())
    )
    return float(Q), float(eta @ eta)


def sgnq_statistic(A: np.ndarray) -> tuple[float, float]:
    """(psi, Q) of equation 2.19."""
    Q, norm2 = signed_quadrilateral(A)
    scale = (norm2 - 1.0) ** 2
    if scale <= 0:
        raise ValueError("the network is too sparse for the SgnQ normalisation")
    return float((Q - 2.0 * scale) / (np.sqrt(8.0) * scale)), Q


def _p_from_null(psi: float, null: np.ndarray) -> float:
    null = null[np.isfinite(null)]
    return float((1 + np.sum(null >= psi)) / (len(null) + 1))


def sgnq_test(A: np.ndarray | sparse.spmatrix, *, n_sim: int = 0, family: str = "poisson", seed: int = 0) -> SgnQResult:
    """SgnQ for a symmetric network.

    With ``n_sim`` the p-value comes from networks drawn under the fitted null
    eta eta', with edges Poisson (``family="poisson"``, for counts) or 0/1
    (``family="bernoulli"``). Without it the p-value is the normal one.
    """
    M = np.asarray(A.toarray() if sparse.issparse(A) else A, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1] or not np.allclose(M, M.T):
        raise ValueError("the network must be a symmetric matrix")
    M = M - np.diag(np.diag(M))
    psi, Q = sgnq_statistic(M)
    p_normal = float(stats.norm.sf(psi))
    if n_sim <= 0:
        return SgnQResult(Q=Q, psi=psi, p_normal=p_normal, p_value=p_normal, n_sim=0, n_nodes=M.shape[0])
    if family not in ("poisson", "bernoulli"):
        raise ValueError(f"family must be 'poisson' or 'bernoulli', got {family!r}")
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    eta = M.sum(axis=1) / np.sqrt(M.sum())
    mean = np.outer(eta, eta)
    iu = np.triu_indices(n, 1)
    null = np.full(n_sim, np.nan)
    for b in range(n_sim):
        draw = rng.poisson(mean[iu]) if family == "poisson" else (rng.random(len(iu[0])) < np.minimum(mean[iu], 1.0))
        S = np.zeros((n, n))
        S[iu] = draw
        S = S + S.T
        try:
            null[b] = sgnq_statistic(S)[0]
        except ValueError:
            continue
    return SgnQResult(Q=Q, psi=psi, p_normal=p_normal, p_value=_p_from_null(psi, null), n_sim=n_sim, n_nodes=n)


def _quasi_independence(W: np.ndarray, n_iter: int = 200) -> np.ndarray:
    """The fitted means u_a v_b off the diagonal, by iterative proportional fitting."""
    n = W.shape[0]
    off = ~np.eye(n, dtype=bool)
    rows, cols = (W * off).sum(axis=1), (W * off).sum(axis=0)
    u, v = np.ones(n), np.ones(n)
    for _ in range(n_iter):
        denom = (off * v[None, :]).sum(axis=1)
        u_new = np.where(denom > 0, rows / np.where(denom > 0, denom, 1.0), 0.0)
        denom = (off * u_new[:, None]).sum(axis=0)
        v_new = np.where(denom > 0, cols / np.where(denom > 0, denom, 1.0), 0.0)
        done = np.allclose(u_new, u, rtol=1e-10, atol=1e-12) and np.allclose(v_new, v, rtol=1e-10, atol=1e-12)
        u, v = u_new, v_new
        if done:
            break
    return np.outer(u, v) * off


def sgnq_directed_test(W: np.ndarray, *, how: str = "geometric", n_sim: int = 500, seed: int = 0) -> SgnQResult:
    """SgnQ for directed citation counts between agents, W[a, b] = times a cites b.

    One community means W_ab ~ Poisson(u_a v_b) off the diagonal, with u how much a
    cites and v how much b is cited. W is made symmetric by ``how`` (see
    ``analysis.arrays.symmetrize``) and psi is compared with its values on draws from
    the fitted null, made symmetric the same way. The normal p-value is reported too,
    but W + W' has rank two under this null when u and v differ, so only the simulated
    one can be trusted.
    """
    W = np.asarray(W, dtype=np.float64)
    psi, Q = sgnq_statistic(symmetrize(W, how=how))
    mean = _quasi_independence(W)
    rng = np.random.default_rng(seed)
    null = np.full(n_sim, np.nan)
    for b in range(n_sim):
        try:
            null[b] = sgnq_statistic(symmetrize(rng.poisson(mean).astype(np.float64), how=how))[0]
        except ValueError:
            continue
    return SgnQResult(Q=Q, psi=psi, p_normal=float(stats.norm.sf(psi)), p_value=_p_from_null(psi, null), n_sim=n_sim, n_nodes=W.shape[0])


def sgnq_cocitation_test(
    cites: sparse.spmatrix,
    author: np.ndarray,
    n_agents: int,
    *,
    kind: str = "citee",
    n_sim: int = 500,
    seed: int = 0,
) -> SgnQResult:
    """SgnQ for a co-citation network, with its null drawn at the level of messages.

    For ``kind="citee"`` a message that cites m agents cites, under the null, m agents
    drawn without replacement in proportion to how many messages cite each, never its
    own author. For ``kind="citer"`` the same holds for the agents that cite a message.
    The network is rebuilt from each draw, so the dependence among its weights, which
    the normal limit ignores, is in the null distribution.
    """
    a = np.asarray(author, dtype=np.int64)
    M = len(a)
    A = sparse.csr_matrix(cites, dtype=np.float64)
    by_author = sparse.csr_matrix((np.ones(M), (np.arange(M), a)), shape=(M, n_agents))
    if kind == "citee":
        B = (A @ by_author).toarray()
    elif kind == "citer":
        B = (A.T @ by_author).toarray()
    else:
        raise ValueError(f"kind must be 'citee' or 'citer', got {kind!r}")
    B[np.arange(M), a] = 0.0
    B = (B > 0).astype(np.float64)

    def network(Bm: np.ndarray) -> np.ndarray:
        C = Bm.T @ Bm
        np.fill_diagonal(C, 0.0)
        return C

    psi, Q = sgnq_statistic(network(B))
    size = B.sum(axis=1).astype(np.int64)
    rows = np.flatnonzero(size >= 2)  # a row with one agent adds nothing off the diagonal
    popularity = B.sum(axis=0)
    with np.errstate(divide="ignore"):
        log_w = np.where(popularity > 0, np.log(np.where(popularity > 0, popularity, 1.0)), -np.inf)
    base = np.broadcast_to(log_w, (len(rows), n_agents)).copy()
    base[np.arange(len(rows)), a[rows]] = -np.inf
    take = size[rows]
    rng = np.random.default_rng(seed)
    null = np.full(n_sim, np.nan)
    for b in range(n_sim):
        keys = base + rng.gumbel(size=base.shape)
        rank = np.argsort(np.argsort(-keys, axis=1), axis=1)
        draw = (rank < take[:, None]) & np.isfinite(base)
        try:
            null[b] = sgnq_statistic(network(draw.astype(np.float64)))[0]
        except ValueError:
            continue
    return SgnQResult(Q=Q, psi=psi, p_normal=float(stats.norm.sf(psi)), p_value=_p_from_null(psi, null), n_sim=n_sim, n_nodes=n_agents)
