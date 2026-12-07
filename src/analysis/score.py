"""SCORE, Mixed-SCORE and simplex vertex hunting, as in Lectures 9 and 10.

Everything here takes a symmetric nonnegative matrix (an adjacency matrix, or the
agent-level count matrix W + W^T) and returns arrays.
Slide references are to the STAT 236 lecture slides, which are not distributed here.

SCORE (Lec 9, slide 18)
    1. K leading eigenvectors of A, ordered by absolute eigenvalue (slide 39).
    2. R = [xi_2 / xi_1, ..., xi_K / xi_1], entrywise.
    3. k-means on the rows of R.

Mixed-SCORE (Lec 10, slides 23 and 24)
    1. The same R.
    2. Vertex hunting on the rows of R.
    3. Barycentric coordinates w_i of r_i in the estimated simplex, truncated at zero
       and renormalised.
    4. b_1(k) = [lambda_1 + v_k' diag(lambda_2..lambda_K) v_k]^(-1/2), then
       pi_i proportional to w_i / b_1.

We always restrict to the giant component (Lec 9, slide 20), where Perron's theorem
makes xi_1 strictly positive and R well defined.

Two extensions, both giving labels and not mixed memberships:

SCORE+ (Jin, Ke and Luo, "Improvements on SCORE, especially for weak signals", section 3.1)
    1. L = (D + delta d_max I)^(-1/2) A (D + delta d_max I)^(-1/2).
    2. Keep K + 1 eigenvectors of L instead of K if 1 - lambda_(K+1) / lambda_K <= t.
    3. R = [eta_2 / eta_1, ...] with eta_k = lambda_k xi_k, then k-means.

SCORE with node attributes (Ji and Jin 2016, as on Lec 11, slide 4)
    k-means on the rows of [R, tau H], with H the first K left singular vectors of
    the attribute matrix X.

Which eigenvectors. The slides take the K eigenvalues largest in absolute value
(Lec 9, slide 39), since a network whose communities avoid themselves carries its
signal in negative eigenvalues. A network has no self-edges, so what is observed is
Omega - diag(Omega) plus noise, and both the missing diagonal and the noise add
negative eigenvalues. For a thousand nodes they are far below the signal. For
sixteen agents with four domains they are as large as it, and the rule then puts
junk among the K eigenvectors. ``eigen="largest"`` takes the K largest eigenvalues
instead, which is right when agents cite within their domains more than across, and
is what the measures of ``analysis.properties`` use. The rehearsal (``ext_eigen``)
compares the two.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

__all__ = [
    "MixedScoreFit",
    "ScoreFit",
    "align_columns",
    "barycentric_coordinates",
    "clustering_error",
    "giant_component",
    "kmeans",
    "knn_denoise",
    "leading_eigenpairs",
    "membership_error",
    "mixed_score",
    "score",
    "score_plus",
    "score_ratios",
    "score_with_attributes",
    "successive_projection",
    "vertex_hunting",
]

_DENSE_EIG_LIMIT = 2500


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------


def _as_symmetric(A: np.ndarray | sparse.spmatrix) -> np.ndarray | sparse.csr_matrix:
    if sparse.issparse(A):
        M = sparse.csr_matrix(A, dtype=np.float64)
        if M.shape[0] != M.shape[1]:
            raise ValueError(f"matrix must be square, got {M.shape}")
        if abs(M - M.T).max() > 1e-9 * max(1.0, abs(M).max()):
            raise ValueError("matrix must be symmetric")
        return M
    M = np.asarray(A, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"matrix must be square, got {M.shape}")
    if not np.allclose(M, M.T, atol=1e-9 * max(1.0, float(np.abs(M).max(initial=0.0)))):
        raise ValueError("matrix must be symmetric")
    return M


def giant_component(A: np.ndarray | sparse.spmatrix) -> np.ndarray:
    """Indices of the largest connected component of the graph with edges where A > 0."""
    M = sparse.csr_matrix(A)
    n = M.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    _, comp = connected_components(M != 0, directed=False)
    sizes = np.bincount(comp)
    return np.flatnonzero(comp == int(np.argmax(sizes))).astype(np.int64)


def leading_eigenpairs(A: np.ndarray | sparse.spmatrix, K: int, *, eigen: str = "absolute") -> tuple[np.ndarray, np.ndarray]:
    """K leading eigenpairs of a symmetric matrix.

    The first is taken to be the Perron pair (largest algebraic eigenvalue), and its
    eigenvector is signed to have a nonnegative sum. The others are the largest in
    absolute value (``eigen="absolute"``, the slides' rule) or the largest
    (``eigen="largest"``). They keep whatever sign the solver returns, which only
    reflects the simplex.
    """
    if eigen not in ("absolute", "largest"):
        raise ValueError(f"eigen must be 'absolute' or 'largest', got {eigen!r}")
    M = _as_symmetric(A)
    n = M.shape[0]
    if not 1 <= K <= n:
        raise ValueError(f"need 1 <= K <= n, got K={K}, n={n}")
    if n <= _DENSE_EIG_LIMIT or K >= n - 1:
        dense = M.toarray() if sparse.issparse(M) else M
        vals, vecs = np.linalg.eigh(dense)
    else:
        v0 = np.full(n, 1.0 / np.sqrt(n))
        # Ask for a few more than K so that the Perron pair is among them.
        k_req = min(n - 2, K + 2)
        vals, vecs = eigsh(sparse.csr_matrix(M), k=k_req, which="LM" if eigen == "absolute" else "LA", v0=v0)
    perron = int(np.argmax(vals))
    rank = -np.abs(vals) if eigen == "absolute" else -vals
    rest = [i for i in np.argsort(rank, kind="stable") if i != perron]
    order = np.array([perron, *rest[: K - 1]], dtype=np.int64)
    lam = vals[order].astype(np.float64)
    xi = vecs[:, order].astype(np.float64).copy()
    if xi[:, 0].sum() < 0:
        xi[:, 0] = -xi[:, 0]
    return lam, xi


def score_ratios(xi: np.ndarray, *, clip: float | None = None) -> np.ndarray:
    """The SCORE matrix R = [xi_2/xi_1, ..., xi_K/xi_1], entrywise (Lec 9, slide 18).

    ``clip`` truncates the entries at +-clip, as Jin (2015) does with clip = log n.
    """
    xi = np.asarray(xi, dtype=np.float64)
    first = xi[:, 0]
    if np.any(first <= 0):
        raise ValueError(
            "xi_1 has nonpositive entries, so the graph is not connected or the matrix "
            "is not nonnegative; restrict to the giant component first"
        )
    R = xi[:, 1:] / first[:, None]
    if clip is not None:
        R = np.clip(R, -clip, clip)
    return R


# ---------------------------------------------------------------------------
# k-means
# ---------------------------------------------------------------------------


def _sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    d = (X * X).sum(axis=1)[:, None] - 2.0 * X @ C.T + (C * C).sum(axis=1)[None, :]
    return np.maximum(d, 0.0)


def kmeans(
    X: np.ndarray,
    k: int,
    *,
    seed: int = 0,
    n_init: int = 10,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd's algorithm with k-means++ starts. Returns (labels, centers)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    n = X.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    rng = np.random.default_rng(seed)
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for _ in range(n_init):
        centers = np.empty((k, X.shape[1]))
        centers[0] = X[rng.integers(n)]
        d2 = _sq_dists(X, centers[:1])[:, 0]
        for c in range(1, k):
            tot = d2.sum()
            pick = rng.integers(n) if tot <= 0 else rng.choice(n, p=d2 / tot)
            centers[c] = X[pick]
            d2 = np.minimum(d2, _sq_dists(X, centers[c : c + 1])[:, 0])
        labels = np.full(n, -1, dtype=np.int64)
        for _ in range(max_iter):
            new = np.argmin(_sq_dists(X, centers), axis=1)
            if np.array_equal(new, labels):
                break
            labels = new
            for c in range(k):
                members = labels == c
                if members.any():
                    centers[c] = X[members].mean(axis=0)
                else:
                    # Reseed an empty cluster at the point farthest from its center.
                    far = int(np.argmax(_sq_dists(X, centers)[np.arange(n), labels]))
                    centers[c] = X[far]
        inertia = float(_sq_dists(X, centers)[np.arange(n), labels].sum())
        if best is None or inertia < best[0] - 1e-12:
            best = (inertia, labels.copy(), centers.copy())
    assert best is not None
    return best[1], best[2]


# ---------------------------------------------------------------------------
# Vertex hunting (Lec 10, slides 32 to 45)
# ---------------------------------------------------------------------------


def successive_projection(X: np.ndarray, K: int) -> np.ndarray:
    """Successive projection (Lec 10, slide 37). Returns the indices of K rows of X.

    At each step the points are projected onto the orthogonal complement of the span
    of the points already chosen, and the one with the largest norm is chosen next.
    The slide states this for points in R^d. A simplex with K vertices in R^(K-1) has
    only K - 1 linearly independent directions, so we run it on the lifted points
    (1, x_i), whose K vertices are linearly independent. The norm is convex, hence
    each step still lands on a vertex in the noiseless case.
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    if not 1 <= K <= n:
        raise ValueError(f"need 1 <= K <= n, got K={K}, n={n}")
    Y = np.hstack([np.ones((n, 1)), X])
    chosen: list[int] = []
    for _ in range(K):
        norms = (Y * Y).sum(axis=1)
        norms[chosen] = -1.0
        j = int(np.argmax(norms))
        chosen.append(j)
        u = Y[j]
        nu = float(np.linalg.norm(u))
        if nu > 1e-12:
            u = u / nu
            Y = Y - np.outer(Y @ u, u)
    return np.array(chosen, dtype=np.int64)


def knn_denoise(X: np.ndarray, *, m: int = 3, n_neighbors: int | None = None, radius: float = 0.05) -> np.ndarray:
    """The KNN denoising step of sketched vertex search (Lec 10, slide 43).

    A point with fewer than ``m`` other points within ``radius`` times the diameter of
    the cloud is removed. Every other point is replaced by the mean of its
    ``n_neighbors`` nearest neighbours, itself included (default n / 10).
    """
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    N = max(1, round(n / 10)) if n_neighbors is None else int(n_neighbors)
    N = min(N, n)
    D = np.sqrt(_sq_dists(X, X))
    diameter = float(D.max())
    close = (D <= radius * diameter).sum(axis=1) - 1
    keep = close >= m
    if keep.sum() == 0:
        return X.copy()
    nearest = np.argsort(D, axis=1, kind="stable")[:, :N]
    return X[nearest].mean(axis=1)[keep]


def vertex_hunting(
    X: np.ndarray,
    K: int,
    *,
    method: str = "sp",
    seed: int = 0,
    n_sketch: int | None = None,
) -> np.ndarray:
    """Estimate the K vertices of the simplex containing the rows of X.

    ``method`` is one of the versions compared on Lec 10, slide 45:

    - ``"sp"``: successive projection on the raw points.
    - ``"svs"``: k-means to L = 10 K centers, then successive projection (SVS*).
    - ``"svs+"``: KNN denoising, then successive projection (SVS+).
    - ``"auto"``: ``"svs+"`` with 200 points or more and ``"sp"`` with fewer. In the
      rehearsal (``score_sizes``) the denoised version is the better one from 256
      nodes up and the worse one at 64, where a tenth of the points is too few to average.

    A denoising step that would leave fewer than K points falls back to ``"sp"``.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    n = X.shape[0]
    if method == "auto":
        method = "svs+" if n >= 200 else "sp"
    if method == "sp":
        return X[successive_projection(X, K)]
    if method == "svs":
        L = 10 * K if n_sketch is None else int(n_sketch)
        if n < 2 * L:
            return X[successive_projection(X, K)]
        _, centers = kmeans(X, L, seed=seed, n_init=3)
        return centers[successive_projection(centers, K)]
    if method == "svs+":
        Y = knn_denoise(X)
        if Y.shape[0] < K or n < 30:
            return X[successive_projection(X, K)]
        return Y[successive_projection(Y, K)]
    raise ValueError(f"unknown vertex hunting method {method!r}")


def barycentric_coordinates(X: np.ndarray, vertices: np.ndarray, *, project: bool = True) -> np.ndarray:
    """Barycentric coordinates of the rows of X in the simplex with the given vertices.

    Solves [1 ... 1; v_1 ... v_K] w = [1; x] (Lec 10, slide 14). With ``project`` the
    negative entries are set to zero and each row renormalised to sum to one, as in
    step 3 of Mixed-SCORE (slide 24).
    """
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(vertices, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if V.ndim == 1:
        V = V[:, None]
    n, K = X.shape[0], V.shape[0]
    lhs = np.vstack([np.ones((1, K)), V.T])
    rhs = np.vstack([np.ones((1, n)), X.T])
    if lhs.shape[0] == lhs.shape[1] and np.linalg.cond(lhs) < 1e12:
        W = np.linalg.solve(lhs, rhs).T
    else:
        W = np.linalg.lstsq(lhs, rhs, rcond=None)[0].T
    if not project:
        return W
    W = np.maximum(W, 0.0)
    sums = W.sum(axis=1, keepdims=True)
    empty = sums[:, 0] <= 1e-12
    if empty.any():
        nearest = np.argmin(_sq_dists(X[empty], V), axis=1)
        W[empty] = 0.0
        W[np.flatnonzero(empty), nearest] = 1.0
        sums = W.sum(axis=1, keepdims=True)
    return W / sums


# ---------------------------------------------------------------------------
# SCORE and Mixed-SCORE
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoreFit:
    """SCORE on the giant component. Nodes outside it have label -1."""

    labels: np.ndarray  # (n,)
    nodes: np.ndarray  # indices of the giant component
    ratios: np.ndarray  # (len(nodes), K - 1)
    eigenvalues: np.ndarray  # (K,)
    eigenvectors: np.ndarray  # (len(nodes), K)


@dataclass(frozen=True)
class MixedScoreFit:
    """Mixed-SCORE on the giant component. Rows outside it are NaN."""

    memberships: np.ndarray  # pi_hat, (n, K)
    weights: np.ndarray  # barycentric w_hat before the b_1 step, (n, K)
    theta: np.ndarray  # degree parameters, (n,)
    P: np.ndarray  # (K, K), unit diagonal
    b1: np.ndarray  # (K,)
    vertices: np.ndarray  # (K, K - 1)
    nodes: np.ndarray
    ratios: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray


def _restrict(A: np.ndarray | sparse.spmatrix, K: int, eigen: str = "absolute") -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    M = _as_symmetric(A)
    n = M.shape[0]
    nodes = giant_component(M)
    if len(nodes) <= K:
        raise ValueError(f"giant component has {len(nodes)} nodes, too few for K={K}")
    sub = M[nodes][:, nodes] if sparse.issparse(M) else M[np.ix_(nodes, nodes)]
    lam, xi = leading_eigenpairs(sub, K, eigen=eigen)
    return nodes, lam, xi, n


def score(
    A: np.ndarray | sparse.spmatrix,
    K: int,
    *,
    clip: float | None | str = "log",
    seed: int = 0,
    n_init: int = 10,
    eigen: str = "absolute",
) -> ScoreFit:
    """SCORE community detection (Lec 9, slide 18).

    ``clip="log"`` truncates the ratios at +-log n as in Jin (2015), which keeps a few
    nodes with tiny xi_1 from dominating k-means. Pass ``None`` for the bare algorithm
    on the slide. ``eigen`` is explained at the top of this module.
    """
    if K < 2:
        raise ValueError("SCORE needs K >= 2")
    nodes, lam, xi, n = _restrict(A, K, eigen)
    bound = float(np.log(len(nodes))) if clip == "log" else clip
    R = score_ratios(xi, clip=bound)
    sub_labels, _ = kmeans(R, K, seed=seed, n_init=n_init)
    labels = np.full(n, -1, dtype=np.int64)
    labels[nodes] = sub_labels
    return ScoreFit(labels=labels, nodes=nodes, ratios=R, eigenvalues=lam, eigenvectors=xi)


def score_plus(
    A: np.ndarray | sparse.spmatrix,
    K: int,
    *,
    delta: float = 0.1,
    t: float = 0.1,
    clip: float | None | str = "log",
    seed: int = 0,
    n_init: int = 10,
    eigen: str = "absolute",
) -> ScoreFit:
    """SCORE+ (Jin, Ke and Luo, section 3.1), with their defaults delta = t = 0.1.

    ``eigenvalues`` and ``eigenvectors`` are those of the regularised Laplacian, and
    have K + 1 columns when the extra eigenvector was kept.
    """
    if K < 2:
        raise ValueError("SCORE+ needs K >= 2")
    M = _as_symmetric(A)
    n = M.shape[0]
    nodes = giant_component(M)
    if len(nodes) <= K + 1:
        raise ValueError(f"giant component has {len(nodes)} nodes, too few for K={K}")
    sub = M[nodes][:, nodes]
    sub = sub.toarray() if sparse.issparse(sub) else sub
    degree = sub.sum(axis=1)
    scale = 1.0 / np.sqrt(degree + delta * float(degree.max()))
    L = scale[:, None] * sub * scale[None, :]
    lam, xi = leading_eigenpairs(L, K + 1, eigen=eigen)
    weak = 1.0 - abs(lam[K]) / abs(lam[K - 1]) <= t
    m = K + 1 if weak else K
    lam, xi = lam[:m], xi[:, :m]
    bound = float(np.log(len(nodes))) if clip == "log" else clip
    R = score_ratios(xi, clip=None) * (lam[1:] / lam[0])[None, :]
    if bound is not None:
        R = np.clip(R, -bound, bound)
    sub_labels, _ = kmeans(R, K, seed=seed, n_init=n_init)
    labels = np.full(n, -1, dtype=np.int64)
    labels[nodes] = sub_labels
    return ScoreFit(labels=labels, nodes=nodes, ratios=R, eigenvalues=lam, eigenvectors=xi)


def score_with_attributes(
    A: np.ndarray | sparse.spmatrix,
    X: np.ndarray | sparse.spmatrix,
    K: int,
    *,
    tau: float | None = None,
    clip: float | None | str = "log",
    seed: int = 0,
    n_init: int = 10,
    eigen: str = "absolute",
) -> ScoreFit:
    """SCORE with node attributes: k-means on [R, tau H] (Ji and Jin 2016; Lec 11, slide 4).

    R is the SCORE matrix of A and H the first K left singular vectors of the
    (nodes x attributes) matrix X. The slide leaves tau as a tuning parameter. With
    ``tau=None`` we take the value at which the two blocks have equal total variance,
    which is our choice and not the slide's. ``ratios`` in the result is [R, tau H].
    """
    if K < 2:
        raise ValueError("SCORE needs K >= 2")
    nodes, lam, xi, n = _restrict(A, K, eigen)
    Xd = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=np.float64)
    if Xd.shape[0] != n:
        raise ValueError("X needs one row per node")
    bound = float(np.log(len(nodes))) if clip == "log" else clip
    R = score_ratios(xi, clip=bound)
    U, _, _ = np.linalg.svd(Xd[nodes], full_matrices=False)
    if U.shape[1] < K:
        raise ValueError(f"X has rank below K={K} on the giant component")
    H = U[:, :K]
    if tau is None:
        spread_r = float(R.var(axis=0).sum())
        spread_h = float(H.var(axis=0).sum())
        tau = float(np.sqrt(spread_r / spread_h)) if spread_h > 0 else 1.0
    Z = np.hstack([R, tau * H])
    sub_labels, _ = kmeans(Z, K, seed=seed, n_init=n_init)
    labels = np.full(n, -1, dtype=np.int64)
    labels[nodes] = sub_labels
    return ScoreFit(labels=labels, nodes=nodes, ratios=Z, eigenvalues=lam, eigenvectors=xi)


def mixed_score(
    A: np.ndarray | sparse.spmatrix,
    K: int,
    *,
    vertex_method: str = "sp",
    clip: float | None = None,
    seed: int = 0,
    eigen: str = "absolute",
) -> MixedScoreFit:
    """Mixed-SCORE membership estimation (Lec 10, slide 24).

    Besides pi_hat this returns the two quantities the slides' identities give for
    free. From Xi = Theta Pi B and the unit diagonal of P (slide 23),
    B = diag(b_1) [1, V], so P_hat = B diag(lambda) B' and
    theta_i = xi_1(i) / (pi_i' b_1). Neither formula is on a slide.

    ``eigen="largest"`` takes the K largest eigenvalues and not the K largest in
    absolute value, which is what makes the fit possible for a few agents (see the top
    of this module).
    """
    if K < 2:
        raise ValueError("Mixed-SCORE needs K >= 2")
    nodes, lam, xi, n = _restrict(A, K, eigen)
    R = score_ratios(xi, clip=clip)
    V = vertex_hunting(R, K, method=vertex_method, seed=seed)
    W = barycentric_coordinates(R, V)

    inner = lam[0] + np.einsum("kj,j,kj->k", V, lam[1:], V)
    if np.any(inner <= 0):
        raise ValueError(
            "lambda_1 + v_k' diag(lambda_2..K) v_k is not positive at an estimated vertex, "
            "so b_1 is undefined; the vertices are too noisy for this K"
        )
    b1 = inner**-0.5
    Pi = W / b1[None, :]
    Pi = Pi / Pi.sum(axis=1, keepdims=True)
    B = b1[:, None] * np.hstack([np.ones((K, 1)), V])
    P = (B * lam[None, :]) @ B.T
    theta_sub = xi[:, 0] / (Pi @ b1)

    def full(x: np.ndarray) -> np.ndarray:
        out = np.full((n, *x.shape[1:]), np.nan)
        out[nodes] = x
        return out

    return MixedScoreFit(
        memberships=full(Pi),
        weights=full(W),
        theta=full(theta_sub),
        P=P,
        b1=b1,
        vertices=V,
        nodes=nodes,
        ratios=R,
        eigenvalues=lam,
        eigenvectors=xi,
    )


# ---------------------------------------------------------------------------
# Comparing an estimate with the truth
# ---------------------------------------------------------------------------


def align_columns(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Permutation ``perm`` such that estimate[:, perm] best matches truth in L1."""
    est = np.asarray(estimate, dtype=np.float64)
    tru = np.asarray(truth, dtype=np.float64)
    ok = ~(np.isnan(est).any(axis=1) | np.isnan(tru).any(axis=1))
    cost = np.abs(tru[ok][:, :, None] - est[ok][:, None, :]).sum(axis=0)
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(est.shape[1], dtype=np.int64)
    perm[rows] = cols
    return perm


def membership_error(estimate: np.ndarray, truth: np.ndarray) -> float:
    """Mean over nodes of ||pi_hat_i - pi_i||_1, after the best column permutation."""
    est = np.asarray(estimate, dtype=np.float64)
    tru = np.asarray(truth, dtype=np.float64)
    perm = align_columns(est, tru)
    ok = ~(np.isnan(est).any(axis=1) | np.isnan(tru).any(axis=1))
    return float(np.abs(est[ok][:, perm] - tru[ok]).sum(axis=1).mean())


def clustering_error(labels: np.ndarray, truth: np.ndarray) -> float:
    """Share of nodes mis-clustered, after the best relabelling. Label -1 is skipped."""
    lab = np.asarray(labels)
    tru = np.asarray(truth)
    ok = lab >= 0
    lab, tru = lab[ok], tru[ok]
    if lab.size == 0:
        return float("nan")
    a = np.unique(lab, return_inverse=True)[1]
    b = np.unique(tru, return_inverse=True)[1]
    k = int(max(a.max(), b.max())) + 1
    table = np.zeros((k, k))
    np.add.at(table, (a, b), 1.0)
    rows, cols = linear_sum_assignment(-table)
    best = table[rows, cols].sum()
    return float(1.0 - best / lab.size)
