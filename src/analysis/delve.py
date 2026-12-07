"""DELVE, the DEbiased and Length-adjusted Variability Estimator (Lecture 15, slides 2 to 8).

Documents X_i ~ Multinomial(N_i, Omega_i) fall in K known groups S_1..S_K with
within-group mean PMFs mu_k, and the null is mu_1 = ... = mu_K. With

    a_k = n_k N_bar_k = sum_{i in S_k} N_i,   a = n N_bar = sum_i N_i,   c_k = 1/a_k - 1/a,

the statistic is

    T = sum_k a_k ||mu_hat_k - mu_hat||^2 - sum_k c_k sum_{i in S_k} sum_j X_ij (N_i - X_ij) / (N_i - 1),

    V = 2 sum_k c_k^2 sum_{i in S_k} sum_j [N_i X_ij^2 / (N_i - 1) - N_i X_ij (N_i - X_ij) / (N_i - 1)^2]
      + (2 / a^2) sum_{k != l} sum_{i in S_k} sum_{m in S_l} sum_j X_ij X_mj
      + 2 sum_k c_k^2 sum_{i != m in S_k} sum_j X_ij X_mj,

and psi = T / sqrt(V) is N(0, 1) under the null. In the project the groups are agents
and the documents their messages.

Two places where this departs from the slides as printed, both checked against the
paper (Cai, Ke and Turner 2024, equations 6, 9 and 11) and by simulation in
``analysis.rehearse``:

1. Slides 5 and 6 put a factor 1 / (n N_bar) in front of rho^2 and T_0. With it the
   bias term of the lemma on slide 6 no longer matches, and E[T] is not rho^2. The
   paper has no such factor, and neither do we.
2. Slide 8 prints 4 / (n^2 N_bar^2) on the between-group term of V. Summed over
   ordered pairs k != l, as the same formula sums i != m, the coefficient is 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse, stats

__all__ = ["DelveResult", "delve", "delve_stratified"]


@dataclass(frozen=True)
class DelveResult:
    T: float  # unbiased for rho^2 = sum_k a_k ||mu_k - mu||^2
    V: float
    psi: float  # T / sqrt(V), N(0, 1) under the null
    p_value: float  # one-sided, P(N(0, 1) >= psi)
    omega2: float  # T / (a ||mu_hat||^2), a size-free between-group variability
    n_groups: int
    n_docs: int
    n_dropped: int  # documents with fewer than two words, which the statistic cannot use
    total_words: float
    V_parts: tuple[float, float, float]  # the three lines of V above
    T0: float  # the raw term sum_k a_k ||mu_hat_k - mu_hat||^2
    bias: float  # the term subtracted from T0


def delve(counts: np.ndarray | sparse.spmatrix, groups: np.ndarray) -> DelveResult:
    """DELVE for an (n documents) x (p words) matrix of counts and a group label per document.

    Passing a distinct label for every document gives the K = n case, which tests
    whether the documents share one PMF (slide 15).
    """
    X = sparse.csr_matrix(counts, dtype=np.float64)
    labels = np.asarray(groups).ravel()
    if X.shape[0] != labels.size:
        raise ValueError("one group label per document is required")
    if X.nnz and X.data.min() < 0:
        raise ValueError("counts must be nonnegative")

    lengths_all = np.asarray(X.sum(axis=1)).ravel()
    keep = lengths_all >= 2
    n_dropped = int((~keep).sum())
    X, labels, N = X[keep], labels[keep], lengths_all[keep]
    n = X.shape[0]
    codes = np.unique(labels, return_inverse=True)[1]
    K = int(codes.max()) + 1 if n else 0
    if K < 2:
        raise ValueError("DELVE needs at least two groups with a document of two or more words")

    a = float(N.sum())
    a_k = np.bincount(codes, weights=N, minlength=K)
    c_k = 1.0 / a_k - 1.0 / a
    c_doc = c_k[codes]

    # Group sums S_k (K x p) and the overall sum S.
    membership = sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(K, n))
    S_k = membership @ X
    S = np.asarray(S_k.sum(axis=0)).ravel()
    sq_group = np.asarray(S_k.multiply(S_k).sum(axis=1)).ravel()  # ||S_k||^2
    sq_doc = np.asarray(X.multiply(X).sum(axis=1)).ravel()  # ||X_i||^2
    sq_total = float(S @ S)

    T0 = float((sq_group / a_k).sum() - sq_total / a)
    # sum_j X_ij (N_i - X_ij) = N_i^2 - ||X_i||^2
    bias = float((c_doc * (N * N - sq_doc) / (N - 1.0)).sum())
    T = T0 - bias

    # N X^2/(N-1) - N X (N-X)/(N-1)^2 = N^2 X (X-1) / (N-1)^2, and sum_j X_ij (X_ij - 1) = ||X_i||^2 - N_i
    v1 = float(2.0 * (c_doc**2 * N * N * (sq_doc - N) / (N - 1.0) ** 2).sum())
    v2 = float(2.0 / (a * a) * (sq_total - sq_group.sum()))
    within = sq_group - np.bincount(codes, weights=sq_doc, minlength=K)
    v3 = float(2.0 * (c_k**2 * within).sum())
    V = v1 + v2 + v3

    psi = T / np.sqrt(V) if V > 0 else 0.0
    mu_sq = sq_total / (a * a)
    return DelveResult(
        T=T,
        V=V,
        psi=float(psi),
        p_value=float(stats.norm.sf(psi)),
        omega2=float(T / (a * mu_sq)),
        n_groups=K,
        n_docs=n,
        n_dropped=n_dropped,
        total_words=a,
        V_parts=(v1, v2, v3),
        T0=T0,
        bias=bias,
    )


def delve_stratified(counts: np.ndarray | sparse.spmatrix, groups: np.ndarray, strata: np.ndarray) -> dict[str, float]:
    """DELVE inside each stratum, combined as sum(psi) / sqrt(number of strata).

    The strata share no document, so under the null the combined statistic is N(0, 1).
    A stratum enters if at least two groups have a document of two or more words in
    it. ``omega2`` is the mean of the strata's size-free variability, weighted by words.
    """
    X = sparse.csr_matrix(counts, dtype=np.float64)
    g = np.asarray(groups).ravel()
    st = np.asarray(strata).ravel()
    psis, omegas, weights, docs = [], [], [], 0
    for value in np.unique(st):
        rows = np.flatnonzero(st == value)
        if np.unique(g[rows]).size < 2:
            continue
        try:
            res = delve(X[rows], g[rows])
        except ValueError:
            continue
        if res.V <= 0:
            continue
        psis.append(res.psi)
        omegas.append(res.omega2)
        weights.append(res.total_words)
        docs += res.n_docs
    if not psis:
        return {"psi": float("nan"), "p_value": float("nan"), "omega2": float("nan"), "n_strata": 0.0, "n_docs": 0.0}
    psi = float(np.sum(psis) / np.sqrt(len(psis)))
    return {
        "psi": psi,
        "p_value": float(stats.norm.sf(psi)),
        "omega2": float(np.average(omegas, weights=weights)),
        "n_strata": float(len(psis)),
        "n_docs": float(docs),
    }
