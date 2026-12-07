"""Topic-SCORE (Ke and Wang), as in Lecture 13, slides 13 to 17.

Input is a matrix of word counts with one row per document, which is the transpose
of the slides' p x n matrix. For the project a document is either a message or all
the messages of one agent.

    1. d_i = X_i / N_i, M = diag(n^-1 sum_i (N_bar / N_i) d_i), D~ = M^(-1/2) D.
    2. xi_1..xi_K the first K left singular vectors of D~, R = [xi_2/xi_1, ..].
    3. Vertex hunting on the p rows of R.
    4. pi_j the barycentric coordinates of r_j, truncated and renormalised,
       A~ = M^(1/2) diag(xi_1) Pi, A_k = A~_k / ||A~_k||_1.
    5. w_i by least squares of d_i on the columns of A, truncated and renormalised.

D~ D~' is nonnegative, so xi_1 is positive exactly when the word-document graph is
connected. We therefore fit on its giant component, as SCORE does for a network.

M above is the normalisation of Ke and Wang's paper on short documents ("Entry-wise
eigenvector analysis and improved rates for topic modeling on short documents",
equation 5), which is what the slides print. Their Remark 1 adds one step for rare
words, whose entries of M are near zero: sum the rows of D whose M is below a small
multiple of the average into a single meta-word. ``merge_rare`` does that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import svds

from analysis.score import barycentric_coordinates, score_ratios, vertex_hunting

__all__ = ["TopicScoreFit", "topic_score"]

_DENSE_SVD_LIMIT = 4_000_000  # entries of the word-document matrix above which only K singular vectors are computed


@dataclass(frozen=True)
class TopicScoreFit:
    """Rows of ``topics`` are words and rows of ``weights`` documents. Those left out are NaN."""

    topics: np.ndarray  # A_hat, (p, K), columns sum to one over the fitted words
    weights: np.ndarray  # W_hat, (n, K), rows sum to one
    word_memberships: np.ndarray  # Pi_hat, (p, K)
    words: np.ndarray  # indices of the fitted words
    docs: np.ndarray  # indices of the fitted documents
    coverage: float  # share of all tokens that lie in the fitted words and documents
    ratios: np.ndarray  # (len(words), K - 1)
    vertices: np.ndarray  # (K, K - 1)
    singular_values: np.ndarray  # (K,)

    def anchor_scores(self) -> np.ndarray:
        """a_j(k) = A_k(j) / sum_l A_l(j), near one for an anchor word of topic k (slide 39)."""
        tot = self.topics.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(tot > 0, self.topics / tot, np.nan)


def _giant_bipartite(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, p = X.shape
    B = sparse.csr_matrix(X > 0)
    graph = sparse.bmat([[None, B], [B.T, None]], format="csr")
    _, comp = connected_components(graph, directed=False)
    doc_comp, word_comp = comp[:n], comp[n:]
    tokens = np.bincount(doc_comp, weights=X.sum(axis=1), minlength=comp.max() + 1)
    best = int(np.argmax(tokens))
    return np.flatnonzero(doc_comp == best), np.flatnonzero(word_comp == best)


def topic_score(
    counts: np.ndarray | sparse.spmatrix,
    K: int,
    *,
    vertex_method: str = "svs",
    seed: int = 0,
    merge_rare: float | None = None,
) -> TopicScoreFit:
    """Fit a K-topic model to an (n documents) x (p words) matrix of counts.

    With ``merge_rare`` (the paper suggests 0.05) the words whose entry of M is below
    that multiple of the average are fitted as one meta-word. Their rows of ``topics``
    and ``word_memberships`` are NaN, and the columns of ``topics`` then sum to less
    than one by the mass of the meta-word.
    """
    X_all = np.asarray(counts.toarray() if sparse.issparse(counts) else counts, dtype=np.float64)
    if X_all.ndim != 2:
        raise ValueError("counts must be a documents x words matrix")
    if np.any(X_all < 0):
        raise ValueError("counts must be nonnegative")
    if K < 2:
        raise ValueError("Topic-SCORE needs K >= 2")
    n_all, p_all = X_all.shape
    total = float(X_all.sum())
    if total <= 0:
        raise ValueError("counts are all zero")

    docs, words = _giant_bipartite(X_all)
    X = X_all[np.ix_(docs, words)]
    n, p = X.shape
    if n < K or p < K:
        raise ValueError(
            f"the connected part of the corpus has {n} documents and {p} words, too few for K={K}"
        )

    lengths = X.sum(axis=1)
    D = (X / lengths[:, None]).T  # p x n, as on the slides
    M = (D * (lengths.mean() / lengths)[None, :]).mean(axis=1)
    merged = np.zeros(p, dtype=bool)
    if merge_rare is not None:
        merged = M < merge_rare * M.mean()
        if merged.sum() >= 2 and (~merged).sum() >= K:
            D = np.vstack([D[~merged], D[merged].sum(axis=0, keepdims=True)])
            M = np.concatenate([M[~merged], [M[merged].sum()]])
            p = D.shape[0]
        else:
            merged = np.zeros(p, dtype=bool)
    D_tilde = D / np.sqrt(M)[:, None]
    if p * n <= _DENSE_SVD_LIMIT or K >= min(p, n) - 1:
        U, s, _ = np.linalg.svd(D_tilde, full_matrices=False)
    else:
        U, s, _ = svds(D_tilde, k=K, v0=np.full(min(p, n), 1.0 / np.sqrt(min(p, n))))
        order = np.argsort(-s)
        U, s = U[:, order], s[order]
    xi = U[:, :K].copy()
    if xi[:, 0].sum() < 0:
        xi[:, 0] = -xi[:, 0]
    # Perron gives xi_1 > 0 on a connected corpus; guard against round-off at rare words.
    xi[:, 0] = np.maximum(xi[:, 0], 1e-12 * float(xi[:, 0].max()))

    R = score_ratios(xi)
    V = vertex_hunting(R, K, method=vertex_method, seed=seed)
    Pi = barycentric_coordinates(R, V)
    A_tilde = (np.sqrt(M) * xi[:, 0])[:, None] * Pi
    col = A_tilde.sum(axis=0)
    if np.any(col <= 0):
        raise ValueError("an estimated topic has no mass; the vertices are degenerate for this K")
    A = A_tilde / col[None, :]

    W = np.linalg.lstsq(A, D, rcond=None)[0].T  # n x K
    W = np.maximum(W, 0.0)
    sums = W.sum(axis=1, keepdims=True)
    W = np.where(sums > 0, W / np.where(sums > 0, sums, 1.0), 1.0 / K)

    if merged.any():
        kept = words[~merged]
        A_words, Pi_words = A[:-1], Pi[:-1]
    else:
        kept, A_words, Pi_words = words, A, Pi
    topics = np.full((p_all, K), np.nan)
    topics[kept] = A_words
    memberships = np.full((p_all, K), np.nan)
    memberships[kept] = Pi_words
    weights = np.full((n_all, K), np.nan)
    weights[docs] = W
    return TopicScoreFit(
        topics=topics,
        weights=weights,
        word_memberships=memberships,
        words=kept,
        docs=docs,
        coverage=float(X.sum() / total),
        ratios=R,
        vertices=V,
        singular_values=s[:K].copy(),
    )
