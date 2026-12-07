"""Single-run report: citation-network topology and the course's tools on one run directory.

The tools themselves live beside this file and take arrays, namely ``analysis.score`` (SCORE,
Mixed-SCORE), ``analysis.topic_score``, ``analysis.hc`` and ``analysis.delve``. The functions here
with the same names as before are thin wrappers over them that keep the report's keys.

What else is here: degree and PageRank concentration, hub statistics, modularity, depth against
reuse, windowed topic drift, and the signed-cycle tests. The cycle tests are not in this year's
slides and are kept only because the report still prints them.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import numpy as np
from scipy import linalg, sparse, stats
from scipy.sparse.csgraph import connected_components

from analysis import score as score_tools
from analysis.delve import delve, delve_stratified
from analysis.hc import citation_hc_test
from analysis.topic_score import topic_score
from scalemas.io_utils import read_json_strict, write_json_atomic
from scalemas.ranker import tokenize
from analysis.graphs import NetworkArtifacts, export_network_artifacts, legacy_eval, legacy_manifest

_STOPWORDS = frozenset(
    {
        "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be",
        "been", "before", "being", "between", "both", "but", "by", "can", "could", "did", "do",
        "does", "done", "during", "each", "for", "from", "had", "has", "have", "he", "her",
        "here", "him", "his", "how", "i", "if", "in", "into", "is", "it", "its", "just", "may",
        "more", "most", "my", "no", "not", "now", "of", "on", "one", "only", "or", "other",
        "our", "out", "over", "own", "same", "she", "should", "so", "some", "such", "than",
        "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "up", "use", "used", "using", "ve", "very", "via",
        "was", "we", "were", "what", "when", "where", "which", "while", "who", "will", "with",
        "would", "you", "your",
    }
)


def _safe_float(val: float, default: float = 0.0) -> float:
    return float(val) if math.isfinite(val) else default


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    if len(x) < 3 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return None, None
    res = stats.spearmanr(x, y)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if not (math.isfinite(rho) and math.isfinite(pval)):
        return None, None
    return rho, pval


def _safe_kendall(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    if len(x) < 3 or np.std(x) <= 1e-15 or np.std(y) <= 1e-15:
        return None, None
    res = stats.kendalltau(x, y)
    tau = float(res.statistic)
    pval = float(res.pvalue)
    if not (math.isfinite(tau) and math.isfinite(pval)):
        return None, None
    return tau, pval


# ---------------------------------------------------------------------------
# 1. Concentration & PageRank
# ---------------------------------------------------------------------------


def concentration_metrics(values: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Compute Gini, HHI, effective count, normalized Shannon entropy, and top-k shares."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {
            "count": 0.0,
            "sum": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "max": 0.0,
            "gini": 0.0,
            "hhi": 0.0,
            "effective_count": 0.0,
            "normalized_entropy": 0.0,
            "top1_share": 0.0,
            "top3_share": 0.0,
            "top10pct_share": 0.0,
        }
    arr = np.maximum(arr, 0.0)
    total = float(arr.sum())
    if total <= 0.0:
        return {
            "count": float(n),
            "sum": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "max": 0.0,
            "gini": 0.0,
            "hhi": 0.0,
            "effective_count": 0.0,
            "normalized_entropy": 0.0,
            "top1_share": 0.0,
            "top3_share": 0.0,
            "top10pct_share": 0.0,
        }

    asc = np.sort(arr)
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * idx - n - 1.0) * asc) / (n * total))
    p = arr / total
    hhi = float(np.sum(p * p))
    eff = (1.0 / hhi) if hhi > 0.0 else 0.0
    pos = p[p > 0.0]
    entropy = float(-np.sum(pos * np.log(pos)))
    norm_ent = (entropy / math.log(n)) if n > 1 else 0.0

    desc = asc[::-1]
    top10_k = max(1, math.ceil(0.10 * n))
    return {
        "count": float(n),
        "sum": total,
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "max": float(desc[0]),
        "gini": _safe_float(max(0.0, min(1.0, gini))),
        "hhi": _safe_float(hhi),
        "effective_count": _safe_float(eff),
        "normalized_entropy": _safe_float(max(0.0, min(1.0, norm_ent))),
        "top1_share": _safe_float(float(desc[0]) / total),
        "top3_share": _safe_float(float(desc[: min(3, n)].sum()) / total),
        "top10pct_share": _safe_float(float(desc[:top10_k].sum()) / total),
    }


def compute_pagerank(
    adj: sparse.spmatrix,
    *,
    damping: float = 0.85,
    personalization: np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> np.ndarray:
    """Compute exact PageRank on directed/undirected sparse matrix where adj[i, j] > 0 is edge i -> j."""
    n = adj.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)

    if personalization is None:
        v = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        v = np.maximum(np.asarray(personalization, dtype=np.float64), 0.0)
        s = float(v.sum())
        v = (v / s) if s > 0.0 else np.full(n, 1.0 / n, dtype=np.float64)

    M = adj.tocsr().astype(np.float64)
    out_deg = np.asarray(M.sum(axis=1)).ravel()
    dangling = out_deg <= 0.0
    inv_out = np.where(out_deg > 0.0, 1.0 / np.where(out_deg > 0.0, out_deg, 1.0), 0.0)
    P_T = (sparse.diags(inv_out) @ M).T.tocsr()

    pr = v.copy()
    for _ in range(max_iter):
        dangling_mass = float(pr[dangling].sum())
        pr_next = damping * (P_T.dot(pr) + dangling_mass * v) + (1.0 - damping) * v
        s = float(pr_next.sum())
        if s > 0.0:
            pr_next /= s
        if float(np.abs(pr_next - pr).sum()) < tol:
            pr = pr_next
            break
        pr = pr_next
    return pr


# ---------------------------------------------------------------------------
# 2. Modularity, SCORE, Mixed-SCORE, and Clustering Metrics
# ---------------------------------------------------------------------------


def compute_modularity(adj_sym: sparse.spmatrix, labels: Sequence[int] | np.ndarray) -> float:
    """Exact Newman-Girvan modularity Q for an undirected non-negative symmetric matrix."""
    n = adj_sym.shape[0]
    if n == 0 or len(labels) != n:
        return 0.0
    M = adj_sym.tocsr().astype(np.float64)
    deg = np.asarray(M.sum(axis=1)).ravel()
    two_m = float(deg.sum())
    if two_m <= 0.0:
        return 0.0
    lbl = np.asarray(labels)
    coo = M.tocoo()
    same_mask = lbl[coo.row] == lbl[coo.col]
    internal_weight = float(coo.data[same_mask].sum())

    expected_sq = 0.0
    for c in np.unique(lbl):
        if int(c) < 0:
            continue
        dc = float(deg[lbl == c].sum())
        expected_sq += (dc / two_m) ** 2
    return _safe_float((internal_weight / two_m) - expected_sq)


def global_clustering_coefficient(adj_sym: sparse.spmatrix) -> float:
    """Exact global transitivity (3 * triangles / connected triples) for simple undirected graph."""
    n = adj_sym.shape[0]
    if n < 3:
        return 0.0
    B = (adj_sym > 0).astype(np.float64).tocsr()
    B.setdiag(0.0)
    B.eliminate_zeros()
    deg = np.asarray(B.sum(axis=1)).ravel()
    triples = float(np.sum(deg * (deg - 1.0)))
    if triples <= 0.0:
        return 0.0
    # trace(B^3) = 6 * triangles; 3 * triangles / (triples / 2) = trace(B^3) / triples
    B2 = B @ B
    trace_b3 = float(B2.multiply(B).sum())
    return _safe_float(max(0.0, min(1.0, trace_b3 / triples)))


def normalized_mutual_info(labels_a: Sequence[int] | np.ndarray, labels_b: Sequence[int] | np.ndarray) -> float:
    """Normalized Mutual Information (symmetric arithmetic mean normalization) in [0, 1]."""
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    n = len(a)
    if n == 0 or len(b) != n:
        return 0.0
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    if len(ua) <= 1 and len(ub) <= 1:
        return 1.0
    if len(ua) <= 1 or len(ub) <= 1:
        return 0.0
    cont = np.zeros((len(ua), len(ub)), dtype=np.float64)
    np.add.at(cont, (ia, ib), 1.0)
    p_ij = cont / n
    p_i = p_ij.sum(axis=1, keepdims=True)
    p_j = p_ij.sum(axis=0, keepdims=True)
    nz = p_ij > 0.0
    mi = float(np.sum(p_ij[nz] * np.log(p_ij[nz] / (p_i @ p_j)[nz])))
    h_a = float(-np.sum(p_i[p_i > 0.0] * np.log(p_i[p_i > 0.0])))
    h_b = float(-np.sum(p_j[p_j > 0.0] * np.log(p_j[p_j > 0.0])))
    denom = 0.5 * (h_a + h_b)
    return _safe_float(max(0.0, min(1.0, mi / denom))) if denom > 1e-15 else 0.0


def adjusted_rand_index(labels_a: Sequence[int] | np.ndarray, labels_b: Sequence[int] | np.ndarray) -> float:
    """Exact Hubert-Arabie Adjusted Rand Index (ARI)."""
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    n = len(a)
    if n < 2 or len(b) != n:
        return 0.0
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    cont = np.zeros((len(ua), len(ub)), dtype=np.float64)
    np.add.at(cont, (ia, ib), 1.0)

    def _comb2(x: np.ndarray | float) -> np.ndarray | float:
        return x * (x - 1.0) / 2.0

    sum_comb_c = float(np.sum(_comb2(cont)))
    sum_comb_a = float(np.sum(_comb2(cont.sum(axis=1))))
    sum_comb_b = float(np.sum(_comb2(cont.sum(axis=0))))
    total_comb = float(_comb2(float(n)))
    if total_comb <= 0.0:
        return 0.0
    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if abs(denom) <= 1e-15:
        return 1.0 if abs(sum_comb_c - expected) <= 1e-15 else 0.0
    return _safe_float((sum_comb_c - expected) / denom)


def fit_score_and_mixed_score(
    adj_sym: sparse.spmatrix,
    *,
    num_communities: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """SCORE (Lec 9) and Mixed-SCORE (Lec 10) on the giant component, through ``analysis.score``.

    With ``num_communities`` unset, K is the place of the largest gap among the absolute eigenvalues,
    between 2 and 5. That rule is ours and not the slides', which read K off the scree plot.
    ``memberships`` is empty and ``mixed_score_failed`` gives the reason when Mixed-SCORE cannot be
    fitted, and then ``theta`` is the leading eigenvector, which is the degree parameter only up to
    a factor that depends on the membership.
    """
    n = adj_sym.shape[0]
    if n == 0:
        return {
            "fitted": False,
            "reason": "empty_graph",
            "k": 0,
            "lcc_size": 0,
            "lcc_fraction": 0.0,
            "labels": [],
            "memberships": [],
            "theta": [],
            "modularity": 0.0,
            "top_eigenvalues": [],
        }

    M = adj_sym.tocsr().astype(np.float64)
    n_comp, _ = connected_components(M, directed=False)
    lcc_idx = score_tools.giant_component(M)
    lcc_size = int(len(lcc_idx))
    sub = M[lcc_idx][:, lcc_idx]
    if lcc_size < 3 or sub.nnz == 0:
        return {
            "fitted": False,
            "reason": "lcc_too_small",
            "k": 1,
            "lcc_size": lcc_size,
            "lcc_fraction": float(lcc_size / n),
            "num_components": int(n_comp),
            "labels": [-1] * n,
            "memberships": [],
            "theta": [0.0] * n,
            "modularity": 0.0,
            "top_eigenvalues": [],
        }

    evals, evecs = score_tools.leading_eigenpairs(sub, min(7, lcc_size - 1))
    if num_communities is None:
        abs_ev = np.abs(evals)
        gaps = [(k_cand, abs_ev[k_cand - 1] - abs_ev[k_cand]) for k_cand in range(2, min(5, len(abs_ev)))]
        k = max(gaps, key=lambda kv: kv[1])[0] if gaps else 2
    else:
        k = max(2, min(int(num_communities), len(evals)))
    k = min(k, lcc_size - 1)

    # The K largest eigenvalues, not the K largest in absolute value: see analysis.score and the rehearsal (ext_eigen).
    lcc_labels = score_tools.score(sub, k, seed=seed, eigen="largest").labels
    theta_lcc = np.abs(evecs[:, 0])
    lcc_pi: np.ndarray | None = None
    failed: str | None = None
    P_hat: list[list[float]] | None = None
    try:
        mixed = score_tools.mixed_score(sub, k, vertex_method="auto", seed=seed, eigen="largest")
        lcc_pi, theta_lcc = mixed.memberships, mixed.theta
        P_hat = np.round(mixed.P, 6).tolist()
    except ValueError as exc:
        failed = str(exc)
    mean_theta = float(theta_lcc.mean())
    if mean_theta > 1e-12:
        theta_lcc = theta_lcc / mean_theta

    full_labels = np.full(n, -1, dtype=np.int64)
    full_labels[lcc_idx] = lcc_labels
    full_theta = np.zeros(n, dtype=np.float64)
    full_theta[lcc_idx] = theta_lcc
    memberships: list[list[float]] = []
    purity = 0.0
    if lcc_pi is not None:
        full_pi = np.zeros((n, k), dtype=np.float64)
        full_pi[lcc_idx] = lcc_pi
        memberships = np.round(full_pi, 6).tolist()
        purity = float(lcc_pi.max(axis=1).mean())

    return {
        "fitted": True,
        "k": int(k),
        "lcc_size": lcc_size,
        "lcc_fraction": _safe_float(lcc_size / n),
        "num_components": int(n_comp),
        "labels": full_labels.tolist(),
        "memberships": memberships,
        "mixed_score_failed": failed,
        "P": P_hat,
        "theta": np.round(full_theta, 6).tolist(),
        "modularity": compute_modularity(sub, lcc_labels),
        "mean_membership_purity": _safe_float(purity),
        "top_eigenvalues": [round(_safe_float(float(v)), 6) for v in evals[: min(6, len(evals))]],
    }


# ---------------------------------------------------------------------------
# 3. Topic-SCORE (Ke & Wang 2024), Embeddings, and Temporal Drift
# ---------------------------------------------------------------------------


def _text_counts(
    texts: Sequence[str],
    *,
    max_vocab: int = 1500,
    min_df: int = 2,
) -> tuple[list[str], np.ndarray]:
    """(vocab, counts [n x p]) from message texts, keeping the words most documents use."""
    n = len(texts)
    doc_tfs: list[Counter[str]] = []
    df_counts: Counter[str] = Counter()
    for text in texts:
        toks = [t for t in tokenize(text) if len(t) >= 2 and t not in _STOPWORDS]
        if not toks:
            toks = tokenize(text)
        tf = Counter(toks)
        doc_tfs.append(tf)
        for term in tf:
            df_counts[term] += 1

    eff_min_df = min_df if n >= 6 else 1
    eligible = [t for t, df in df_counts.items() if df >= eff_min_df]
    if len(eligible) < 4:
        eligible = list(df_counts.keys())
    # Rank vocabulary by document frequency then alphabetical tie-break
    eligible.sort(key=lambda t: (-df_counts[t], t))
    vocab = eligible[:max_vocab]
    term_to_idx = {t: idx for idx, t in enumerate(vocab)}
    counts = np.zeros((n, len(vocab)), dtype=np.float64)
    for row, tf in enumerate(doc_tfs):
        for term, cnt in tf.items():
            col = term_to_idx.get(term)
            if col is not None:
                counts[row, col] = float(cnt)
    return vocab, counts


def build_text_matrices(
    texts: Sequence[str],
    *,
    max_vocab: int = 1500,
    min_df: int = 2,
    embedding_dim: int = 16,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Build (vocab, word_doc_freq_D [p x n], unit_svd_embeddings [n x d_emb]) from message texts."""
    n = len(texts)
    if n == 0:
        return [], np.zeros((0, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)
    vocab, doc_counts = _text_counts(texts, max_vocab=max_vocab, min_df=min_df)
    p = len(vocab)
    if p == 0:
        return [], np.zeros((0, n), dtype=np.float64), np.zeros((n, 1), dtype=np.float64)
    counts = doc_counts.T

    col_sums = counts.sum(axis=0, keepdims=True)
    D = np.where(col_sums > 0.0, counts / np.where(col_sums > 0.0, col_sums, 1.0), 0.0)

    # TF-IDF matrix (n x p) -> truncated SVD L2-normalized semantic embeddings
    df_vec = np.maximum(1.0, (counts > 0.0).sum(axis=1))
    idf = np.log(1.0 + (n + 1.0) / (df_vec + 1.0))
    tfidf = (D * idf[:, None]).T  # n x p
    norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
    tfidf_unit = np.where(norms > 1e-12, tfidf / np.where(norms > 1e-12, norms, 1.0), 0.0)

    d_eff = max(1, min(embedding_dim, n, p))
    U, s_vals, _ = linalg.svd(tfidf_unit, full_matrices=False)
    emb = U[:, :d_eff] * s_vals[:d_eff][None, :]
    emb_norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb_unit = np.where(emb_norms > 1e-12, emb / np.where(emb_norms > 1e-12, emb_norms, 1.0), 0.0)
    return vocab, D, emb_unit


def fit_topic_score(
    texts: Sequence[str],
    *,
    num_topics: int = 3,
    max_vocab: int = 1500,
    min_df: int = 2,
    embedding_dim: int = 16,
    min_coverage: float = 0.5,
) -> dict[str, Any]:
    """Topic-SCORE (Lec 13, slides 13 to 17) on message texts, through ``analysis.topic_score``.

    Topic-SCORE needs a connected word-document graph, so it is fitted on the largest connected part
    of the corpus. If that part holds less than ``min_coverage`` of the tokens the corpus is several
    unrelated corpora and nothing is fitted. A document outside the fitted part gets weight 1/K on
    every topic, and ``docs_outside_fit`` says how many there are.
    """
    n = len(texts)
    vocab, _, embeddings = build_text_matrices(texts, max_vocab=max_vocab, min_df=min_df, embedding_dim=embedding_dim)
    p = len(vocab)

    def unfitted(reason: str, coverage: float | None = None) -> dict[str, Any]:
        w_uniform = np.ones((n, 1), dtype=np.float64) if n > 0 else np.zeros((0, 0), dtype=np.float64)
        return {
            "fitted": False,
            "reason": reason,
            "coverage": coverage,
            "k": 1 if n > 0 else 0,
            "vocab_size": p,
            "topic_keywords": [],
            "topic_weights": w_uniform,
            "hard_topics": [0] * n,
            "embeddings": embeddings,
            "mean_topic_entropy": 0.0,
            "top_singular_values": [],
        }

    if n < 3 or p < 3:
        return unfitted("insufficient_corpus")
    k = max(2, min(int(num_topics), n - 1, p - 1))
    _, counts = _text_counts(texts, max_vocab=max_vocab, min_df=min_df)
    try:
        fit = topic_score(counts, k)
    except ValueError as exc:
        return unfitted(f"topic_score_failed: {exc}")
    if fit.coverage < min_coverage:
        return unfitted("disconnected_corpus", fit.coverage)

    A_hat = np.nan_to_num(fit.topics, nan=0.0)
    W_hat = np.where(np.isnan(fit.weights), 1.0 / k, fit.weights)
    # Canonicalize topic order by descending total weight
    order = np.argsort(-W_hat.sum(axis=0))
    A_hat, W_hat = A_hat[:, order], W_hat[:, order]
    hard_topics = np.argmax(W_hat, axis=1)

    topic_keywords: list[list[str]] = []
    for t_idx in range(k):
        top_w_idx = np.argsort(-A_hat[:, t_idx])[:8]
        topic_keywords.append([vocab[int(j)] for j in top_w_idx])

    entropies = []
    for i in range(n):
        row = W_hat[i]
        pos = row[row > 0.0]
        entropies.append(float(-np.sum(pos * np.log(pos))) / math.log(k))

    return {
        "fitted": True,
        "coverage": _safe_float(fit.coverage),
        "docs_outside_fit": int(n - len(fit.docs)),
        "k": int(k),
        "vocab_size": int(p),
        "topic_keywords": topic_keywords,
        "topic_weights": W_hat,
        "hard_topics": hard_topics.tolist(),
        "embeddings": embeddings,
        "mean_topic_entropy": _safe_float(float(np.mean(entropies))),
        "top_singular_values": [round(_safe_float(float(v)), 6) for v in fit.singular_values],
    }


def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return _safe_float(max(-1.0, min(1.0, float(np.dot(a, b)) / (na * nb))))


def compute_topic_alignment_and_drift(
    nodes: Sequence[dict[str, Any]],
    adj: sparse.csr_matrix,
    topic_weights: np.ndarray,
    hard_topics: Sequence[int],
    embeddings: np.ndarray,
    score_labels: Sequence[int],
    *,
    changepoint_step: int | None = None,
    n_permutations: int = 300,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate network-text alignment and windowed topic-alignment drift over logical steps."""
    n = len(nodes)
    if n == 0:
        return {
            "network_topic_nmi": 0.0,
            "network_topic_ari": 0.0,
            "edge_topic_cosine_mean": 0.0,
            "non_edge_topic_cosine_mean": 0.0,
            "edge_alignment_gap": 0.0,
            "edge_alignment_perm_p": None,
            "windows": [],
            "cumulative_topic_drift": 0.0,
            "mean_step_drift_velocity": 0.0,
            "diversity_slope_rho": None,
            "alignment_slope_rho": None,
        }

    # 1. Hard community vs topic alignment on LCC nodes (score_labels >= 0)
    lbl_arr = np.asarray(score_labels, dtype=np.int64)
    top_arr = np.asarray(hard_topics, dtype=np.int64)
    valid_mask = lbl_arr >= 0
    if int(valid_mask.sum()) >= 3:
        nmi = normalized_mutual_info(lbl_arr[valid_mask], top_arr[valid_mask])
        ari = adjusted_rand_index(lbl_arr[valid_mask], top_arr[valid_mask])
    else:
        nmi, ari = 0.0, 0.0

    # Ground-truth subtask alignment if nodes carry subtask/cluster tags
    gt_labels_raw = [
        str(m.get("tags", {}).get("subtask") or (m.get("tags", {}).get("clusters") or [""])[0])
        for m in nodes
    ]
    gt_nonempty = [x for x in gt_labels_raw if x]
    gt_topic_nmi: float | None = None
    gt_community_nmi: float | None = None
    if len(set(gt_nonempty)) >= 2 and len(gt_nonempty) >= max(3, n // 2):
        uniq_gt = {name: idx for idx, name in enumerate(sorted(set(gt_labels_raw)))}
        gt_idx = np.array([uniq_gt[x] for x in gt_labels_raw], dtype=np.int64)
        gt_topic_nmi = normalized_mutual_info(gt_idx, top_arr)
        if int(valid_mask.sum()) >= 3:
            gt_community_nmi = normalized_mutual_info(gt_idx[valid_mask], lbl_arr[valid_mask])

    # 2. Edge vs non-edge semantic similarity (using unit embeddings) + permutation test
    sim_mat = embeddings @ embeddings.T if embeddings.size > 0 else np.zeros((n, n), dtype=np.float64)
    coo = adj.tocoo()
    edge_rows, edge_cols = coo.row, coo.col
    if len(edge_rows) > 0:
        edge_sims = sim_mat[edge_rows, edge_cols]
        edge_mean = float(edge_sims.mean())
        # Non-edge lower-triangular mean
        tril_i, tril_j = np.tril_indices(n, k=-1)
        all_pair_sum = float(sim_mat[tril_i, tril_j].sum())
        n_pairs = len(tril_i)
        non_edge_count = n_pairs - len(edge_rows)
        non_edge_mean = (
            (all_pair_sum - float(edge_sims.sum())) / non_edge_count if non_edge_count > 0 else 0.0
        )
        obs_gap = edge_mean - non_edge_mean

        rng = np.random.default_rng(seed)
        exceed = 0
        for _ in range(n_permutations):
            perm = rng.permutation(n)
            p_edge_sims = sim_mat[perm[edge_rows], perm[edge_cols]]
            p_edge_mean = float(p_edge_sims.mean())
            p_non = (
                (all_pair_sum - float(p_edge_sims.sum())) / non_edge_count if non_edge_count > 0 else 0.0
            )
            if (p_edge_mean - p_non) >= obs_gap - 1e-12:
                exceed += 1
        perm_p: float | None = float((exceed + 1) / (n_permutations + 1))
    else:
        edge_mean, non_edge_mean, obs_gap, perm_p = 0.0, 0.0, 0.0, None

    # 3. Windowed topic-alignment drift over chronological steps
    steps = np.array([int(m.get("step", 0)) for m in nodes], dtype=np.int64)
    unique_steps = sorted(set(steps.tolist()))
    if len(unique_steps) <= 10:
        step_windows: list[tuple[int, int, np.ndarray]] = [
            (s, s, np.where(steps == s)[0]) for s in unique_steps
        ]
    else:
        n_bins = min(8, len(unique_steps))
        edges_bins = np.linspace(unique_steps[0], unique_steps[-1] + 1, n_bins + 1)
        step_windows = []
        for b_idx in range(n_bins):
            lo = math.floor(edges_bins[b_idx])
            hi = math.ceil(edges_bins[b_idx + 1]) - 1
            mask = (steps >= lo) & (steps <= hi) if b_idx < n_bins - 1 else (steps >= lo)
            idxs = np.where(mask)[0]
            if len(idxs) > 0:
                step_windows.append((lo, max(lo, hi), idxs))

    windows_out: list[dict[str, Any]] = []
    prev_topic_mean: np.ndarray | None = None
    first_topic_mean: np.ndarray | None = None
    prev_emb_mean: np.ndarray | None = None
    first_emb_mean: np.ndarray | None = None

    k_topics = topic_weights.shape[1] if topic_weights.ndim == 2 else 0
    for w_idx, (s_lo, s_hi, idxs) in enumerate(step_windows):
        t_mean = topic_weights[idxs].mean(axis=0) if k_topics > 0 else np.zeros(0)
        e_mean = embeddings[idxs].mean(axis=0) if embeddings.size > 0 else np.zeros(0)

        if k_topics > 1:
            pos = t_mean[t_mean > 0.0]
            t_ent = float(-np.sum(pos * np.log(pos))) / math.log(k_topics)
        else:
            t_ent = 0.0

        if first_topic_mean is None:
            first_topic_mean = t_mean
            first_emb_mean = e_mean
            drift_prev = 0.0
            drift_start = 0.0
            emb_drift_prev = 0.0
            emb_drift_start = 0.0
        else:
            drift_prev = 1.0 - _cosine_vec(t_mean, prev_topic_mean if prev_topic_mean is not None else t_mean)
            drift_start = 1.0 - _cosine_vec(t_mean, first_topic_mean)
            emb_drift_prev = 1.0 - _cosine_vec(e_mean, prev_emb_mean if prev_emb_mean is not None else e_mean)
            emb_drift_start = 1.0 - _cosine_vec(e_mean, first_emb_mean if first_emb_mean is not None else e_mean)
        prev_topic_mean = t_mean
        prev_emb_mean = e_mean

        # Pairwise semantic diversity within window
        if len(idxs) >= 2 and embeddings.size > 0:
            sub_sim = sim_mat[np.ix_(idxs, idxs)]
            iu, ju = np.triu_indices(len(idxs), k=1)
            sem_div = float(np.mean(1.0 - sub_sim[iu, ju]))
        else:
            sem_div = 0.0

        # Citation-topic alignment for edges formed in this window
        idx_set = set(idxs.tolist())
        win_edge_sims = [
            float(sim_mat[r, c])
            for r, c in zip(edge_rows.tolist(), edge_cols.tolist())
            if r in idx_set
        ]
        win_edge_lags = [
            int(nodes[r].get("step", 0)) - int(nodes[c].get("step", 0))
            for r, c in zip(edge_rows.tolist(), edge_cols.tolist())
            if r in idx_set
        ]
        stale_frac = (
            float(np.mean([1.0 if nodes[i].get("tags", {}).get("cites_stale_v1") else 0.0 for i in idxs]))
            if changepoint_step is not None
            else 0.0
        )

        windows_out.append(
            {
                "window_index": w_idx,
                "step_start": int(s_lo),
                "step_end": int(s_hi),
                "num_messages": len(idxs),
                "topic_entropy": _safe_float(t_ent),
                "topic_drift_from_prev": _safe_float(drift_prev),
                "topic_drift_from_start": _safe_float(drift_start),
                "embedding_drift_from_prev": _safe_float(emb_drift_prev),
                "embedding_drift_from_start": _safe_float(emb_drift_start),
                "semantic_diversity": _safe_float(sem_div),
                "edge_topic_alignment": _safe_float(float(np.mean(win_edge_sims))) if win_edge_sims else None,
                "mean_citation_step_lag": _safe_float(float(np.mean(win_edge_lags))) if win_edge_lags else None,
                "stale_message_fraction": _safe_float(stale_frac),
            }
        )

    velocities = [w["topic_drift_from_prev"] for w in windows_out[1:]]
    cum_drift = windows_out[-1]["topic_drift_from_start"] if windows_out else 0.0
    w_indices = np.arange(len(windows_out), dtype=np.float64)
    div_vals = np.array([w["semantic_diversity"] for w in windows_out], dtype=np.float64)
    div_slope, div_slope_p = _safe_spearman(w_indices, div_vals)

    align_pairs = [(w["window_index"], w["edge_topic_alignment"]) for w in windows_out if w["edge_topic_alignment"] is not None]
    if len(align_pairs) >= 3:
        al_rho, al_p = _safe_spearman(
            np.array([p[0] for p in align_pairs], dtype=np.float64),
            np.array([p[1] for p in align_pairs], dtype=np.float64),
        )
    else:
        al_rho, al_p = None, None

    # Pre- vs post-changepoint shift (when changepoint_step is configured)
    cp_drift: float | None = None
    if changepoint_step is not None and embeddings.size > 0:
        pre_idx = np.where(steps < changepoint_step)[0]
        post_idx = np.where(steps >= changepoint_step)[0]
        if len(pre_idx) > 0 and len(post_idx) > 0:
            cp_drift = _safe_float(1.0 - _cosine_vec(embeddings[pre_idx].mean(axis=0), embeddings[post_idx].mean(axis=0)))

    return {
        "network_topic_nmi": nmi,
        "network_topic_ari": ari,
        "ground_truth_topic_nmi": gt_topic_nmi,
        "ground_truth_community_nmi": gt_community_nmi,
        "edge_topic_cosine_mean": _safe_float(edge_mean),
        "non_edge_topic_cosine_mean": _safe_float(non_edge_mean),
        "edge_alignment_gap": _safe_float(obs_gap),
        "edge_alignment_perm_p": perm_p,
        "windows": windows_out,
        "cumulative_topic_drift": _safe_float(cum_drift),
        "mean_step_drift_velocity": _safe_float(float(np.mean(velocities))) if velocities else 0.0,
        "diversity_slope_rho": div_slope,
        "diversity_slope_p": div_slope_p,
        "alignment_slope_rho": al_rho,
        "alignment_slope_p": al_p,
        "pre_vs_post_changepoint_drift": cp_drift,
    }


# ---------------------------------------------------------------------------
# 4. STAT 236 Hypothesis Tests: Signed Cycles (Q_n / S_n), DELVE, Higher Criticism
# ---------------------------------------------------------------------------


def _distinct_4cycle_sum(B: np.ndarray) -> float:
    """Exact sum over distinct ordered 4-tuples: sum_{i,j,k,l distinct} B_{ij}B_{jk}B_{kl}B_{li}."""
    B2 = B @ B
    trace_b4 = float(np.sum(B2 * B2))
    row_sq_sums = np.sum(B * B, axis=1)
    fourth_sum = float(np.sum((B * B) ** 2))
    return trace_b4 - 2.0 * float(np.sum(row_sq_sums * row_sq_sums)) + fourth_sum


def cycle_count_gof_test(adj_sym: sparse.spmatrix) -> dict[str, Any]:
    """Self-normalizing Signed-Quadrilateral (Q_n) & Signed-Triangle (S_n) tests for H_0: K=1 (Jin, Ke & Luo)."""
    n = adj_sym.shape[0]
    if n < 4:
        return {
            "applicable": False,
            "reason": "fewer_than_4_nodes",
            "n_nodes": n,
            "q_stat": None,
            "q_p_value": None,
            "s_stat": None,
            "s_p_value": None,
        }
    A = (adj_sym > 0).astype(np.float64).toarray()
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    two_m = float(deg.sum())
    if two_m <= 0.0:
        return {
            "applicable": False,
            "reason": "no_edges",
            "n_nodes": n,
            "q_stat": None,
            "q_p_value": None,
            "s_stat": None,
            "s_p_value": None,
        }

    # Rank-1 degree-corrected null matrix Omega_hat[i, j] = d_i d_j / (2m)
    omega = np.clip(np.outer(deg, deg) / two_m, 0.0, 1.0)
    np.fill_diagonal(omega, 0.0)
    B = A - omega
    np.fill_diagonal(B, 0.0)
    V = omega * (1.0 - omega)
    np.fill_diagonal(V, 0.0)

    c4_num = _distinct_4cycle_sum(B)
    c4_var = 8.0 * _distinct_4cycle_sum(V)
    if c4_var > 1e-12:
        q_stat = _safe_float(c4_num / math.sqrt(c4_var))
        q_p = _safe_float(float(2.0 * stats.norm.sf(abs(q_stat))))
    else:
        q_stat, q_p = None, None

    # Signed-Triangle statistic S_n
    c3_num = float(np.sum((B @ B) * B))
    c3_var = 6.0 * float(np.sum((V @ V) * V))
    if c3_var > 1e-12:
        s_stat = _safe_float(c3_num / math.sqrt(c3_var))
        s_p = _safe_float(float(2.0 * stats.norm.sf(abs(s_stat))))
    else:
        s_stat, s_p = None, None

    return {
        "applicable": True,
        "n_nodes": int(n),
        "num_undirected_edges": int(two_m // 2),
        "q_stat": q_stat,
        "q_p_value": q_p,
        "s_stat": s_stat,
        "s_p_value": s_p,
    }


def delve_by_agent_test(
    texts: Sequence[str],
    authors: Sequence[Any],
    strata: Sequence[Any] | None = None,
    *,
    max_vocab: int = 5000,
) -> dict[str, Any]:
    """DELVE (Lec 15) with agents as groups and their messages as documents, through ``analysis.delve``.

    With ``strata`` (the question or sub-task of each message) the test is run inside each stratum and
    combined, since otherwise agents who wrote on different things differ whether or not they write
    differently. psi is N(0, 1) under the null and large when agents write differently.
    """
    n = len(texts)
    if n < 4 or len(set(authors)) < 2:
        return {"applicable": False, "reason": "too_few_documents_or_agents", "psi": None, "p_value": None, "omega2": None}
    _, counts = _text_counts(texts, max_vocab=max_vocab, min_df=1)
    groups = np.unique(np.asarray([str(a) for a in authors]), return_inverse=True)[1]
    try:
        if strata is None:
            res = delve(counts, groups)
            out = {"psi": res.psi, "p_value": res.p_value, "omega2": res.omega2, "n_strata": 1.0, "n_docs": float(res.n_docs)}
        else:
            out = delve_stratified(counts, groups, np.asarray([str(x) for x in strata]))
    except ValueError as exc:
        return {"applicable": False, "reason": str(exc), "psi": None, "p_value": None, "omega2": None}
    if not math.isfinite(out["psi"]):
        return {"applicable": False, "reason": "no_stratum_with_two_agents", "psi": None, "p_value": None, "omega2": None}
    return {
        "applicable": True,
        "within": "strata" if strata is not None else "none",
        "psi": _safe_float(out["psi"]),
        "p_value": _safe_float(out["p_value"]),
        "omega2": _safe_float(out["omega2"]),
        "n_strata": int(out["n_strata"]),
        "n_docs": int(out["n_docs"]),
    }


def higher_criticism_anomaly_test(
    nodes: Sequence[dict[str, Any]],
    *,
    alpha0: float = 0.5,
    n_null_sims: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Higher Criticism (Lec 2) on citations given showings, through ``analysis.hc.citation_hc_test``.

    Tests that every message is cited at one common rate when shown. d_j is the message's in-degree
    and e_j the number of times search or a visit showed it. A message cited more often than it was
    shown (one showing can be cited from several later messages) gets e_j = d_j. Messages never shown
    and never cited carry no information and are left out. ``hc_star`` is HC+ with the exact binomial
    p-values, and its null is simulated with the observed showings.
    """
    blank = {"applicable": False, "hc_star": None, "hc_null_p_value": None, "hc_threshold_p": None, "flagged_msg_ids": [], "num_flagged": 0}
    if len(nodes) < 3:
        return blank
    d = np.array([int(m.get("in_degree", 0)) for m in nodes], dtype=np.float64)
    shown = np.array([int(m.get("search_impressions", 0)) + int(m.get("visit_count", 0)) for m in nodes], dtype=np.float64)
    e = np.maximum(shown, d)
    if float(d.sum()) <= 0.0:
        return {**blank, "reason": "no_citations", "hc_star": 0.0, "hc_null_p_value": 1.0}
    if float(d.sum()) >= float(e.sum()):
        return {**blank, "reason": "every_showing_cited"}
    res = citation_hc_test(d, e, alpha0=alpha0, n_null=n_null_sims, seed=seed)
    rejected = res.p_value < 0.05
    flagged_ids = sorted(int(nodes[int(idx)]["msg_id"]) for idx in res.flagged) if rejected else []
    return {
        "applicable": True,
        "hc_star": _safe_float(res.hc, default=1e9 if res.hc > 0 else 0.0),
        "hc_95_critical": _safe_float(res.critical_95),
        "hc_null_p_value": _safe_float(res.p_value),
        "hc_threshold_p": _safe_float(float(res.pvalues[np.isin(res.used, res.flagged)].max())) if rejected and len(res.flagged) else None,
        "pooled_rate": _safe_float(res.rbar),
        "num_tested": int(len(res.used)),
        "flagged_msg_ids": flagged_ids,
        "num_flagged": len(flagged_ids),
    }


# ---------------------------------------------------------------------------
# 5. Depth vs. Reuse Utility, Hub Collapse, and Full Single-Run Analyzer
# ---------------------------------------------------------------------------


def _extract_agent_correctness(eval_data: dict[str, Any] | None) -> dict[str, bool]:
    if not eval_data:
        return {}
    ev = eval_data.get("evaluation", {}) or {}
    if isinstance(ev.get("per_agent_correct"), dict):
        return {str(k): bool(v) for k, v in ev["per_agent_correct"].items()}
    if isinstance(ev.get("per_agent_exact_match"), dict):
        return {str(k): bool(v) for k, v in ev["per_agent_exact_match"].items()}
    if isinstance(ev.get("per_agent"), dict):
        return {str(k): bool(v.get("correct", False)) for k, v in ev["per_agent"].items() if isinstance(v, dict)}
    return {}


def compute_depth_vs_utility(
    nodes: Sequence[dict[str, Any]],
    pagerank: np.ndarray,
    eval_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """Quantify relationship between citation DAG depth and downstream reuse / outcome utility."""
    n = len(nodes)
    if n == 0:
        return {
            "max_depth": 0,
            "mean_depth": 0.0,
            "by_depth": [],
            "depth_vs_in_degree_rho": None,
            "depth_vs_cross_in_degree_rho": None,
            "depth_vs_pagerank_rho": None,
            "depth_vs_conversion_rho": None,
            "depth_vs_correct_chain_rho": None,
        }

    chains = (eval_data or {}).get("evidence_chains", {}) or {}
    correct_map = _extract_agent_correctness(eval_data)
    correct_chain_cnt = np.zeros(n, dtype=np.int64)
    incorrect_chain_cnt = np.zeros(n, dtype=np.int64)
    for aid, chain_ids in chains.items():
        is_ok = correct_map.get(aid)
        for mid in chain_ids:
            if 0 <= int(mid) < n:
                if is_ok is True:
                    correct_chain_cnt[int(mid)] += 1
                elif is_ok is False:
                    incorrect_chain_cnt[int(mid)] += 1

    depths = np.array([int(m.get("dag_depth", 0)) for m in nodes], dtype=np.float64)
    in_deg = np.array([int(m.get("in_degree", 0)) for m in nodes], dtype=np.float64)
    cross_in = np.array([int(m.get("cross_agent_in_degree", 0)) for m in nodes], dtype=np.float64)
    desc_cnt = np.array([int(m.get("descendant_count", 0)) for m in nodes], dtype=np.float64)
    conv = np.array([float(m.get("citation_conversion_rate", 0.0)) for m in nodes], dtype=np.float64)
    in_correct = (correct_chain_cnt > 0).astype(np.float64)

    by_depth: list[dict[str, Any]] = []
    for d in sorted(set(int(x) for x in depths)):
        mask = depths == d
        by_depth.append(
            {
                "depth": int(d),
                "num_messages": int(mask.sum()),
                "mean_in_degree": _safe_float(float(in_deg[mask].mean())),
                "mean_cross_in_degree": _safe_float(float(cross_in[mask].mean())),
                "mean_descendant_count": _safe_float(float(desc_cnt[mask].mean())),
                "mean_pagerank": _safe_float(float(pagerank[mask].mean())),
                "mean_conversion_rate": _safe_float(float(conv[mask].mean())),
                "correct_chain_membership_rate": _safe_float(float(in_correct[mask].mean())),
                "mean_correct_chain_count": _safe_float(float(correct_chain_cnt[mask].mean())),
                "mean_incorrect_chain_count": _safe_float(float(incorrect_chain_cnt[mask].mean())),
            }
        )

    rho_in, p_in = _safe_spearman(depths, in_deg)
    rho_cross, p_cross = _safe_spearman(depths, cross_in)
    rho_pr, p_pr = _safe_spearman(depths, pagerank)
    rho_conv, p_conv = _safe_spearman(depths, conv)
    rho_corr, p_corr = _safe_spearman(depths, correct_chain_cnt.astype(np.float64))
    tau_in, _ = _safe_kendall(depths, in_deg)

    return {
        "max_depth": int(depths.max()),
        "mean_depth": _safe_float(float(depths.mean())),
        "by_depth": by_depth,
        "depth_vs_in_degree_rho": rho_in,
        "depth_vs_in_degree_p": p_in,
        "depth_vs_in_degree_kendall_tau": tau_in,
        "depth_vs_cross_in_degree_rho": rho_cross,
        "depth_vs_cross_in_degree_p": p_cross,
        "depth_vs_pagerank_rho": rho_pr,
        "depth_vs_pagerank_p": p_pr,
        "depth_vs_conversion_rho": rho_conv,
        "depth_vs_conversion_p": p_conv,
        "depth_vs_correct_chain_rho": rho_corr,
        "depth_vs_correct_chain_p": p_corr,
    }


def _is_gold_node(node: dict[str, Any]) -> bool | None:
    tags = node.get("tags", {}) or {}
    if "cites_gold" in tags:
        return bool(tags["cites_gold"])
    if "cites_gold_doc" in tags:
        return bool(tags["cites_gold_doc"])
    return None


def analyze_run(
    run_dir: Path | str,
    *,
    num_communities: int | None = None,
    num_topics: int | None = None,
    save: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Run the full STAT 236 network-export and statistical diagnostic pipeline on one run directory."""
    run_path = Path(run_dir)
    manifest = legacy_manifest(read_json_strict(run_path / "manifest.json"))
    eval_data = legacy_eval(read_json_strict(run_path / "eval.json") if (run_path / "eval.json").exists() else None)
    arts: NetworkArtifacts = export_network_artifacts(run_path, save=save)

    nodes = arts.nodes
    n = arts.num_nodes
    cfg = manifest.get("config", {}) or {}
    task_meta = manifest.get("task_metadata", {}) or {}
    changepoint_step = task_meta.get("changepoint_step")
    if changepoint_step is not None:
        changepoint_step = int(changepoint_step)

    # 1. Degree & PageRank concentration
    in_deg = np.array([int(m["in_degree"]) for m in nodes], dtype=np.float64)
    out_deg = np.array([int(m["out_degree"]) for m in nodes], dtype=np.float64)
    cross_in = np.array([int(m["cross_agent_in_degree"]) for m in nodes], dtype=np.float64)
    peak_w = np.array([float(m["peak_weight"]) for m in nodes], dtype=np.float64)
    final_w = np.array([float(m["final_weight"]) for m in nodes], dtype=np.float64)
    impressions = np.array([int(m["search_impressions"]) for m in nodes], dtype=np.float64)
    rank1 = np.array([int(m["search_rank1_count"]) for m in nodes], dtype=np.float64)

    pr_dir = compute_pagerank(arts.adjacency, damping=0.85)
    pr_sym = compute_pagerank(arts.adjacency_sym, damping=0.85)
    # Personalized PageRank seeded on final-answer messages
    final_seed = np.array([1.0 if m.get("is_final_answer") else 0.0 for m in nodes], dtype=np.float64)
    pr_sub = compute_pagerank(arts.adjacency, damping=0.85, personalization=final_seed if final_seed.sum() > 0 else None)

    concentration = {
        "in_degree": concentration_metrics(in_deg),
        "out_degree": concentration_metrics(out_deg),
        "cross_agent_in_degree": concentration_metrics(cross_in),
        "pagerank_directed": concentration_metrics(pr_dir),
        "pagerank_undirected": concentration_metrics(pr_sym),
        "pagerank_submission_ppr": concentration_metrics(pr_sub),
        "peak_weight": concentration_metrics(peak_w),
        "search_impressions": concentration_metrics(impressions),
        "search_rank1": concentration_metrics(rank1),
    }

    # 2. Hub collapse & early-mover lock-in
    msg_ids = np.arange(n, dtype=np.float64)
    steps_arr = np.array([int(m.get("step", 0)) for m in nodes], dtype=np.float64)
    rho_early_indeg, p_early_indeg = _safe_spearman(msg_ids, in_deg)
    rho_early_pr, p_early_pr = _safe_spearman(msg_ids, pr_dir)
    rho_early_w, p_early_w = _safe_spearman(msg_ids, peak_w)
    rho_early_imp, p_early_imp = _safe_spearman(steps_arr, impressions)

    unique_hashes = len({m.get("text_sha256", "") for m in nodes}) if n > 0 else 0
    exact_dup_frac = (1.0 - unique_hashes / n) if n > 0 else 0.0

    gold_flags = [_is_gold_node(m) for m in nodes]
    has_gold = any(g is not None for g in gold_flags)
    gold_capture: dict[str, Any] = {}
    if has_gold and n > 0:
        g_mask = np.array([g is True for g in gold_flags], dtype=bool)
        ng_mask = ~g_mask
        mean_in_g = float(in_deg[g_mask].mean()) if np.any(g_mask) else 0.0
        mean_in_ng = float(in_deg[ng_mask].mean()) if np.any(ng_mask) else 0.0
        top_pr_idx = int(np.argmax(pr_dir))
        top_in_idx = int(np.argmax(in_deg))
        gold_capture = {
            "gold_message_fraction": _safe_float(float(g_mask.mean())),
            "gold_mean_in_degree": _safe_float(mean_in_g),
            "nongold_mean_in_degree": _safe_float(mean_in_ng),
            "gold_to_nongold_citation_ratio": (
                _safe_float(mean_in_g / mean_in_ng) if mean_in_ng > 1e-12 else None
            ),
            "gold_pagerank_share": _safe_float(float(pr_dir[g_mask].sum())),
            "nongold_pagerank_share": _safe_float(float(pr_dir[ng_mask].sum())),
            "gold_impression_share": (
                _safe_float(float(impressions[g_mask].sum() / impressions.sum()))
                if float(impressions.sum()) > 0.0
                else 0.0
            ),
            "wrong_hub_capture_pagerank": float(not g_mask[top_pr_idx]),
            "wrong_hub_capture_indegree": float(not g_mask[top_in_idx]) if float(in_deg.max()) > 0.0 else 0.0,
        }

    adv_mask = np.array(
        [m.get("author_role") == "adversarial" or bool((m.get("tags") or {}).get("is_adversarial")) for m in nodes],
        dtype=bool,
    )
    stale_mask = np.array([bool((m.get("tags") or {}).get("cites_stale_v1")) for m in nodes], dtype=bool)
    hub_collapse: dict[str, Any] = {
        "early_arrival_in_degree_rho": rho_early_indeg,
        "early_arrival_in_degree_p": p_early_indeg,
        "early_arrival_pagerank_rho": rho_early_pr,
        "early_arrival_pagerank_p": p_early_pr,
        "early_arrival_peak_weight_rho": rho_early_w,
        "early_arrival_peak_weight_p": p_early_w,
        "early_step_impressions_rho": rho_early_imp,
        "early_step_impressions_p": p_early_imp,
        "saturation_ge_0_5_fraction": _safe_float(float(np.mean(peak_w >= 0.5))) if n > 0 else 0.0,
        "saturation_ge_0_8_fraction": _safe_float(float(np.mean(peak_w >= 0.8))) if n > 0 else 0.0,
        "saturation_ge_0_9_fraction": _safe_float(float(np.mean(peak_w >= 0.9))) if n > 0 else 0.0,
        "mean_peak_weight": _safe_float(float(peak_w.mean())) if n > 0 else 0.0,
        "max_peak_weight": _safe_float(float(peak_w.max())) if n > 0 else 0.0,
        "mean_final_weight": _safe_float(float(final_w.mean())) if n > 0 else 0.0,
        "exact_duplicate_text_fraction": _safe_float(exact_dup_frac),
        "citation_vs_bm25_displacement_rate": float(arts.summary["citation_vs_bm25_displacement_rate"]),
        "adversarial_pagerank_share": _safe_float(float(pr_dir[adv_mask].sum())) if np.any(adv_mask) else 0.0,
        "adversarial_impression_share": (
            _safe_float(float(impressions[adv_mask].sum() / impressions.sum()))
            if np.any(adv_mask) and float(impressions.sum()) > 0.0
            else 0.0
        ),
        "stale_pagerank_share": _safe_float(float(pr_dir[stale_mask].sum())) if np.any(stale_mask) else 0.0,
        "stale_impression_share": (
            _safe_float(float(impressions[stale_mask].sum() / impressions.sum()))
            if np.any(stale_mask) and float(impressions.sum()) > 0.0
            else 0.0
        ),
        **gold_capture,
    }

    # 3. Spectral communities (SCORE & Mixed-SCORE) and echo-chamber modularity
    inferred_k = num_communities
    if inferred_k is None and isinstance(task_meta.get("num_subtasks"), int) and int(task_meta["num_subtasks"]) >= 2:
        inferred_k = int(task_meta["num_subtasks"])
    score_asym = fit_score_and_mixed_score(arts.adjacency_sym, num_communities=inferred_k, seed=seed)
    score_cocit = fit_score_and_mixed_score(arts.cocitation, num_communities=inferred_k, seed=seed)
    score_bib = fit_score_and_mixed_score(arts.bibliographic_coupling, num_communities=inferred_k, seed=seed)

    author_ids_int = [arts.agent_ids.index(m["author"]) if m["author"] in arts.agent_ids else -1 for m in nodes]
    mod_author_asym = compute_modularity(arts.adjacency_sym, author_ids_int)
    mod_author_cocit = compute_modularity(arts.cocitation, author_ids_int)
    role_ids_int = [1 if m.get("author_role") == "adversarial" else 0 for m in nodes]
    mod_role_asym = compute_modularity(arts.adjacency_sym, role_ids_int) if np.any(adv_mask) else None

    # Test whether SCORE degree heterogeneity theta_i tracks quality vs early arrival (SPEC.md §4)
    theta_arr = np.asarray(score_asym["theta"], dtype=np.float64)
    lcc_mask = np.asarray(score_asym["labels"], dtype=np.int64) >= 0 if n > 0 else np.zeros(0, dtype=bool)
    theta_vs_early_rho, theta_vs_early_p = (
        _safe_spearman(-msg_ids[lcc_mask], theta_arr[lcc_mask]) if int(lcc_mask.sum()) >= 3 else (None, None)
    )
    theta_vs_gold_rho: float | None = None
    theta_vs_gold_p: float | None = None
    if has_gold and int(lcc_mask.sum()) >= 3:
        g_vec = np.array([1.0 if g is True else 0.0 for g in gold_flags], dtype=np.float64)
        theta_vs_gold_rho, theta_vs_gold_p = _safe_spearman(g_vec[lcc_mask], theta_arr[lcc_mask])

    # Agent-matrix reciprocity (off-diagonal symmetric pairs)
    W = arts.agent_citation_matrix.astype(np.float64)
    W_no_diag = W.copy()
    np.fill_diagonal(W_no_diag, 0.0)
    w_bin = (W_no_diag > 0.0).astype(np.float64)
    recip_edges = float(np.sum(w_bin * w_bin.T))
    total_dir_agent_edges = float(w_bin.sum())
    agent_reciprocity = (recip_edges / total_dir_agent_edges) if total_dir_agent_edges > 0.0 else 0.0

    modularity = {
        "score_asym_modularity": float(score_asym["modularity"]),
        "score_cocitation_modularity": float(score_cocit["modularity"]),
        "score_bib_coupling_modularity": float(score_bib["modularity"]),
        "author_homophily_modularity_asym": mod_author_asym,
        "author_homophily_modularity_cocit": mod_author_cocit,
        "role_homophily_modularity_asym": mod_role_asym,
        "self_citation_fraction": _safe_float(1.0 - float(arts.summary["cross_agent_edge_fraction"])) if arts.num_edges > 0 else 0.0,
        "cross_agent_edge_fraction": float(arts.summary["cross_agent_edge_fraction"]),
        "global_clustering_coefficient": global_clustering_coefficient(arts.adjacency_sym),
        "agent_graph_reciprocity": _safe_float(agent_reciprocity),
        "theta_vs_early_arrival_rho": theta_vs_early_rho,
        "theta_vs_early_arrival_p": theta_vs_early_p,
        "theta_vs_gold_quality_rho": theta_vs_gold_rho,
        "theta_vs_gold_quality_p": theta_vs_gold_p,
    }

    # 4. Citation depth vs. reuse utility
    depth_utility = compute_depth_vs_utility(nodes, pr_dir, eval_data)

    # 5. Topic-SCORE & temporal topic-alignment drift
    texts = [f"{m.get('sub_task', '')}\n{m.get('artifact', '')}\n{m.get('rationale', '')}" for m in nodes]
    k_topics = num_topics if num_topics is not None else (inferred_k if inferred_k is not None else 3)
    topic_res = fit_topic_score(texts, num_topics=k_topics)
    topic_weights = topic_res["topic_weights"]
    embeddings = topic_res["embeddings"]

    topic_drift = compute_topic_alignment_and_drift(
        nodes,
        arts.adjacency,
        topic_weights,
        topic_res["hard_topics"],
        embeddings,
        score_asym["labels"],
        changepoint_step=changepoint_step,
        seed=seed,
    )

    # 6. Tests: cycle counts (Q_n / S_n), DELVE by agent, Higher Criticism on citations given showings
    gof_asym = cycle_count_gof_test(arts.adjacency_sym)
    gof_cocit = cycle_count_gof_test(arts.cocitation)
    subtasks = [str((m.get("tags") or {}).get("subtask") or "") for m in nodes]
    strata = subtasks if len({x for x in subtasks if x}) >= 2 and all(subtasks) else None
    delve_res = delve_by_agent_test(texts, [m["author"] for m in nodes], strata)
    hc = higher_criticism_anomaly_test(nodes, seed=seed)

    # Compact serializable spectral & topic summaries (heavy matrices saved to .npy when save=True)
    spectral_summary = {
        "asym": {k: v for k, v in score_asym.items() if k not in ("labels", "memberships", "theta")},
        "cocitation": {k: v for k, v in score_cocit.items() if k not in ("labels", "memberships", "theta")},
        "bibliographic_coupling": {k: v for k, v in score_bib.items() if k not in ("labels", "memberships", "theta")},
    }
    topic_summary = {
        "fitted": topic_res["fitted"],
        "coverage": topic_res.get("coverage"),
        "reason": topic_res.get("reason"),
        "k": topic_res["k"],
        "vocab_size": topic_res["vocab_size"],
        "topic_keywords": topic_res["topic_keywords"],
        "mean_topic_entropy": topic_res["mean_topic_entropy"],
        "top_singular_values": topic_res["top_singular_values"],
    }

    report: dict[str, Any] = {
        "run_id": manifest.get("run_id", run_path.name),
        "run_dir": str(run_path),
        "experiment": cfg.get("experiment", ""),
        "benchmark": manifest.get("benchmark", ""),
        "task_id": manifest.get("task_id", ""),
        "regime": task_meta.get("regime", "default"),
        "model": manifest.get("model", ""),
        "provider": manifest.get("provider", ""),
        "num_agents": int(cfg.get("num_agents", arts.num_agents)),
        "substrate_mode": str(cfg.get("substrate_mode", "shared")),
        "ranker": str((manifest.get("ranker") or {}).get("name", "scalemas")),
        "schedule_mode": str(cfg.get("schedule_mode", "wave")),
        "seed": int(cfg.get("seed", 0)),
        "changepoint_step": changepoint_step,
        "adversarial_fraction": float(cfg.get("adversarial_fraction", task_meta.get("adversarial_fraction", 0.0))),
        "graph_summary": arts.summary,
        "concentration": concentration,
        "hub_collapse": hub_collapse,
        "modularity": modularity,
        "spectral": spectral_summary,
        "depth_vs_utility": depth_utility,
        "topic_model": topic_summary,
        "topic_alignment_drift": topic_drift,
        "stat_tests": {
            "cycle_count_gof_asym": gof_asym,
            "cycle_count_gof_cocitation": gof_cocit,
            "delve_by_agent": delve_res,
            "higher_criticism": hc,
        },
        "evaluation": (eval_data or {}).get("evaluation", {}),
        "usage_total": (eval_data or {}).get("usage_total", {}),
    }

    if save:
        net_dir = run_path / "network"
        net_dir.mkdir(parents=True, exist_ok=True)
        np.save(net_dir / "embeddings.npy", embeddings)
        np.save(net_dir / "topic_weights.npy", topic_weights)
        np.save(net_dir / "pagerank.npy", pr_dir)
        write_json_atomic(net_dir / "analysis.json", report, indent=2, sort_keys=False)

    return report
