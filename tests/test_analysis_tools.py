"""The course's tools against the slides: SCORE, Mixed-SCORE, Topic-SCORE, Higher Criticism, DELVE."""

from __future__ import annotations

import numpy as np
import pytest

from analysis import simulate as sim
from analysis.delve import delve, delve_stratified
from analysis.hc import (
    binomial_pvalues,
    citation_hc_test,
    citation_zscores,
    hc_gumbel_critical,
    hc_null_sample,
    hc_objective,
    hc_threshold_selection,
    higher_criticism,
    phase_region,
    pvalues_from_z,
    rare_weak_coordinates,
    rho_detect,
    rho_exact,
)
from analysis.score import (
    align_columns,
    barycentric_coordinates,
    clustering_error,
    leading_eigenpairs,
    membership_error,
    mixed_score,
    score,
    score_ratios,
    successive_projection,
    vertex_hunting,
)
from analysis.topic_score import topic_score

# ----- SCORE and Mixed-SCORE (Lectures 9 and 10) -----


def _dcmm(n: int = 240, seed: int = 0):
    rng = np.random.default_rng(seed)
    Pi = sim.random_memberships(n, 3, rng)
    theta = rng.uniform(0.2, 1.0, size=n)
    P = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.5], [0.1, 0.5, 1.0]])
    return theta, Pi, P, rng


def test_mixed_score_is_exact_on_the_expected_matrix() -> None:
    theta, Pi, P, _ = _dcmm()
    fit = mixed_score(sim.dcmm_mean(theta, Pi, P), 3)
    assert membership_error(fit.memberships, Pi) < 1e-10
    perm = align_columns(fit.memberships, Pi)
    assert np.allclose(fit.P[np.ix_(perm, perm)], P, atol=1e-10)
    assert np.allclose(fit.theta, theta, rtol=1e-9)
    # Slide 23 of Lecture 10: pi is w / b_1 renormalised, and w alone is not pi when P is uneven.
    assert membership_error(fit.weights, Pi) > 0.02


def test_score_ratios_cancel_the_degree_parameters() -> None:
    theta, Pi, P, _ = _dcmm()
    pure = Pi.max(axis=1) == 1.0
    Om = sim.dcmm_mean(theta[pure], Pi[pure], P)
    lam, xi = leading_eigenpairs(Om, 3)
    assert abs(lam[0]) >= abs(lam[1]) >= abs(lam[2])
    R = score_ratios(xi)
    labels = Pi[pure].argmax(axis=1)
    # Lecture 9, slide 21: R has K distinct rows, one per community, whatever theta is.
    for k in range(3):
        assert np.allclose(R[labels == k], R[labels == k][0], atol=1e-8)
    assert clustering_error(score(Om, 3).labels, labels) == 0.0


def test_score_and_mixed_score_recover_a_noisy_network() -> None:
    theta, Pi, P, rng = _dcmm(n=600, seed=3)
    A = sim.sample_dcmm(theta, Pi, P, rng)
    pure = Pi.max(axis=1) == 1.0
    assert clustering_error(score(A, 3).labels[pure], Pi[pure].argmax(axis=1)) < 0.1
    flat = float(np.abs(1.0 / 3 - Pi).sum(axis=1).mean())
    assert membership_error(mixed_score(A, 3, vertex_method="svs+").memberships, Pi) < 0.5 * flat


def test_mixed_score_restricts_to_the_giant_component() -> None:
    theta, Pi, P, rng = _dcmm(n=200, seed=5)
    A = sim.sample_dcmm(theta * 2.0, Pi, P, rng, counts=True)
    A = np.pad(A, ((0, 3), (0, 3)))  # three isolated nodes
    fit = mixed_score(A, 3)
    assert len(fit.nodes) <= 200
    assert np.isnan(fit.memberships[200:]).all()
    assert score(A, 3).labels[200:].tolist() == [-1, -1, -1]


def test_vertex_hunting_and_barycentric_coordinates() -> None:
    rng = np.random.default_rng(1)
    V = np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 3.0]])
    W = np.vstack([np.eye(3), rng.dirichlet(np.ones(3), size=60)])
    X = W @ V
    found = X[successive_projection(X, 3)]
    assert sorted(map(tuple, np.round(found, 8))) == sorted(map(tuple, V))
    assert np.allclose(barycentric_coordinates(X, V), W, atol=1e-10)
    # A point outside the simplex is truncated and renormalised (Lecture 10, slide 24).
    outside = barycentric_coordinates(np.array([[-1.0, -1.0]]), V)
    assert np.allclose(outside, [[1.0, 0.0, 0.0]])
    # The denoised versions average neighbours, so they need several pure points at each vertex.
    W_many = np.vstack([np.repeat(np.eye(3), 25, axis=0), rng.dirichlet(np.ones(3), size=80)])
    X_many = W_many @ V + rng.normal(scale=0.03, size=(155, 2))
    for method in ("sp", "svs", "svs+"):
        est = vertex_hunting(X_many, 3, method=method)
        nearest = np.abs(est[:, None, :] - V[None, :, :]).sum(axis=2).min(axis=1)
        assert nearest.max() < 0.4, method


def test_mixed_score_reports_when_b1_is_undefined() -> None:
    rng = np.random.default_rng(0)
    A = (rng.random((30, 30)) < 0.2).astype(float)
    A = np.triu(A, 1)
    A = A + A.T
    try:
        mixed_score(A, 5)
    except ValueError as exc:
        assert "b_1" in str(exc) or "giant component" in str(exc)


# ----- Topic-SCORE (Lecture 13) -----


def test_topic_score_is_exact_without_noise_whatever_the_lengths() -> None:
    rng = np.random.default_rng(2)
    K, p, n = 3, 200, 150
    A = sim.random_topics(p, K, rng)
    W = sim.random_memberships(n, K, rng)
    lengths = rng.integers(20, 2000, size=n)
    fit = topic_score((W @ A.T) * lengths[:, None], K, vertex_method="sp")
    assert membership_error(fit.weights, W) < 1e-8
    perm = align_columns(fit.weights, W)
    assert np.abs(fit.topics[:, perm] - A).max() < 1e-10
    assert fit.coverage == 1.0
    # An anchor word of topic k has a_j(k) = 1 (slide 39).
    assert np.allclose(fit.anchor_scores()[:30].max(axis=1), 1.0)


def test_topic_score_recovers_weights_from_counts() -> None:
    rng = np.random.default_rng(4)
    K, p, n = 3, 300, 200
    A = sim.random_topics(p, K, rng)
    W = sim.random_memberships(n, K, rng)
    X = sim.sample_topic_corpus(A, W, rng.integers(300, 900, size=n), rng)
    flat = float(np.abs(1.0 / K - W).sum(axis=1).mean())
    assert membership_error(topic_score(X, K).weights, W) < 0.25 * flat


def test_topic_score_fits_the_connected_part_of_a_corpus() -> None:
    rng = np.random.default_rng(6)
    K, p, n = 2, 80, 60
    A = sim.random_topics(p, K, rng, anchors=5)
    X = sim.sample_topic_corpus(A, sim.random_memberships(n, K, rng), np.full(n, 300), rng)
    island = np.zeros((4, p + 3))
    island[:, p:] = 5.0  # four documents on three words that nothing else uses
    full = np.vstack([np.hstack([X, np.zeros((n, 3))]), island])
    fit = topic_score(full, K)
    assert len(fit.docs) == n and fit.coverage < 1.0
    assert np.isnan(fit.weights[n:]).all() and np.isnan(fit.topics[p:]).all()


# ----- Higher Criticism (Lectures 2 to 5) -----


def test_hc_scores_follow_slide_20() -> None:
    pv = np.array([0.5, 0.001, 0.2, 0.9, 0.04, 0.6, 0.3, 0.8, 0.7, 0.1])
    ordered, scores = hc_objective(pv)
    p = pv.size
    k = np.arange(1, p + 1)
    assert np.allclose(scores, np.sqrt(p) * (k / p - ordered) / np.sqrt(ordered * (1 - ordered)))
    star = higher_criticism(pv, variant="star")
    assert star.k == 1 and np.isclose(star.hc, scores[0])  # the tiny p-value dominates HC*
    plus = higher_criticism(pv, variant="plus")
    assert plus.k == 4 and np.isclose(plus.hc, scores[3])  # HC+ skips 0.001, 0.04 and 0.1, which are <= 1/p
    assert plus.threshold == 0.2 and np.isclose(plus.hc, np.sqrt(10) * (0.4 - 0.2) / 0.4)


def test_hc_critical_values_match_slide_26() -> None:
    assert round(hc_gumbel_critical(1000, 0.05), 2) == 3.00
    assert round(hc_gumbel_critical(5000, 0.05), 2) == 3.08
    assert round(hc_gumbel_critical(1000, 0.01), 2) == 3.83
    null = hc_null_sample(1000, 4000, seed=1)
    assert abs(np.quantile(null, 0.95) - 3.17) < 0.12
    # HC* has the heavy tail that HC+ was introduced to remove (slide 20).
    assert np.quantile(hc_null_sample(1000, 4000, variant="star", seed=1), 0.99) > 6.0


def test_hc_detects_rare_weak_signals_above_the_boundary_only() -> None:
    p = 20000
    crit = np.quantile(hc_null_sample(p, 600, seed=0), 0.95)
    rng = np.random.default_rng(0)

    def power(vartheta: float, r: float) -> float:
        hits = 0
        for _ in range(40):
            z, _ = sim.sample_rare_weak(p, vartheta, r, rng)
            hits += higher_criticism(pvalues_from_z(z, "greater")).hc > crit
        return hits / 40

    assert power(0.6, 0.02) < 0.3  # far below rho(0.6) = 0.1
    assert power(0.6, 0.6) > 0.9


def test_phase_diagram_boundaries() -> None:
    assert rho_detect(0.4) == 0.0
    assert np.isclose(rho_detect(0.6), 0.1)
    assert np.isclose(rho_detect(0.84), (1 - 0.4) ** 2)
    assert np.isclose(rho_exact(0.75), 2.25)
    assert phase_region(0.6, 0.05) == "undetectable"
    assert phase_region(0.6, 0.3) == "detectable, not recoverable"
    assert phase_region(0.6, 1.0) == "almost fully recoverable"
    assert phase_region(0.6, 3.0) == "exactly recoverable"
    vartheta, r = rare_weak_coordinates(10000, 100, np.sqrt(2 * 0.5 * np.log(10000)))
    assert np.isclose(vartheta, 0.5) and np.isclose(r, 0.5)


def test_hc_thresholding_selects_the_small_pvalues() -> None:
    rng = np.random.default_rng(0)
    pv = rng.random(500)
    pv[:25] = rng.random(25) * 1e-4
    chosen = hc_threshold_selection(pv)
    assert chosen[:25].all() and chosen.sum() < 80
    assert not hc_threshold_selection(np.linspace(0.5, 1.0, 50)).any()


def test_citation_zscores_and_binomial_pvalues() -> None:
    d = np.array([0, 2, 5, 0])
    e = np.array([4, 4, 10, 0])
    z, used, rbar = citation_zscores(d, e)
    assert used.tolist() == [0, 1, 2] and np.isclose(rbar, 7 / 18)
    assert np.allclose(z, (d[:3] - e[:3] * rbar) / np.sqrt(e[:3] * rbar * (1 - rbar)))
    with pytest.raises(ValueError):
        citation_zscores(np.array([3]), np.array([2]))
    rng = np.random.default_rng(0)
    e_big = rng.integers(1, 12, size=20000)
    pv = binomial_pvalues(rng.binomial(e_big, 0.3), e_big, 0.3, rng=rng)
    # Randomised exact p-values are uniform under the null even when counts are tiny.
    assert abs(pv.mean() - 0.5) < 0.01 and abs((pv < 0.05).mean() - 0.05) < 0.006


def test_citation_hc_test_level_and_power() -> None:
    rng = np.random.default_rng(1)
    rejections = 0
    for rep in range(60):
        e = rng.integers(1, 30, size=300)
        rejections += citation_hc_test(rng.binomial(e, 0.25), e, n_null=150, seed=rep).p_value < 0.05
    assert rejections <= 9  # 5% of 60 is 3
    e = rng.integers(10, 60, size=600)
    wrong = np.arange(600) < 40
    res = citation_hc_test(rng.binomial(e, np.where(wrong, 0.05, 0.25)), e, n_null=300, seed=0)
    assert res.p_value < 0.01
    assert wrong[res.flagged].mean() > 0.6


# ----- DELVE (Lecture 15) -----


def _delve_by_definition(X: np.ndarray, g: np.ndarray) -> tuple[float, float]:
    """T and V summed term by term as on slides 7 and 8, with the two corrections in analysis.delve."""
    n, p = X.shape
    N = X.sum(axis=1)
    a = N.sum()
    groups = [np.flatnonzero(g == k) for k in np.unique(g)]
    mu = X.sum(axis=0) / a
    T = 0.0
    V = 0.0
    for S in groups:
        a_k = N[S].sum()
        c = 1 / a_k - 1 / a
        mu_k = X[S].sum(axis=0) / a_k
        T += a_k * ((mu_k - mu) ** 2).sum()
        for i in S:
            for j in range(p):
                T -= c * X[i, j] * (N[i] - X[i, j]) / (N[i] - 1)
                V += 2 * c**2 * (N[i] * X[i, j] ** 2 / (N[i] - 1) - N[i] * X[i, j] * (N[i] - X[i, j]) / (N[i] - 1) ** 2)
            for m in S:
                if m != i:
                    V += 2 * c**2 * (X[i] * X[m]).sum()
    for S in groups:
        for S2 in groups:
            if S is not S2:
                for i in S:
                    for m in S2:
                        V += 2 / a**2 * (X[i] * X[m]).sum()
    return T, V


def test_delve_equals_its_definition_term_by_term() -> None:
    rng = np.random.default_rng(0)
    X = rng.multinomial(12, rng.dirichlet(np.ones(9)), size=14).astype(float)
    g = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3])
    T, V = _delve_by_definition(X, g)
    res = delve(X, g)
    assert np.isclose(res.T, T) and np.isclose(res.V, V)
    assert np.isclose(res.psi, T / np.sqrt(V))
    assert np.isclose(sum(res.V_parts), V)


def test_delve_is_unbiased_and_standard_normal_under_the_null() -> None:
    rng = np.random.default_rng(1)
    p = 300
    for K, docs in ((2, 40), (6, 12)):
        psi, T, slide = [], [], []
        for _ in range(500):
            mu = rng.dirichlet(np.full(p, 0.3))
            X, g = sim.sample_group_documents(np.tile(mu, (K, 1)), docs, (20, 40), rng)
            res = delve(X, g)
            v1, v2, v3 = res.V_parts
            psi.append(res.psi)
            T.append(res.T)
            slide.append(res.T / np.sqrt(v1 + 2 * v2 + v3))
        assert abs(np.mean(T)) < 4 * np.std(T) / np.sqrt(500)
        assert 0.88 < np.std(psi) < 1.12
        assert abs(np.mean(psi)) < 0.15
        if K == 2:
            # Slide 8 prints 4 where the paper has 2, which shrinks psi by sqrt(2/3) for two groups.
            assert np.std(slide) < 0.9 < np.std(psi)


def test_delve_has_power_and_drops_documents_it_cannot_use() -> None:
    rng = np.random.default_rng(2)
    p = 300
    mu = rng.dirichlet(np.full(p, 0.3), size=4)
    means = 0.8 * mu[:1] + 0.2 * mu
    X, g = sim.sample_group_documents(means, 30, (30, 50), rng)
    res = delve(X, g)
    assert res.psi > 4.0 and res.p_value < 1e-4 and res.omega2 > 0
    X[0] = 0
    X[0, 0] = 1  # a one-word document has no N - 1
    assert delve(X, g).n_dropped == 1
    with pytest.raises(ValueError):
        delve(X[:5], np.zeros(5))


def test_delve_stratified_separates_what_from_how() -> None:
    rng = np.random.default_rng(3)
    p = 300
    topics = rng.dirichlet(np.full(p, 0.2), size=4)
    topic = rng.integers(4, size=320)
    agent = rng.integers(8, size=320)
    X = np.vstack([rng.multinomial(40, topics[t]) for t in topic])
    # Agents write alike but on different topics by chance: the plain test rejects, the stratified one does not.
    assert delve(X, agent).psi > 3.0
    assert abs(delve_stratified(X, agent, topic)["psi"]) < 3.0
