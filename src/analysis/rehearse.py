"""Rehearsal of every tool on simulated data with planted truth.

    python -m analysis.rehearse                 every experiment, tables to docs/rehearsal.md
    python -m analysis.rehearse --only hc,delve only the experiments whose name starts with one of these,
                                                keeping the other tables as they are in docs/rehearsal.json
    python -m analysis.rehearse --quick --out /tmp/r.md   a tenth of the replications, for a smoke test

Each experiment returns a table. A row is one condition, and its numbers are means
over replications unless the column says otherwise. "reject" is the share of
replications in which a level-0.05 test rejects, so under a null it should be near
0.05, give or take 2 sqrt(0.05 * 0.95 / replications).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse, stats

from analysis import simulate as sim
from analysis.arrays import agent_matrix, choice_sets, cocitation, symmetrize
from analysis.delve import delve
from analysis.hc import (
    citation_hc_test,
    hc_gumbel_critical,
    hc_null_sample,
    higher_criticism,
    innovated_pvalues,
    pc_adjusted_pvalues,
    pvalues_from_z,
    rho_detect,
)
from analysis.properties import (
    _text_attributes,
    _text_labels,
    agent_correlation,
    agents_write_differently,
    chosen_if_right,
    chosen_when_shown,
    citation_phase_point,
    citation_structure_test,
    correction_effect_on_showing,
    coverage_summary,
    fit_correlation_decay,
    independent_lines,
    mistake_reproduction,
    popularity_decomposition,
    position_propensities,
    shown_or_chosen,
    time_to_correction,
    who_does_what,
    winner_consistency,
)
from analysis.score import barycentric_coordinates, clustering_error, membership_error, mixed_score, score, score_plus, score_with_attributes
from analysis.sgnq import sgnq_cocitation_test, sgnq_directed_test, sgnq_test
from analysis.survival import kaplan_meier
from analysis.topic_score import topic_score

Table = dict[str, Any]
EXPERIMENTS: dict[str, Callable[[float], Table]] = {}


def experiment(name: str) -> Callable[[Callable[[float], Table]], Callable[[float], Table]]:
    def register(fn: Callable[[float], Table]) -> Callable[[float], Table]:
        EXPERIMENTS[name] = fn
        return fn

    return register


def _reps(n: int, scale: float) -> int:
    return max(4, int(round(n * scale)))


def _table(title: str, columns: list[str], rows: list[list[Any]], note: str = "") -> Table:
    return {"title": title, "columns": columns, "rows": rows, "note": note}


def _mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.nanmean(arr)) if arr.size and np.any(np.isfinite(arr)) else float("nan")


# ---------------------------------------------------------------------------
# SCORE and Mixed-SCORE
# ---------------------------------------------------------------------------


def _dcmm_case(n: int, K: int, degree: float, rng: np.random.Generator, *, off: float = 0.2, sigma: float = 0.5, pure: float = 0.5):
    Pi = sim.random_memberships(n, K, rng, pure_share=pure)
    P = off + (1.0 - off) * np.eye(K)
    theta = np.exp(rng.normal(0.0, sigma, size=n))
    Om = sim.dcmm_mean(theta, Pi, P)
    np.fill_diagonal(Om, 0.0)
    theta = theta * np.sqrt(degree / Om.sum(axis=1).mean())
    return theta, Pi, P


@experiment("score_exact")
def score_exact(scale: float) -> Table:
    rng = np.random.default_rng(0)
    n, K = 300, 3
    Pi = sim.random_memberships(n, K, rng)
    theta = rng.uniform(0.2, 1.0, size=n)
    P = np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.5], [0.1, 0.5, 1.0]])
    Om = sim.dcmm_mean(theta, Pi, P)
    fit = mixed_score(Om, K)
    xi1 = fit.eigenvectors[:, 0]
    naive_theta = xi1 * (xi1 @ theta) / (xi1 @ xi1)
    rows = [
        ["pi_hat, mean L1 error", membership_error(fit.memberships, Pi)],
        ["pi_hat without the b_1 step (the earlier code), mean L1 error", membership_error(fit.weights, Pi)],
        ["theta_hat = xi_1 / (pi' b_1), largest relative error", float(np.max(np.abs(fit.theta / theta - 1.0)))],
        ["theta_hat proportional to xi_1 (the earlier code), largest relative error", float(np.max(np.abs(naive_theta / theta - 1.0)))],
        ["P_hat, largest entry error up to relabelling", float(np.abs(np.sort(fit.P.ravel()) - np.sort(P.ravel())).max())],
    ]
    return _table(
        "Mixed-SCORE on a noiseless DCMM (n = 300, K = 3, half the nodes mixed)",
        ["quantity", "value"],
        rows,
        "Exact recovery is what the slides' identities promise, and it needs the b_1 step.",
    )


@experiment("score_sizes")
def score_sizes(scale: float) -> Table:
    reps = _reps(20, scale)
    K = 4
    rows = []
    for off in (0.2, 0.02):
        for degree in (20, 60, 200):
            for n in (16, 64, 256, 1024):
                rng = np.random.default_rng(1000 * n + degree + int(100 * off))
                out: dict[str, list[float]] = {k: [] for k in ("score", "sp", "svs+", "failed", "oracle")}
                flat = []
                for _ in range(reps):
                    theta, Pi, P = _dcmm_case(n, K, degree, rng, off=off)
                    A = sim.sample_dcmm(theta, Pi, P, rng, counts=True)
                    pure = Pi.max(axis=1) == 1.0
                    flat.append(float(np.abs(1.0 / K - Pi).sum(axis=1).mean()))
                    try:
                        labels = score(A, K).labels
                        out["score"].append(clustering_error(labels[pure], Pi[pure].argmax(axis=1)))
                    except ValueError:
                        out["score"].append(np.nan)
                    failed = 0.0
                    for method in ("sp", "svs+"):
                        try:
                            fit = mixed_score(A, K, vertex_method=method)
                            out[method].append(membership_error(fit.memberships, Pi))
                            if method == "sp":
                                # With the vertices placed at the mean of each community's pure nodes.
                                R = fit.ratios
                                sub = Pi[fit.nodes]
                                V = np.vstack([R[(sub[:, k] == 1.0)].mean(axis=0) for k in range(K)])
                                inner = fit.eigenvalues[0] + np.einsum("kj,j,kj->k", V, fit.eigenvalues[1:], V)
                                if np.all(inner > 0):
                                    Pio = barycentric_coordinates(R, V) / inner**-0.5
                                    Pio /= Pio.sum(axis=1, keepdims=True)
                                    out["oracle"].append(float(np.abs(Pio - sub).sum(axis=1).mean()))
                        except ValueError:
                            out[method].append(np.nan)
                            failed = 1.0 if method == "sp" else failed
                    out["failed"].append(failed)
                rows.append([off, degree, n, _mean(out["score"]), _mean(out["sp"]), _mean(out["svs+"]), _mean(out["oracle"]), _mean(flat), _mean(out["failed"])])
    return _table(
        "SCORE and Mixed-SCORE across sizes (K = 4, counts with the given mean weighted degree)",
        ["P off the diagonal", "degree", "n", "SCORE error", "pi error (SP)", "pi error (SVS+)", "pi error (true vertices)", "pi error of 1/K", "failed"],
        rows,
        "P has ones on the diagonal, so 0.02 off it is agents who almost only cite within a domain and 0.2 is a fifth "
        "as often across. SCORE error is the share of pure nodes mis-clustered. pi error is the mean L1 distance to "
        "the true memberships over the fits that could be made, which is 2 at worst. 'pi error of 1/K' is what "
        "answering 1/K for everyone scores, so an estimate is only informative well below it. 'failed' is the share of "
        "fits in which b_1 was undefined. These fits take the K eigenvalues largest in absolute value, as the slides do. "
        "`ext_eigen` shows that most of the failures and much of the error up to 256 nodes come from that rule.",
    )


# ---------------------------------------------------------------------------
# The exposure argument in the DCMM
# ---------------------------------------------------------------------------


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    if ok.sum() < 3:
        return float("nan")
    return float(np.corrcoef(np.log(a[ok]), np.log(b[ok]))[0, 1])


@experiment("exposure_by_node")
def exposure_by_node(scale: float) -> Table:
    reps = _reps(30, scale)
    n, K = 128, 3
    P = 0.25 + 0.75 * np.eye(K)
    rows = []
    for sigma_e in (0.0, 0.5, 1.0):
        rng = np.random.default_rng(int(10 * sigma_e) + 7)
        acc: dict[str, list[float]] = {k: [] for k in ("pop", "pi_w", "pi_r", "th_w_ek", "th_w_k", "th_r_k", "th_r_e", "pairs0")}
        for _ in range(reps):
            Pi = sim.random_memberships(n, K, rng)
            eps = np.exp(rng.normal(0.0, sigma_e, size=n))
            eps /= np.sqrt(np.mean(np.outer(eps, eps)))
            kappa = np.exp(rng.normal(0.0, 0.3, size=n))
            kappa /= kappa.max()
            acc["pop"].append(membership_error(mixed_score(sim.dcmm_mean(eps * kappa, Pi, P), K).memberships, Pi))
            draw = sim.sample_shown_and_cited(Pi, P, rng, shows=40.0, cite=0.9, appeal=kappa, visibility=eps, directed=False)
            W, E = draw["W_bar"], draw["E_bar"]
            rates = np.where(E > 0, W / np.where(E > 0, E, 1.0), 0.0)
            acc["pairs0"].append(float((E[np.triu_indices(n, 1)] == 0).mean()))
            try:
                fw = mixed_score(W, K, vertex_method="svs+")
                acc["pi_w"].append(membership_error(fw.memberships, Pi))
                acc["th_w_ek"].append(_corr(fw.theta, eps * kappa))
                acc["th_w_k"].append(_corr(fw.theta, kappa))
            except ValueError:
                acc["pi_w"].append(np.nan)
            try:
                fr = mixed_score(rates, K, vertex_method="svs+")
                acc["pi_r"].append(membership_error(fr.memberships, Pi))
                acc["th_r_k"].append(_corr(fr.theta, kappa))
                acc["th_r_e"].append(_corr(fr.theta, eps))
            except ValueError:
                acc["pi_r"].append(np.nan)
        rows.append([sigma_e] + [_mean(acc[k]) for k in ("pop", "pi_w", "pi_r", "th_w_ek", "th_w_k", "th_r_k", "th_r_e", "pairs0")])
    return _table(
        "Exposure that varies only by node, in the symmetric form of section 2 (n = 128, K = 3)",
        [
            "sd of log exposure",
            "pi error without noise, W_bar",
            "pi error, W_bar",
            "pi error, rates",
            "corr(theta_W, exposure x appeal)",
            "corr(theta_W, appeal)",
            "corr(theta_rate, appeal)",
            "corr(theta_rate, exposure)",
            "pairs never shown",
        ],
        rows,
        "The claim is about the expectation, so it holds if the error without noise is zero in every row, theta from "
        "W_bar follows exposure times appeal, and theta from the rates follows appeal alone. With noise the error "
        "grows with the spread of exposure, as it does with any degree heterogeneity, since an agent shown little has few citations.",
    )


def _population_directed(Pi: np.ndarray, P: np.ndarray, vis: np.ndarray) -> np.ndarray:
    match = Pi @ P @ Pi.T
    return (vis[None, :] + vis[:, None]) * match


@experiment("exposure_directed")
def exposure_directed(scale: float) -> Table:
    reps = _reps(30, scale)
    n, K = 128, 3
    P = 0.25 + 0.75 * np.eye(K)
    rows = []
    for sigma_v in (0.0, 0.5, 1.0, 1.5):
        rng = np.random.default_rng(int(10 * sigma_v) + 11)
        acc: dict[str, list[float]] = {k: [] for k in ("pop_add", "pop_geo", "pop_mult", "noisy_add", "noisy_geo", "noisy_mult", "score_add", "score_geo", "score_mult")}
        for _ in range(reps):
            Pi = sim.random_memberships(n, K, rng)
            vis = np.exp(rng.normal(0.0, sigma_v, size=n))
            vis /= vis.mean()
            pure = Pi.max(axis=1) == 1.0
            truth = Pi[pure].argmax(axis=1)
            # What W + W' is in expectation when every agent reads alike and is seen unequally.
            add = _population_directed(Pi, P, vis)
            # The DCMM with the same node factors, for comparison.
            mult = sim.dcmm_mean(vis, Pi, P)
            directed_mean = vis[None, :] * (Pi @ P @ Pi.T)
            geo = np.sqrt(directed_mean * directed_mean.T)
            for key, Om in (("pop_add", add), ("pop_geo", geo), ("pop_mult", mult)):
                try:
                    acc[key].append(membership_error(mixed_score(Om, K).memberships, Pi))
                except ValueError:
                    acc[key].append(np.nan)
            draw = sim.sample_shown_and_cited(Pi, P, rng, shows=60.0 / n * 20.0, cite=0.9, visibility=vis, directed=True)
            Wd = draw["W_bar"]
            theta_m = np.sqrt(vis) * np.sqrt(Wd.sum() / max(sim.dcmm_mean(np.sqrt(vis), Pi, P).sum(), 1e-12))
            Wm = sim.sample_dcmm(theta_m, Pi, P, rng, counts=True)
            Wg = np.sqrt(draw["W"] * draw["W"].T)
            for key, mat in (("noisy_add", Wd), ("noisy_geo", Wg), ("noisy_mult", Wm)):
                try:
                    acc[key].append(membership_error(mixed_score(mat, K, vertex_method="svs+").memberships, Pi))
                except ValueError:
                    acc[key].append(np.nan)
            for key, mat in (("score_add", Wd), ("score_geo", Wg), ("score_mult", Wm)):
                try:
                    acc[key].append(clustering_error(score(mat, K).labels[pure], truth))
                except ValueError:
                    acc[key].append(np.nan)
        rows.append([sigma_v] + [_mean(acc[k]) for k in ("pop_add", "pop_geo", "pop_mult", "noisy_add", "noisy_geo", "noisy_mult", "score_add", "score_geo", "score_mult")])
    return _table(
        "Exposure that varies only by node, as citations are made: a reads, b is seen (n = 128, K = 3)",
        [
            "sd of log visibility",
            "pi error without noise, W + W'",
            "pi error without noise, sqrt(W W')",
            "pi error without noise, DCMM",
            "pi error, W + W'",
            "pi error, sqrt(W W')",
            "pi error, DCMM of equal size",
            "SCORE error, W + W'",
            "SCORE error, sqrt(W W')",
            "SCORE error, DCMM",
        ],
        rows,
        "If agents read alike and are seen unequally, E[W_ab] = v_b pi_a' P pi_b, so E[W + W'] = (v_a + v_b) pi_a' P pi_b, "
        "which is additive in the node factor and not a DCMM. The columns without noise apply Mixed-SCORE to the "
        "expectation itself, so what they show is bias. The entrywise geometric mean sqrt(W_ab W_ba) has expectation "
        "close to sqrt(v_a v_b) pi_a' P pi_b, which is a DCMM again. Each ordered pair here has about 5 citations. "
        "These fits take the K eigenvalues largest in absolute value, as the slides do. With the K largest the bias of "
        "W + W' is about a quarter of what is shown here, and with noise it does better than sqrt(W W') (`ext_directed_bias`).",
    )


@experiment("exposure_blocks")
def exposure_blocks(scale: float) -> Table:
    reps = _reps(30, scale)
    n, K = 120, 3
    flat = np.ones((K, K))
    assort = 0.2 + 0.8 * np.eye(K)
    cancel = 0.2 / assort
    cases = [
        ("agents choose by domain, search shows evenly", assort, flat),
        ("agents choose evenly, search shows by domain", flat, assort),
        ("both by domain", assort, assort),
        ("choice by domain, search against it (P o Q flat)", assort, cancel),
    ]
    rows = []
    for name, P, Q in cases:
        for mixed in (False, True):
            rng = np.random.default_rng(abs(hash((name, mixed))) % 2**32)
            acc: dict[str, list[float]] = {k: [] for k in ("s_w", "s_r", "pi_pop_w", "pi_pop_r", "pi_w", "pi_r")}
            for _ in range(reps):
                Pi = sim.random_memberships(n, K, rng, pure_share=0.5 if mixed else 1.0)
                pure = Pi.max(axis=1) == 1.0
                truth = Pi[pure].argmax(axis=1)
                draw = sim.sample_shown_and_cited(Pi, P, rng, shows=30.0, cite=0.5, Q=Q, directed=False)
                W, E = draw["W_bar"], draw["E_bar"]
                rates = np.where(E > 0, W / np.where(E > 0, E, 1.0), 0.0)
                for key, mat in (("s_w", W), ("s_r", rates)):
                    try:
                        acc[key].append(clustering_error(score(mat, K).labels[pure], truth))
                    except ValueError:
                        acc[key].append(np.nan)
                pop_w = (Pi @ Q @ Pi.T) * (Pi @ P @ Pi.T)
                pop_r = Pi @ P @ Pi.T
                for key, mat, method in (("pi_pop_w", pop_w, "sp"), ("pi_pop_r", pop_r, "sp"), ("pi_w", W, "svs+"), ("pi_r", rates, "svs+")):
                    try:
                        acc[key].append(membership_error(mixed_score(mat, K, vertex_method=method).memberships, Pi))
                    except (ValueError, np.linalg.LinAlgError):
                        acc[key].append(np.nan)
            rows.append([name, "half mixed" if mixed else "all pure"] + [_mean(acc[k]) for k in ("s_w", "s_r", "pi_pop_w", "pi_pop_r", "pi_w", "pi_r")])
    return _table(
        "Exposure with block structure of its own (n = 120, K = 3)",
        ["case", "agents", "SCORE error, W_bar", "SCORE error, rates", "pi error without noise, W_bar", "pi error without noise, rates", "pi error, W_bar", "pi error, rates"],
        rows,
        "SCORE error is on the pure agents, against their domain, and 0.67 is chance. Where agents choose evenly the "
        "rates have no communities to find, so a large error there is the right answer and a small error on W_bar is "
        "structure that search made. Where a matrix has rank one in expectation there is nothing to recover, and the "
        "pi error is that of a fit to noise.",
    )


@experiment("exposure_sparse")
def exposure_sparse(scale: float) -> Table:
    reps = _reps(12, scale)
    K = 4
    P = 0.2 + 0.8 * np.eye(K)
    rows = []
    for shown_per_agent in (200, 1000):
        for n in (32, 128, 512, 1024):
            rng = np.random.default_rng(n + shown_per_agent)
            acc: dict[str, list[float]] = {k: [] for k in ("zero", "pi_w", "pi_r", "pi_r_seen", "s_w", "s_r")}
            for _ in range(reps):
                Pi = sim.random_memberships(n, K, rng)
                pure = Pi.max(axis=1) == 1.0
                truth = Pi[pure].argmax(axis=1)
                draw = sim.sample_shown_and_cited(Pi, P, rng, shows=shown_per_agent / (n - 1), cite=0.3, directed=False)
                W, E = draw["W_bar"], draw["E_bar"]
                rates = np.where(E > 0, W / np.where(E > 0, E, 1.0), 0.0)
                acc["zero"].append(float((E[np.triu_indices(n, 1)] == 0).mean()))
                for key, mat in (("pi_w", W), ("pi_r", rates)):
                    try:
                        acc[key].append(membership_error(mixed_score(mat, K, vertex_method="svs+").memberships, Pi))
                    except (ValueError, np.linalg.LinAlgError):
                        acc[key].append(np.nan)
                for key, mat in (("s_w", W), ("s_r", rates)):
                    try:
                        acc[key].append(clustering_error(score(mat, K).labels[pure], truth))
                    except ValueError:
                        acc[key].append(np.nan)
            rows.append([shown_per_agent, n] + [_mean(acc[k]) for k in ("zero", "s_w", "s_r", "pi_w", "pi_r")])
    return _table(
        "The rates W_bar / E_bar when reads are bounded, so that exposure thins as N grows (K = 4)",
        ["showings per agent", "n", "pairs never shown", "SCORE error, W_bar", "SCORE error, rates", "pi error, W_bar", "pi error, rates"],
        rows,
        "Exposure here is even and choice is by domain, so W_bar and the rates carry the same communities. A pair "
        "never shown has no rate, and we enter it as 0, as an absent edge.",
    )


# ---------------------------------------------------------------------------
# Topic-SCORE
# ---------------------------------------------------------------------------


@experiment("topic_score")
def topic_score_sizes(scale: float) -> Table:
    reps = _reps(10, scale)
    K, p = 4, 600
    rows = []
    rng0 = np.random.default_rng(5)
    A0 = sim.random_topics(p, K, rng0)
    W0 = sim.random_memberships(200, K, rng0)
    exact = topic_score((W0 @ A0.T) * rng0.integers(50, 400, size=200)[:, None], K, vertex_method="sp")
    rows.append(["no noise", 200, "50 to 400", membership_error(exact.weights, W0), float("nan"), float("nan"), float("nan")])
    for words in (400, 2000, 10000):
        for n in (16, 64, 256, 1024):
            rng = np.random.default_rng(n + words)
            acc: dict[str, list[float]] = {k: [] for k in ("sp", "svs", "svs+")}
            flat = []
            for _ in range(reps):
                A = sim.random_topics(p, K, rng)
                W = sim.random_memberships(n, K, rng)
                lengths = rng.integers(words // 2, words * 3 // 2 + 1, size=n)
                X = sim.sample_topic_corpus(A, W, lengths, rng)
                flat.append(float(np.abs(1.0 / K - W).sum(axis=1).mean()))
                for method in acc:
                    try:
                        acc[method].append(membership_error(topic_score(X, K, vertex_method=method).weights, W))
                    except (ValueError, np.linalg.LinAlgError):
                        acc[method].append(np.nan)
            rows.append(["multinomial", n, f"{words // 2} to {words * 3 // 2}", _mean(acc["sp"]), _mean(acc["svs"]), _mean(acc["svs+"]), _mean(flat)])
    return _table(
        "Topic-SCORE with each agent's messages as one document (K = 4 topics, 600 words, 10 anchor words a topic)",
        ["data", "documents", "words per document", "w error (SP)", "w error (SVS)", "w error (SVS+)", "w error of 1/K"],
        rows,
        "w error is the mean L1 distance between estimated and true topic weights of a document.",
    )


# ---------------------------------------------------------------------------
# Higher Criticism
# ---------------------------------------------------------------------------


@experiment("hc_null")
def hc_null(scale: float) -> Table:
    n_sims = _reps(20000, scale)
    rows = []
    slide = {(1000, 0.05): 3.17, (1000, 0.01): 3.95, (5000, 0.05): 3.22, (5000, 0.01): 3.97, (25000, 0.05): 3.26, (25000, 0.01): 3.96}
    for p in (100, 1000, 5000, 25000):
        plus = hc_null_sample(p, n_sims, variant="plus", seed=p)
        star = hc_null_sample(p, n_sims, variant="star", seed=p + 1)
        for alpha in (0.05, 0.01):
            gumbel = hc_gumbel_critical(p, alpha)
            rows.append(
                [
                    p,
                    alpha,
                    float(np.quantile(plus, 1.0 - alpha)),
                    slide.get((p, alpha), float("nan")),
                    gumbel,
                    float((plus > gumbel).mean()),
                    float(np.quantile(star, 1.0 - alpha)),
                ]
            )
    return _table(
        "Critical values of HC under the global null",
        ["p", "level", "HC+ simulated", "HC+ on slide 26", "Gumbel", "size of HC+ with the Gumbel value", "HC* simulated"],
        rows,
        "The simulated critical values of HC+ should match the slide's table, which they do. The Gumbel value is too "
        "small at these p, so a test that uses it rejects too often. HC* without the restriction pi_(k) > 1/p has a "
        "heavy upper tail, which is why HC+ is the one to use.",
    )


@experiment("hc_power")
def hc_power(scale: float) -> Table:
    reps = _reps(300, scale)
    rows = []
    for p in (2000, 50000):
        crit = float(np.quantile(hc_null_sample(p, _reps(4000, scale), seed=p), 0.95))
        for vartheta in (0.55, 0.65, 0.75, 0.85):
            boundary = float(rho_detect(vartheta))
            for mult in (0.5, 1.0, 2.0, 3.0):
                r = boundary * mult
                rng = np.random.default_rng(int(p + 1000 * vartheta + 10 * mult))
                rejected, maxrej = [], []
                bonf = stats.norm.isf(0.05 / p)
                for _ in range(reps):
                    z, _ = sim.sample_rare_weak(p, vartheta, r, rng)
                    rejected.append(higher_criticism(pvalues_from_z(z, "greater")).hc > crit)
                    maxrej.append(z.max() > bonf)
                rows.append([p, vartheta, boundary, mult, r, float(np.mean(rejected)), float(np.mean(maxrej))])
    return _table(
        "Power of HC+ at level 0.05 across the phase diagram",
        ["p", "vartheta", "boundary rho(vartheta)", "r / boundary", "r", "HC+ rejects", "Bonferroni rejects"],
        rows,
        "The boundary is asymptotic, and at these p the power only rises well above it. HC+ is ahead of the min-P "
        "test for vartheta up to 0.65 and behind it from 0.75, where the two share a boundary (the figure on slide 26 "
        "of Lecture 3) and HC+ gives up the p-values below 1/p, which is where a very sparse signal shows.",
    )


def _exposures(M: int, mean: float, rng: np.random.Generator) -> np.ndarray:
    # A long-tailed number of showings, at least one.
    return 1 + rng.negative_binomial(1.5, 1.5 / (1.5 + max(mean - 1.0, 0.1)), size=M)


@experiment("hc_citations")
def hc_citations(scale: float) -> Table:
    reps = _reps(100, scale)
    n_null = _reps(200, max(scale, 0.5))
    rows = []
    for M in (300, 3000):
        for mean_e in (5, 20, 80):
            for label, share_wrong, odds in (("null", 0.0, 1.0), ("5% wrong, cited half as often", 0.05, 0.5), ("5% wrong, cited a quarter as often", 0.05, 0.25)):
                rng = np.random.default_rng(M + 7 * mean_e + int(100 * odds))
                rej = {"normal": [], "binomial": []}
                recall, precision, region = [], [], []
                for rep in range(reps):
                    e = _exposures(M, mean_e, rng)
                    wrong = rng.random(M) < share_wrong
                    d = sim.sample_citation_counts(e, rng, rate=0.2, wrong=wrong, rate_wrong=0.2 * odds)
                    for method in rej:
                        res = citation_hc_test(d, e, method=method, n_null=n_null, seed=rep)
                        rej[method].append(res.p_value < 0.05)
                    if share_wrong > 0 and wrong.any():
                        flagged = np.zeros(M, dtype=bool)
                        flagged[res.flagged] = True
                        recall.append((flagged & wrong).sum() / wrong.sum())
                        precision.append((flagged & wrong).sum() / max(flagged.sum(), 1))
                        region.append(citation_phase_point(d, e, ~wrong)["region"])
                common = max(set(region), key=region.count) if region else ""
                rows.append([M, mean_e, label, float(np.mean(rej["normal"])), float(np.mean(rej["binomial"])), _mean(recall), _mean(precision), common])
    return _table(
        "HC on citations given showings, d_j ~ Binomial(e_j, 0.2), wrong messages cited less",
        ["messages", "mean showings", "truth", "reject, normal p-values", "reject, binomial p-values", "recall of flagged", "precision of flagged", "region"],
        rows,
        "Both versions simulate their null with the observed showings, so both hold their level. The exact binomial "
        "p-values have more power than normal p-values of the z-scores when showings are few. Flagging is HC "
        "thresholding, and the region is where the labels put the run on the phase diagram.",
    )


@experiment("hc_store")
def hc_store(scale: float) -> Table:
    reps = _reps(100, scale)
    n_null = _reps(200, max(scale, 0.5))
    rows = []
    for label, cr, cw in (("null: wrong and right cited alike", 0.3, 0.3), ("wrong cited a third as often", 0.3, 0.1)):
        for N in (16, 64):
            rej: dict[str, list[bool]] = {"sum of E": [], "showings": [], "showings, normal": []}
            recall, precision = [], []
            for seed in range(reps):
                run = sim.simulate_store(sim.StoreConfig(n_agents=N, n_steps=80, n_questions=60, cite_right=cr, cite_wrong=cw, seed=seed))
                d = run.citations_received()
                # A showing in the last step cannot be cited before the run ends.
                shows = run.showings(through=run.n_steps - 2)
                rej["sum of E"].append(citation_hc_test(d, run.times_shown(store_only=True), n_null=n_null, seed=seed).p_value < 0.05)
                res = citation_hc_test(d, shows, n_null=n_null, seed=seed)
                rej["showings"].append(res.p_value < 0.05)
                rej["showings, normal"].append(citation_hc_test(d, shows, method="normal", n_null=n_null, seed=seed).p_value < 0.05)
                if cw != cr:
                    wrong = ~run.right
                    flagged = np.zeros(run.n_messages, dtype=bool)
                    flagged[res.flagged] = True
                    recall.append((flagged & wrong).sum() / max(wrong[res.used].sum(), 1))
                    precision.append((flagged & wrong).sum() / max(flagged.sum(), 1))
            rows.append([label, N, run.n_messages] + [float(np.mean(rej[k])) for k in rej] + [_mean(recall), _mean(precision)])
    return _table(
        "HC on a scripted store, by what is taken as e_j",
        ["truth", "agents", "messages", "reject, e = column sum of E", "reject, e = showings", "reject, e = showings, normal p-values", "recall of flagged", "precision of flagged"],
        rows,
        "Under the null the first version rejects most or all of the time. The column sum of E counts every later "
        "message of an agent that once saw j, so old messages have large e_j and low d_j / e_j whatever agents think "
        "of them, and one pooled rate does not fit. Counting showings repairs it, and then the exact binomial p-values "
        "are needed for power, since a message is shown too few times for its z-score to be normal. Flagging is HC "
        "thresholding on the showings version, with recall and precision against the wrong messages.",
    )


# ---------------------------------------------------------------------------
# DELVE
# ---------------------------------------------------------------------------


@experiment("delve_null")
def delve_null(scale: float) -> Table:
    reps = _reps(600, scale)
    rows = []
    p = 800
    for K, docs, within in ((2, 60, 0.0), (2, 60, 0.02), (8, 20, 0.0), (8, 20, 0.02), (32, 6, 0.0), (120, 1, 0.0)):
        rng = np.random.default_rng(K * 100 + int(1000 * within))
        psi, t_stat, slide_t, slide_v = [], [], [], []
        for _ in range(reps):
            mu = rng.dirichlet(np.full(p, 0.3))
            if within > 0:
                # A composite null: documents differ within a group, and every group holds the same PMFs.
                base = rng.dirichlet(mu / within, size=docs)
                lens = rng.integers(20, 61, size=docs)
                X = np.vstack([rng.multinomial(lens[i], base[i]) for _ in range(K) for i in range(docs)])
                g = np.repeat(np.arange(K), docs)
            else:
                X, g = sim.sample_group_documents(np.tile(mu, (K, 1)), docs, (20, 60), rng)
            res = delve(X, g)
            v1, v2, v3 = res.V_parts
            psi.append(res.psi)
            t_stat.append(res.T)
            slide_t.append((res.T0 / res.total_words - res.bias) / np.sqrt(res.V))
            slide_v.append(res.T / np.sqrt(v1 + 2.0 * v2 + v3))
        psi_a, sv = np.array(psi), np.array(slide_v)
        rows.append(
            [
                K,
                docs,
                "differ" if within > 0 else "equal",
                float(np.mean(t_stat)),
                float(np.std(t_stat) / np.sqrt(reps)),
                float(psi_a.mean()),
                float(psi_a.std()),
                float((psi_a > 1.645).mean()),
                float(np.mean(slide_t)),
                float(sv.std()),
                float((sv > 1.645).mean()),
            ]
        )
    return _table(
        "DELVE under the null (800 words, documents of 20 to 60 words)",
        [
            "groups",
            "documents per group",
            "PMFs within a group",
            "mean T",
            "its standard error",
            "mean psi",
            "sd psi",
            "reject",
            "mean psi with slide 6's 1/(n N_bar)",
            "sd psi with slide 8's 4",
            "reject with slide 8's 4",
        ],
        rows,
        "T should average 0 and psi should have mean 0, sd 1 and reject 5% of the time. With the factor 1/(n N_bar) "
        "that slide 6 puts on T_0 the statistic is far below zero, and with the 4 that slide 8 prints on the "
        "between-group term the variance is too large by (K + 1) / K, which matters most with two groups.",
    )


@experiment("delve_power")
def delve_power(scale: float) -> Table:
    reps = _reps(200, scale)
    rows = []
    p = 800
    for agents in (8, 32, 128):
        for msgs in (5, 20):
            for shift in (0.0, 0.05, 0.15):
                rng = np.random.default_rng(agents * 1000 + msgs * 10 + int(100 * shift))
                psi = []
                for _ in range(reps):
                    mu = rng.dirichlet(np.full(p, 0.3))
                    style = rng.dirichlet(np.full(p, 0.3), size=agents)
                    means = (1.0 - shift) * mu[None, :] + shift * style
                    X, g = sim.sample_group_documents(means, msgs, (30, 50), rng)
                    psi.append(delve(X, g).psi)
                psi_a = np.array(psi)
                rows.append([agents, msgs, shift, float(psi_a.mean()), float((psi_a > 1.645).mean())])
    return _table(
        "DELVE with agents as groups: power against a share of each agent's words being its own",
        ["agents", "messages per agent", "share of own words", "mean psi", "reject"],
        rows,
        "Messages have 30 to 50 words. With a share of 0 the agents write alike and the test should reject 5% of the time.",
    )


@experiment("delve_store")
def delve_store(scale: float) -> Table:
    reps = _reps(60, scale)
    rows = []
    for store in (True, False):
        for style in (0.0, 0.1):
            acc: dict[str, list[float]] = {k: [] for k in ("plain", "domain", "question")}
            omega: dict[str, list[float]] = {k: [] for k in acc}
            for seed in range(reps):
                run = sim.simulate_store(sim.StoreConfig(n_agents=32, n_steps=80, n_questions=60, style=style, store=store, seed=seed))
                for key, within in (("plain", None), ("domain", "domain"), ("question", "question")):
                    res = agents_write_differently(run, within=within)
                    acc[key].append(res["psi"])
                    omega[key].append(res["omega2"])
            rows.append(
                ["store" if store else "no store", style]
                + [x for key in ("plain", "domain", "question") for x in (float(np.nanmean(acc[key])), float(np.nanmean(np.array(acc[key]) > 1.645)))]
                + [float(np.nanmean(omega["domain"]))]
            )
    return _table(
        "DELVE by agent on a scripted swarm of 32 agents whose messages use the words of their question's domain",
        ["condition", "share of own words", "mean psi, plain", "reject, plain", "mean psi, within domain", "reject, within domain", "mean psi, within question", "reject, within question", "omega^2, within domain"],
        rows,
        "With a share of 0 no agent writes differently from another, yet plain DELVE rejects every time, since two "
        "agents who wrote on different questions have different mean word frequencies. Run within a domain and "
        "combined, it holds its level and keeps its power.",
    )


# ---------------------------------------------------------------------------
# 1. Curation
# ---------------------------------------------------------------------------


@experiment("curation_shown_or_chosen")
def curation_shown_or_chosen(scale: float) -> Table:
    reps = _reps(40, scale)
    regimes = [
        ("curates: right cited 4x as often", dict(cite_right=0.4, cite_wrong=0.1)),
        ("amplifies only: cited alike", dict(cite_right=0.3, cite_wrong=0.3)),
        ("no feedback: ranked by relevance", dict(cite_right=0.3, cite_wrong=0.3, use_weight=False)),
    ]
    keys = ("exposure_right", "excess_exposure_right", "exposure_arrival", "excess_exposure_arrival", "rate_right", "rate_arrival")
    rows = []
    for name, kwargs in regimes:
        for N in (16, 64, 256):
            acc: dict[str, list[float]] = {k: [] for k in keys}
            wald: dict[str, list[float]] = {"exposure_right": [], "rate_right": []}
            artefact, share_e = [], []
            for seed in range(reps):
                run = sim.simulate_store(sim.StoreConfig(n_agents=N, n_steps=80, n_questions=max(20, N), seed=seed, **kwargs))
                d, shows = run.citations_received(), run.showings(through=run.n_steps - 2)
                res = shown_or_chosen(d, shows, run.right, run.step, n_steps=run.n_steps, e_reference=run.truth["shown_reference"])
                for k in keys:
                    acc[k].append(res.get(k, np.nan))
                for k in wald:
                    if k in res and res.get(f"{k}_se", 0) > 0:
                        wald[k].append(abs(res[k] / res[f"{k}_se"]) > 1.96)
                by_e = shown_or_chosen(d, run.times_shown(store_only=True), run.right, run.step, n_steps=run.n_steps)
                artefact.append(by_e.get("rate_arrival", np.nan))
                share_e.append(popularity_decomposition(d, shows)["share_exposure"])
            se = {k: float(np.nanstd(acc[k]) / np.sqrt(reps)) for k in keys}
            rows.append(
                [name, N]
                + [_mean(acc[k]) for k in keys]
                + [se["excess_exposure_right"], _mean(wald["exposure_right"]), _mean(wald["rate_right"]), _mean(artefact), _mean(share_e)]
            )
    return _table(
        "Shown or chosen, on a scripted store (80 steps)",
        [
            "regime",
            "agents",
            "exposure: right",
            "of which beyond relevance alone",
            "exposure: arrival",
            "of which beyond relevance alone (arrival)",
            "rate: right",
            "rate: arrival",
            "s.e. of excess (right) over seeds",
            "per-run test rejects, exposure: right",
            "per-run test rejects, rate: right",
            "rate: arrival with e = column sum of E",
            "share of Var(log d) from exposure",
        ],
        rows,
        "Coefficients are log ratios (exposure) and log odds ratios (rate). The planted log odds ratio of citing right "
        "over wrong is 1.56 in the first regime and 0 in the others, and arrival has no planted effect on the rate. "
        "The per-run tests use the sandwich standard error of one run, so their share of rejections in the two "
        "regimes where nothing is planted shows whether one run's p-value can be believed.",
    )


@experiment("curation_winners")
def curation_winners(scale: float) -> Table:
    reps = _reps(200, scale)
    n_null = _reps(200, max(scale, 0.5))
    merit = np.array([0.5, 0.3, 0.2])
    rows = []
    for seeds in (5, 20):
        for questions in (10, 40):
            for citations in (20, 100):
                for lock_in in (0.0, 0.05, 0.3):
                    rng = np.random.default_rng(seeds * 1000 + questions * 10 + citations + int(100 * lock_in))
                    rej, excess, agree = [], [], []
                    for rep in range(reps):
                        counts = sim.sample_worlds(seeds, questions, rng, merit=merit, citations=citations, lock_in=lock_in)
                        res = winner_consistency(counts, n_null=n_null, seed=rep)
                        rej.append(res["p_value"] < 0.05)
                        excess.append(res["excess_unpredictability"])
                        agree.append(res["agreement"])
                    rows.append([seeds, questions, citations, lock_in, float(np.mean(agree)), float(np.mean(excess)), float(np.mean(rej))])
    return _table(
        "The same winner every time: seeds of one task, three claims with merit 0.5, 0.3, 0.2",
        ["seeds", "questions", "citations per question", "lock-in", "agreement on the winner", "excess unpredictability", "reject"],
        rows,
        "Lock-in 0 is the null in which every seed draws from the same shares, so 'reject' there is the level of the test.",
    )


# ---------------------------------------------------------------------------
# 2. Division of labor
# ---------------------------------------------------------------------------


@experiment("division_coverage")
def division_coverage(scale: float) -> Table:
    reps = _reps(1000, scale)
    rows = []
    for K in (20, 200):
        for m in (K // 2, 2 * K):
            rng = np.random.default_rng(K + m)
            z, eff = [], []
            for _ in range(reps):
                res = coverage_summary(rng.integers(K, size=m), rng.random(m) < 0.7, K)
                z.append(res["z"])
                eff.append(res["efficiency"])
            z_a = np.array(z)
            rows.append(["uniform at random", "-", K, m, float(np.mean(eff)), float(np.nanmean(z_a)), float(np.nanmean(np.abs(z_a) > 1.96))])
    store_reps = _reps(40, scale)
    for division in ("random", "partition", "herd"):
        for store in (True, False):
            for N, K in ((16, 200), (64, 800)):
                z, eff = [], []
                for seed in range(store_reps):
                    run = sim.simulate_store(sim.StoreConfig(n_agents=N, n_steps=30, n_questions=K, division=division, store=store, seed=seed))
                    res = coverage_summary(run.question, run.right, K)
                    z.append(res["z"])
                    eff.append(res["efficiency"])
                z_a = np.array(z)
                rows.append([f"scripted swarm, {division}", "store" if store else "no store", K, run.n_messages, float(np.mean(eff)), float(np.nanmean(z_a)), float(np.nanmean(np.abs(z_a) > 1.96))])
    return _table(
        "Coverage against workers who choose uniformly at random",
        ["workers", "condition", "questions", "messages", "efficiency", "mean z", "|z| > 1.96"],
        rows,
        "Efficiency is 0 for random workers, 1 for workers who never repeat, negative for a swarm that finds the same "
        "things again. The first four rows are the null, where |z| > 1.96 should happen 5% of the time.",
    )


@experiment("division_who")
def division_who(scale: float) -> Table:
    reps = _reps(12, scale)
    G = 4
    rows = []
    for N in (16, 64, 256):
        for steps in (100, 400):
            acc: dict[str, list[float]] = {k: [] for k in ("cited", "shown", "rate", "text")}
            fail: dict[str, list[float]] = {k: [] for k in acc}
            flat, msgs, cites, truth_err = [], [], [], []
            for seed in range(reps):
                rng = np.random.default_rng(seed + N)
                Pi = sim.random_memberships(N, G, rng)
                run = sim.simulate_store(
                    sim.StoreConfig(n_agents=N, n_steps=steps, n_questions=max(40, N), n_domains=G, division="membership", memberships=Pi, seed=seed)
                )
                res = who_does_what(run, G)
                shares = res["shares"]
                flat.append(float(np.nanmean(np.abs(1.0 / G - shares).sum(axis=1))))
                truth_err.append(membership_error(shares, Pi))
                msgs.append(run.n_messages / N)
                cites.append(run.cites.nnz / N)
                for key in acc:
                    entry = res.get(key, {"failed": "absent"})
                    fail[key].append(float("failed" in entry))
                    acc[key].append(entry.get("error", np.nan))
            rows.append([N, steps, _mean(msgs), _mean(cites)] + [x for k in acc for x in (_mean(acc[k]), _mean(fail[k]))] + [_mean(flat), _mean(truth_err)])
    return _table(
        "Who does what: pi_hat against the share of each agent's messages in each domain (4 domains, scripted store)",
        [
            "agents",
            "steps",
            "messages per agent",
            "citations per agent",
            "error, cited",
            "failed",
            "error, shown",
            "failed ",
            "error, rates",
            "failed  ",
            "error, text",
            "failed   ",
            "error of 1/G",
            "shares against planted pi",
        ],
        rows,
        "Agents pick a domain by their planted membership and then a question in it, and cite what they are shown "
        "on that question. 'Error of 1/G' is what answering 1/G for every agent scores, and the last column is how far "
        "the shares themselves are from the planted memberships, which no estimate of the shares can beat. The fits "
        "take the K largest eigenvalues (see `ext_eigen`), which is what makes them possible at 16 agents.",
    )


# ---------------------------------------------------------------------------
# 3. Correction
# ---------------------------------------------------------------------------


@experiment("correction_spread")
def correction_spread(scale: float) -> Table:
    reps = _reps(200, scale)
    T, delay, horizon = 80, 5.0, 25
    rows = []
    for R in (0.5, 1.0, 1.5):
        for roots in (20, 200):
            rng = np.random.default_rng(int(10 * R) + roots)
            est, naive, cover, below, n_used = [], [], [], [], []
            target = R * (1.0 - np.exp(-horizon / delay))
            for _ in range(reps):
                c = sim.sample_cascades(roots, T, rng, R=R, correction_rate=0.03, delay=delay)
                res = mistake_reproduction(c["cites"], c["question"], c["claim"], c["right"], c["step"], n_steps=T, horizon=horizon)
                est.append(res["R"])
                naive.append(res["R_all"])
                n_used.append(res["n_used"])
                cover.append(abs(res["R"] - target) <= 1.96 * res["R_se"])
                below.append(res["R"] + 1.645 * res["R_se"] < 1.0)
            rows.append([R, roots, _mean(n_used), target, _mean(est), float(np.nanstd(est)), _mean(naive), _mean(cover), _mean(below)])
    return _table(
        "Does a mistake spread: R from a branching process of repeated mistakes (80 steps, citing delay 5 steps, horizon 25)",
        ["planted R", "root mistakes", "wrong messages used", "R within the horizon", "R estimate", "its sd over runs", "R without the horizon", "interval covers", "concludes R < 1"],
        rows,
        "The interval is the estimate plus or minus 1.96 standard errors with wrong messages taken as independent. "
        "'Concludes R < 1' is a one-sided test at 0.05, which should reject often at planted R = 0.5, 5% of the time "
        "at R = 1, and never at R = 1.5.",
    )


@experiment("correction_time")
def correction_time(scale: float) -> Table:
    reps = _reps(200, scale)
    rows = []
    for rate in (0.02, 0.1):
        for T in (50, 400):
            for roots in (30, 300):
                rng = np.random.default_rng(int(1000 * rate) + T + roots)
                err10, err30, censored, naive10 = [], [], [], []
                for _ in range(reps):
                    c = sim.sample_cascades(roots, T, rng, R=0.0, correction_rate=rate)
                    time_, event, _ = time_to_correction(c["cites"], c["question"], c["right"], c["step"], n_steps=T)
                    km = kaplan_meier(time_, event)
                    err10.append(km.survival_at(10) - np.exp(-rate * 10))
                    err30.append(km.survival_at(30) - np.exp(-rate * 30))
                    censored.append(1.0 - event.mean())
                    naive10.append(float((time_[event] > 10).mean()) - np.exp(-rate * 10) if event.any() else np.nan)
                rows.append([rate, T, roots, _mean(censored), _mean(err10), float(np.nanstd(err10)), _mean(err30), _mean(naive10)])
    return _table(
        "Time to the first correction, with censoring (exponential with the planted rate)",
        ["rate per step", "steps", "wrong messages", "share censored", "bias of S(10)", "sd of S(10)", "bias of S(30)", "bias of S(10) if censored ones are dropped"],
        rows,
        "S(t) is the chance that a wrong message is still uncorrected t steps on. Kaplan-Meier is unbiased whatever "
        "the censoring, whereas dropping the uncorrected messages makes correction look faster than it is.",
    )


@experiment("correction_showing")
def correction_showing(scale: float) -> Table:
    reps = _reps(60, scale)
    rows = []
    for label, weight in (("the paper's rule: a correction counts as a citation", 1.0), ("corrections carry no weight", 0.0)):
        for N in (32, 128):
            eff, z, n = [], [], []
            for seed in range(reps):
                run = sim.simulate_store(
                    sim.StoreConfig(n_agents=N, n_steps=120, n_questions=N, accuracy=0.6, cite_right=0.15, cite_wrong=0.15, copy=0.3, correction_weight=weight, seed=seed)
                )
                res = correction_effect_on_showing(run, window=10)
                eff.append(res.get("effect", np.nan))
                z.append(res.get("z", np.nan))
                n.append(res["n_corrected"])
            z_a = np.array(z)
            rows.append([label, N, _mean(n), _mean(eff), float(np.nanstd(eff) / np.sqrt(reps)), float(np.nanmean(np.abs(z_a) > 1.96)), float(np.nanmean(z_a))])
    return _table(
        "Does correcting a message bury it: showings per step after its first correction, against matched controls",
        ["store", "agents", "corrected messages used", "effect", "its s.e. over seeds", "per-run |z| > 1.96", "mean z"],
        rows,
        "The last two rows are the null, in which a correction changes nothing, so the per-run test should reject 5% of the time there.",
    )


# ---------------------------------------------------------------------------
# 4. Independence
# ---------------------------------------------------------------------------


@experiment("independence_echo")
def independence_echo(scale: float) -> Table:
    reps = _reps(20, scale)
    rows = []
    for lines in (1, 3, 10, 30):
        for label, kwargs in (("own source each", {}), ("one shared source", dict(shared_source=True)), ("one message all pass through", dict(bottleneck=True))):
            rng = np.random.default_rng(lines)
            exact, exact_lit, d_mean = [], [], []
            for _ in range(reps):
                g = sim.planted_evidence(lines, rng, chain=3, echoes=4, **kwargs)
                exact.append(independent_lines(g["cites"], g["source_refs"], g["support"]) == g["kappa"])
                exact_lit.append(independent_lines(g["cites"], g["source_refs"], g["support"], one_path_per_source=False) == g["kappa_messages_only"])
                d_mean.append(g["d"])
            rows.append([lines, label, _mean(d_mean), g["kappa"], g["kappa_messages_only"], float(np.mean(exact)), float(np.mean(exact_lit))])
    return _table(
        "Echo: independent lines of evidence behind a claim, on graphs where the number is known",
        ["planted lines", "sources", "messages in support d", "kappa, one path per source", "kappa, messages only", "recovered", "recovered (messages only)"],
        rows,
        "Each line is a chain of 3 messages from a source with 4 messages that cite it without reading a source. "
        "The two readings of kappa differ when lines share a source.",
    )


@experiment("independence_agents")
def independence_agents(scale: float) -> Table:
    reps = _reps(200, scale)
    rows = []
    for rho in (0.0, 0.05, 0.3):
        for N in (4, 16, 64, 256):
            for K in (20, 200):
                rng = np.random.default_rng(int(100 * rho) + N + K)
                est, anova, used = [], [], []
                for _ in range(reps):
                    res = agent_correlation(sim.sample_answers(N, K, rng, rho=rho))
                    est.append(res["rho"])
                    anova.append(res["rho_anova"])
                    used.append(res["n_agents_used"] / N)
                rows.append([rho, N, K, _mean(est), float(np.nanstd(est)), _mean(anova), float(np.nanstd(anova)), _mean(used), N / (1 + (N - 1) * rho)])
    return _table(
        "Correlation between agents' answers, rho, on planted equicorrelated answers",
        ["planted rho", "agents", "questions", "rho, mean of pairs", "its sd", "rho, one-way", "its sd ", "agents usable", "planted N_eff"],
        rows,
    )


@experiment("independence_decay")
def independence_decay(scale: float) -> Table:
    reps = _reps(200, scale)
    sizes = np.array([4, 8, 16, 32, 64, 128])
    rows = []
    for c0, eta in ((0.5, 0.5), (0.5, 1.0), (0.2, 0.25)):
        for K in (50, 500):
            for seeds in (1, 5):
                rng = np.random.default_rng(int(100 * eta) + K + seeds)
                c_hat, eta_hat, dropped = [], [], []
                for _ in range(reps):
                    Ns, rhos = [], []
                    for N in sizes:
                        for _ in range(seeds):
                            Ns.append(N)
                            rhos.append(agent_correlation(sim.sample_answers(int(N), K, rng, rho=c0 * N ** (-eta)))["rho_anova"])
                    fit = fit_correlation_decay(np.array(Ns), np.array(rhos))
                    c_hat.append(fit["c"])
                    eta_hat.append(fit["eta"])
                    dropped.append(fit["n_dropped"] / len(Ns))
                rows.append([c0, eta, K, seeds, float(np.nanmedian(c_hat)), _mean(eta_hat), float(np.nanstd(eta_hat)), _mean(dropped)])
    return _table(
        "Fitting rho_N = c N^-eta across N = 4, 8, ..., 128",
        ["planted c", "planted eta", "questions", "seeds per N", "c estimate (median)", "eta estimate", "its sd", "points dropped (rho <= 0)"],
        rows,
        "A point with a nonpositive estimate of rho has no logarithm and is dropped, which biases the fit when rho is small against its noise.",
    )


# ---------------------------------------------------------------------------
# Extensions beyond the four tools of the brief
# ---------------------------------------------------------------------------


def _try(fn: Callable[[], float]) -> float:
    try:
        return float(fn())
    except (ValueError, np.linalg.LinAlgError):
        return float("nan")


def _share(values: list[float]) -> float:
    """Mean of the values that could be computed."""
    return _mean(values)


@experiment("ext_eigen")
def ext_eigen(scale: float) -> Table:
    reps = _reps(60, scale)
    rows = []
    cases = [(16, K, pure, off, degree) for K in (2, 4) for pure in (0.5, 1.0) for off in (0.2, 0.02) for degree in (60, 200)]
    cases += [(n, 4, 0.5, 0.2, degree) for n in (32, 64, 256, 1024) for degree in (60, 200)]
    cases += [(n, 2, 0.5, 5.0, 60) for n in (16, 256)]  # agents who cite the other domain five times as often as their own
    for n, K, pure, off, degree in cases:
        rng = np.random.default_rng(1000 * K + int(100 * pure) + int(1000 * off) + degree + n)
        keys = ("absolute", "largest")
        err: dict[str, list[float]] = {k: [] for k in keys}
        lab: dict[str, list[float]] = {k: [] for k in keys}
        plus: dict[str, list[float]] = {k: [] for k in keys}
        flat = []
        for _ in range(reps if n <= 256 else max(4, reps // 6)):
            theta, Pi, P = _dcmm_case(n, K, degree, rng, off=off, pure=pure)
            A = sim.sample_dcmm(theta, Pi, P, rng, counts=True)
            is_pure = Pi.max(axis=1) == 1.0
            truth = Pi.argmax(axis=1)
            flat.append(float(np.abs(1.0 / K - Pi).sum(axis=1).mean()))
            for key in keys:
                err[key].append(_try(lambda: membership_error(mixed_score(A, K, vertex_method="auto", eigen=key).memberships, Pi)))
                lab[key].append(_try(lambda: clustering_error(score(A, K, eigen=key).labels[is_pure], truth[is_pure])))
                plus[key].append(_try(lambda: clustering_error(score_plus(A, K, eigen=key).labels[is_pure], truth[is_pure])))
        rows.append(
            [n, K, pure, off, degree]
            + [x for key in keys for x in (_mean(err[key]), float(np.mean(np.isnan(err[key]))))]
            + [_mean(flat)]
            + [_mean(lab[key]) for key in keys]
            + [_mean(plus[key]) for key in keys]
        )
    return _table(
        "Which eigenvectors: the K largest in absolute value (the slides) or the K largest, on a DCMM with counts",
        [
            "agents", "domains", "share of agents in one domain", "P off the diagonal", "degree",
            "pi error, absolute", "failed, absolute", "pi error, largest", "failed, largest", "pi error of 1/K",
            "SCORE error, absolute", "SCORE error, largest", "SCORE+ error, absolute", "SCORE+ error, largest",
        ],
        rows,
        "P has ones on the diagonal. 'pi error' is over the fits that could be made, 'failed' is the share in which b_1 "
        "was undefined, and the SCORE errors are the share of one-domain agents put in the wrong cluster. In the last "
        "two rows agents cite the other domain five times as often as their own, so the signal is in a negative "
        "eigenvalue and the K largest miss it, which is the case the slides' rule is for.",
    )


@experiment("ext_directed_bias")
def ext_directed_bias(scale: float) -> Table:
    reps = _reps(30, scale)
    rows = []
    for n, K in ((128, 3), (16, 4), (16, 2)):
        P = 0.25 + 0.75 * np.eye(K)
        for sigma_v in (0.0, 0.5, 1.0, 1.5):
            rng = np.random.default_rng(int(10 * sigma_v) + 11 + n + K)
            acc: dict[str, list[float]] = {k: [] for k in ("add_abs", "add_big", "geo_big", "noisy_abs", "noisy_big", "noisy_geo")}
            for _ in range(reps):
                Pi = sim.random_memberships(n, K, rng)
                vis = np.exp(rng.normal(0.0, sigma_v, size=n))
                vis /= vis.mean()
                add = _population_directed(Pi, P, vis)
                directed_mean = vis[None, :] * (Pi @ P @ Pi.T)
                geo = np.sqrt(directed_mean * directed_mean.T)
                acc["add_abs"].append(_try(lambda: membership_error(mixed_score(add, K).memberships, Pi)))
                acc["add_big"].append(_try(lambda: membership_error(mixed_score(add, K, eigen="largest").memberships, Pi)))
                acc["geo_big"].append(_try(lambda: membership_error(mixed_score(geo, K, eigen="largest").memberships, Pi)))
                draw = sim.sample_shown_and_cited(Pi, P, rng, shows=60.0 / n * 20.0, cite=0.9, visibility=vis, directed=True)
                acc["noisy_abs"].append(_try(lambda: membership_error(mixed_score(draw["W_bar"], K, vertex_method="auto").memberships, Pi)))
                acc["noisy_big"].append(_try(lambda: membership_error(mixed_score(draw["W_bar"], K, vertex_method="auto", eigen="largest").memberships, Pi)))
                acc["noisy_geo"].append(_try(lambda: membership_error(mixed_score(np.sqrt(draw["W"] * draw["W"].T), K, vertex_method="auto", eigen="largest").memberships, Pi)))
            rows.append([n, K, sigma_v] + [_mean(acc[k]) for k in acc] + [float(np.mean(np.isnan(acc["noisy_abs"]))), float(np.mean(np.isnan(acc["noisy_big"])))])
    return _table(
        "The bias of W + W' when agents are cited unequally, under the two rules for the eigenvalues",
        [
            "agents", "domains", "sd of log being cited",
            "no noise: W + W', absolute", "no noise: W + W', largest", "no noise: sqrt(W W'), largest",
            "with noise: W + W', absolute", "with noise: W + W', largest", "with noise: sqrt(W W'), largest",
            "failed, absolute", "failed, largest",
        ],
        rows,
        "The columns without noise fit Mixed-SCORE to the expectation, so they are bias. The earlier table "
        "(`exposure_directed`) used the slides' rule. E[W + W'] = (v_a + v_b) pi_a' P pi_b has negative eigenvalues as "
        "large as the positive ones once v varies, and the slides' rule takes them. With the K largest the bias is "
        "smaller, and sqrt(W W') still has none.",
    )


@experiment("ext_cocitation")
def ext_cocitation(scale: float) -> Table:
    reps = _reps(20, scale)
    rows = []
    for n, K in ((16, 2), (16, 4), (64, 4), (256, 4)):
        for per_agent in (60, 1000):
            if per_agent * n > 70_000:
                continue
            for sd_read, sd_vis in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)):
                rng = np.random.default_rng(n + 10 * K + per_agent + int(7 * sd_read) + int(13 * sd_vis))
                names = ("sum", "geometric", "co_cited", "co_citing")
                err: dict[str, list[float]] = {k: [] for k in names}
                flat = []
                P = 0.2 + 0.8 * np.eye(K)
                for _ in range(reps):
                    Pi = sim.random_memberships(n, K, rng)
                    reading = np.exp(rng.normal(0.0, sd_read, size=n))
                    visibility = np.exp(rng.normal(0.0, sd_vis, size=n))
                    draw = sim.sample_citing_messages(
                        Pi, P, rng, n_messages=per_agent * n, refs=3.0, reading=reading, visibility=visibility, own_messages=per_agent // 3
                    )
                    W = draw["W"]
                    nets = {
                        "sum": symmetrize(W, how="sum"),
                        "geometric": symmetrize(W, how="geometric"),
                        "co_cited": cocitation(draw["cites"], draw["author"], n, kind="citee"),
                        "co_citing": cocitation(draw["cites"], draw["author"], n, kind="citer"),
                    }
                    flat.append(float(np.abs(1.0 / K - Pi).sum(axis=1).mean()))
                    for name in names:
                        err[name].append(_try(lambda: membership_error(mixed_score(nets[name], K, vertex_method="auto", eigen="largest").memberships, Pi)))
                rows.append(
                    [n, K, per_agent, sd_read, sd_vis]
                    + [_mean(err[k]) for k in names]
                    + [float(np.mean(np.isnan(err[k]))) for k in names]
                    + [_mean(flat)]
                )
    return _table(
        "Co-citation networks against W + W' and sqrt(W W'), when agents cite and are cited unequally",
        [
            "agents", "domains", "citing messages per agent", "sd of log citing", "sd of log being cited",
            "pi error, W + W'", "pi error, sqrt(W W')", "pi error, co-cited", "pi error, co-citing",
            "failed, W + W'", "failed, sqrt(W W')", "failed, co-cited", "failed, co-citing", "pi error of 1/K",
        ],
        rows,
        "Each message is in one domain, drawn from its author's memberships, and makes about three citations, which is "
        "the generator of `sample_citing_messages`. P is 1 on the diagonal and 0.2 off it and half the agents are "
        "mixed. With 1,000 citing messages per agent there is little noise left, so the error there is mostly the bias "
        "of the network. An agent has a third as many messages to be cited as it writes citing ones. Co-cited links "
        "agents cited by one message, and co-citing links agents who cited one message. Every fit takes the K largest "
        "eigenvalues.",
    )


@experiment("ext_sgnq")
def ext_sgnq(scale: float) -> Table:
    reps = _reps(60, scale)
    n_sim = _reps(100, max(scale, 0.5))
    rows = []
    # A symmetric network of counts, where the paper's test applies as written.
    for n in (16, 64, 256):
        for K, label in ((1, "one community"), (2, "two communities, 0.2 across")):
            rng = np.random.default_rng(31 * n + K)
            normal, simulated = [], []
            for rep in range(reps):
                Pi = np.ones((n, 1)) if K == 1 else sim.random_memberships(n, K, rng)
                P = np.ones((1, 1)) if K == 1 else 0.2 + 0.8 * np.eye(K)
                theta = np.exp(rng.normal(0.0, 0.5, size=n))
                Om = sim.dcmm_mean(theta, Pi, P)
                np.fill_diagonal(Om, 0.0)
                theta = theta * np.sqrt(20.0 / Om.sum(axis=1).mean())
                A = sim.sample_dcmm(theta, Pi, P, rng, counts=True)
                try:
                    res = sgnq_test(A, n_sim=n_sim, family="poisson", seed=rep)
                except ValueError:
                    continue
                normal.append(res.p_normal < 0.05)
                simulated.append(res.p_value < 0.05)
            rows.append(["symmetric counts, degree 20", n, label, float(np.mean(normal)), float(np.mean(simulated)), float("nan"), float("nan"), float("nan"), float("nan")])
    # Directed citations, where agents are cited unequally.
    for n in (16, 64):
        for K, label in ((1, "one community"), (2, "two communities, 0.2 across"), (4, "four communities, 0.2 across")):
            rng = np.random.default_rng(77 * n + K)
            out: dict[str, list[bool]] = {k: [] for k in ("sum_normal", "geo_normal", "geo_sim", "cited_normal", "cited_sim", "citing_sim")}
            for rep in range(reps):
                Pi = np.ones((n, 1)) if K == 1 else sim.random_memberships(n, K, rng)
                P = np.ones((1, 1)) if K == 1 else 0.2 + 0.8 * np.eye(K)
                visibility = np.exp(rng.normal(0.0, 1.0, size=n))
                draw = sim.sample_citing_messages(Pi, P, rng, n_messages=60 * n, refs=3.0, visibility=visibility, own_messages=20)
                try:
                    out["sum_normal"].append(sgnq_test(symmetrize(draw["W"], how="sum")).p_normal < 0.05)
                    geo = sgnq_directed_test(draw["W"], how="geometric", n_sim=n_sim, seed=rep)
                    out["geo_normal"].append(geo.p_normal < 0.05)
                    out["geo_sim"].append(geo.p_value < 0.05)
                    cited = sgnq_cocitation_test(draw["cites"], draw["author"], n, kind="citee", n_sim=n_sim, seed=rep)
                    out["cited_normal"].append(cited.p_normal < 0.05)
                    out["cited_sim"].append(cited.p_value < 0.05)
                    out["citing_sim"].append(sgnq_cocitation_test(draw["cites"], draw["author"], n, kind="citer", n_sim=n_sim, seed=rep).p_value < 0.05)
                except ValueError:
                    continue
            rows.append(
                ["directed citations, sd of log being cited 1", n, label, float(np.mean(out["sum_normal"])), float(np.mean(out["geo_sim"])),
                 float(np.mean(out["geo_normal"])), float(np.mean(out["cited_normal"])), float(np.mean(out["cited_sim"])), float(np.mean(out["citing_sim"]))]
            )
    return _table(
        "SgnQ: is there more than one community",
        [
            "network", "agents", "truth", "reject, normal p-value (W + W' if directed)", "reject, simulated null (sqrt(W W') if directed)",
            "reject, sqrt(W W') with the normal p-value", "reject, co-cited with the normal p-value", "reject, co-cited with its simulated null", "reject, co-citing with its simulated null",
        ],
        rows,
        "With one community every column should be near 0.05. The normal p-value is the paper's, for a symmetric network "
        "of independent edges. For directed citations the simulated nulls are those of `analysis.sgnq`.",
    )


@experiment("ext_labels")
def ext_labels(scale: float) -> Table:
    reps = _reps(20, scale)
    p = 600
    rows = []
    for n in (16, 64, 256):
        for K in (2, 4):
            for degree in (10, 60):
                for text, own in (("clear", 1.0), ("faint", 0.1)):
                    words = 100
                    rng = np.random.default_rng(n + 100 * K + degree + int(1000 * own))
                    acc: dict[str, list[float]] = {k: [] for k in ("score", "plus", "text", "both", "best")}
                    for _ in range(reps):
                        theta, Pi, P = _dcmm_case(n, K, degree, rng, off=0.2, pure=1.0)
                        A = sim.sample_dcmm(theta, Pi, P, rng, counts=True)
                        truth = Pi.argmax(axis=1)
                        topics = sim.random_topics(p, K, rng)
                        # A faint text: every domain writes mostly the same words.
                        topics = own * topics + (1.0 - own) * topics.mean(axis=1, keepdims=True)
                        lengths = rng.integers(words // 2, words * 3 // 2 + 1, size=n)
                        X = _text_attributes(sparse.csr_matrix(sim.sample_topic_corpus(topics, Pi, lengths, rng)))
                        acc["score"].append(_try(lambda: clustering_error(score(A, K, eigen="largest").labels, truth)))
                        acc["plus"].append(_try(lambda: clustering_error(score_plus(A, K, eigen="largest").labels, truth)))
                        acc["text"].append(_try(lambda: clustering_error(_text_labels(X, K, 0), truth)))

                        def with_text(tau: float | None) -> float:
                            fit = score_with_attributes(A, X, K, tau=tau, eigen="largest")
                            inside = fit.labels >= 0
                            return clustering_error(fit.labels[inside], truth[inside])

                        acc["both"].append(_try(lambda: with_text(None)))
                        grid = [_try(lambda t=t: with_text(t)) for t in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]
                        acc["best"].append(float(np.nanmin(grid)) if np.any(np.isfinite(grid)) else float("nan"))
                    rows.append([n, K, degree, text] + [_mean(acc[k]) for k in ("score", "plus", "text", "both", "best")])
    return _table(
        "Labels from citations, from text, and from both (every agent in one domain, P 0.2 off the diagonal, 50 to 150 words per agent from 600)",
        ["agents", "domains", "degree", "text", "SCORE error", "SCORE+ error", "text error", "SCORE with text, our tau", "SCORE with text, best tau"],
        rows,
        "Errors are the share of agents put in the wrong cluster. With a clear text each domain has its own topic, and "
        "with a faint one a tenth of each domain's words come from its topic and the rest from a mixture all domains "
        "share. 'Our tau' makes the two blocks of [R, tau H] equal in total variance, and 'best tau' is the smallest "
        "error over six values of tau, which no one could pick without the truth, so it is a bound on what tuning can "
        "buy. Every fit takes the K largest eigenvalues.",
    )


@experiment("ext_who")
def ext_who(scale: float) -> Table:
    reps = _reps(12, scale)
    n_sim = _reps(100, max(scale, 0.5))
    rows = []
    cases = [("by membership", N, G, steps) for N, G, steps in ((16, 2, 200), (16, 4, 200), (64, 4, 200), (256, 4, 100))]
    cases += [("none: every agent picks questions at random", N, G, 200) for N, G in ((16, 4), (64, 4))]
    for division, N, G, steps in cases:
        for appeal_sd in (0.0, 1.0):
            keys = ("cited", "geometric", "co_cited", "co_citing", "text")
            label_keys = ("score", "score_plus", "text", "score_with_text")
            test_keys = ("directed", "co_cited", "co_citing")
            err: dict[str, list[float]] = {k: [] for k in keys}
            lab: dict[str, list[float]] = {k: [] for k in label_keys}
            rej: dict[str, list[float]] = {k: [] for k in test_keys}
            flat = []
            for seed in range(reps):
                rng = np.random.default_rng(seed + N + 10 * G)
                Pi = sim.random_memberships(N, G, rng)
                config = sim.StoreConfig(
                    n_agents=N, n_steps=steps, n_questions=max(40, N), n_domains=G, appeal_sd=appeal_sd, seed=seed,
                    division="membership" if division == "by membership" else "random", memberships=Pi,
                )
                run = sim.simulate_store(config)
                res = who_does_what(run, G)
                shares = res["shares"]
                flat.append(float(np.nanmean(np.abs(1.0 / G - shares).sum(axis=1))))
                W = agent_matrix(run.cites, run.author, N)
                for key in ("cited", "co_cited", "co_citing", "text"):
                    err[key].append(res.get(key, {}).get("error", np.nan))
                err["geometric"].append(_try(lambda: membership_error(mixed_score(symmetrize(W, how="geometric"), G, vertex_method="auto", eigen="largest").memberships, shares)))
                for key in label_keys:
                    lab[key].append(res["labels"].get(key, {}).get("error", np.nan))
                tests = citation_structure_test(run, n_sim=n_sim, seed=seed)
                for key in test_keys:
                    rej[key].append(float(tests[key]["p_value"] < 0.05) if "p_value" in tests[key] else np.nan)
            by_membership = division == "by membership"
            rows.append(
                [division, N, G, steps, appeal_sd]
                + [(_mean(err[k]) if by_membership else float("nan")) for k in keys]
                + [_mean(flat) if by_membership else float("nan")]
                + [(_mean(lab[k]) if by_membership else float("nan")) for k in label_keys]
                + [_mean(rej[k]) for k in test_keys]
            )
    return _table(
        "Who does what on the scripted store, with the co-citation networks, labels, and the test for any structure",
        [
            "division of labor", "agents", "domains", "steps", "sd of log appeal of an agent's messages",
            "pi error, W + W'", "pi error, sqrt(W W')", "pi error, co-cited", "pi error, co-citing", "pi error, text", "pi error of 1/G",
            "label error, SCORE", "label error, SCORE+", "label error, text", "label error, SCORE with text",
            "reject one community, sqrt(W W')", "reject, co-cited", "reject, co-citing",
        ],
        rows,
        "In the first rows agents pick a domain by their planted membership, so the tests should reject. In the last "
        "rows every agent picks questions uniformly at random, so no agent differs from another in what it works on, "
        "and a test at level 0.05 should reject 5% of the time. pi errors are against each agent's shares of messages "
        "by domain, and label errors against its largest share.",
    )


@experiment("ext_topic_rare")
def ext_topic_rare(scale: float) -> Table:
    reps = _reps(20, scale)
    K, p = 4, 600
    rows = []
    for n in (16, 64):
        for words in (100, 400, 2000):
            rng = np.random.default_rng(3 * n + words)
            plain, merged, n_merged = [], [], []
            for _ in range(reps):
                A = sim.random_topics(p, K, rng)
                W = sim.random_memberships(n, K, rng)
                lengths = rng.integers(words // 2, words * 3 // 2 + 1, size=n)
                X = sim.sample_topic_corpus(A, W, lengths, rng)
                plain.append(_try(lambda: membership_error(topic_score(X, K).weights, W)))
                try:
                    fit = topic_score(X, K, merge_rare=0.05)
                    merged.append(membership_error(fit.weights, W))
                    n_merged.append(float((X.sum(axis=0) > 0).sum() - len(fit.words)))
                except (ValueError, np.linalg.LinAlgError):
                    merged.append(np.nan)
            rows.append([n, f"{words // 2} to {words * 3 // 2}", _mean(plain), _mean(merged), _mean(n_merged)])
    return _table(
        "Topic-SCORE with rare words merged into one (Ke and Wang's Remark 1, threshold 0.05 of the average)",
        ["documents", "words per document", "w error as fitted before", "w error with rare words merged", "words merged"],
        rows,
        "Four topics and a vocabulary of 600 words, as in `topic_score`.",
    )


def _store_for_hc(N: int, seed: int, **extra: Any) -> Any:
    return sim.simulate_store(sim.StoreConfig(n_agents=N, n_steps=100, n_questions=max(40, 5 * N // 8), seed=seed, **extra))


@experiment("ext_hc_dependence")
def ext_hc_dependence(scale: float) -> Table:
    n_null = _reps(150, max(scale, 0.5))
    rows = []
    everything = dict(question_spread=0.7, cite_spread=1.0, position_decay=0.8)
    regimes = [
        ("null: one rate, as before", {}, False),
        ("null: the rate differs by question", dict(question_spread=0.7), False),
        ("null: publishes differ in how much they cite", dict(cite_spread=1.0), False),
        ("null: lower places are cited less", dict(position_decay=0.8), False),
        ("null: all three", everything, False),
        ("wrong cited half as often, one rate otherwise", dict(cite_right=0.3, cite_wrong=0.15), True),
        ("wrong cited half as often, with all three", dict(cite_right=0.3, cite_wrong=0.15, **everything), True),
    ]
    tests = ("one rate", "rate per question", "one rate, place", "choice sets", "choice sets, place", "choice sets, place by message")
    for N in (32, 128):
        for label, extra, _ in regimes:
            if N == 128 and extra not in ({}, everything) and "cite_wrong" not in extra:
                continue
            reps = _reps(40 if N == 32 else 16, scale)
            rej: dict[str, list[float]] = {k: [] for k in tests}
            used = []
            for seed in range(reps):
                run = _store_for_hc(N, seed, **extra)
                d = run.citations_received()
                shows = run.showings(through=run.n_steps - 2)
                d = np.minimum(d, shows)
                rej["one rate"].append(_try(lambda: citation_hc_test(d, shows, min_exposure=5, n_null=n_null, seed=seed).p_value < 0.05))
                rej["rate per question"].append(_try(lambda: citation_hc_test(d, shows, min_exposure=5, strata=run.question, n_null=n_null, seed=seed).p_value < 0.05))
                rej["one rate, place"].append(_try(lambda: chosen_when_shown(run, conditional=False, n_null=n_null, seed=seed)["test"].p_value < 0.05))
                rej["choice sets"].append(_try(lambda: chosen_when_shown(run, position=None, n_null=n_null, seed=seed)["test"].p_value < 0.05))
                try:
                    res = chosen_when_shown(run, n_null=n_null, seed=seed)
                    rej["choice sets, place"].append(float(res["test"].p_value < 0.05))
                    used.append(float(len(res["test"].used)))
                except ValueError:
                    rej["choice sets, place"].append(np.nan)
                rej["choice sets, place by message"].append(_try(lambda: chosen_when_shown(run, position="message", n_null=n_null, seed=seed)["test"].p_value < 0.05))
            rows.append([label, N, _mean(used)] + [_mean(rej[k]) for k in tests])
    return _table(
        "HC on a scripted store when citations are not one rate: rejection at 0.05, two-sided",
        ["truth", "agents", "messages tested", "one rate on showings", "one rate per question", "one rate on candidacies, by place", "choice sets", "choice sets, by place", "choice sets, place fitted with each message's appeal"],
        rows,
        "The first column is the test recommended before. In the five null rows no message is preferred to another shown "
        "in the same place, so a test that rejects there is rejecting for a reason other than what the messages say. "
        "'Choice sets' holds fixed how many of the messages in front of it each publish cited. Every test uses messages "
        "with at least five showings or candidacies.",
    )


@experiment("ext_position")
def ext_position(scale: float) -> Table:
    rows = []
    places = (1, 4, 7)
    for label, extra in (
        ("place does not matter, right and wrong cited alike", dict(position_decay=1.0)),
        ("each place down 0.8 as cited, right and wrong alike", dict(position_decay=0.8)),
        ("each place down 0.8, and right cited 3 times as often", dict(position_decay=0.8, cite_right=0.45, cite_wrong=0.15)),
    ):
        for N in (32, 128):
            reps = _reps(40 if N == 32 else 16, scale)
            pooled, by_message = [], []
            beta_pos, beta_plain, rej_pos, rej_plain = [], [], [], []
            for seed in range(reps):
                run = _store_for_hc(N, seed, **extra)
                cs = choice_sets(run)
                for method, store in (("pooled", pooled), ("message", by_message)):
                    fit = position_propensities(cs, method=method)
                    lv = fit["levels"]
                    row = []
                    base = fit["propensity"][(lv[:, 0] == 1) & (lv[:, 2] == 0)]
                    for place in places:
                        here = fit["propensity"][(lv[:, 0] == 1) & (lv[:, 2] == place)]
                        row.append(float(here[0] / base[0]) if len(here) and len(base) and base[0] > 0 else np.nan)
                    store.append(row)
                with_place = chosen_if_right(run, position=True)
                without = chosen_if_right(run, position=False)
                beta_pos.append(with_place.get("right", np.nan))
                beta_plain.append(without.get("right", np.nan))
                rej_pos.append(float(with_place["p_value"] < 0.05) if "p_value" in with_place else np.nan)
                rej_plain.append(float(without["p_value"] < 0.05) if "p_value" in without else np.nan)
            decay = extra["position_decay"]
            pooled_mean, message_mean = np.nanmean(np.array(pooled), axis=0), np.nanmean(np.array(by_message), axis=0)
            rows.append(
                [label, N]
                + [x for i, place in enumerate(places) for x in (decay**place, float(pooled_mean[i]), float(message_mean[i]))]
                + [_mean(beta_pos), _mean(rej_pos), _mean(beta_plain), _mean(rej_plain)]
            )
    columns = ["truth", "agents"]
    for place in places:
        columns += [f"place {place + 1}: planted", f"place {place + 1}: pooled", f"place {place + 1}: with each message's appeal"]
    columns += ["log odds of citing right, place held fixed", "its test rejects", "log odds of citing right, place ignored", "its test rejects "]
    return _table(
        "Where a message is shown: propensities relative to the first place, and whether right messages are chosen",
        columns,
        rows,
        "Propensities are for candidates from the agent's latest read. In the last regime the planted log odds ratio is "
        "between 1.16 (eighth place) and 1.53 (first place), since the planted effect multiplies the chance and not the "
        "odds. The tests are of a zero log odds ratio, with errors that allow dependence within a publish.",
    )


@experiment("ext_hc_exact")
def ext_hc_exact(scale: float) -> Table:
    reps = _reps(100, scale)
    n_null = _reps(200, max(scale, 0.5))
    rows = []
    for M in (300, 3000):
        for mean_e in (5, 20):
            for label, share_wrong, odds in (("null", 0.0, 1.0), ("5% wrong, cited half as often", 0.05, 0.5)):
                rng = np.random.default_rng(M + 11 * mean_e + int(100 * odds))
                rej: dict[str, list[bool]] = {k: [] for k in ("two, random", "two, exact", "less, random", "less, exact")}
                for rep in range(reps):
                    e = _exposures(M, mean_e, rng)
                    wrong = rng.random(M) < share_wrong
                    d = sim.sample_citation_counts(e, rng, rate=0.2, wrong=wrong, rate_wrong=0.2 * odds)
                    for alt, key in (("two-sided", "two"), ("less", "less")):
                        rej[f"{key}, random"].append(citation_hc_test(d, e, alternative=alt, n_null=n_null, seed=rep).p_value < 0.05)
                        rej[f"{key}, exact"].append(citation_hc_test(d, e, alternative=alt, randomize=False, n_null=n_null, seed=rep).p_value < 0.05)
                rows.append([M, mean_e, label] + [float(np.mean(rej[k])) for k in rej])
    return _table(
        "Randomised against plain exact binomial p-values in HC (Donoho and Kipnis recommend the plain ones)",
        ["messages", "mean showings", "truth", "two-sided, randomised", "two-sided, exact", "cited less, randomised", "cited less, exact"],
        rows,
        "All four simulate their null with the observed showings. 'Cited less' is the one-sided test, against messages "
        "cited less than the common rate, which is the direction of the question about wrong messages.",
    )


@experiment("ext_hc_colored")
def ext_hc_colored(scale: float) -> Table:
    n_null = _reps(2000, scale)
    reps = _reps(500, scale)
    p, n_signals = 200, 6
    rng = np.random.default_rng(11)
    tri = np.eye(p) + 0.4 * (np.eye(p, k=1) + np.eye(p, k=-1))
    loadings = rng.normal(size=(p, 2))
    low = loadings @ loadings.T + np.eye(p)
    rows = []
    for label, Sigma, transform in (
        ("tridiagonal, 0.4 beside the diagonal", tri, lambda x, S: innovated_pvalues(x, np.linalg.inv(S))),
        ("two factors plus identity", low, lambda x, S: pc_adjusted_pvalues(x, S, 2)),
    ):
        chol = np.linalg.cholesky(Sigma)
        sd = np.sqrt(np.diag(Sigma))

        def draws(tau: float, n: int) -> np.ndarray:
            mu = np.zeros((n, p))
            for r in range(n):
                mu[r, rng.choice(p, n_signals, replace=False)] = tau
            return mu * sd[None, :] + rng.normal(size=(n, p)) @ chol.T

        def stat(x: np.ndarray, plain: bool) -> np.ndarray:
            pv = pvalues_from_z(x / sd[None, :], "greater") if plain else transform(x, Sigma)
            return np.array([higher_criticism(row).hc for row in pv])

        null = draws(0.0, n_null)
        crit_plain, crit_new = np.quantile(stat(null, True), 0.95), np.quantile(stat(null, False), 0.95)
        for tau in (0.0, 1.5, 2.5, 3.5):
            x = draws(tau, reps)
            rows.append([label, tau, float(np.mean(stat(x, True) > crit_plain)), float(np.mean(stat(x, False) > crit_new))])
    return _table(
        "HC for normal z-scores with correlated noise (Lecture 4): 200 coordinates, 6 of them shifted",
        ["covariance", "shift, in standard deviations", "reject, HC on the z-scores as they are", "reject, after the transform"],
        rows,
        "The transform is the innovated one for the tridiagonal covariance and the removal of two principal components "
        "for the factor covariance, with the covariance known. Critical values are simulated, so the first row of each "
        "block is the level.",
    )


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


SECTIONS = [
    ("SCORE and Mixed-SCORE (Lectures 9 and 10)", ["score_exact", "score_sizes"]),
    ("The exposure argument in the DCMM (section 2)", ["exposure_by_node", "exposure_directed", "exposure_blocks", "exposure_sparse"]),
    ("Topic-SCORE (Lecture 13)", ["topic_score"]),
    ("Higher Criticism (Lectures 2 to 4)", ["hc_null", "hc_power", "hc_citations", "hc_store"]),
    ("DELVE (Lecture 15)", ["delve_null", "delve_power", "delve_store"]),
    ("1. Curation", ["curation_shown_or_chosen", "curation_winners"]),
    ("2. Division of labor", ["division_coverage", "division_who"]),
    ("3. Correction", ["correction_spread", "correction_time", "correction_showing"]),
    ("4. Independence", ["independence_echo", "independence_agents", "independence_decay"]),
    (
        "Extensions: small swarms, co-citation, SCORE+, text as attributes, SgnQ",
        ["ext_eigen", "ext_directed_bias", "ext_cocitation", "ext_sgnq", "ext_labels", "ext_who", "ext_topic_rare"],
    ),
    (
        "Extensions: Higher Criticism when citations depend on place, question and each other",
        ["ext_hc_dependence", "ext_position", "ext_hc_exact", "ext_hc_colored"],
    ),
]


def _fmt(value: Any) -> str:
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if not np.isfinite(v):
            return "-" if np.isnan(v) else ("inf" if v > 0 else "-inf")
        if v == 0:
            return "0"
        if abs(v) >= 1000 or (abs(v) >= 100 and v == int(v)):
            return f"{v:.0f}"
        if abs(v) < 0.001:
            return f"{v:.1e}"
        return f"{v:.3g}"
    return str(value)


def render(results: dict[str, Table]) -> str:
    seconds = sum(float(t.get("seconds", 0.0)) for t in results.values())
    scales = sorted({float(t.get("scale", 1.0)) for t in results.values()})
    partial = "" if scales == [1.0] else " Replications are at " + ", ".join(f"{x:g}" for x in scales) + " of the full number."
    lines = [
        "# Rehearsal of the analysis tools",
        "",
        f"Written by `python -m analysis.rehearse` in {seconds / 60:.0f} minutes of computing.{partial} Do not edit by hand. "
        "What each table shows is in the note under it, and every number is a mean over replications unless its column "
        "says otherwise. `reject` is the share of replications in which a test at level 0.05 rejects.",
        "",
    ]
    for heading, names in SECTIONS:
        present = [n for n in names if n in results]
        if not present:
            continue
        lines += [f"## {heading}", ""]
        for name in present:
            t = results[name]
            lines += [f"**{t['title']}.** (`{name}`)", ""]
            lines.append("| " + " | ".join(c.strip() for c in t["columns"]) + " |")
            lines.append("|" + "|".join("---" for _ in t["columns"]) + "|")
            for row in t["rows"]:
                lines.append("| " + " | ".join(_fmt(v) for v in row) + " |")
            lines.append("")
            if t.get("note"):
                lines += [t["note"], ""]
    return "\n".join(lines)


def run(names: list[str] | None = None, *, scale: float = 1.0, verbose: bool = True) -> dict[str, Table]:
    chosen = [n for n in EXPERIMENTS if names is None or any(n.startswith(prefix) for prefix in names)]
    results: dict[str, Table] = {}
    for name in chosen:
        start = time.time()
        results[name] = {**EXPERIMENTS[name](scale), "seconds": 0.0, "scale": scale}
        results[name]["seconds"] = time.time() - start
        if verbose:
            print(f"{name}: {results[name]['seconds']:.1f}s", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a tenth of the replications")
    parser.add_argument("--scale", type=float, default=None, help="share of the full replications")
    parser.add_argument("--only", default=None, help="comma-separated prefixes of experiment names; the other tables are kept")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "docs" / "rehearsal.md"), help="the tables, with the same name in .json beside it")
    args = parser.parse_args(argv)
    scale = args.scale if args.scale is not None else (0.1 if args.quick else 1.0)
    out = Path(args.out)
    store = out.with_suffix(".json")
    kept: dict[str, Table] = json.loads(store.read_text()) if args.only and store.exists() else {}
    results = {**kept, **run(args.only.split(",") if args.only else None, scale=scale)}
    store.write_text(json.dumps(results, indent=1, default=float) + "\n")
    out.write_text(render(results) + "\n")
    print(f"wrote {out} and {store}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
