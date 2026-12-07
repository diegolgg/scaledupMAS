"""The network measures, one group of functions per property.

Every function takes arrays (see ``analysis.arrays``) and returns numbers. Where a
measure depends on how large or how old things are, it comes with a reference at the
same size, since otherwise size is mistaken for structure (section 2, "What would
make the data unusable", item 2).

1. Curation: ``popularity_decomposition``, ``shown_or_chosen``, ``winner_consistency``,
   and, allowing for where in a list a message was shown, ``position_propensities``,
   ``chosen_when_shown`` and ``chosen_if_right``.
2. Division of labor: ``coverage_curve``, ``coverage_summary``, ``who_does_what``,
   ``citation_structure_test``.
3. Correction: ``mistake_reproduction``, ``time_to_correction``, ``correction_effect_on_showing``,
   ``citation_phase_point`` (the test itself is ``analysis.hc.citation_hc_test``).
4. Staleness: ``stale_share_curve``, ``stale_half_life``, ``answer_switch_times``,
   ``stale_earnings``, ``weight_path``, ``effective_decay``.
5. Independence: ``independent_lines``, ``echo``, ``agent_correlation``,
   ``effective_team_size``, ``fit_correlation_decay``, ``agents_write_differently``.

Across conditions: ``score_three_ways``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import sparse, stats
from scipy.sparse.csgraph import maximum_flow

from analysis.arrays import ChoiceSets, RunArrays, StaleEvent, agent_matrix, choice_sets, cocitation, symmetrize
from analysis.delve import delve, delve_stratified
from analysis.hc import choice_hc_test, citation_hc_test, citation_zscores, phase_region, rare_weak_coordinates
from analysis.score import align_columns, clustering_error, kmeans, membership_error, mixed_score, score, score_plus, score_with_attributes
from analysis.sgnq import sgnq_cocitation_test, sgnq_directed_test
from analysis.topic_score import topic_score

__all__ = [
    "agent_correlation",
    "agents_write_differently",
    "answer_switch_times",
    "chosen_if_right",
    "chosen_when_shown",
    "citation_phase_point",
    "citation_structure_test",
    "correction_effect_on_showing",
    "coverage_curve",
    "coverage_reference",
    "coverage_summary",
    "domain_shares",
    "echo",
    "effective_decay",
    "effective_team_size",
    "fit_correlation_decay",
    "independent_lines",
    "mistake_reproduction",
    "popularity_decomposition",
    "position_propensities",
    "score_three_ways",
    "shown_or_chosen",
    "stale_earnings",
    "stale_half_life",
    "stale_share_curve",
    "time_to_correction",
    "weight_path",
    "who_does_what",
    "winner_consistency",
]


# ---------------------------------------------------------------------------
# A small GLM, for rates that depend on whether a message is right and when it arrived
# ---------------------------------------------------------------------------


def _glm(
    X: np.ndarray,
    y: np.ndarray,
    family: str,
    *,
    offset: np.ndarray | None = None,
    trials: np.ndarray | None = None,
    max_iter: int = 60,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Poisson (log link) or binomial (logit link) regression by IRLS, with sandwich standard errors.

    With ``groups`` the errors allow any dependence among observations of one group.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n_obs, k = X.shape
    off = np.zeros(n_obs) if offset is None else np.asarray(offset, dtype=np.float64)
    m = np.ones(n_obs) if trials is None else np.asarray(trials, dtype=np.float64)
    beta = np.zeros(k)
    if family == "poisson":
        beta[0] = np.log(max(y.sum(), 0.5) / np.exp(off).sum())
    ridge = 1e-8 * np.eye(k)
    for _ in range(max_iter):
        eta = np.clip(X @ beta + off, -30.0, 30.0)
        if family == "poisson":
            mu = np.exp(eta)
            w = mu
        elif family == "binomial":
            prob = 1.0 / (1.0 + np.exp(-eta))
            mu = m * prob
            w = m * prob * (1.0 - prob)
        else:
            raise ValueError(f"unknown family {family!r}")
        w = np.maximum(w, 1e-12)
        z = eta - off + (y - mu) / w
        new = np.linalg.solve(X.T @ (w[:, None] * X) + ridge, X.T @ (w * z))
        done = np.max(np.abs(new - beta)) < 1e-9
        beta = new
        if done:
            break
    eta = np.clip(X @ beta + off, -30.0, 30.0)
    if family == "poisson":
        mu = np.exp(eta)
        w = mu
    else:
        prob = 1.0 / (1.0 + np.exp(-eta))
        mu = m * prob
        w = m * prob * (1.0 - prob)
    bread = np.linalg.inv(X.T @ (np.maximum(w, 1e-12)[:, None] * X) + ridge)
    if groups is None:
        meat = X.T @ (((y - mu) ** 2)[:, None] * X)
    else:
        code = np.unique(np.asarray(groups), return_inverse=True)[1]
        scores = np.zeros((int(code.max()) + 1, k))
        np.add.at(scores, code, (y - mu)[:, None] * X)
        meat = scores.T @ scores
    se = np.sqrt(np.clip(np.diag(bread @ meat @ bread), 0.0, None))
    return beta, se


# ---------------------------------------------------------------------------
# 1. Curation
# ---------------------------------------------------------------------------


def popularity_decomposition(d: np.ndarray, e: np.ndarray) -> dict[str, float]:
    """How much of the variation in log d comes from log e, with d = e r.

    On the messages cited at least once, log d = log e + log r exactly, hence
    Var(log d) = Cov(log d, log e) + Cov(log d, log r), and the two shares sum to one.
    Messages never cited have no log d, so the share of messages covered is returned.
    """
    d = np.asarray(d, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    cited = d > 0
    if np.any(d[cited] > e[cited]):
        raise ValueError("a message is cited more often than it was shown")
    out = {"n_messages": float(d.size), "n_cited": float(cited.sum()), "covered": float(cited.mean()) if d.size else 0.0}
    if cited.sum() < 3:
        return {**out, "var_log_d": float("nan"), "share_exposure": float("nan"), "share_rate": float("nan"), "corr_exposure_rate": float("nan")}
    log_d, log_e = np.log(d[cited]), np.log(e[cited])
    log_r = log_d - log_e
    var = float(np.var(log_d))
    if var <= 0:
        return {**out, "var_log_d": 0.0, "share_exposure": float("nan"), "share_rate": float("nan"), "corr_exposure_rate": float("nan")}
    cov_e = float(np.mean((log_d - log_d.mean()) * (log_e - log_e.mean())))
    corr = float(np.corrcoef(log_e, log_r)[0, 1]) if np.std(log_e) > 0 and np.std(log_r) > 0 else float("nan")
    return {**out, "var_log_d": var, "share_exposure": cov_e / var, "share_rate": 1.0 - cov_e / var, "corr_exposure_rate": corr}


def shown_or_chosen(
    d: np.ndarray,
    e: np.ndarray,
    right: np.ndarray,
    step: np.ndarray,
    *,
    n_steps: int,
    e_reference: np.ndarray | None = None,
    known: np.ndarray | None = None,
) -> dict[str, float]:
    """Which of exposure and citation rate follows y, and which the arrival step.

    Two regressions on the messages alive for at least one step, with
    tau_j = t(j) / n_steps the arrival time as a share of the run.

    - Exposure: e_j ~ Poisson(age_j exp(b0 + b_right y_j + b_arrival tau_j)), where
      age_j = n_steps - 1 - t(j) is the number of steps j could be shown in.
    - Citation rate: d_j ~ Binomial(e_j, logistic(g0 + g_right y_j + g_arrival tau_j)).

    A store that curates has b_right > 0, and one that only amplifies has
    b_arrival < 0 with b_right near 0. An early message is shown more per step even
    under a ranking that ignores citations, since it competed with fewer messages.
    ``e_reference``, the exposures the same searches give with relevance alone, has
    the same regression fitted to it, and the differences are returned as
    ``excess_*``, which is the part of each effect that the citation weight adds.

    The standard errors are sandwich estimates within one run. Exposures of different
    messages compete for the same k slots, so use them across seeds and not alone.
    ``known`` marks the messages the task labelled right or wrong, and the others are left out.
    """
    d = np.asarray(d, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    t = np.asarray(step, dtype=np.float64)
    age = (n_steps - 1) - t
    alive = age >= 1
    if known is not None:
        alive &= np.asarray(known, dtype=bool)
    tau = t / float(n_steps)
    design = np.column_stack([np.ones(alive.sum()), y[alive], tau[alive]])
    out: dict[str, float] = {"n_messages": float(alive.sum()), "share_right": float(y[alive].mean()) if alive.any() else float("nan")}
    if alive.sum() < 10 or y[alive].min() == y[alive].max():
        return {**out, "fitted": 0.0}

    b, b_se = _glm(design, e[alive], "poisson", offset=np.log(age[alive]))
    out.update({"exposure_right": b[1], "exposure_right_se": b_se[1], "exposure_arrival": b[2], "exposure_arrival_se": b_se[2]})
    if e_reference is not None:
        b0, _ = _glm(design, np.asarray(e_reference, dtype=np.float64)[alive], "poisson", offset=np.log(age[alive]))
        out.update({"excess_exposure_right": b[1] - b0[1], "excess_exposure_arrival": b[2] - b0[2]})

    shown = alive & (e > 0)
    design_r = np.column_stack([np.ones(shown.sum()), y[shown], tau[shown]])
    if shown.sum() >= 10 and y[shown].min() != y[shown].max() and 0 < d[shown].sum() < e[shown].sum():
        g, g_se = _glm(design_r, d[shown], "binomial", trials=e[shown])
        out.update({"rate_right": g[1], "rate_right_se": g_se[1], "rate_arrival": g[2], "rate_arrival_se": g_se[2]})
    right_mask, wrong_mask = shown & (y > 0), shown & (y == 0)
    out["rate_right_pooled"] = float(d[right_mask].sum() / e[right_mask].sum()) if e[right_mask].sum() > 0 else float("nan")
    out["rate_wrong_pooled"] = float(d[wrong_mask].sum() / e[wrong_mask].sum()) if e[wrong_mask].sum() > 0 else float("nan")
    out["fitted"] = 1.0
    return out


def position_propensities(cs: ChoiceSets, *, method: str = "pooled", n_iter: int = 500) -> dict[str, Any]:
    """How much more a candidate is cited for where and how it was shown, whatever it says.

    A candidate's class is whether it came from the agent's latest read, the operation
    that showed it, and its place in the list. Under the position-based model of the
    ranking literature (Joachims, Swaminathan and Schnabel 2017), the chance that a
    candidate is cited is the propensity of its class times the appeal of the message,
    and only ratios of propensities are identified.

    ``method="pooled"`` takes the citation rate of each class, which is right when no
    message is preferred and overstates the effect of place when better messages are
    ranked higher. ``method="message"`` gives each message its own appeal and fits the
    two together, so that place is learned from the same message shown in different
    places (the idea of Agarwal et al. 2018 for estimating position bias without
    interventions). In the rehearsal (``position_recovery``) it understates the effect
    of place, because a message keeps much the same place from one search to the
    next and its appeal absorbs it, so the tests use "pooled" unless told otherwise.
    Propensities are scaled so that the largest is one.

    Returns ``levels`` (rows of (last, op, pos)), ``propensity`` per level, ``weight``
    per candidate row, and the counts ``shown`` and ``cited`` per level.
    """
    if method not in ("pooled", "message"):
        raise ValueError(f"method must be 'pooled' or 'message', got {method!r}")
    key = np.column_stack([cs.last.astype(np.int64), cs.op, cs.pos])
    levels, level = np.unique(key, axis=0, return_inverse=True)
    level = np.asarray(level).ravel()
    L = len(levels)
    y = cs.cited.astype(np.float64)
    shown = np.bincount(level, minlength=L).astype(np.float64)
    cited = np.bincount(level, weights=y, minlength=L)
    eta = np.where(shown > 0, cited / np.where(shown > 0, shown, 1.0), 0.0)
    if method == "message" and cited.sum() > 0:
        ids, owner = np.unique(cs.msg, return_inverse=True)
        d = np.bincount(owner, weights=y, minlength=len(ids))
        for _ in range(n_iter):
            reach = np.bincount(owner, weights=eta[level], minlength=len(ids))
            kappa = np.where(reach > 0, d / np.where(reach > 0, reach, 1.0), 0.0)
            pull = np.bincount(level, weights=kappa[owner], minlength=L)
            new = np.where(pull > 0, cited / np.where(pull > 0, pull, 1.0), 0.0)
            new = new / new.max() if new.max() > 0 else new
            done = np.max(np.abs(new - eta / max(eta.max(), 1e-300))) < 1e-10
            eta = new
            if done:
                break
    top = float(eta.max())
    eta = eta / top if top > 0 else eta
    return {"levels": levels, "propensity": eta, "weight": eta[level], "level": level, "shown": shown, "cited": cited}


def chosen_when_shown(
    run: RunArrays,
    *,
    position: str | None = "pooled",
    conditional: bool = True,
    alternative: str = "two-sided",
    min_sets: int = 5,
    floor: float = 0.02,
    n_null: int = 500,
    seed: int = 0,
    randomize: bool = True,
) -> dict[str, Any]:
    """Is any message cited more or less than the others shown beside it (section 2, "Could citations reveal it").

    The candidates of each publish come from ``analysis.arrays.choice_sets``. With
    ``conditional`` the test is ``analysis.hc.choice_hc_test``, which holds fixed how
    many candidates each publish cited. Otherwise it is ``citation_hc_test`` on each
    message's count over its candidacies, with one common rate. In both, ``position``
    names the method of ``position_propensities`` that sets each candidate's chance
    (None for equal chances), and a candidate whose class has a propensity under
    ``floor`` is dropped, as in practice it could not be cited.
    """
    cs = choice_sets(run)
    if len(cs.msg) == 0:
        raise ValueError("no message was shown to an agent before it published")
    out: dict[str, Any] = {"covered": cs.covered, "n_candidates": int(len(cs.msg))}
    if position is None:
        weight = np.ones(len(cs.msg))
    else:
        fit = position_propensities(cs, method=position)
        weight = np.where(fit["weight"] >= floor, fit["weight"], 0.0)
        out["propensities"] = fit
    keep = weight > 0
    out["n_used"] = int(keep.sum())
    if conditional:
        out["test"] = choice_hc_test(
            cs.publish[keep], cs.msg[keep], cs.cited[keep], weight=weight[keep],
            alternative=alternative, min_sets=min_sets, n_null=n_null, seed=seed, randomize=randomize,
        )
        return out
    M = run.n_messages
    e = np.bincount(cs.msg[keep], minlength=M).astype(np.float64)
    d = np.bincount(cs.msg[keep], weights=cs.cited[keep].astype(np.float64), minlength=M)
    reach = np.bincount(cs.msg[keep], weights=weight[keep], minlength=M)
    scale = np.where(e > 0, reach / np.where(e > 0, e, 1.0), 1.0)
    out["test"] = citation_hc_test(d, e, alternative=alternative, min_exposure=min_sets, scale=scale, n_null=n_null, seed=seed, randomize=randomize)
    return out


def chosen_if_right(run: RunArrays, *, position: bool = True) -> dict[str, float]:
    """The log odds ratio of citing a right candidate over a wrong one shown in the same kind of place.

    A logistic regression over the candidates of ``choice_sets``, with an intercept for
    each class of ``position_propensities`` when ``position`` is set, and standard
    errors that allow dependence among the candidates of one publish. Classes that
    are never cited are dropped. This is the rate half of ``shown_or_chosen`` with
    place held fixed, which matters because a store that ranks right messages higher
    makes them more cited even by agents who do not tell right from wrong. Candidates
    the task labelled neither right nor wrong are left out.
    """
    if run.right is None:
        raise ValueError("the run has no labels of right and wrong")
    cs = choice_sets(run)
    fit = position_propensities(cs, method="pooled")
    live = (fit["cited"][fit["level"]] > 0) & run.judged()[cs.msg]
    y = cs.cited[live].astype(np.float64)
    right = run.right[cs.msg[live]].astype(np.float64)
    out = {"n_candidates": float(live.sum()), "share_right": float(right.mean()) if live.any() else float("nan")}
    if live.sum() < 20 or right.min() == right.max() or y.min() == y.max():
        return {**out, "fitted": 0.0}
    if position:
        level = np.unique(fit["level"][live], return_inverse=True)[1]
        dummies = np.zeros((len(level), int(level.max()) + 1))
        dummies[np.arange(len(level)), level] = 1.0
        design = np.column_stack([right, dummies])
    else:
        design = np.column_stack([right, np.ones(len(right))])
    beta, se = _glm(design, y, "binomial", groups=cs.publish[live])
    z = beta[0] / se[0] if se[0] > 0 else float("nan")
    return {**out, "right": float(beta[0]), "right_se": float(se[0]), "z": float(z), "p_value": float(2.0 * stats.norm.sf(abs(z))), "fitted": 1.0}


def winner_consistency(
    counts: np.ndarray,
    *,
    right_claim: np.ndarray | None = None,
    n_null: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """How much seeds of one task differ in which claim ends up most cited.

    ``counts[s, q, c]`` is the number of citations to messages supporting claim c of
    question q in seed s. Returned are

    - ``agreement``: the chance that two seeds have the same most-cited claim, averaged
      over questions (ties share the win),
    - ``unpredictability``: the mean over questions and claims of the mean absolute
      difference in citation share between two seeds, as in Salganik, Dodds and Watts,
    - the same two under the reference in which every seed draws its citations from
      one common share vector per question, which leaves only sampling noise, and the
      share of reference draws at least as unpredictable (``p_value``).

    If citations follow merit the excess over the reference is nil, and if they follow
    early chance the seeds disagree by more than sampling allows.
    """
    C = np.asarray(counts, dtype=np.float64)
    if C.ndim != 3 or C.shape[0] < 2:
        raise ValueError("counts must be (seeds, questions, claims) with at least two seeds")
    S, Q, _ = C.shape

    def summarise(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Agreement and unpredictability of an array (..., seeds, questions, claims), over its leading axes."""
        totals = arr.sum(axis=-1, keepdims=True)
        live = totals[..., 0] > 0  # (..., S, Q)
        n_live = live.sum(axis=-2).astype(np.float64)  # (..., Q)
        pairs = n_live * (n_live - 1.0)
        usable = n_live >= 2
        safe_tot = np.where(totals > 0, totals, 1.0)
        top = (arr == arr.max(axis=-1, keepdims=True)) & (totals > 0)
        wins = top / np.maximum(top.sum(axis=-1, keepdims=True), 1)
        # Pairs of seeds that share a winner: (sum_s w_s)^2 - sum_s w_s^2, summed over claims.
        col = wins.sum(axis=-3)
        same = (col * col).sum(axis=-1) - (wins * wins).sum(axis=(-3, -1))
        agree_q = np.where(usable, same / np.where(usable, pairs, 1.0), np.nan)
        # Sum over ordered pairs of |x_s - x_t| is 2 sum_k (2k - n + 1) x_(k) over the sorted live values.
        shares = np.where(totals > 0, arr / safe_tot, np.inf)
        ordered = np.sort(shares, axis=-3)
        rank = np.arange(arr.shape[-3], dtype=np.float64).reshape((-1, 1, 1))
        weight = np.where(rank < n_live[..., None, :, None], 2.0 * rank - n_live[..., None, :, None] + 1.0, 0.0)
        spread = 2.0 * (weight * np.where(np.isfinite(ordered), ordered, 0.0)).sum(axis=-3).mean(axis=-1)
        unpred_q = np.where(usable, spread / np.where(usable, pairs, 1.0), np.nan)
        with np.errstate(invalid="ignore"):
            return np.nanmean(agree_q, axis=-1), np.nanmean(unpred_q, axis=-1)

    if not np.any((C.sum(axis=2) > 0).sum(axis=0) >= 2):
        raise ValueError("no question has citations in two seeds")
    agreement, unpred = (float(x) for x in summarise(C))
    rng = np.random.default_rng(seed)
    pooled = C.sum(axis=0)
    pooled_tot = pooled.sum(axis=1, keepdims=True)
    probs = np.where(pooled_tot > 0, pooled / np.where(pooled_tot > 0, pooled_tot, 1.0), 1.0 / C.shape[2])
    totals = C.sum(axis=2).astype(np.int64)
    null_agree, null_unpred = np.empty(n_null), np.empty(n_null)
    chunk = max(1, int(2e6 // max(C.size, 1)))
    for start in range(0, n_null, chunk):
        stop = min(n_null, start + chunk)
        draws = rng.multinomial(totals, probs, size=(stop - start, S, Q)).astype(np.float64)
        null_agree[start:stop], null_unpred[start:stop] = summarise(draws)
    out = {
        "agreement": agreement,
        "unpredictability": unpred,
        "reference_agreement": float(np.nanmean(null_agree)),
        "reference_unpredictability": float(np.nanmean(null_unpred)),
        "excess_unpredictability": unpred - float(np.nanmean(null_unpred)),
        "p_value": float((1 + np.sum(null_unpred >= unpred)) / (n_null + 1)),
        "n_seeds": float(S),
        "n_questions": float(Q),
    }
    if right_claim is not None:
        rc = np.asarray(right_claim, dtype=np.int64)
        totals_f = C.sum(axis=2)
        top = C == C.max(axis=2, keepdims=True)
        win_right = np.take_along_axis(top / top.sum(axis=2, keepdims=True), rc[None, :, None], axis=2)[:, :, 0]
        out["right_wins"] = float(win_right[totals_f > 0].mean()) if np.any(totals_f > 0) else float("nan")
    return out


# ---------------------------------------------------------------------------
# 2. Division of labor
# ---------------------------------------------------------------------------


def coverage_curve(question: np.ndarray, right: np.ndarray, n_questions: int) -> np.ndarray:
    """D(m) for m = 0..M, the number of questions with a right message among the first m."""
    q = np.asarray(question, dtype=np.int64)
    y = np.asarray(right).astype(bool)
    M = q.size
    first = np.full(n_questions, M, dtype=np.int64)
    idx = np.flatnonzero(y & (q >= 0))
    np.minimum.at(first, q[idx], idx)
    hits = np.bincount(first[first < M], minlength=M)
    return np.concatenate([[0], np.cumsum(hits)]).astype(np.float64)


def coverage_reference(m: np.ndarray | float, n_questions: int) -> np.ndarray:
    """K (1 - (1 - 1/K)^m), the expected coverage of m workers who choose uniformly at random."""
    K = float(n_questions)
    return K * (1.0 - (1.0 - 1.0 / K) ** np.asarray(m, dtype=np.float64))


def _occupancy_sd(m: float, K: float) -> float:
    var = K * (K - 1.0) * (1.0 - 2.0 / K) ** m + K * (1.0 - 1.0 / K) ** m - K * K * (1.0 - 1.0 / K) ** (2.0 * m)
    return float(np.sqrt(max(var, 0.0)))


def coverage_summary(
    question: np.ndarray,
    right: np.ndarray,
    n_questions: int,
    *,
    baseline: np.ndarray | None = None,
) -> dict[str, float]:
    """Coverage against workers who choose at random, the ceiling, and a no-store run.

    ``efficiency`` is the area between D and the random reference over the area
    between the ceiling min(m, K) and that reference, so it is 0 for uniform random
    workers, 1 for workers who never repeat a question, and negative for a swarm that
    finds the same things again. The reference counts right messages only, namely
    K (1 - (1 - 1/K)^(right messages among the first m)), since a wrong message covers
    nothing whichever question it is on. ``z`` standardises the final coverage by the
    exact mean and variance of the occupancy problem with that many right messages.
    ``baseline`` is the curve D of the same agents with no store, and ``gain_over_baseline``
    is the same area ratio with the baseline in place of the random reference.
    """
    D = coverage_curve(question, right, n_questions)
    M = D.size - 1
    y = np.asarray(right).astype(bool) & (np.asarray(question) >= 0)
    n_right = np.concatenate([[0], np.cumsum(y)]).astype(np.float64)
    K = float(n_questions)
    ref = coverage_reference(n_right, n_questions)
    ceiling = np.minimum(n_right, K)
    room = float((ceiling - ref)[1:].sum())
    sd = _occupancy_sd(float(n_right[-1]), K)
    out = {
        "n_messages": float(M),
        "n_right": float(n_right[-1]),
        "covered": float(D[-1]),
        "covered_share": float(D[-1] / K),
        "reference_final": float(ref[-1]),
        "reference_all_messages_final": float(coverage_reference(M, n_questions)),
        "ceiling_final": float(ceiling[-1]),
        "efficiency": float((D - ref)[1:].sum() / room) if room > 0 else float("nan"),
        "z": float((D[-1] - ref[-1]) / sd) if sd > 0 else float("nan"),
    }
    out["p_value_two_sided"] = float(2.0 * stats.norm.sf(abs(out["z"]))) if np.isfinite(out["z"]) else float("nan")
    if baseline is not None:
        base = np.asarray(baseline, dtype=np.float64)
        # Compare at equal numbers of messages, holding the shorter curve at its last value.
        base_m = base[np.minimum(np.arange(M + 1), base.size - 1)]
        top = np.minimum(np.arange(M + 1, dtype=np.float64), K)
        room_b = float((top - base_m)[1:].sum())
        out["gain_over_baseline"] = float((D - base_m)[1:].sum() / room_b) if room_b > 0 else float("nan")
        out["baseline_final"] = float(base_m[-1])
    return out


def domain_shares(author: np.ndarray, domain: np.ndarray, n_agents: int, n_domains: int) -> np.ndarray:
    """The share of each agent's messages in each domain. An agent with no message gets NaN."""
    a = np.asarray(author, dtype=np.int64)
    g = np.asarray(domain, dtype=np.int64)
    keep = g >= 0
    counts = np.zeros((n_agents, n_domains))
    np.add.at(counts, (a[keep], g[keep]), 1.0)
    tot = counts.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, counts / np.where(tot > 0, tot, 1.0), np.nan)


def who_does_what(
    run: RunArrays,
    n_domains: int,
    *,
    rows: np.ndarray | None = None,
    vertex_method: str = "auto",
    symmetrization: str = "sum",
    seed: int = 0,
    eigen: str = "largest",
) -> dict[str, Any]:
    """pi_hat for every agent, from the network and from the text, against the domain shares.

    Mixed-SCORE is fitted to W_bar (what agents cited), to E_bar (what they were shown),
    to the rates W_bar / E_bar (what they chose when shown), and to the two co-citation
    networks of ``analysis.arrays.cocitation`` (``co_cited``: agents cited by the same
    message, ``co_citing``: agents citing the same message), and Topic-SCORE to the
    agents' pooled messages. ``rows`` restricts the citing messages, for windows of
    steps. Each entry of the result holds ``memberships`` (N x G, columns matched to
    the domains), ``error`` (mean L1 distance to the shares) and, when a fit could not
    be made, ``failed`` with the reason.

    ``labels`` holds one label per agent from methods that cluster and do not mix:
    SCORE and SCORE+ on W_bar and on the co-cited network, k-means on the text alone,
    and SCORE with the text as node attributes. Each has ``error``, the share of agents
    whose label differs from their largest domain share, after matching.

    ``eigen="largest"`` takes the K largest eigenvalues of each network and not the K
    largest in absolute value, which is what lets the fits be made for sixteen agents
    (see ``analysis.score``). It assumes agents cite within a domain more than across.

    ``sd_log_cited`` and ``sd_log_citing`` are the spread across agents of the log of
    how often each is cited and how often each cites. W + W' is a DCMM only if the two
    move together, and the rehearsal (``exposure_directed``) shows the fit breaking
    once the first exceeds the second by about one. Then use ``symmetrization="geometric"``.
    """
    if run.domain is None:
        raise ValueError("the run has no domain labels")
    N, M = run.n_agents, run.n_messages
    mask = np.ones(M, dtype=bool) if rows is None else np.zeros(M, dtype=bool)
    if rows is not None:
        mask[np.asarray(rows)] = True
    shares = domain_shares(run.author[mask], run.domain[mask], N, n_domains)
    pick = sparse.diags(mask.astype(np.float64))

    W = agent_matrix(pick @ run.cites, run.author, N)
    E = agent_matrix(pick @ run.exposure(store_only=True), run.author, N)
    W_bar, E_bar = symmetrize(W, how=symmetrization), symmetrize(E, how=symmetrization)
    with np.errstate(invalid="ignore", divide="ignore"):
        rates = np.where(E_bar > 0, W_bar / np.where(E_bar > 0, E_bar, 1.0), 0.0)

    off = W - np.diag(np.diag(W))
    cited, citing = off.sum(axis=0), off.sum(axis=1)
    out: dict[str, Any] = {
        "shares": shares,
        "W_bar": W_bar,
        "E_bar": E_bar,
        "rates": rates,
        "sd_log_cited": float(np.std(np.log(cited[cited > 0]))) if np.any(cited > 0) else float("nan"),
        "sd_log_citing": float(np.std(np.log(citing[citing > 0]))) if np.any(citing > 0) else float("nan"),
    }
    picked = sparse.csr_matrix(pick @ run.cites)
    co_cited = cocitation(picked, run.author, N, kind="citee")
    co_citing = cocitation(picked, run.author, N, kind="citer")
    out["co_cited_network"], out["co_citing_network"] = co_cited, co_citing
    for name, matrix in (("cited", W_bar), ("shown", E_bar), ("rate", rates), ("co_cited", co_cited), ("co_citing", co_citing)):
        try:
            fit = mixed_score(matrix, n_domains, vertex_method=vertex_method, seed=seed, eigen=eigen)
        except (ValueError, np.linalg.LinAlgError) as exc:
            out[name] = {"failed": str(exc)}
            continue
        perm = align_columns(fit.memberships, shares)
        out[name] = {
            "memberships": fit.memberships[:, perm],
            "theta": fit.theta,
            "error": membership_error(fit.memberships, shares),
            "n_fitted": int(len(fit.nodes)),
        }
    if run.words is not None:
        docs = sparse.csr_matrix((np.ones(M)[mask], (run.author[mask], np.flatnonzero(mask))), shape=(N, M)) @ run.words
        try:
            fit_t = topic_score(docs, n_domains, seed=seed)
            perm = align_columns(fit_t.weights, shares)
            out["text"] = {
                "memberships": fit_t.weights[:, perm],
                "error": membership_error(fit_t.weights, shares),
                "n_fitted": int(len(fit_t.docs)),
                "coverage": fit_t.coverage,
            }
        except (ValueError, np.linalg.LinAlgError) as exc:
            out["text"] = {"failed": str(exc)}

    # Methods that give one label per agent.
    known = ~np.isnan(shares).any(axis=1)
    main = np.where(known, np.nan_to_num(shares).argmax(axis=1), -1)
    attributes = None
    if run.words is not None:
        docs = sparse.csr_matrix((np.ones(M)[mask], (run.author[mask], np.flatnonzero(mask))), shape=(N, M)) @ run.words
        attributes = _text_attributes(docs)
    labels: dict[str, Any] = {}

    def record(name: str, fit_labels: Callable[[], np.ndarray]) -> None:
        try:
            got = fit_labels()
        except (ValueError, np.linalg.LinAlgError) as exc:
            labels[name] = {"failed": str(exc)}
            return
        both = known & (got >= 0)
        labels[name] = {"labels": got, "error": clustering_error(got[both], main[both]) if both.sum() > 1 else float("nan"), "n_fitted": int((got >= 0).sum())}

    record("score", lambda: score(W_bar, n_domains, seed=seed, eigen=eigen).labels)
    record("score_plus", lambda: score_plus(W_bar, n_domains, seed=seed, eigen=eigen).labels)
    record("score_co_cited", lambda: score(co_cited, n_domains, seed=seed, eigen=eigen).labels)
    record("score_plus_co_cited", lambda: score_plus(co_cited, n_domains, seed=seed, eigen=eigen).labels)
    if attributes is not None:
        record("text", lambda: _text_labels(attributes, n_domains, seed))
        record("score_with_text", lambda: score_with_attributes(W_bar, attributes, n_domains, seed=seed, eigen=eigen).labels)
        record("score_co_cited_with_text", lambda: score_with_attributes(co_cited, attributes, n_domains, seed=seed, eigen=eigen).labels)
    out["labels"] = labels
    return out


def _text_attributes(docs: sparse.spmatrix) -> np.ndarray:
    """Agents x words frequencies with the word normalisation of Topic-SCORE, as node attributes."""
    X = np.asarray(docs.todense(), dtype=np.float64)
    lengths = X.sum(axis=1)
    out = np.zeros_like(X)
    has = lengths > 0
    if not has.any():
        return out
    D = X[has] / lengths[has][:, None]
    weight = lengths[has].mean() / lengths[has]
    m = (D * weight[:, None]).mean(axis=0)
    used = m > 0
    out[np.ix_(has, used)] = D[:, used] / np.sqrt(m[used])[None, :]
    return out


def _text_labels(attributes: np.ndarray, K: int, seed: int) -> np.ndarray:
    """k-means on the first K left singular vectors of the attributes, the text half of SCORE with attributes."""
    has = attributes.any(axis=1)
    if has.sum() <= K:
        raise ValueError("too few agents have text")
    U, _, _ = np.linalg.svd(attributes[has], full_matrices=False)
    sub_labels, _ = kmeans(U[:, :K], K, seed=seed)
    out = np.full(attributes.shape[0], -1, dtype=np.int64)
    out[has] = sub_labels
    return out


def citation_structure_test(run: RunArrays, *, rows: np.ndarray | None = None, n_sim: int = 300, seed: int = 0) -> dict[str, Any]:
    """Do agents' citations have any community structure at all, before pi_hat is read.

    Three SgnQ tests of one community against several (``analysis.sgnq``), each with its
    null drawn by simulation: on sqrt(W * W') with W_ab ~ Poisson(u_a v_b) as the null,
    and on the co-cited and co-citing networks with a null that keeps how many agents
    each message cites, or is cited by. A small p-value says agents differ in whom they
    cite or are cited with by more than how much each cites and is cited.

    Read the first. On the scripted store with no division of labor (``ext_who``) it
    holds its level, and the two co-citation tests reject most of the time at 64
    agents, because two agents who happened to write on the same questions are cited
    together whether or not they differ in what they work on.
    """
    M, N = run.n_messages, run.n_agents
    mask = np.ones(M, dtype=bool) if rows is None else np.zeros(M, dtype=bool)
    if rows is not None:
        mask[np.asarray(rows)] = True
    picked = sparse.csr_matrix(sparse.diags(mask.astype(np.float64)) @ run.cites)
    W = agent_matrix(picked, run.author, N)
    out: dict[str, Any] = {}
    for name, test in (
        ("directed", lambda: sgnq_directed_test(W, how="geometric", n_sim=n_sim, seed=seed)),
        ("co_cited", lambda: sgnq_cocitation_test(picked, run.author, N, kind="citee", n_sim=n_sim, seed=seed)),
        ("co_citing", lambda: sgnq_cocitation_test(picked, run.author, N, kind="citer", n_sim=n_sim, seed=seed)),
    ):
        try:
            res = test()
            out[name] = {"psi": res.psi, "p_value": res.p_value, "p_normal": res.p_normal}
        except ValueError as exc:
            out[name] = {"failed": str(exc)}
    return out


# ---------------------------------------------------------------------------
# 3. Correction
# ---------------------------------------------------------------------------


def mistake_reproduction(
    cites: sparse.spmatrix,
    question: np.ndarray,
    claim: np.ndarray,
    right: np.ndarray,
    step: np.ndarray,
    *,
    n_steps: int,
    horizon: int | None = None,
    known: np.ndarray | None = None,
) -> dict[str, float]:
    """R, the mean number of messages citing a wrong message that repeat its claim.

    Mistakes die out if R < 1 and spread if R > 1. A recent message has had no time to
    be cited, which biases R down, so with ``horizon`` h only wrong messages published
    at least h steps before the end are counted, each with its citers of the first h
    steps. ``R_all`` is the unadjusted mean, for comparison. The standard error treats
    wrong messages as independent, which they are not within a run.

    A wrong message counts only if it has a question and a claim, since a repeat is a
    citer with the same two, and only if the task judged it (``known``). So a message
    with no labels is never a mistake, and two of them are never a repeat.
    """
    A = sparse.csr_matrix(cites)
    q, c = np.asarray(question), np.asarray(claim)
    wrong = ~np.asarray(right).astype(bool) & (q >= 0) & (c >= 0)
    if known is not None:
        wrong &= np.asarray(known, dtype=bool)
    t = np.asarray(step, dtype=np.int64)
    coo = A.tocoo()
    repeats = (q[coo.row] == q[coo.col]) & (c[coo.row] == c[coo.col]) & wrong[coo.col]
    lag = t[coo.row] - t[coo.col]
    M = A.shape[0]
    all_counts = np.bincount(coo.col[repeats], minlength=M)[wrong]
    out = {"n_wrong": float(wrong.sum()), "R_all": float(all_counts.mean()) if wrong.any() else float("nan")}
    if horizon is None:
        counts, eligible = all_counts, wrong
    else:
        eligible = wrong & (t <= n_steps - 1 - horizon)
        counts = np.bincount(coo.col[repeats & (lag <= horizon)], minlength=M)[eligible]
    n = int(eligible.sum())
    out.update(
        {
            "n_used": float(n),
            "R": float(counts.mean()) if n else float("nan"),
            "R_se": float(counts.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan"),
            "share_never_repeated": float((counts == 0).mean()) if n else float("nan"),
        }
    )
    return out


def time_to_correction(
    cites: sparse.spmatrix,
    question: np.ndarray,
    right: np.ndarray,
    step: np.ndarray,
    *,
    n_steps: int,
    which: np.ndarray | None = None,
    known: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each wrong message, the steps until the first citing message with the right claim.

    Returns (time, event, message index). A message never corrected is censored at the
    end of the run, with time n_steps - t(j). ``which`` restricts to a subset of the
    messages. Feed the first two to ``analysis.survival.kaplan_meier``. The wrong
    messages are those on a question that the task judged wrong (``known``), and a
    correction is a citer on the same question that it judged right.
    """
    A = sparse.csr_matrix(cites)
    q = np.asarray(question)
    y = np.asarray(right).astype(bool)
    judged = np.ones(len(y), dtype=bool) if known is None else np.asarray(known, dtype=bool)
    y = y & judged
    t = np.asarray(step, dtype=np.int64)
    M = A.shape[0]
    target = (~y & judged & (q >= 0)) if which is None else np.asarray(which).astype(bool)
    coo = A.tocoo()
    corrects = y[coo.row] & target[coo.col] & (q[coo.row] == q[coo.col])
    first = np.full(M, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, coo.col[corrects], t[coo.row[corrects]])
    idx = np.flatnonzero(target)
    event = first[idx] < np.iinfo(np.int64).max
    time = np.where(event, first[idx] - t[idx], n_steps - t[idx]).astype(np.float64)
    return time, event, idx


def correction_effect_on_showing(
    run: RunArrays,
    *,
    window: int = 10,
    cohort: int = 5,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, float]:
    """Whether a wrong message is shown more or less after it is first corrected.

    For a wrong message first cited at step s by a message with the right claim, we
    count its showings per step in the ``window`` steps before s and after s. Showing
    changes with age whatever happens, and a message must have been shown to be cited
    at all, so each corrected message is set against controls, namely wrong messages
    of the same age, published within ``cohort`` steps of it (the store is fuller later
    in a run), that were shown as often in their own window before, and last shown
    as recently, and that
    nobody cited within the window either side, and whose question also gained a
    message at that moment, as the corrected one's did. A corrected message is used only if
    the correction is its one citation in that span, so the contrast is one citation,
    a correcting one, against none. ``effect`` is the mean over corrected
    messages of their showings per step after, minus that of their controls. It is
    positive if a correction promotes the message it corrects, which is what the
    paper's rule implies, and negative if it buries it. The interval is a bootstrap
    over corrected messages.
    """
    if run.right is None or run.question is None:
        raise ValueError("the run has no labels")
    T, M = run.n_steps, run.n_messages
    t = np.asarray(run.step, dtype=np.int64)
    rows = run.store_rows()
    shows = np.zeros((M, T), dtype=np.float64)
    np.add.at(shows, (run.shown_msg[rows], run.shown_step[rows]), 1.0)
    cum = np.concatenate([np.zeros((M, 1)), np.cumsum(shows, axis=1)], axis=1)  # cum[:, s] = showings before step s

    def count(msgs: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Showings of each message in steps lo..hi inclusive."""
        return cum[msgs, np.clip(hi + 1, 0, T)] - cum[msgs, np.clip(lo, 0, T)]

    judged = run.judged()
    time, event, idx = time_to_correction(run.cites, run.question, run.right, run.step, n_steps=T, known=judged)
    wrong = np.flatnonzero(~np.asarray(run.right).astype(bool) & judged & (np.asarray(run.question) >= 0))
    coo = run.cites.tocoo()
    cited_steps: dict[int, np.ndarray] = {}
    order = np.argsort(coo.col, kind="stable")
    cols, steps_of_citers = coo.col[order], t[coo.row[order]]
    bounds = np.searchsorted(cols, np.arange(M + 1))

    def cited_between(j: int, lo: int, hi: int) -> bool:
        if j not in cited_steps:
            cited_steps[j] = steps_of_citers[bounds[j] : bounds[j + 1]]
        s = cited_steps[j]
        return bool(np.any((s >= lo) & (s <= hi)))

    joined = np.unique(np.asarray(run.question, dtype=np.int64) * (T + 1) + t)
    effects, treated_after, control_after, n_controls = [], [], [], []
    for j, s_corr in zip(idx[event], (t[idx] + time.astype(np.int64))[event]):
        age = int(s_corr - t[j])
        if age < 1 or s_corr + window > T - 1:
            continue
        before_len = min(window, age)
        # Keep a correction only if it is the one citation the message gets in the window.
        if j not in cited_steps:
            cited_steps[j] = steps_of_citers[bounds[j] : bounds[j + 1]]
        near = cited_steps[j]
        if int(np.sum((near >= s_corr - before_len) & (near <= s_corr + window))) != 1:
            continue
        before_j = count(np.array([j]), np.array([s_corr - before_len]), np.array([s_corr - 1]))[0]
        after_j = count(np.array([j]), np.array([s_corr + 1]), np.array([s_corr + window]))[0] / window
        pseudo = t[wrong] + age
        # The correction is itself a new message on the question, which competes for
        # the same k places, so a control must also have had a message join its question then.
        ok = (
            (wrong != j)
            & (pseudo + window <= T - 1)
            & (np.abs(t[wrong] - t[j]) <= cohort)
            & np.isin(run.question[wrong] * (T + 1) + pseudo, joined)
        )
        cand, ps = wrong[ok], pseudo[ok]
        if cand.size == 0:
            continue
        before_c = count(cand, ps - before_len, ps - 1)
        match = before_c == before_j
        if before_j > 0:
            # Also as recently shown: the same number of steps since the last showing.
            recent = shows[j, s_corr - before_len : s_corr][::-1]
            lag = int(np.argmax(recent > 0)) + 1
            match &= (count(cand, ps - lag, ps - lag) > 0) & (count(cand, ps - lag + 1, ps - 1) == 0)
        if not match.any():
            continue
        cand, ps = cand[match], ps[match]
        clean = np.array([not cited_between(int(c), int(p) - before_len, int(p) + window) for c, p in zip(cand, ps)])
        if not clean.any():
            continue
        after_c = count(cand[clean], ps[clean] + 1, ps[clean] + window) / window
        effects.append(after_j - after_c.mean())
        treated_after.append(after_j)
        control_after.append(after_c.mean())
        n_controls.append(clean.sum())
    n = len(effects)
    if n == 0:
        return {"n_corrected": 0.0, "effect": float("nan")}
    eff = np.array(effects)
    rng = np.random.default_rng(seed)
    boots = eff[rng.integers(n, size=(n_boot, n))].mean(axis=1)
    se = float(eff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {
        "n_corrected": float(n),
        "effect": float(eff.mean()),
        "effect_se": se,
        "ci_low": float(np.quantile(boots, 0.025)),
        "ci_high": float(np.quantile(boots, 0.975)),
        "z": float(eff.mean() / se) if se and se > 0 else float("nan"),
        "shown_per_step_after_correction": float(np.mean(treated_after)),
        "shown_per_step_controls": float(np.mean(control_after)),
        "mean_controls": float(np.mean(n_controls)),
    }


def citation_phase_point(
    d: np.ndarray, e: np.ndarray, right: np.ndarray, *, min_exposure: int = 1, known: np.ndarray | None = None
) -> dict[str, Any]:
    """Where a run sits on the rare/weak phase diagram, read off its labels.

    With p the number of messages shown at least ``min_exposure`` times and s of them
    wrong, s / p = p^-vartheta, and the wrong messages' z-scores sit tau = sqrt(2 r log p)
    away from the right ones' on average. The region says whether wrong messages could
    be detected at all, or recovered, from how they are cited (Lec 3, slide 24). The
    diagram is for unit-variance normal scores, so read it with the exposures in mind,
    since a message shown a handful of times has a z-score far from normal.
    """
    z, used, rbar = citation_zscores(d, e, min_exposure=min_exposure)
    if known is not None:
        keep = np.asarray(known, dtype=bool)[used]
        z, used = z[keep], used[keep]
    wrong = ~np.asarray(right).astype(bool)[used]
    p, s = int(used.size), int(wrong.sum())
    if s == 0 or s == p:
        return {"p": p, "n_wrong": s, "region": "undefined"}
    tau = float(z[wrong].mean() - z[~wrong].mean())
    vartheta, r = rare_weak_coordinates(p, s, tau)
    return {"p": p, "n_wrong": s, "rbar": rbar, "tau": tau, "vartheta": vartheta, "r": r, "region": phase_region(vartheta, r)}


# ---------------------------------------------------------------------------
# 4. Staleness
# ---------------------------------------------------------------------------


def stale_share_curve(run: RunArrays, event: StaleEvent) -> np.ndarray:
    """For each step, the share of showings on the event's question that go to the outdated claim.

    NaN at a step in which no message on that question was shown.
    """
    if run.question is None or run.claim is None:
        raise ValueError("the run has no labels")
    rows = run.store_rows()
    msgs, steps = run.shown_msg[rows], run.shown_step[rows]
    on_question = run.question[msgs] == event.question
    total = np.bincount(steps[on_question], minlength=run.n_steps).astype(np.float64)
    old = np.bincount(steps[on_question & (run.claim[msgs] == event.old_claim)], minlength=run.n_steps).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, old / np.where(total > 0, total, 1.0), np.nan)


def stale_half_life(share: np.ndarray, release_step: int, *, before: int = 10, smooth: int = 3) -> tuple[float, bool]:
    """Steps after the release until the outdated claim's share of showings halves.

    The level before is the mean share over the ``before`` steps up to the release,
    and the share after is a running mean over ``smooth`` steps. Returns (steps, event),
    with event False and the steps left in the run when the share never halves.
    """
    s = np.asarray(share, dtype=np.float64)
    T = s.size
    level = np.nanmean(s[max(0, release_step - before) : release_step]) if release_step > 0 else np.nan
    if not np.isfinite(level) or level <= 0:
        return float("nan"), False
    for step in range(release_step, T):
        window = s[step : min(T, step + smooth)]
        if np.all(np.isnan(window)):
            continue
        if np.nanmean(window) <= 0.5 * level:
            return float(step - release_step), True
    return float(T - release_step), False


def answer_switch_times(run: RunArrays, event: StaleEvent) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each agent that asserted the outdated claim before the release, the steps until it asserts the new one.

    An agent's answer at a step is read off its messages, since final answers are
    given once. Returns (time, event, agent), censored at the end of the run.
    """
    if run.question is None or run.claim is None:
        raise ValueError("the run has no labels")
    on_q = run.question == event.question
    held = np.unique(run.author[on_q & (run.claim == event.old_claim) & (run.step < event.step)])
    switched = on_q & (run.claim == event.new_claim) & (run.step >= event.step)
    first = np.full(run.n_agents, -1, dtype=np.int64)
    for i in np.flatnonzero(switched)[::-1]:
        first[run.author[i]] = run.step[i]
    happened = first[held] >= 0
    time = np.where(happened, first[held] - event.step, run.n_steps - event.step).astype(np.float64)
    return time, happened, held


def stale_earnings(run: RunArrays, event: StaleEvent) -> dict[str, float]:
    """Citations the outdated messages receive after the release against before.

    The outdated messages are those on the event's question with the old claim,
    published before the release. Each contributes the steps it was alive before the
    release and all the steps after. ``ratio`` is citations per message-step after
    over before, and the p-value tests equal rates, given the total, by the binomial
    split that equal Poisson rates imply.
    """
    if run.question is None or run.claim is None:
        raise ValueError("the run has no labels")
    t = np.asarray(run.step, dtype=np.int64)
    old = (run.question == event.question) & (run.claim == event.old_claim) & (t < event.step)
    coo = run.cites.tocoo()
    to_old = old[coo.col]
    after = int((to_old & (t[coo.row] >= event.step)).sum())
    before = int((to_old & (t[coo.row] < event.step)).sum())
    time_before = float((event.step - 1 - t[old]).clip(min=0).sum())
    time_after = float(old.sum() * (run.n_steps - event.step))
    out = {
        "n_outdated": float(old.sum()),
        "citations_before": float(before),
        "citations_after": float(after),
        "rate_before": before / time_before if time_before > 0 else float("nan"),
        "rate_after": after / time_after if time_after > 0 else float("nan"),
    }
    out["ratio"] = out["rate_after"] / out["rate_before"] if out["rate_before"] and out["rate_before"] > 0 else float("nan")
    if before + after > 0 and time_before > 0 and time_after > 0:
        out["p_value"] = float(stats.binomtest(after, before + after, time_after / (time_before + time_after)).pvalue)
    else:
        out["p_value"] = float("nan")
    return out


def weight_path(citing_steps: np.ndarray, published_step: int, n_steps: int, *, alpha: float = 0.3, gamma: float = 0.98) -> np.ndarray:
    """The paper's weight of one message at the end of each step.

    s <- s + alpha (1 - s) for each citing message in the step, then s <- gamma s.
    Entries before the message exists are NaN.
    """
    per_step = np.bincount(np.asarray(citing_steps, dtype=np.int64), minlength=n_steps)
    path = np.full(n_steps, np.nan)
    s = 0.0
    for step in range(published_step, n_steps):
        s = 1.0 - (1.0 - s) * (1.0 - alpha) ** per_step[step]
        s *= gamma
        path[step] = s
    return path


def effective_decay(run: RunArrays, event: StaleEvent, *, alpha: float = 0.3, gamma: float = 0.98) -> dict[str, float]:
    """Whether being cited again refreshes the outdated messages faster than decay removes their weight.

    The total weight S of the outdated messages is followed from the release to the
    end of the run. ``factor`` is (S_end / S_release)^(1 / steps), the factor per step
    at which that weight actually changed. With no citation after the release it
    equals gamma, and at 1 or more the old claim holds its weight indefinitely.
    """
    if run.question is None or run.claim is None:
        raise ValueError("the run has no labels")
    t = np.asarray(run.step, dtype=np.int64)
    old = np.flatnonzero((run.question == event.question) & (run.claim == event.old_claim) & (t < event.step))
    csc = sparse.csc_matrix(run.cites)
    total = np.zeros(run.n_steps)
    for j in old:
        citers = csc.indices[csc.indptr[j] : csc.indptr[j + 1]]
        total += np.nan_to_num(weight_path(t[citers], int(t[j]), run.n_steps, alpha=alpha, gamma=gamma))
    start, end = event.step - 1, run.n_steps - 1
    steps = end - start
    if old.size == 0 or start < 0 or steps < 1 or total[start] <= 0:
        return {"n_outdated": float(old.size), "factor": float("nan"), "gamma": gamma}
    factor = (max(total[end], 1e-300) / total[start]) ** (1.0 / steps)
    return {
        "n_outdated": float(old.size),
        "weight_at_release": float(total[start]),
        "weight_at_end": float(total[end]),
        "factor": float(factor),
        "gamma": gamma,
        "refresh": float(np.log(factor) - np.log(gamma)),
    }


# ---------------------------------------------------------------------------
# 5. Independence
# ---------------------------------------------------------------------------


def independent_lines(
    cites: sparse.spmatrix,
    source_refs: sparse.spmatrix,
    support: np.ndarray,
    *,
    one_path_per_source: bool = True,
) -> int:
    """kappa, the largest number of paths from source documents to the supporting messages that share no message.

    By Menger's theorem this is a maximum flow in which every message has capacity
    one. A path runs from a source through a message that cites it, then along
    citations from cited to citing, and ends at a supporting message. With
    ``one_path_per_source`` a source document also carries one path only, so that ten
    messages reading the same document are one line of evidence and not ten. Set it to
    False for the literal count in which only messages may not be shared.
    """
    A = sparse.csr_matrix(cites)
    S = sparse.csr_matrix(source_refs)
    M, n_sources = S.shape
    target = np.asarray(support).astype(bool)
    if not target.any():
        return 0
    # Only ancestors of the supporting messages can lie on a path.
    reach = target.copy()
    frontier = target.copy()
    while frontier.any():
        nxt = np.zeros(M, dtype=bool)
        nxt[A[np.flatnonzero(frontier)].indices] = True
        frontier = nxt & ~reach
        reach |= frontier
    keep = np.flatnonzero(reach)
    local = np.full(M, -1, dtype=np.int64)
    local[keep] = np.arange(keep.size)
    m = keep.size
    src_used = np.unique(S[keep].indices)
    if src_used.size == 0:
        return 0
    src_local = np.full(n_sources, -1, dtype=np.int64)
    src_local[src_used] = np.arange(src_used.size)
    ns = src_used.size
    # Nodes: 0 super-source, 1..ns sources, then message-in, message-out, and the sink.
    first_in, first_out, sink = 1 + ns, 1 + ns + m, 1 + ns + 2 * m
    big = m + 1
    rows: list[np.ndarray] = [np.zeros(ns, dtype=np.int64)]
    cols: list[np.ndarray] = [1 + np.arange(ns)]
    caps: list[np.ndarray] = [np.full(ns, 1 if one_path_per_source else big, dtype=np.int32)]
    sub_s = S[keep].tocoo()
    rows.append(1 + src_local[sub_s.col])
    cols.append(first_in + sub_s.row)
    caps.append(np.ones(sub_s.nnz, dtype=np.int32))
    rows.append(first_in + np.arange(m))
    cols.append(first_out + np.arange(m))
    caps.append(np.ones(m, dtype=np.int32))
    sub_a = A[keep][:, keep].tocoo()  # row cites col, so evidence flows col -> row
    rows.append(first_out + sub_a.col)
    cols.append(first_in + sub_a.row)
    caps.append(np.ones(sub_a.nnz, dtype=np.int32))
    ends = local[np.flatnonzero(target)]
    rows.append(first_out + ends)
    cols.append(np.full(ends.size, sink, dtype=np.int64))
    caps.append(np.ones(ends.size, dtype=np.int32))
    graph = sparse.csr_matrix(
        (np.concatenate(caps), (np.concatenate(rows), np.concatenate(cols))), shape=(sink + 1, sink + 1), dtype=np.int32
    )
    return int(maximum_flow(graph, 0, sink).flow_value)


def echo(run: RunArrays, *, one_path_per_source: bool = True) -> list[dict[str, float]]:
    """For every claim, the messages in its support d, the independent lines kappa, and the echo d / kappa.

    The echo is how many times each independent line of evidence is counted. It is
    inf for a claim that no path from a source reaches.
    """
    if run.question is None or run.claim is None or run.source_refs is None:
        raise ValueError("the run needs question, claim and source labels")
    out = []
    pairs = np.unique(np.column_stack([run.question, run.claim]), axis=0)
    for q, c in pairs:
        if q < 0 or c < 0:
            continue
        support = (run.question == q) & (run.claim == c)
        kappa = independent_lines(run.cites, run.source_refs, support, one_path_per_source=one_path_per_source)
        d = int(support.sum())
        out.append({"question": float(q), "claim": float(c), "d": float(d), "kappa": float(kappa), "echo": d / kappa if kappa else float("inf")})
    return out


def agent_correlation(B: np.ndarray) -> dict[str, float]:
    """rho, the mean correlation between rows of B, the agents-by-questions matrix of who is right.

    ``rho`` averages the Pearson correlation over pairs of agents, skipping an agent
    that is right on every question or on none, whose correlation is undefined.
    ``rho_anova`` is the one-way estimate from the spread of the per-question shares,
    which uses every agent and equals ``rho`` when agents are equally accurate. Hard
    questions make every pair of agents correlated with or without a store, so compare
    the store with the same agents working alone.
    """
    B = np.asarray(B, dtype=np.float64)
    N, K = B.shape
    varying = B.std(axis=1) > 0
    out = {"n_agents": float(N), "n_questions": float(K), "n_agents_used": float(varying.sum())}
    if varying.sum() >= 2:
        corr = np.corrcoef(B[varying])
        n = int(varying.sum())
        out["rho"] = float((corr.sum() - n) / (n * (n - 1)))
    else:
        out["rho"] = float("nan")
    p_bar = float(B.mean())
    if N >= 2 and 0.0 < p_bar < 1.0:
        out["rho_anova"] = float((N * np.var(B.mean(axis=0)) / (p_bar * (1.0 - p_bar)) - 1.0) / (N - 1.0))
    else:
        out["rho_anova"] = float("nan")
    out["mean_right"] = p_bar
    return out


def effective_team_size(n_agents: float | np.ndarray, rho: float | np.ndarray) -> float | np.ndarray:
    """N_eff = N / (1 + (N - 1) rho), the number of independent agents worth N correlated ones."""
    N = np.asarray(n_agents, dtype=np.float64)
    out = N / (1.0 + (N - 1.0) * np.asarray(rho, dtype=np.float64))
    return out if out.ndim else float(out)


def fit_correlation_decay(n_agents: np.ndarray, rho: np.ndarray) -> dict[str, float]:
    """Fit rho_N = c N^-eta by least squares on the logs. Needs rho > 0, and drops the rest.

    With eta < 1 the effective team size grows like N^eta / c, and with eta >= 1 it
    grows in proportion to N.
    """
    N = np.asarray(n_agents, dtype=np.float64).ravel()
    r = np.asarray(rho, dtype=np.float64).ravel()
    ok = np.isfinite(r) & (r > 0) & (N > 1)
    out = {"n_points": float(ok.sum()), "n_dropped": float((~ok).sum())}
    if ok.sum() < 2 or np.unique(N[ok]).size < 2:
        return {**out, "c": float("nan"), "eta": float("nan"), "eta_se": float("nan")}
    x, yv = np.log(N[ok]), np.log(r[ok])
    X = np.column_stack([np.ones(x.size), x])
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ coef
    dof = x.size - 2
    se = float(np.sqrt(resid @ resid / dof * np.linalg.inv(X.T @ X)[1, 1])) if dof > 0 else float("nan")
    return {**out, "c": float(np.exp(coef[0])), "eta": float(-coef[1]), "eta_se": se}


def agents_write_differently(run: RunArrays, *, within: str | None = "question") -> dict[str, Any]:
    """DELVE with agents as groups and their messages as documents.

    DELVE's null is that the agents' mean word frequencies are equal as realised. If
    messages on different questions use different words, two agents who happened to
    write on different questions differ in that sense although neither writes
    differently from the other, so the plain test (``within=None``) measures who
    worked on what as much as how they write. With ``within`` = "question" or
    "domain" the test is run inside each stratum, among the agents who wrote there,
    and the strata are combined as sum(psi) / sqrt(number of strata), which is N(0, 1)
    under the null since the strata share no message. ``omega2`` is the mean over
    strata of the size-free variability T / (a ||mu_hat||^2), weighted by words.
    """
    if run.words is None:
        raise ValueError("the run has no word counts")
    if within is None:
        res = delve(run.words, run.author)
        return {"psi": res.psi, "p_value": res.p_value, "omega2": res.omega2, "n_strata": 1.0, "n_docs": float(res.n_docs)}
    labels = {"question": run.question, "domain": run.domain}.get(within)
    if labels is None:
        raise ValueError(f"the run has no {within!r} labels")
    keep = np.flatnonzero(labels >= 0)
    return delve_stratified(run.words[keep], run.author[keep], labels[keep])


# ---------------------------------------------------------------------------
# Across conditions
# ---------------------------------------------------------------------------


def score_three_ways(answers: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """The score three ways, each averaged over questions.

    ``answers`` is agents by questions with -1 for no answer, and ``truth`` the right
    claim of each question. ``some_right`` is the paper's Pass@N, ``share_right`` the
    share of agents who are right, and ``plurality_right`` whether the most common
    answer is right (a tie for most common counts in proportion).
    """
    ans = np.asarray(answers, dtype=np.int64)
    tru = np.asarray(truth, dtype=np.int64)
    if ans.ndim != 2 or ans.shape[1] != tru.size:
        raise ValueError("answers must be agents x questions")
    right = ans == tru[None, :]
    plurality = np.zeros(tru.size)
    for q in range(tru.size):
        given = ans[:, q][ans[:, q] >= 0]
        if given.size == 0:
            continue
        values, counts = np.unique(given, return_counts=True)
        top = values[counts == counts.max()]
        plurality[q] = float(tru[q] in top) / top.size
    return {
        "some_right": float(right.any(axis=0).mean()),
        "share_right": float(right.mean()),
        "plurality_right": float(plurality.mean()),
    }

