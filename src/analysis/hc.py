"""Higher Criticism and the rare/weak phase diagram, as in Lectures 2 to 5.

The statistic (Lec 2, slide 20). With sorted p-values pi_(1) <= ... <= pi_(p),

    HC_{p,k} = sqrt(p) (k/p - pi_(k)) / sqrt(pi_(k) (1 - pi_(k))),
    HC*  = max over 1 <= k <= alpha0 p,
    HC+  = max over {1 <= k <= alpha0 p, pi_(k) > 1/p},

with alpha0 = 1/2. Critical values come from simulating the null, or from the Gumbel
approximation of slides 25 and 26.

The use in this project.
Message j was shown e_j times and cited d_j times, and with r_bar the pooled rate,

    z_j = (d_j - e_j r_bar) / sqrt(e_j r_bar (1 - r_bar)).

Exposures are small integers, so z_j is far from normal and its normal p-value is
far from uniform. ``citation_hc_test`` therefore offers the exact binomial tail of
the same count, randomised to be uniform, and in either case calibrates HC by
simulating d_j ~ Binomial(e_j, r_bar) with the observed exposures, which is the
slides' "simulate the null" with the right null. Donoho and Kipnis (2022) use the
same exact binomial p-values for two tables of counts, and prefer them not randomised
(their section 4.2), which ``randomize=False`` gives.

Three things the one common rate leaves out, and what handles each:

1. The rate differs by question or by place in the list for reasons that are not
   the message's own. ``strata`` fits a rate per stratum and ``scale`` a known
   multiplier per message.
2. Messages shown together compete for the same citations, so their counts are
   dependent. ``choice_hc_test`` conditions on how many of the messages in front of
   an agent it cited and asks only which ones, which also removes any difference
   between agents, questions and steps in how much is cited.
3. Normal z-scores with a known covariance. ``innovated_pvalues`` and
   ``pc_adjusted_pvalues`` are the two transforms of Lecture 4 (slides 9, 13 and 20).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = [
    "ChoiceHC",
    "CitationHC",
    "HCResult",
    "binomial_pvalues",
    "choice_hc_test",
    "citation_hc_test",
    "citation_zscores",
    "empirical_null",
    "innovated_pvalues",
    "pc_adjusted_pvalues",
    "hc_gumbel_critical",
    "hc_null_sample",
    "hc_objective",
    "hc_threshold_selection",
    "higher_criticism",
    "phase_region",
    "pvalues_from_z",
    "rare_weak_coordinates",
    "rho_detect",
    "rho_exact",
    "rho_recover",
]

_TINY = 1e-300


# ---------------------------------------------------------------------------
# The statistic
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HCResult:
    hc: float
    k: int  # the maximising index, 1-based, or 0 if the range is empty
    threshold: float  # pi_(k) at the maximiser
    variant: str
    alpha0: float
    p: int


def hc_objective(pvals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted p-values and the scores HC_{p,k}, k = 1..p. Works along the last axis."""
    pv = np.sort(np.clip(np.asarray(pvals, dtype=np.float64), _TINY, 1.0), axis=-1)
    p = pv.shape[-1]
    k = np.arange(1, p + 1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = np.sqrt(p) * (k / p - pv) / np.sqrt(pv * (1.0 - pv))
    # pi_(k) = 1 gives 0/0 or -x/0. Such a k never carries evidence against the null.
    scores = np.where(pv >= 1.0, -np.inf, scores)
    return pv, scores


def _hc_max(pvals: np.ndarray, alpha0: float, variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pv, scores = hc_objective(pvals)
    p = pv.shape[-1]
    k_max = max(1, int(np.floor(alpha0 * p)))
    scores = scores[..., :k_max]
    if variant == "plus":
        scores = np.where(pv[..., :k_max] > 1.0 / p, scores, -np.inf)
    elif variant != "star":
        raise ValueError(f"variant must be 'star' or 'plus', got {variant!r}")
    arg = np.argmax(scores, axis=-1)
    best = np.take_along_axis(scores, arg[..., None], axis=-1)[..., 0]
    return best, arg, pv


def higher_criticism(pvals: np.ndarray, *, alpha0: float = 0.5, variant: str = "plus") -> HCResult:
    """HC* or HC+ of a vector of p-values (Lec 2, slide 20).

    HC+ is undefined when every one of the alpha0 p smallest p-values is at most 1/p,
    in which case the signal is overwhelming and we return +inf.
    """
    pv_in = np.asarray(pvals, dtype=np.float64).ravel()
    if pv_in.size == 0:
        raise ValueError("no p-values")
    if np.any(~np.isfinite(pv_in)) or np.any(pv_in < 0) or np.any(pv_in > 1):
        raise ValueError("p-values must lie in [0, 1]")
    best, arg, pv = _hc_max(pv_in, alpha0, variant)
    if not np.isfinite(best):
        if variant == "plus" and pv[max(1, int(np.floor(alpha0 * pv.size))) - 1] <= 1.0 / pv.size:
            return HCResult(float("inf"), 0, float("nan"), variant, alpha0, pv.size)
        return HCResult(float("-inf"), 0, float("nan"), variant, alpha0, pv.size)
    k = int(arg) + 1
    return HCResult(float(best), k, float(pv[k - 1]), variant, alpha0, pv.size)


def hc_null_sample(
    p: int,
    n_sims: int = 2000,
    *,
    alpha0: float = 0.5,
    variant: str = "plus",
    seed: int = 0,
) -> np.ndarray:
    """HC under the global null, from ``n_sims`` draws of p independent Uniform(0, 1)."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_sims)
    chunk = max(1, min(n_sims, int(4e6 // max(p, 1))))
    for start in range(0, n_sims, chunk):
        stop = min(n_sims, start + chunk)
        best, _, _ = _hc_max(rng.random((stop - start, p)), alpha0, variant)
        out[start:stop] = best
    return out


def hc_gumbel_critical(p: int, alpha: float) -> float:
    """The Gumbel approximation h_Gum(p, alpha) to the critical value of HC+ (Lec 2, slide 26)."""
    if p < 16:
        raise ValueError("log log log p needs p >= 16")
    ll = np.log(np.log(p))
    b = np.sqrt(2.0 * ll)
    c = 2.0 * ll + 0.5 * (np.log(ll) - np.log(4.0 * np.pi))
    return float((c - np.log(np.log(1.0 / (1.0 - alpha)))) / b)


def hc_threshold_selection(pvals: np.ndarray, *, alpha0: float = 0.5) -> np.ndarray:
    """Higher Criticism thresholding (Lec 5, slide 12). Returns a boolean mask.

    m* maximises sqrt(p) (m/p - pi_(m)) / sqrt((m/p)(1 - m/p)) and the selected set is
    {j : pi_j <= pi_(m*)}. The slide maximises over all m. We stop at alpha0 p as HC
    does, since the last term vanishes at m = p.
    """
    pv = np.clip(np.asarray(pvals, dtype=np.float64).ravel(), _TINY, 1.0)
    p = pv.size
    order = np.sort(pv)
    m = np.arange(1, p + 1, dtype=np.float64)
    k_max = max(1, int(np.floor(alpha0 * p)))
    with np.errstate(divide="ignore", invalid="ignore"):
        obj = np.sqrt(p) * (m / p - order) / np.sqrt((m / p) * (1.0 - m / p))
    obj = obj[:k_max]
    if not np.any(np.isfinite(obj)):
        return np.zeros(p, dtype=bool)
    m_star = int(np.nanargmax(obj))
    if obj[m_star] <= 0:
        return np.zeros(p, dtype=bool)
    return pv <= order[m_star]


def pvalues_from_z(z: np.ndarray, alternative: str = "two-sided") -> np.ndarray:
    """Normal p-values. "greater" is the slides' pi = 1 - Phi(z), "two-sided" is 2 [1 - Phi(|z|)]."""
    z = np.asarray(z, dtype=np.float64)
    if alternative == "greater":
        return stats.norm.sf(z)
    if alternative == "less":
        return stats.norm.cdf(z)
    if alternative == "two-sided":
        return 2.0 * stats.norm.sf(np.abs(z))
    raise ValueError(f"unknown alternative {alternative!r}")


def empirical_null(z: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Efron's empirical null (Lec 2, slide 8): (z - delta0) / sigma0 with both read off the bulk.

    The slides leave the estimator open. We take the median and 1.4826 times the
    median absolute deviation, which a sparse set of signals barely moves.
    """
    z = np.asarray(z, dtype=np.float64)
    delta = float(np.median(z))
    sigma = float(1.4826 * np.median(np.abs(z - delta)))
    if sigma <= 0:
        raise ValueError("the z-scores have zero spread around their median")
    return (z - delta) / sigma, delta, sigma


# ---------------------------------------------------------------------------
# The phase diagram (Lec 3, slide 24)
# ---------------------------------------------------------------------------


def rho_detect(vartheta: np.ndarray | float) -> np.ndarray | float:
    """Detection boundary: vartheta - 1/2 below 3/4, (1 - sqrt(1 - vartheta))^2 above, zero below 1/2."""
    v = np.asarray(vartheta, dtype=np.float64)
    out = np.where(v <= 0.5, 0.0, np.where(v <= 0.75, v - 0.5, (1.0 - np.sqrt(np.clip(1.0 - v, 0.0, None))) ** 2))
    return out if out.ndim else float(out)


def rho_recover(vartheta: np.ndarray | float) -> np.ndarray | float:
    """Almost full recovery needs r > vartheta."""
    v = np.asarray(vartheta, dtype=np.float64)
    return v if v.ndim else float(v)


def rho_exact(vartheta: np.ndarray | float) -> np.ndarray | float:
    """Exact recovery needs r > (1 + sqrt(1 - vartheta))^2."""
    v = np.asarray(vartheta, dtype=np.float64)
    out = (1.0 + np.sqrt(np.clip(1.0 - v, 0.0, None))) ** 2
    return out if out.ndim else float(out)


def phase_region(vartheta: float, r: float) -> str:
    """Which of the four regions of the phase diagram (vartheta, r) falls in."""
    if r > rho_exact(vartheta):
        return "exactly recoverable"
    if r > rho_recover(vartheta):
        return "almost fully recoverable"
    if r > rho_detect(vartheta):
        return "detectable, not recoverable"
    return "undetectable"


def rare_weak_coordinates(p: int, n_signals: int, tau: float) -> tuple[float, float]:
    """(vartheta, r) with n_signals / p = p^-vartheta and tau = sqrt(2 r log p) (Lec 3, slide 3)."""
    if p < 2 or n_signals < 1 or n_signals > p:
        raise ValueError("need p >= 2 and 1 <= n_signals <= p")
    vartheta = float(np.log(p / n_signals) / np.log(p))
    r = float(tau * tau / (2.0 * np.log(p)))
    return vartheta, r


# ---------------------------------------------------------------------------
# Citations given exposure
# ---------------------------------------------------------------------------


def citation_zscores(d: np.ndarray, e: np.ndarray, *, min_exposure: int = 1) -> tuple[np.ndarray, np.ndarray, float]:
    """z_j = (d_j - e_j r_bar) / sqrt(e_j r_bar (1 - r_bar)) over messages with e_j >= min_exposure.

    Returns (z, the indices used, r_bar). r_bar is the pooled rate sum d / sum e over
    the messages used.
    """
    d = np.asarray(d, dtype=np.float64).ravel()
    e = np.asarray(e, dtype=np.float64).ravel()
    if d.shape != e.shape:
        raise ValueError("d and e must have the same length")
    if np.any(d > e):
        raise ValueError("a message is cited more often than it was shown")
    used = np.flatnonzero(e >= max(1, min_exposure))
    if used.size == 0:
        raise ValueError("no message has been shown")
    rbar = float(d[used].sum() / e[used].sum())
    if not 0.0 < rbar < 1.0:
        raise ValueError(f"pooled citation rate is {rbar}, so the z-scores are undefined")
    z = (d[used] - e[used] * rbar) / np.sqrt(e[used] * rbar * (1.0 - rbar))
    return z, used, rbar


def _tail_pvalues(upper_strict: np.ndarray, at: np.ndarray, u: np.ndarray | float | None, alternative: str) -> np.ndarray:
    """P-values from P(D > d) and P(D = d). ``u`` uniform randomises, 0.5 is mid-p, None is the exact test."""
    if u is None:
        upper = upper_strict + at  # P(D >= d)
        lower = 1.0 - upper_strict  # P(D <= d)
    else:
        upper = upper_strict + u * at
        lower = 1.0 - upper
    upper, lower = np.clip(upper, 0.0, 1.0), np.clip(lower, 0.0, 1.0)
    if alternative == "greater":
        return upper
    if alternative == "less":
        return lower
    if alternative == "two-sided":
        return np.clip(2.0 * np.minimum(upper, lower), 0.0, 1.0)
    raise ValueError(f"unknown alternative {alternative!r}")


def binomial_pvalues(
    d: np.ndarray,
    e: np.ndarray,
    rate: float | np.ndarray,
    *,
    alternative: str = "two-sided",
    rng: np.random.Generator | None = None,
    conservative: bool = False,
) -> np.ndarray:
    """Exact p-values for d_j ~ Binomial(e_j, rate).

    With ``rng`` they are randomised so as to be uniform under the null: with u_j
    uniform, the upper p-value is P(D > d_j) + u_j P(D = d_j), the lower one is its
    complement, and the two-sided one is twice the smaller. Without ``rng`` the mid-p
    value u_j = 1/2 is used, which is deterministic and nearly uniform. With
    ``conservative`` they are the usual exact ones, P(D >= d_j) and P(D <= d_j), which
    are larger than uniform under the null.
    """
    d = np.asarray(d, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    u = None if conservative else (0.5 if rng is None else rng.random(d.shape))
    return _tail_pvalues(stats.binom.sf(d, e, rate), stats.binom.pmf(d, e, rate), u, alternative)


@dataclass(frozen=True)
class CitationHC:
    hc: float
    p_value: float  # share of simulated null statistics at least as large
    critical_95: float
    rbar: float
    z: np.ndarray
    pvalues: np.ndarray
    used: np.ndarray  # indices of the messages that entered
    flagged: np.ndarray  # indices selected by HC thresholding
    variant: str
    alternative: str
    method: str
    rates: np.ndarray | None = None  # the null rate of each message used


def citation_hc_test(
    d: np.ndarray,
    e: np.ndarray,
    *,
    alternative: str = "two-sided",
    method: str = "binomial",
    variant: str = "plus",
    alpha0: float = 0.5,
    min_exposure: int = 1,
    n_null: int = 1000,
    seed: int = 0,
    strata: np.ndarray | None = None,
    scale: np.ndarray | None = None,
    randomize: bool = True,
) -> CitationHC:
    """Test that every message is cited at one common rate when shown.

    ``method="normal"`` turns the z-scores of section 2 into normal p-values, and
    ``method="binomial"`` uses the exact binomial tail of the same counts, randomised
    unless ``randomize=False``. Either way the null distribution of HC is simulated
    with the observed exposures, re-estimating the rate in each draw, so neither the
    discreteness of the counts nor the estimated rate is ignored.

    With ``strata`` (a label per message, such as its question) the null is one rate
    per stratum, and with ``scale`` (a positive number per message, such as the mean
    propensity of the places it was shown at) the rate of message j is the common
    rate times ``scale[j]``. A stratum with no citation, or in which every showing
    was cited, says nothing and is left out.
    """
    if method not in ("normal", "binomial"):
        raise ValueError(f"method must be 'normal' or 'binomial', got {method!r}")
    d_all = np.asarray(d, dtype=np.float64).ravel()
    e_all = np.asarray(e, dtype=np.float64).ravel()
    if d_all.shape != e_all.shape:
        raise ValueError("d and e must have the same length")
    if np.any(d_all > e_all):
        raise ValueError("a message is cited more often than it was shown")
    s_all = np.ones_like(e_all) if scale is None else np.asarray(scale, dtype=np.float64).ravel()
    g_all = np.zeros(len(e_all), dtype=np.int64) if strata is None else np.unique(np.asarray(strata).ravel(), return_inverse=True)[1]
    if s_all.shape != e_all.shape or g_all.shape != e_all.shape:
        raise ValueError("strata and scale need one entry per message")
    if np.any(s_all[e_all > 0] <= 0):
        raise ValueError("scale must be positive")

    eligible = e_all >= max(1, min_exposure)
    n_strata = int(g_all.max()) + 1 if len(g_all) else 0
    cited_in = np.bincount(g_all[eligible], weights=d_all[eligible], minlength=n_strata)
    shown_in = np.bincount(g_all[eligible], weights=e_all[eligible], minlength=n_strata)
    informative = (cited_in > 0) & (cited_in < shown_in)
    used = np.flatnonzero(eligible & informative[g_all])
    if used.size == 0:
        raise ValueError("no message can be tested: nothing was shown, or no stratum has both cited and uncited showings")
    d_used, e_used, s_used = d_all[used], e_all[used], s_all[used]
    g_used = np.unique(g_all[used], return_inverse=True)[1]
    G = int(g_used.max()) + 1
    weight_in = np.bincount(g_used, weights=e_used * s_used, minlength=G)
    member = np.zeros((used.size, G))
    member[np.arange(used.size), g_used] = 1.0
    rng = np.random.default_rng(seed)

    def rates_of(dd: np.ndarray) -> np.ndarray:
        per_stratum = (dd @ member) / weight_in
        return np.clip(per_stratum[..., g_used] * s_used, 1e-12, 1.0 - 1e-12)

    def pvalues(dd: np.ndarray, rate: np.ndarray) -> np.ndarray:
        if method == "binomial":
            return binomial_pvalues(dd, e_used, rate, alternative=alternative, rng=rng if randomize else None, conservative=not randomize)
        return pvalues_from_z((dd - e_used * rate) / np.sqrt(e_used * rate * (1.0 - rate)), alternative)

    rate = rates_of(d_used)
    rbar = float(d_used.sum() / e_used.sum())
    if not 0.0 < rbar < 1.0:
        raise ValueError(f"pooled citation rate is {rbar}, so the test is undefined")
    z = (d_used - e_used * rate) / np.sqrt(e_used * rate * (1.0 - rate))
    pv = pvalues(d_used, rate)
    observed = higher_criticism(pv, alpha0=alpha0, variant=variant).hc

    null = np.empty(n_null)
    chunk = max(1, min(n_null, int(2e6 // max(used.size, 1))))
    for start_at in range(0, n_null, chunk):
        stop = min(n_null, start_at + chunk)
        d_sim = rng.binomial(e_used.astype(np.int64), rate, size=(stop - start_at, used.size)).astype(np.float64)
        best, _, _ = _hc_max(pvalues(d_sim, rates_of(d_sim)), alpha0, variant)
        null[start_at:stop] = best
    p_value = float((1 + np.sum(null >= observed)) / (n_null + 1))
    flagged = used[hc_threshold_selection(pv, alpha0=alpha0)]
    return CitationHC(
        hc=float(observed),
        p_value=p_value,
        critical_95=float(np.quantile(null, 0.95)),
        rbar=rbar,
        z=z,
        pvalues=pv,
        used=used,
        flagged=flagged,
        variant=variant,
        alternative=alternative,
        method=method,
        rates=rate,
    )


# ---------------------------------------------------------------------------
# Which of the messages in front of it an agent cites
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChoiceHC:
    hc: float
    p_value: float
    critical_95: float
    pvalues: np.ndarray
    used: np.ndarray  # the messages that entered
    flagged: np.ndarray
    cited: np.ndarray  # d_j over the choice sets that entered
    expected: np.ndarray  # its mean under the null
    n_sets: int
    n_rows: int
    alternative: str


def _poisson_binomial_tables(q: np.ndarray, owner: np.ndarray, n_owners: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each owner, the distribution of a sum of independent Bernoulli(q) over its rows.

    Returns flat arrays ``pmf`` and ``sf`` (P(D > d)) and ``offset``, with the values
    for owner j and count d at ``offset[j] + d``.
    """
    count = np.bincount(owner, minlength=n_owners)
    offset = np.concatenate([[0], np.cumsum(count + 1)])
    pmf = np.zeros(offset[-1])
    order = np.argsort(owner, kind="stable")
    q_sorted = q[order]
    row_start = np.concatenate([[0], np.cumsum(count)])
    by_size = np.argsort(count, kind="stable")
    for lo in range(0, n_owners, 256):
        batch = by_size[lo : lo + 256]
        width = int(count[batch].max())
        Q = np.zeros((len(batch), width))
        for r, j in enumerate(batch):
            Q[r, : count[j]] = q_sorted[row_start[j] : row_start[j] + count[j]]
        table = np.zeros((len(batch), width + 1))
        table[:, 0] = 1.0
        for t in range(width):
            qt = Q[:, t][:, None]
            shifted = np.zeros_like(table)
            shifted[:, 1:] = table[:, :-1]
            table = table * (1.0 - qt) + shifted * qt
        for r, j in enumerate(batch):
            pmf[offset[j] : offset[j] + count[j] + 1] = table[r, : count[j] + 1]
    sf = np.zeros_like(pmf)
    for j in range(n_owners):
        seg = pmf[offset[j] : offset[j + 1]]
        sf[offset[j] : offset[j + 1]] = np.clip(seg[::-1].cumsum()[::-1] - seg, 0.0, 1.0)
    return pmf, sf, offset[:-1]


def choice_hc_test(
    set_id: np.ndarray,
    msg: np.ndarray,
    cited: np.ndarray,
    *,
    weight: np.ndarray | None = None,
    alternative: str = "two-sided",
    variant: str = "plus",
    alpha0: float = 0.5,
    min_sets: int = 1,
    n_null: int = 1000,
    seed: int = 0,
    randomize: bool = True,
) -> ChoiceHC:
    """Test that, of the messages in front of it, an agent cites none in preference to another.

    One row per (choice set, candidate message): ``set_id`` names the occasion, ``msg``
    the candidate and ``cited`` whether it was cited. The number cited in each set is
    held fixed, and under the null which ones are cited is a draw without replacement
    with chances proportional to ``weight`` (equal if None; pass the propensity of the
    candidate's place in the list to allow for position). So nothing is assumed about
    how much an agent, a question or a step cites, and candidates shown together are
    dependent in the null as they are in the data.

    The p-value of message j is the tail of its count d_j among sums of independent
    Bernoulli(c w / sum w) over its sets, and HC of those is compared with its values
    on draws from the null. A set in which nothing or everything was cited is left out.
    """
    set_id = np.asarray(set_id).ravel()
    msg = np.asarray(msg).ravel()
    y = np.asarray(cited).ravel().astype(bool)
    w = np.ones(len(msg)) if weight is None else np.asarray(weight, dtype=np.float64).ravel()
    if not (len(set_id) == len(msg) == len(y) == len(w)):
        raise ValueError("set_id, msg, cited and weight need one entry per row")
    if np.any(w < 0):
        raise ValueError("weights must be nonnegative")

    sets = np.unique(set_id, return_inverse=True)[1]
    n_sets_all = int(sets.max()) + 1 if len(sets) else 0
    positive = w > 0
    chosen = np.bincount(sets, weights=(y & positive).astype(np.float64), minlength=n_sets_all)
    size = np.bincount(sets, weights=positive.astype(np.float64), minlength=n_sets_all)
    keep = positive & ((chosen > 0) & (chosen < size))[sets]
    if not np.any(keep):
        raise ValueError("no choice set has both a cited and an uncited candidate")
    sets, msg_kept, y, w = sets[keep], msg[keep], y[keep], w[keep]
    order = np.argsort(sets, kind="stable")
    sets, msg_kept, y, w = sets[order], msg_kept[order], y[order], w[order]
    sets = np.unique(sets, return_inverse=True)[1]
    S = int(sets.max()) + 1
    c = np.bincount(sets, weights=y.astype(np.float64), minlength=S)
    total_w = np.bincount(sets, weights=w, minlength=S)
    q = np.clip(c[sets] * w / total_w[sets], 0.0, 1.0)

    ids, owner = np.unique(msg_kept, return_inverse=True)
    appearances = np.bincount(owner, minlength=len(ids))
    enough = appearances >= max(1, min_sets)
    if not np.any(enough):
        raise ValueError("no message appears in enough choice sets")
    relabel = np.full(len(ids), -1, dtype=np.int64)
    relabel[enough] = np.arange(int(enough.sum()))
    owner_used = relabel[owner]
    rows_used = owner_used >= 0
    n_used = int(enough.sum())
    pmf, sf, offset = _poisson_binomial_tables(q[rows_used], owner_used[rows_used], n_used)
    expected = np.bincount(owner_used[rows_used], weights=q[rows_used], minlength=n_used)
    rng = np.random.default_rng(seed)

    def pvalues(dd: np.ndarray) -> np.ndarray:
        at = offset + dd.astype(np.int64)
        u = rng.random(dd.shape) if randomize else None
        return _tail_pvalues(sf[at], pmf[at], u, alternative)

    d_obs = np.bincount(owner_used[rows_used], weights=y[rows_used].astype(np.float64), minlength=n_used)
    pv = pvalues(d_obs)
    observed = higher_criticism(pv, alpha0=alpha0, variant=variant).hc

    # Draws from the null: in each set, the c candidates with the largest log w + Gumbel.
    R = len(sets)
    start = np.concatenate([[0], np.cumsum(np.bincount(sets, minlength=S))])
    place = np.arange(R) - start[sets]
    taken = place < c[sets]
    log_w = np.log(w)
    null = np.empty(n_null)
    for b in range(n_null):
        key = np.clip(log_w + rng.gumbel(size=R), -19.0, 19.0)
        ranked = np.argsort(sets * 40.0 - key, kind="stable")
        drawn = ranked[taken]
        drawn = drawn[rows_used[drawn]]
        d_sim = np.bincount(owner_used[drawn], minlength=n_used).astype(np.float64)
        null[b] = _hc_max(pvalues(d_sim)[None, :], alpha0, variant)[0][0]
    return ChoiceHC(
        hc=float(observed),
        p_value=float((1 + np.sum(null >= observed)) / (n_null + 1)),
        critical_95=float(np.quantile(null, 0.95)),
        pvalues=pv,
        used=ids[enough],
        flagged=ids[enough][hc_threshold_selection(pv, alpha0=alpha0)],
        cited=d_obs,
        expected=expected,
        n_sets=S,
        n_rows=R,
        alternative=alternative,
    )


# ---------------------------------------------------------------------------
# Normal z-scores with correlated noise (Lecture 4)
# ---------------------------------------------------------------------------


def innovated_pvalues(x: np.ndarray, omega: np.ndarray, *, alternative: str = "greater") -> np.ndarray:
    """P-values after the innovated transform (Lec 4, slides 9 and 13; Hall and Jin 2010).

    For X ~ N(mu, Sigma) and Omega the inverse of Sigma, Y = Omega X ~ N(Omega mu, Omega),
    so Y_j / sqrt(Omega_jj) is N(0, 1) under the null. Plug the result into
    ``higher_criticism``.
    """
    x = np.asarray(x, dtype=np.float64)
    omega = np.asarray(omega, dtype=np.float64)
    y = x @ omega.T
    return pvalues_from_z(y / np.sqrt(np.diag(omega)), alternative)


def pc_adjusted_pvalues(x: np.ndarray, sigma: np.ndarray, n_components: int, *, alternative: str = "greater") -> np.ndarray:
    """P-values after removing the leading principal components (Lec 4, slide 20; Ke, Xue and Yang 2020).

    With (lambda_k, xi_k) the leading eigenpairs of ``sigma``, X~ = X - sum_k (xi_k' X) xi_k
    and Sigma_0 = sigma - sum_k lambda_k xi_k xi_k', and X~_j / sqrt(Sigma_0(j, j)) is
    taken as N(0, 1) under the null.
    """
    x = np.asarray(x, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    vals, vecs = np.linalg.eigh(sigma)
    top = np.argsort(-vals)[:n_components]
    xi, lam = vecs[:, top], vals[top]
    x_adj = x - (x @ xi) @ xi.T
    sigma0 = sigma - (xi * lam[None, :]) @ xi.T
    return pvalues_from_z(x_adj / np.sqrt(np.clip(np.diag(sigma0), 1e-12, None)), alternative)
