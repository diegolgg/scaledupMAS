"""Kaplan-Meier and the log-rank test, for times to correction and to switching with censoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

__all__ = ["KaplanMeier", "kaplan_meier", "logrank_test"]


@dataclass(frozen=True)
class KaplanMeier:
    times: np.ndarray  # the distinct event times, increasing
    survival: np.ndarray  # S(t) just after each of them
    at_risk: np.ndarray
    events: np.ndarray
    variance: np.ndarray  # Greenwood's estimate of Var S(t)
    n: int
    n_events: int

    def survival_at(self, t: float) -> float:
        """S(t), the estimated probability that the event has not happened by time t."""
        idx = int(np.searchsorted(self.times, t, side="right")) - 1
        return 1.0 if idx < 0 else float(self.survival[idx])

    def quantile(self, q: float = 0.5) -> float:
        """The first time at which S drops to 1 - q or below, or inf if it never does."""
        below = np.flatnonzero(self.survival <= 1.0 - q)
        return float(self.times[below[0]]) if below.size else float("inf")

    def restricted_mean(self, horizon: float) -> float:
        """The area under S on [0, horizon], namely the mean time capped at the horizon."""
        grid = np.concatenate([[0.0], self.times[self.times < horizon], [horizon]])
        levels = np.concatenate([[1.0], self.survival[self.times < horizon]])
        return float(np.sum(np.diff(grid) * levels))


def kaplan_meier(time: np.ndarray, event: np.ndarray) -> KaplanMeier:
    """The product-limit estimate from times and indicators (1 for the event, 0 for censored).

    A subject censored at t is counted at risk at t, the usual convention.
    """
    t = np.asarray(time, dtype=np.float64).ravel()
    ev = np.asarray(event).astype(bool).ravel()
    if t.shape != ev.shape:
        raise ValueError("time and event must have the same length")
    if t.size == 0:
        empty = np.zeros(0)
        return KaplanMeier(empty, empty, empty, empty, empty, 0, 0)
    times = np.unique(t[ev])
    at_risk = np.array([(t >= s).sum() for s in times], dtype=np.float64)
    events = np.array([((t == s) & ev).sum() for s in times], dtype=np.float64)
    survival = np.cumprod(1.0 - events / at_risk)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(at_risk > events, events / (at_risk * (at_risk - events)), 0.0)
    variance = survival**2 * np.cumsum(terms)
    return KaplanMeier(times, survival, at_risk, events, variance, int(t.size), int(ev.sum()))


def logrank_test(time_a: np.ndarray, event_a: np.ndarray, time_b: np.ndarray, event_b: np.ndarray) -> tuple[float, float]:
    """The two-sample log-rank test. Returns (z, two-sided p), with z > 0 when group a fails sooner."""
    ta, tb = np.asarray(time_a, dtype=np.float64).ravel(), np.asarray(time_b, dtype=np.float64).ravel()
    ea, eb = np.asarray(event_a).astype(bool).ravel(), np.asarray(event_b).astype(bool).ravel()
    observed_minus_expected = 0.0
    variance = 0.0
    for s in np.unique(np.concatenate([ta[ea], tb[eb]])):
        na, nb = float((ta >= s).sum()), float((tb >= s).sum())
        da, db = float(((ta == s) & ea).sum()), float(((tb == s) & eb).sum())
        n, dd = na + nb, da + db
        if n < 2 or na == 0 or nb == 0:
            continue
        observed_minus_expected += da - dd * na / n
        variance += dd * (na / n) * (nb / n) * (n - dd) / (n - 1.0)
    if variance <= 0:
        return 0.0, 1.0
    z = observed_minus_expected / np.sqrt(variance)
    return float(z), float(2.0 * stats.norm.sf(abs(z)))
