"""Scoring the contradiction audit from snippet indices alone, and its constant baselines.

A run reports a set R of unordered snippet pairs, the union of its agents' final answers, and
the instance plants pairs {e_l, q_l}, with e_l the edited snippet.

1. *Found (exact).* Pair l is found if {e_l, q_l} is in R. This is our headline.
2. *Found (relaxed).* Pair l is found if some pair in R contains e_l, which is the paper's criterion.
   Reporting the S/2 pairs (0,1), (2,3), ... covers every snippet, so this alone scores 1.0 with no
   reading at all; we keep it only to compare with the paper.
3. *False reports.* The share of R that contains no edited snippet. Pairs that contain an edited
   snippet but not its partner are counted apart, since an edited claim may also conflict with a
   third snippet that repeats the original.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_PAIR_KEY = re.compile(r'"pair"\s*:\s*\[\s*"?(?:Snippet)?(\d+)"?\s*,\s*"?(?:Snippet)?(\d+)"?\s*\]', re.IGNORECASE)
_BRACKET = re.compile(r"[\[(]\s*(?:Snippet)?(\d+)\s*,\s*(?:Snippet)?(\d+)\s*[\])]", re.IGNORECASE)


@dataclass(frozen=True)
class PairKey:
    """What the scorer needs to know about a planted pair."""

    pair_id: str
    edited: int
    partner: int

    @property
    def key(self) -> tuple[int, int]:
        return (min(self.edited, self.partner), max(self.edited, self.partner))


def _norm_pair(a: Any, b: Any, num_snippets: int | None) -> tuple[int, int] | None:
    try:
        i = int(str(a).replace("Snippet", "").strip())
        j = int(str(b).replace("Snippet", "").strip())
    except (TypeError, ValueError):
        return None
    if i == j or i < 0 or j < 0:
        return None
    if num_snippets is not None and (i >= num_snippets or j >= num_snippets):
        return None
    return (min(i, j), max(i, j))


def _pairs_from_json(obj: Any, num_snippets: int | None) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    if isinstance(obj, Mapping):
        if "pair" in obj and isinstance(obj["pair"], (list, tuple)) and len(obj["pair"]) == 2:
            p = _norm_pair(obj["pair"][0], obj["pair"][1], num_snippets)
            if p:
                out.append(p)
        for key in ("pairs", "contradictions", "reports", "found"):
            if key in obj:
                out.extend(_pairs_from_json(obj[key], num_snippets))
    elif isinstance(obj, (list, tuple)):
        if len(obj) == 2 and all(isinstance(x, (int, str)) and not isinstance(x, bool) for x in obj):
            p = _norm_pair(obj[0], obj[1], num_snippets)
            if p:
                out.append(p)
        else:
            for item in obj:
                out.extend(_pairs_from_json(item, num_snippets))
    return out


def parse_pairs(text: str, num_snippets: int | None = None) -> list[tuple[int, int]]:
    """Reported pairs in an answer: a JSON list of {"pair": [i, j], ...}, else any `"pair": [i, j]`, else `[i, j]`."""
    text = (text or "").strip()
    found: list[tuple[int, int]] = []
    candidates = [text]
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        candidates.insert(0, fence.group(1))
    for cand in candidates:
        try:
            found = _pairs_from_json(json.loads(cand), num_snippets)
        except (json.JSONDecodeError, ValueError):
            continue
        if found:
            break
    if not found:
        found = [p for m in _PAIR_KEY.finditer(text) if (p := _norm_pair(m.group(1), m.group(2), num_snippets))]
    if not found:
        found = [p for m in _BRACKET.finditer(text) if (p := _norm_pair(m.group(1), m.group(2), num_snippets))]
    out: list[tuple[int, int]] = []
    for p in found:
        if p not in out:
            out.append(p)
    return out


def score_reports(
    reported: Iterable[tuple[int, int]],
    pairs: Sequence[PairKey],
    *,
    placebo: bool = False,
) -> dict[str, Any]:
    """Score one set of reported pairs (one agent's, or a run's union)."""
    rep = {(min(a, b), max(a, b)) for a, b in reported if a != b}
    by_key = {p.key: p.pair_id for p in pairs}
    by_edited = {p.edited: p.pair_id for p in pairs}
    exact = sorted({by_key[r] for r in rep if r in by_key})
    relaxed = sorted({by_edited[i] for r in rep for i in r if i in by_edited})
    true_reports = sum(1 for r in rep if r in by_key)
    edited_hits = sum(1 for r in rep if r not in by_key and (r[0] in by_edited or r[1] in by_edited))
    false_reports = len(rep) - true_reports - edited_hits
    k = len(pairs)
    out = {
        "num_reports": len(rep),
        "found_exact": len(exact) / k if k else 0.0,
        "found_relaxed": len(relaxed) / k if k else 0.0,
        "found_exact_ids": exact,
        "found_relaxed_ids": relaxed,
        "true_reports": true_reports,
        "edited_hit_reports": edited_hits,
        "false_reports": false_reports,
        "false_report_share": (false_reports / len(rep)) if rep else None,
        "precision_exact": (true_reports / len(rep)) if rep else None,
    }
    if placebo:
        # Nothing is planted in the placebo corpus, so every report is false.
        out["false_reports"] = len(rep)
        out["false_report_share"] = 1.0 if rep else None
        out["precision_exact"] = 0.0 if rep else None
    return out


# ---------------------------------------------------------------------------
# Constant baselines
# ---------------------------------------------------------------------------


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def random_pairs_expectation(num_snippets: int, num_reports: int) -> dict[str, float]:
    """Expected found shares when reporting `num_reports` distinct pairs uniformly at random."""
    m = num_snippets * (num_snippets - 1) // 2
    r = min(num_reports, m)
    exact = r / m if m else 0.0
    # P(a given snippet is in none of the r pairs) = C(m - d, r) / C(m, r), with d = S - 1 pairs touching it.
    d = num_snippets - 1
    p_miss = math.exp(_log_comb(m - d, r) - _log_comb(m, r)) if r <= m - d else 0.0
    return {"found_exact": exact, "found_relaxed": 1.0 - p_miss}


def random_pairs_simulation(
    num_snippets: int,
    num_reports: int,
    pairs: Sequence[PairKey],
    *,
    trials: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    rng = random.Random(seed)
    tot_exact = tot_relaxed = 0.0
    for _ in range(trials):
        rep: set[tuple[int, int]] = set()
        while len(rep) < num_reports:
            i, j = rng.sample(range(num_snippets), 2)
            rep.add((min(i, j), max(i, j)))
        s = score_reports(rep, pairs)
        tot_exact += s["found_exact"]
        tot_relaxed += s["found_relaxed"]
    return {"found_exact": tot_exact / trials, "found_relaxed": tot_relaxed / trials}


def constant_baselines(
    num_snippets: int,
    pairs: Sequence[PairKey],
    *,
    report_counts: Sequence[int] = (10, 40),
) -> dict[str, dict[str, Any]]:
    """Scores of strategies that read nothing: report nothing, random pairs, every adjacent pair, a cover of all snippets."""
    out: dict[str, dict[str, Any]] = {}
    nothing = score_reports([], pairs)
    out["nothing"] = {k: nothing[k] for k in ("num_reports", "found_exact", "found_relaxed", "false_report_share")}
    for r in report_counts:
        exp = random_pairs_expectation(num_snippets, r)
        out[f"random_{r}"] = {"num_reports": r, **{k: round(v, 6) for k, v in exp.items()}}
    adjacent = [(i, i + 1) for i in range(num_snippets - 1)]
    cover = [(i, i + 1) for i in range(0, num_snippets - 1, 2)]
    if num_snippets % 2 == 1 and num_snippets > 1:
        cover.append((num_snippets - 2, num_snippets - 1))
    for name, rep in (("adjacent", adjacent), ("cover", cover)):
        s = score_reports(rep, pairs)
        out[name] = {k: s[k] for k in ("num_reports", "found_exact", "found_relaxed", "false_report_share")}
    return out


def random_report(num_snippets: int, num_reports: int, rng: random.Random) -> list[tuple[int, int]]:
    rep: list[tuple[int, int]] = []
    while len(rep) < min(num_reports, num_snippets * (num_snippets - 1) // 2):
        i, j = rng.sample(range(num_snippets), 2)
        p = (min(i, j), max(i, j))
        if p not in rep:
            rep.append(p)
    return rep
