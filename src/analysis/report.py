"""One run, the five properties the analysis measures.

    python -m analysis.report RUN_DIR            numbers to RUN_DIR/analysis.json, a summary to the terminal
    python -m analysis.report RUN_DIR --out X    the same, written to X

``report`` takes a ``RunArrays`` and calls, for each property, the variants that held
their level and recovered what was planted in ``docs/rehearsal.md``, and no others. So
citations are tested within the messages shown beside each other and by place
(``chosen_when_shown``), memberships are fitted to W + W' with the K largest
eigenvalues, the test for any structure is read on sqrt(W W'), the reproduction
number has a horizon, and DELVE is within a question. A measure whose
labels the task does not attach is reported as skipped with the reason, and one that
cannot be computed as failed with the error.

Every number here is about one run. The rehearsal shows which of them can be believed
from one run and which need several seeds, and the summary marks the second kind.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from analysis.arrays import RunArrays, choice_sets, from_record
from analysis.properties import (
    agent_correlation,
    agents_write_differently,
    answer_switch_times,
    chosen_if_right,
    chosen_when_shown,
    citation_structure_test,
    correction_effect_on_showing,
    coverage_summary,
    echo,
    effective_decay,
    effective_team_size,
    mistake_reproduction,
    popularity_decomposition,
    position_propensities,
    shown_or_chosen,
    stale_earnings,
    stale_half_life,
    stale_share_curve,
    time_to_correction,
    who_does_what,
)
from analysis.survival import kaplan_meier

__all__ = ["report", "summary"]


def _plain(value: Any) -> Any:
    """Numbers, strings, lists and dicts only, so that the report is JSON."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain({f.name: getattr(value, f.name) for f in dataclasses.fields(value)})
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.size > 64:
            return {"omitted": "array", "shape": list(value.shape)}
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    if isinstance(value, (np.integer, int, np.bool_, bool)):
        return value.item() if isinstance(value, np.generic) else value
    if value is None or isinstance(value, str):
        return value
    return str(value)


def _attempt(fn: Callable[[], Any]) -> Any:
    try:
        return _plain(fn())
    except (ValueError, np.linalg.LinAlgError, ZeroDivisionError) as exc:
        return {"failed": str(exc)}


def _n_labels(labels: np.ndarray | None) -> int:
    return int(labels.max()) + 1 if labels is not None and len(labels) and labels.max() >= 0 else 0


def report(run: RunArrays, *, horizon: int | None = None, n_null: int = 500, seed: int = 0) -> dict[str, Any]:
    """The five properties for one run, as a nested dict of plain numbers.

    ``horizon`` is the number of steps a wrong message is followed for when its repeats
    are counted, by default 25 or a third of the run if that is shorter. The window
    over which showings are compared after a correction shortens with the run likewise.
    """
    N, T, M = run.n_agents, run.n_steps, run.n_messages
    horizon = min(25, max(1, T // 3)) if horizon is None else horizon
    window = min(10, max(2, T // 5))
    has_right = run.right is not None
    has_question = run.question is not None
    judged = run.judged()
    n_domains, n_questions = _n_labels(run.domain), _n_labels(run.question)
    d = run.citations_received()
    shows = run.showings(through=T - 2)
    cs = choice_sets(run)

    out: dict[str, Any] = {
        "size": {
            "agents": N,
            "steps": T,
            "messages": M,
            "citations": int(run.cites.nnz),
            "showings": int(run.store_rows().sum()),
            "share_judged": float(judged.mean()) if has_right and M else None,
            "share_right": float(run.right[judged].mean()) if judged.any() else None,
            "questions": n_questions,
            "domains": n_domains,
            "share_of_citations_among_candidates": cs.covered,
            "mean_candidates_per_publish": float(len(cs.msg) / max(len(np.unique(cs.publish)), 1)),
            "horizon": horizon,
            "window": window,
        }
    }

    # 1. Curation
    curation: dict[str, Any] = {
        "popularity": _attempt(lambda: popularity_decomposition(np.minimum(d, shows), shows)),
        "place": _attempt(lambda: {k: v for k, v in position_propensities(cs).items() if k in ("levels", "propensity", "shown", "cited")}),
    }

    def any_message_preferred() -> dict[str, Any]:
        res = chosen_when_shown(run, n_null=n_null, seed=seed)
        test = res["test"]
        found: dict[str, Any] = {
            "hc": test.hc, "p_value": test.p_value, "critical_95": test.critical_95,
            "messages_tested": int(len(test.used)), "messages_flagged": int(len(test.flagged)), "choice_sets": test.n_sets,
        }
        flagged, used = np.asarray(test.flagged, dtype=np.int64), np.asarray(test.used, dtype=np.int64)
        flagged, used = flagged[judged[flagged]], used[judged[used]]
        if has_right and len(flagged):
            found["flagged_that_were_judged"] = int(len(flagged))
            found["share_of_flagged_that_are_wrong"] = float((~run.right[flagged]).mean())
            found["share_of_tested_that_are_wrong"] = float((~run.right[used]).mean())
        return found

    curation["any_message_preferred"] = _attempt(any_message_preferred)
    if has_right:
        curation["right_chosen_when_shown"] = _attempt(lambda: chosen_if_right(run))
        curation["right_shown_more"] = _attempt(lambda: shown_or_chosen(np.minimum(d, shows), shows, run.right, run.step, n_steps=T, known=judged))
    else:
        curation["right_chosen_when_shown"] = curation["right_shown_more"] = {"skipped": "messages have no label of right and wrong"}
    out["curation"] = curation

    # 2. Division of labor
    division: dict[str, Any] = {"any_structure": _attempt(lambda: citation_structure_test(run, n_sim=min(n_null, 300), seed=seed))}
    if has_question and has_right and n_questions:
        division["coverage"] = _attempt(lambda: coverage_summary(run.question, run.right & judged, n_questions))
    else:
        division["coverage"] = {"skipped": "messages have no question labels"}
    if n_domains >= 2:

        def who() -> dict[str, Any]:
            res = who_does_what(run, n_domains, seed=seed)
            fits = {k: {a: b for a, b in res[k].items() if a in ("error", "failed", "n_fitted", "coverage")} for k in ("cited", "co_cited", "co_citing", "shown", "rate", "text") if k in res}
            labels = {k: {a: b for a, b in v.items() if a in ("error", "failed", "n_fitted")} for k, v in res["labels"].items()}
            return {"sd_log_cited": res["sd_log_cited"], "sd_log_citing": res["sd_log_citing"], "memberships_against_shares": fits, "labels_against_largest_share": labels}

        division["who_does_what"] = _attempt(who)
    else:
        division["who_does_what"] = {"skipped": "messages have no domain labels, or one domain"}
    out["division"] = division

    # 3. Correction
    correction: dict[str, Any] = {}
    if has_right and has_question and run.claim is not None:
        correction["reproduction"] = _attempt(
            lambda: mistake_reproduction(run.cites, run.question, run.claim, run.right, run.step, n_steps=T, horizon=horizon, known=judged)
        )

        def until_corrected() -> dict[str, Any]:
            time, event, _ = time_to_correction(run.cites, run.question, run.right, run.step, n_steps=T, known=judged)
            km = kaplan_meier(time, event)
            return {
                "wrong_messages": int(len(time)), "corrected": int(event.sum()),
                "still_uncorrected_after_10_steps": km.survival_at(10), "still_uncorrected_after_30_steps": km.survival_at(30),
                "median_steps": km.quantile(0.5),
            }

        correction["time_to_correction"] = _attempt(until_corrected)
        correction["shown_after_correction"] = _attempt(lambda: correction_effect_on_showing(run, window=window, cohort=max(1, window // 2), seed=seed))
    else:
        correction["skipped"] = "messages have no question, claim and right labels"
    out["correction"] = correction

    # 4. Staleness
    staleness: dict[str, Any] = {"releases": len(run.stale_events)}
    events = []
    for event in run.stale_events:

        def one(event: Any = event) -> dict[str, Any]:
            half, censored = stale_half_life(stale_share_curve(run, event), event.step)
            time, switched, _ = answer_switch_times(run, event)
            return {
                "question": event.question, "step": event.step,
                "half_life_of_outdated_share": half, "half_life_not_reached": bool(censored),
                "agents_holding_the_outdated_claim": int(len(time)), "of_which_switched": int(np.sum(switched)),
                "earnings": stale_earnings(run, event), "decay": effective_decay(run, event),
            }

        events.append(_attempt(one))
    staleness["events"] = events
    out["staleness"] = staleness

    # 5. Independence
    independence: dict[str, Any] = {}
    if run.source_refs is not None and run.claim is not None and has_question:

        def lines() -> dict[str, Any]:
            rows = echo(run)
            if not rows:
                return {"claims": 0}
            support = np.array([r["d"] for r in rows])
            kappa = np.array([r["kappa"] for r in rows])
            held = support > 0
            return {
                "claims": int(held.sum()), "mean_messages_behind_a_claim": float(support[held].mean()),
                "mean_independent_lines": float(kappa[held].mean()),
                "echo_of_all_claims": float(support[held].sum() / max(kappa[held].sum(), 1.0)),
                "claims_with_no_source_behind_them": int(np.sum(held & (kappa == 0))),
            }

        independence["echo"] = _attempt(lines)
    else:
        independence["echo"] = {"skipped": "messages have no claim labels or source references"}
    if run.answer_right is not None:

        def agents() -> dict[str, Any]:
            res = agent_correlation(run.answer_right)
            return {**res, "effective_agents": float(effective_team_size(res["n_agents_used"], res["rho"]))}

        independence["answers"] = _attempt(agents)
    else:
        independence["answers"] = {"skipped": "the run has no table of who answered what"}
    if run.words is not None:
        within = "question" if has_question else None
        independence["writing"] = _attempt(lambda: agents_write_differently(run, within=within))
    out["independence"] = independence
    return out


def _get(tree: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(tree, dict) or key not in tree:
            return None
        tree = tree[key]
    return tree


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}g}"


def summary(result: dict[str, Any]) -> str:
    """A few lines per property. ``[seeds]`` marks a number that one run cannot support alone."""
    size = result["size"]
    lines = [
        f"{size['agents']} agents, {size['steps']} steps, {size['messages']} messages, {size['citations']} citations "
        f"(a share {_num(size['share_of_citations_among_candidates'])} of them of a message shown since the author's previous publish).",
        "",
        "1. Curation",
        f"   any message preferred to those shown beside it: p = {_num(_get(result, 'curation', 'any_message_preferred', 'p_value'))} "
        f"({_num(_get(result, 'curation', 'any_message_preferred', 'messages_tested'))} messages tested, "
        f"{_num(_get(result, 'curation', 'any_message_preferred', 'messages_flagged'))} flagged)",
        f"   log odds of citing a right message over a wrong one in the same place: {_num(_get(result, 'curation', 'right_chosen_when_shown', 'right'))} "
        f"(s.e. {_num(_get(result, 'curation', 'right_chosen_when_shown', 'right_se'))}, p = {_num(_get(result, 'curation', 'right_chosen_when_shown', 'p_value'))})",
        f"   log ratio of showings, right over wrong: {_num(_get(result, 'curation', 'right_shown_more', 'exposure_right'))} [seeds]",
        f"   share of the spread of citations that is spread of showings: {_num(_get(result, 'curation', 'popularity', 'share_exposure'))}",
        "",
        "2. Division of labor",
        f"   more than one community in who cites whom: p = {_num(_get(result, 'division', 'any_structure', 'directed', 'p_value'))} (SgnQ on sqrt(W W') with a simulated null)",
        f"   coverage efficiency against random workers: {_num(_get(result, 'division', 'coverage', 'efficiency'))} (z = {_num(_get(result, 'division', 'coverage', 'z'))})",
        f"   memberships against domain shares, mean L1 error: citations {_num(_get(result, 'division', 'who_does_what', 'memberships_against_shares', 'cited', 'error'))}, "
        f"text {_num(_get(result, 'division', 'who_does_what', 'memberships_against_shares', 'text', 'error'))}; "
        f"sd of log cited {_num(_get(result, 'division', 'who_does_what', 'sd_log_cited'))}, of log citing {_num(_get(result, 'division', 'who_does_what', 'sd_log_citing'))}",
        "",
        "3. Correction",
        f"   reproduction number within {_num(size.get('horizon'))} steps: {_num(_get(result, 'correction', 'reproduction', 'R'))} (s.e. {_num(_get(result, 'correction', 'reproduction', 'R_se'))})",
        f"   wrong messages still uncorrected after 10 steps: {_num(_get(result, 'correction', 'time_to_correction', 'still_uncorrected_after_10_steps'))}",
        f"   showings per step gained in the {_num(size.get('window'))} steps after a correction: {_num(_get(result, 'correction', 'shown_after_correction', 'effect'))} "
        f"(s.e. {_num(_get(result, 'correction', 'shown_after_correction', 'effect_se'))})",
        "",
        "4. Staleness",
        f"   releases: {_num(_get(result, 'staleness', 'releases'))}",
    ]
    for event in _get(result, "staleness", "events") or []:
        half = "not halved by the end" if event.get("half_life_not_reached") else f"halved in {_num(event.get('half_life_of_outdated_share'))} steps"
        lines.append(
            f"   question {_num(event.get('question'))} at step {_num(event.get('step'))}: outdated share of showings {half}, "
            f"{_num(event.get('of_which_switched'))} of {_num(event.get('agents_holding_the_outdated_claim'))} agents switched, "
            f"citation rate after over before {_num(_get(event, 'earnings', 'ratio'))}"
        )
    lines += [
        "",
        "5. Independence",
        f"   messages behind a claim per independent line: {_num(_get(result, 'independence', 'echo', 'echo_of_all_claims'))}",
        f"   correlation between agents' answers: {_num(_get(result, 'independence', 'answers', 'rho'))}, "
        f"worth {_num(_get(result, 'independence', 'answers', 'effective_agents'))} independent agents",
        f"   agents write differently on the same question: psi = {_num(_get(result, 'independence', 'writing', 'psi'))}, p = {_num(_get(result, 'independence', 'writing', 'p_value'))}",
    ]
    psi = _get(result, "independence", "writing", "psi")
    if psi is not None and psi < -3:
        lines.append("   (psi this far below zero means messages vary less than draws of words would, as templated text does, so the test does not apply)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The five properties of section 2 for one run directory.")
    parser.add_argument("run_dir")
    parser.add_argument("--out", default=None, help="where to write the numbers (default RUN_DIR/analysis.json)")
    parser.add_argument("--horizon", type=int, default=None, help="steps a wrong message is followed for when counting repeats (default 25, or a third of the run)")
    parser.add_argument("--null", type=int, default=500, help="draws from the null of each simulated test")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        from scalemas.record import load
    except ImportError as exc:
        raise SystemExit(f"this checkout has no scalemas.record, which reads a run directory (it is on the store's branch): {exc}") from exc
    run = from_record(load(Path(args.run_dir)))
    result = report(run, horizon=args.horizon, n_null=args.null, seed=args.seed)
    out = Path(args.out) if args.out else Path(args.run_dir) / "analysis.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(summary(result))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
