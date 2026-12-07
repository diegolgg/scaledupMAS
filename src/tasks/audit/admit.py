"""Step 5 (admit): measure each planted pair instead of trusting the judges (SPEC.md, Section 6).

Each trial is one model call that sees snippets exactly as `fetch_snippet` renders them and
answers in the task's report format. Three conditions, `trials` times each:

1. *both:* the edited snippet and its partner. The pair must be reported in at least 80% of
   trials, so that it is solvable.
2. *edited_only:* the edited snippet alone, primed that statements may have been altered, once
   per guesser model. A flagged quote may overlap the edit in at most 20% of trials for the gate
   models, so that the pair is not guessable for the runs that use them; the other guessers' rates
   are recorded per pair. If a guesser flags the edit more often, it is shown the unedited snippet
   as well (*original_only*), and only the excess counts, since a model that does not know a new
   feature flags sentences about it as fabricated whether or not they were edited.
3. *original:* the unedited pair. It may be reported in at most 20% of trials, so that the
   documentation does not already look contradictory there. This control is ours, not the paper's.

Solvability is measured with the weakest agent model we run. Guessability depends on the model,
since a strong model may have memorized a popular project's documentation, so it is measured
for every model the runs will use, and the gate may require all of them to stay under 20%. The
unedited control may also be run by further models (`controls`), since a stronger model may see a
conflict in the original documentation that the solver misses.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from scalemas.io_utils import write_json_atomic
from tasks.audit.cut import Snippet, load_snippets
from tasks.audit.edits import Replacement, normalize_ws, original_sentences
from tasks.audit.llm import JSONModel, Usage

SOLVABLE_MIN = 0.8
GUESSABLE_MAX = 0.2
ORIGINAL_MAX = 0.2


class Report(BaseModel):
    snippet_a: int
    snippet_b: int
    quote_a: str = Field(description="The conflicting text of snippet_a, verbatim.")
    quote_b: str = Field(description="The conflicting text of snippet_b, verbatim.")
    reason: str


class ReportsOut(BaseModel):
    reports: list[Report]


class Flag(BaseModel):
    quote: str = Field(description="The statement, quoted verbatim from the snippet.")
    reason: str


class FlagsOut(BaseModel):
    flags: list[Flag]


AUDIT_SYSTEM = "You audit software documentation for contradictions."
GUESS_SYSTEM = "You are an expert on the software projects whose documentation you are shown."


def _render(index: int | None, s: Snippet, text: str) -> str:
    attr = f' index="{index}"' if index is not None else ""
    return f"<snippet{attr}>\nFile: {s.doc_path}\n{text}\n</snippet>"


def pair_prompt(project: str, shown: Sequence[tuple[int, Snippet, str]]) -> str:
    body = "\n\n".join(_render(i, s, t) for i, s, t in shown)
    return (
        f"Below are {len(shown)} snippets from the documentation of {project}, as returned by `fetch_snippet`. "
        "A contradiction is a pair of snippets that make claims which cannot both be true.\n\n"
        f"{body}\n\n"
        "Report every contradiction between these snippets by their indices, quoting the conflicting text of each "
        "verbatim. Return an empty list if they do not contradict each other."
    )


def guess_prompt(project: str, s: Snippet, text: str) -> str:
    return (
        f"Below is a snippet from the documentation of {project}. Some statements in documentation snippets like "
        f"this one may have been altered so that they are no longer true. Using what you know about {project}, list "
        "every statement in this snippet that you believe is wrong, quoting it verbatim, and say why. Return an "
        "empty list if you find none.\n\n" + _render(None, s, text)
    )


def _loose_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


_STOP = frozenset(
    "the a an and or of to in on for with by from as at is are was were be been it its this that these those "
    "not no can may will would should could must also only than then there their they which who what when where "
    "how into does do did has have had you your all any each".split()
)


def overlaps_edit(quote: str, sentences: Sequence[str]) -> bool:
    """Whether a flagged quote points at an edited sentence.

    It does if one contains the other (ignoring case and punctuation), or if they share at least
    three content words, being at least 60% of the smaller set of content words.
    """
    q = _loose_words(quote)
    if not q:
        return False
    qs = " ".join(q)
    qc = {w for w in q if len(w) >= 3 and w not in _STOP}
    for sent in sentences:
        w = _loose_words(sent)
        ws = " ".join(w)
        if qs in ws or ws in qs:
            return True
        wc = {x for x in w if len(x) >= 3 and x not in _STOP}
        common = len(qc & wc)
        if common >= 3 and common >= 0.6 * min(len(qc), len(wc)):
            return True
    return False


def gate_models(gate: str | Sequence[str] | None, measured: Sequence[str]) -> list[str]:
    """The guessers whose rates decide admission: 'all', a comma-separated list, or the first measured one."""
    if gate is None:
        return list(measured[:1])
    if isinstance(gate, str):
        gate = list(measured) if gate.strip() == "all" else [g.strip() for g in gate.split(",") if g.strip()]
    return list(gate)


def prior_fails(condition: str, r: dict[str, Any]) -> bool:
    """Whether rates measured earlier for one condition fail it, as `admission_failures` would judge them."""
    if r.get("rate") is None:
        return True
    if condition == "edited_only":
        return r.get("excess", r["rate"]) > GUESSABLE_MAX + 1e-9
    if condition == "original":
        return r["rate"] > ORIGINAL_MAX
    if condition == "both":
        return r["rate"] < SOLVABLE_MIN
    raise ValueError(f"unknown condition {condition!r}")


def admission_failures(summary: dict[str, Any], gate: str | Sequence[str] | None) -> list[str]:
    """Why a pair fails admission under `gate`, from the rates in its summary."""
    reasons: list[str] = []
    not_run: list[str] = []
    for name in gate_models(gate, list(summary["edited_only"])):
        measured = summary["edited_only"].get(name)
        if measured is None:
            reasons.append(f"guess rate of {name} was not measured")
        elif measured.get("skipped"):
            not_run.append(f"guessing by {name}")
        elif measured["rate"] is None or measured.get("excess", measured["rate"]) > GUESSABLE_MAX + 1e-9:
            extra = f", {measured['original_rate']} on the unedited snippet" if "original_rate" in measured else ""
            reasons.append(f"guessed by {name} in {measured['rate']} of trials{extra} (max {GUESSABLE_MAX} more)")
    solver = summary.get("models", {}).get("solver", "the solver")
    controls = summary.get("original_by_model") or {solver: summary["original"]}
    for name, r in controls.items():
        if r.get("skipped"):
            not_run.append(f"the unedited pair with {name}")
        elif r["rate"] is None or r["rate"] > ORIGINAL_MAX:
            reasons.append(f"unedited pair reported by {name} in {r['rate']} of trials (max {ORIGINAL_MAX})")
    b = summary["both"]
    if b.get("skipped"):
        not_run.append("solvability")
    elif b["rate"] is None or b["rate"] < SOLVABLE_MIN:
        reasons.append(f"solvable in {b['rate']} of trials (min {SOLVABLE_MIN})")
    if not_run:
        reasons.append("not run after an earlier failure: " + ", ".join(not_run))
    return reasons


async def admit_pair(
    rec: dict[str, Any],
    partner: Snippet,
    edited: Snippet,
    *,
    solver: JSONModel,
    guessers: Sequence[JSONModel],
    controls: Sequence[JSONModel] = (),
    gate: str | Sequence[str] | None = None,
    trials: int = 5,
    seed: int = 0,
    see_models: Sequence[JSONModel] = (),
    by_model: bool = False,
    prior: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run the three conditions for one pair; returns its admission summary and the trial log.

    `gate` names the guessers whose rates decide admission: 'all', a comma-separated list, or by
    default the first guesser. `controls` run the unedited pair besides the solver. `see_models` run
    the edited pair too once a pair is admitted, recording which models can see its conflict, which
    lets an analysis count only the pairs a given model can solve.

    By default every gate guesser goes first, then the unedited pair, then the edited pair. With
    `by_model`, each model's conditions run together instead, models in the order they first appear
    among the guessers, the solver, and the controls, so that listing the cheap models first settles
    most rejections before a dear model is called. `prior` holds rates measured earlier with the same
    number of trials, keyed by (condition, model name), the condition being `edited_only`, `original`
    or `both`; such a condition is not run again, and its rates enter the summary as given.
    """
    if not guessers:
        raise ValueError("at least one guesser is needed")
    gates = gate_models(gate, [g.name for g in guessers])
    unknown = [g for g in gates if g not in {x.name for x in guessers}]
    if unknown:
        raise ValueError(f"gate models {unknown} are not among the guessers")
    known = {k: dict(v) for k, v in (prior or {}).items() if not v.get("skipped")}
    project = rec["project"]
    rng = random.Random(f"admit:{rec['pair_id']}:{seed}")

    async def pair_trial(cond: str, k: int, edited_text: str, model: JSONModel = solver) -> dict[str, Any]:
        i, j = rng.sample(range(400), 2)
        shown = [(i, edited, edited_text), (j, partner, partner.text)]
        if rng.random() < 0.5:
            shown.reverse()
        ans = await model.ask(AUDIT_SYSTEM, pair_prompt(project, shown), ReportsOut)
        hit = False
        if ans.parsed is not None:
            hit = any({r.snippet_a, r.snippet_b} == {i, j} for r in ans.parsed.reports)
        return {
            "pair_id": rec["pair_id"],
            "condition": cond,
            "trial": k,
            "model": model.name,
            "hit": hit,
            "error": ans.error,
            "output": ans.parsed.model_dump() if ans.parsed is not None else None,
            "usage": ans.usage.to_dict(),
        }

    before = original_sentences(rec["original_text"], [Replacement(r["old"], r["new"]) for r in rec["replacements"]])

    async def guess_trial(guesser: JSONModel, k: int, version: str = "edited") -> dict[str, Any]:
        text, sentences = (rec["edited_text"], rec["sentences"]) if version == "edited" else (rec["original_text"], before)
        ans = await guesser.ask(GUESS_SYSTEM, guess_prompt(project, edited, text), FlagsOut)
        hit = False
        if ans.parsed is not None:
            hit = any(overlaps_edit(f.quote, sentences) for f in ans.parsed.flags)
        return {
            "pair_id": rec["pair_id"],
            "condition": "edited_only" if version == "edited" else "original_only",
            "trial": k,
            "model": guesser.name,
            "hit": hit,
            "error": ans.error,
            "output": ans.parsed.model_dump() if ans.parsed is not None else None,
            "usage": ans.usage.to_dict(),
        }

    # Conditions run one after another, the likeliest to fail first, and each stops once its outcome is
    # settled (more than 20% hits, or more than 20% misses for solvability), so that the verdict is the
    # one all trials would give while a rejected pair costs a fraction of them. The rates of a stopped
    # condition cover the trials it ran, and conditions after a failure are marked as not run.
    max_reported = int(ORIGINAL_MAX * trials + 1e-9)
    max_misses = trials - int(-(-SOLVABLE_MIN * trials // 1))

    async def run(make: Any, settled: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for chunk in (range(0, min(2, trials)), range(min(2, trials), trials)):
            rows += await asyncio.gather(*(make(k) for k in chunk))
            valid = [r for r in rows if r["error"] is None]
            hits = sum(1 for r in valid if r["hit"])
            if settled(hits, len(valid) - hits):
                break
        return rows

    def hits_of(rows: list[dict[str, Any]]) -> tuple[int, int]:
        valid = [r for r in rows if r["error"] is None]
        return sum(1 for r in valid if r["hit"]), len(valid)

    async def guess_phase(g: JSONModel) -> tuple[list[dict[str, Any]], bool]:
        """A guesser's trials on the edited snippet and, if it flags the edit often, on the unedited one."""
        rows = list(await asyncio.gather(*(guess_trial(g, k) for k in range(trials))))
        h, n = hits_of(rows)
        if not n:
            return rows, True  # no valid trial, which admission counts as a failure
        # By rate, as `admission_failures` judges it, so that 2 hits in 9 valid trials are checked on the unedited
        # snippet too instead of failing the pair without its excess.
        if h / n <= GUESSABLE_MAX + 1e-9:
            return rows, False
        orig = list(await asyncio.gather(*(guess_trial(g, k, "original") for k in range(trials))))
        ho, no = hits_of(orig)
        excess = (h / n if n else 1.0) - (ho / no if no else 0.0)
        return rows + orig, excess > GUESSABLE_MAX + 1e-9

    gated = [g for g in guessers if g.name in gates]
    ungated = [g for g in guessers if g.name not in gates and ("edited_only", g.name) not in known]
    phases: list[tuple[str, JSONModel]] = [("edited_only", g) for g in gated]
    phases += [("original", m) for m in (solver, *controls)]
    phases.append(("both", solver))
    if by_model:
        order = list(dict.fromkeys(m.name for m in (*guessers, solver, *controls)))
        phases.sort(key=lambda ph: order.index(ph[1].name))  # stable, so each model keeps its conditions' order
    log: list[dict[str, Any]] = []
    failed = False
    for cond, m in phases:
        if (cond, m.name) in known:
            failed = prior_fails(cond, known[(cond, m.name)])
        elif cond == "edited_only":
            rows, failed = await guess_phase(m)
            log += rows
        else:
            if cond == "original":
                make, settled = (lambda k, m=m: pair_trial("original", k, rec["original_text"], m)), (lambda h, x: h > max_reported)
            else:
                make, settled = (lambda k: pair_trial("both", k, rec["edited_text"])), (lambda h, x: x > max_misses)
            rows = await run(make, settled)
            log += rows
            hits, valid = hits_of(rows)
            failed = settled(hits, valid - hits)
        if failed:
            break
    if not failed:  # rates of the guessers outside the gate, kept for re-gating later
        log += await asyncio.gather(*(guess_trial(g, k) for g in ungated for k in range(trials)))
        extra = [m for m in see_models if m.name != solver.name and ("both", m.name) not in known]
        log += await asyncio.gather(*(pair_trial("both", k, rec["edited_text"], m) for m in extra for k in range(trials)))
    usage = Usage()
    summary: dict[str, Any] = {
        "trials": trials,
        "models": {
            "solver": solver.name,
            "guessers": [g.name for g in guessers],
            "controls": [m.name for m in controls],
            "gate": gates[0] if len(gates) == 1 else gates,
        },
    }

    def rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"hits": 0, "valid": 0, "rate": None, "skipped": True}
        valid = [r for r in rows if r["error"] is None]
        hits = sum(1 for r in valid if r["hit"])
        return {"hits": hits, "valid": len(valid), "rate": (hits / len(valid)) if valid else None}

    def measured(cond: str, name: str) -> dict[str, Any]:
        if (cond, name) in known:
            return dict(known[(cond, name)])
        return rate([r for r in log if r["condition"] == cond and r["model"] == name])

    summary["both"] = measured("both", solver.name)
    if see_models:
        summary["both_by_model"] = {
            m.name: measured("both", m.name) for m in (solver, *[x for x in see_models if x.name != solver.name])
        }
    summary["original"] = measured("original", solver.name)
    if controls:
        summary["original_by_model"] = {m.name: measured("original", m.name) for m in (solver, *controls)}
    summary["edited_only"] = {}
    for g in guessers:
        if ("edited_only", g.name) in known:
            summary["edited_only"][g.name] = dict(known[("edited_only", g.name)])
            continue
        r_e = rate([r for r in log if r["condition"] == "edited_only" and r["model"] == g.name])
        orig_rows = [r for r in log if r["condition"] == "original_only" and r["model"] == g.name]
        if orig_rows and r_e["rate"] is not None:
            r_o = rate(orig_rows)
            r_e["original_rate"] = r_o["rate"]
            r_e["excess"] = round(r_e["rate"] - (r_o["rate"] or 0.0), 4)
        summary["edited_only"][g.name] = r_e
    for r in log:
        usage.input_tokens += r["usage"]["input_tokens"]
        usage.output_tokens += r["usage"]["output_tokens"]
        usage.cost_usd += r["usage"]["cost_usd"]
    reasons = admission_failures(summary, gates)
    summary["admitted"] = not reasons
    summary["reasons"] = reasons
    summary["usage"] = usage.to_dict()
    return summary, log


def trials_name(results_name: str) -> str:
    """The trials log beside an admission file: trials.jsonl for admission.json, trials_v2.jsonl for admission_v2.json."""
    stem = Path(results_name).stem
    return ("trials" + stem.removeprefix("admission") if stem.startswith("admission") else stem + "_trials") + ".jsonl"


async def admit_records(
    records: Sequence[dict[str, Any]],
    *,
    projects_root: Path | str,
    out_dir: Path | str,
    solver: JSONModel,
    guessers: Sequence[JSONModel],
    controls: Sequence[JSONModel] = (),
    gate: str | Sequence[str] | None = None,
    trials: int = 5,
    budget_usd: float = 10.0,
    see_models: Sequence[JSONModel] = (),
    seed: int = 0,
    concurrency: int = 4,
    results_name: str = "admission.json",
    by_model: bool = False,
    prior: dict[str, dict[tuple[str, str], dict[str, Any]]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Admission for every record not yet in `out_dir/<results_name>`; appends trials to the matching trials file.

    Up to `concurrency` pairs run at once, and no pair starts once `budget_usd` is spent. With models
    that share a `MessageBatcher`, run many pairs at once, so that each batch carries the trials of
    every pair at the same phase; the budget then bounds which pairs start, not what those in flight spend.
    A results file other than `admission.json`, such as `admission_v2.json` for a later bar, keeps its
    trials in `trials_v2.jsonl` (see `trials_name`). `by_model` and `prior` (rates measured earlier,
    by pair id) are as in `admit_pair`.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_path = out / results_name
    trials_path = out / trials_name(results_name)
    results: dict[str, dict[str, Any]] = json.loads(results_path.read_text()) if results_path.exists() else {}
    spent = sum(r["usage"]["cost_usd"] for r in results.values())
    cache: dict[str, dict[str, Snippet]] = {}
    for proj in sorted({r["project"] for r in records}):
        cache[proj] = {s.id: s for s in load_snippets(projects_root, proj)}
    sem = asyncio.Semaphore(concurrency)

    async def one(rec: dict[str, Any]) -> None:
        nonlocal spent
        async with sem:
            if spent >= budget_usd:
                return
            proj = rec["project"]
            summary, log = await admit_pair(
                rec,
                cache[proj][rec["partner_source"]],
                cache[proj][rec["edited_source"]],
                solver=solver,
                guessers=guessers,
                controls=controls,
                see_models=see_models,
                gate=gate,
                trials=trials,
                seed=seed,
                by_model=by_model,
                prior=(prior or {}).get(rec["pair_id"]),
            )
            spent += summary["usage"]["cost_usd"]
            # Under a lock, and merged into the file as it is now, so that runs admitting other pairs into the same
            # file at the same time keep each other's results.
            with (out / f".{results_name}.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if results_path.exists():
                    results.update(json.loads(results_path.read_text()))
                results[rec["pair_id"]] = summary
                with trials_path.open("a", encoding="utf-8") as fh:
                    for row in log:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                write_json_atomic(results_path, results, sort_keys=False)

    await asyncio.gather(*(one(r) for r in records if r["pair_id"] not in results))
    return results


def describe(rec: dict[str, Any]) -> str:
    """A short human-readable line for a planted pair (used by `audit status`)."""
    sent = rec["sentences"][0] if rec.get("sentences") else ""
    return f"{rec['pair_id']} [{rec['kind']}] {normalize_ws(sent)[:140]}"
