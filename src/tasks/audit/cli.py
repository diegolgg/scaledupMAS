"""`scalemas audit <step>`: the build of SPEC.md Section 7, one subcommand per step.

    fetch     clone each project's documentation at its pinned commit      no model
    cut       filter files and pack snippets                                no model
    propose   candidate pairs from shared rare terms                       no model
    plant     subject, edit, mechanical checks, judges                      model calls
    judge     more judges (a second model family) on accepted pairs         model calls
    admit     solvable / not guessable / unedited-pair trials               model calls
    freeze    write an instance: corpus, placebo, pairs, manifest           no model
    baselines constant baselines of a frozen instance                       no model
    status    what a plant run has so far                                   no model
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from scalemas.io_utils import dump_json_strict
from tasks.audit.sources import select_sources

# The models we evaluate, which form the bar, cheapest first: every one of them must fail to spot an edit.
# This is the setup that built audit-v1.
BAR_MODELS = (
    "claude-haiku-5-5",
    "gemini:gemini-3.8-flash",
    "claude-sonnet-5",
    "claude-opus-5-5",
)
FLOOR_MODEL = "claude-haiku-5-5"  # the weakest model we evaluate, which must see each conflict
EDITOR = "claude-opus-5-5"


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    root = Path(args.data_dir)
    return {
        "root": root,
        "sources": root / "sources",
        "projects": root / "projects",
        "plant": root / "plant" / getattr(args, "run", "default"),
        "frozen": root / "frozen",
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _require_claude_key(specs: list[str] | None = None) -> None:
    """Load .env, and require an Anthropic key if any of `specs` (all models, by default) is a Claude model."""
    from tasks.audit.llm import load_env_file

    load_env_file(Path(".env"))
    if specs is not None and not any(is_claude(m) for m in specs if m.strip()):
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set (and not found in .env at the repo root).")


def _cmd_fetch(args: argparse.Namespace) -> int:
    from tasks.audit.fetch import fetch_source

    p = _paths(args)
    out = [fetch_source(src, p["sources"]) for src in select_sources(args.projects)]
    print(dump_json_strict(out, indent=2))
    return 0


def _cmd_cut(args: argparse.Namespace) -> int:
    from tasks.audit.cut import cut_project

    p = _paths(args)
    out = [cut_project(src, p["sources"], p["projects"], target=args.target_tokens) for src in select_sources(args.projects)]
    print(dump_json_strict(out, indent=2))
    return 0


def _cmd_novelty(args: argparse.Namespace) -> int:
    from tasks.audit.novelty import compute_novelty

    p = _paths(args)
    out = [
        compute_novelty(src, projects_root=p["projects"], snapshots_root=p["root"] / "snapshots", cutoff=args.cutoff)
        for src in select_sources(args.projects)
    ]
    print(dump_json_strict(out, indent=2))
    return 0


def _cmd_propose(args: argparse.Namespace) -> int:
    from tasks.audit.cut import load_snippets
    from tasks.audit.novelty import load_new_terms, load_novelty
    from tasks.audit.propose import propose_candidates, write_candidates

    p = _paths(args)
    out: dict[str, Any] = {}
    for src in select_sources(args.projects):
        novel = load_novelty(p["projects"], src.name) if args.novelty else None
        if args.novelty and novel is None:
            raise SystemExit(f"{src.name}: no novelty.json; run `scalemas audit novelty` first, or pass --no-novelty.")
        snippets = load_snippets(p["projects"], src.name)
        new_terms = load_new_terms(p["projects"], src.name) if args.novelty else None
        cands = propose_candidates(
            snippets,
            max_df=args.max_df,
            seed=args.seed,
            min_gap=args.min_gap,
            novel=novel,
            min_novel_chars=args.min_novel_chars,
            new_terms=new_terms,
        )
        write_candidates(p["projects"] / src.name / args.candidates_file, cands)
        out[src.name] = {
            "candidates": len(cands),
            **Counter(c.kind for c in cands),
            "with_new_terms": sum(1 for c in cands if c.fresh),
            "novelty": novel is not None,
        }
    print(dump_json_strict(out, indent=2))
    return 0


def _prices(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    a, b = (float(x) for x in text.split(","))
    return a, b


# Default local endpoints of vLLM servers (scripts/launch/serve_vllm.sh); `vllm:<model-id>` with no URL means one of these.
VLLM_ENDPOINTS = {
    "qwen3.5-9b": "http://localhost:8104/v1",
    "gpt-oss-120b": "http://localhost:8105/v1",
}
GEMINI_THINKING = ("minimal", "low", "medium", "high", "xhigh")
# Output tokens a Gemini call may use, thinking included: at their default thinking level, Gemini models can spend
# more than 32k tokens on a single check before answering.
GEMINI_MAX_TOKENS = 65536


def is_claude(spec: str) -> bool:
    """Whether a model spec names a Claude model (anything that is not `gemini:` or `vllm:`)."""
    return not spec.strip().startswith(("gemini:", "vllm:"))


def _vllm_family(model_id: str) -> str:
    low = model_id.lower()
    return "qwen" if low.startswith("qwen") else "openai" if low.startswith("gpt-oss") else "vllm"


def _model(spec: str, *, effort: str, gemini_prices: tuple[float, float] | None = None, batcher: Any = None) -> Any:
    """A JSON model from a spec, one of:

    - a Claude model id, called at `effort`, through the Message Batches API when a `batcher` is given;
    - `gemini:<model>`, through Vertex AI with Application Default Credentials when no key is set, priced from
      `TEXT_PRICES` unless `gemini_prices` is given. `gemini:<model>:<level>` sets its thinking level (minimal to
      xhigh, named `<model>:<level>`); without one it thinks at its default, as the runs use it;
    - `vllm:<model-id>@<base-url>`, an OpenAI-compatible vLLM server, where `vllm:<model-id>` alone means one of
      `VLLM_ENDPOINTS`; these cost nothing per token.

    Effort, prompt caching and batches are Claude's own, so the other models are always called directly, at their
    default reasoning, and read a cached prompt as the plain text it is.
    """
    from tasks.audit.llm import TEXT_PRICES, BatchClaudeJSON, ClaudeJSON, TextJSONModel

    spec = spec.strip()
    if spec.startswith("gemini:"):
        from swarm.llm import GeminiClient

        model, level = (spec.split(":", 2) + [""])[1:3]
        if level and level not in GEMINI_THINKING:
            raise SystemExit(f"{spec}: unknown Gemini thinking level {level!r} (one of {', '.join(GEMINI_THINKING)})")
        client = GeminiClient(model=model, **({"thinking_level": level} if level else {}))
        prices = gemini_prices or TEXT_PRICES.get(model, (0.0, 0.0))
        out = TextJSONModel(client, family="gemini", prices=prices, max_tokens=GEMINI_MAX_TOKENS)
        if level:
            out.name = f"{model}:{level}"
        return out
    if spec.startswith("vllm:"):
        from swarm.llm import OpenAICompatibleClient

        model, _, url = spec.removeprefix("vllm:").partition("@")
        url = url or VLLM_ENDPOINTS.get(model, "")
        if not model or not url:
            raise SystemExit(f"{spec}: give the server as vllm:<model-id>@<base-url> (known: {', '.join(VLLM_ENDPOINTS)})")
        client = OpenAICompatibleClient(model, base_url=url, provider_label="vllm")
        return TextJSONModel(client, family=_vllm_family(model))
    if batcher is not None:
        return BatchClaudeJSON(spec, batcher=batcher, effort=effort)
    return ClaudeJSON(spec, effort=effort)


def _cmd_plant(args: argparse.Namespace) -> int:
    from tasks.audit.plant import PlantConfig, Planter

    ours = args.recipe == "ours"  # the paper's recipe has no screen and no model checks
    specs = {
        "screen": args.screen_model if ours else "",
        "subject": args.subject_model,
        "edit": args.edit_model,
        "judges": ",".join([args.judge_model] * args.judges + [args.other_judges]),
        "adversaries": args.adversaries if ours else "",
        "solver": args.solver_check if ours else "",
    }
    _require_claude_key([m for v in specs.values() for m in v.split(",")])
    p = _paths(args)
    cfg = PlantConfig(
        run_dir=p["plant"],
        projects_root=p["projects"],
        quota_within=args.quota_within,
        quota_cross=args.quota_cross,
        min_prose_chars=args.min_prose_chars,
        max_attempts_per_project=args.max_attempts,
        budget_usd=args.budget,
        concurrency=args.concurrency,
        file_context_tokens=args.file_context_tokens,
        require_novelty=args.require_novelty and args.novelty and args.recipe == "ours",
        use_novelty=args.novelty and args.recipe == "ours",
        recipe=args.recipe,
        candidates_file=args.candidates_file,
        avoid_runs=tuple(r.strip() for r in args.avoid_runs.split(",") if r.strip()),
        max_added_words=args.max_added_words,
        claim_kind=args.claim_kind,
        near_copy_containment=args.near_copy_containment,
        near_copy_run=args.near_copy_run,
        edit_attempts=args.edit_attempts,
        solver_trials=args.solver_trials,
    )
    gp = _prices(args.gemini_prices)

    def models(role: str, effort: str) -> list[Any]:
        return [_model(m, effort=effort, gemini_prices=gp) for m in specs[role].split(",") if m.strip()]

    planter = Planter(
        cfg,
        subject_model=models("subject", args.subject_effort)[0],
        edit_model=models("edit", args.edit_effort)[0],
        judges=models("judges", args.judge_effort),
        adversaries=models("adversaries", args.adversary_effort),
        solver=next(iter(models("solver", "medium")), None),
        screen_model=next(iter(models("screen", args.screen_effort)), None),
    )
    summary = asyncio.run(planter.run(select_sources(args.projects)))
    print(dump_json_strict(summary, indent=2))
    return 0

def _cmd_judge(args: argparse.Namespace) -> int:
    """Second-family judges on accepted pairs, through the runner's model clients.

    A verdict is written as soon as it is in, and only if every judge answered, so that running the
    step again retries the pairs whose judges failed (a provider error, or a reply that is not the
    JSON asked for) and skips the rest.
    """
    from swarm.llm import GeminiClient, OpenAICompatibleClient
    from tasks.audit.llm import TextJSONModel, Usage, load_env_file
    from tasks.audit.plant import judge_accepted

    load_env_file(Path(".env"))
    p = _paths(args)
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.provider == "gemini":
        client: Any = GeminiClient(model=args.model, api_key=key)  # with no key, Vertex AI through ADC
    else:
        client = OpenAICompatibleClient(model=args.model, api_key=key, base_url=args.base_url, provider_label=args.provider)
    judges = [
        TextJSONModel(client, family=args.provider, prices=(args.price_in, args.price_out), max_tokens=args.max_tokens)
        for _ in range(args.judges)
    ]
    records = _read_jsonl(p["plant"] / "accepted.jsonl")
    out_path = p["plant"] / "judges_second_family.jsonl"
    done = {r["pair_id"] for r in _read_jsonl(out_path)}
    todo = [r for r in records if r["pair_id"] not in done][: args.limit]
    failed: dict[str, list[str]] = {}
    with out_path.open("a", encoding="utf-8") as fh:

        def keep(verdict: dict[str, Any]) -> None:
            errors = [j["error"] for j in verdict["judges"] if j["error"]]
            if errors:
                failed[verdict["pair_id"]] = errors
                return
            fh.write(json.dumps(verdict, ensure_ascii=False) + "\n")
            fh.flush()

        verdicts = asyncio.run(judge_accepted(todo, judges, p["projects"], concurrency=args.concurrency, on_verdict=keep))
    usage = Usage()
    for v in verdicts:
        for j in v["judges"]:
            usage.add(Usage(**j["usage"]))
    kept = [v for v in verdicts if v["pair_id"] not in failed]
    rejected = {
        v["pair_id"]: sorted({k for j in v["judges"] for k, ok in (j["verdict"] or {}).items() if ok is False})
        for v in kept
        if not all(j["accept"] for j in v["judges"])
    }
    summary = {
        "model": args.model,
        "backend": getattr(client, "backend", args.provider),
        "judged": len(kept),
        "accepted": len(kept) - len(rejected),
        "rejected": rejected,
        "failed_will_retry": failed,
        "already_judged": len(done),
        "usage": usage.to_dict(),
    }
    print(dump_json_strict(summary, indent=2))
    return 0


def _cmd_admit(args: argparse.Namespace) -> int:
    from tasks.audit.admit import admit_records
    from tasks.audit.llm import MessageBatcher

    _require_claude_key([args.solver, *(",".join((args.guessers, args.controls, args.see_models)).split(","))])
    p = _paths(args)
    records = _read_jsonl(p["plant"] / "accepted.jsonl")
    if args.projects:
        names = {s.name for s in select_sources(args.projects)}
        records = [r for r in records if r["project"] in names]
    gp = _prices(args.gemini_prices)
    batcher = MessageBatcher(log=lambda msg: print(msg, file=sys.stderr, flush=True)) if args.batch else None

    def model(spec: str, effort: str) -> Any:
        return _model(spec.strip(), effort=effort, gemini_prices=gp, batcher=batcher)

    guessers = [model(m, args.guesser_effort) for m in args.guessers.split(",") if m.strip()]
    controls = [model(m, args.solver_effort) for m in args.controls.split(",") if m.strip()]
    concurrency = args.concurrency or (max(1, len(records)) if args.batch else 4)
    results = asyncio.run(
        admit_records(
            records,
            projects_root=p["projects"],
            out_dir=p["plant"] / "admission",
            solver=model(args.solver, args.solver_effort),
            guessers=guessers,
            controls=controls,
            see_models=[model(m, args.solver_effort) for m in args.see_models.split(",") if m.strip()],
            gate=args.gate,
            trials=args.trials,
            budget_usd=args.budget,
            seed=args.seed,
            concurrency=concurrency,
            results_name=args.admission_file,
            by_model=args.by_model,
        )
    )
    summary = {
        "admission_file": args.admission_file,
        "pairs": len(results),
        "admitted": sum(1 for r in results.values() if r["admitted"]),
        "spent_usd": round(sum(r["usage"]["cost_usd"] for r in results.values()), 4),
        "rejected": {k: r["reasons"] for k, r in results.items() if not r["admitted"]},
    }
    if batcher is not None:
        summary["batches"] = batcher.batch_ids
    print(dump_json_strict(summary, indent=2))
    return 0


def load_plant_records(plant_dir: Path, admission_file: str = "admission.json") -> list[dict[str, Any]]:
    """Accepted pairs with their admission results (from `admission/<admission_file>`) and second-family verdicts attached."""
    records = _read_jsonl(plant_dir / "accepted.jsonl")
    adm_path = plant_dir / "admission" / admission_file
    admission = json.loads(adm_path.read_text()) if adm_path.exists() else {}
    second = {v["pair_id"]: v["judges"] for v in _read_jsonl(plant_dir / "judges_second_family.jsonl")}
    for r in records:
        r["admission"] = admission.get(r["pair_id"])
        if r["pair_id"] in second:
            r["judges"] = list(r["judges"]) + list(second[r["pair_id"]])
            r["second_family_judged"] = True
        else:
            r["second_family_judged"] = False
    return records


def admission_reasons(adm: dict[str, Any], gate: str | None) -> list[str]:
    """Why a pair fails admission, re-gated on `gate` (measured guessers, comma-separated, or 'all') if given."""
    if gate is None:
        return list(adm["reasons"])
    from tasks.audit.admit import admission_failures

    return admission_failures(adm, gate)


def _cmd_freeze(args: argparse.Namespace) -> int:
    from tasks.audit.cut import load_snippets
    from tasks.audit.freeze import adjacent_in_corpus, freeze_instance

    p = _paths(args)
    runs = [r.strip() for r in args.run.split(",") if r.strip()]
    records = []
    for run in runs:  # several runs, e.g. one per claim kind, freeze into one instance with run-prefixed pair ids
        for r in load_plant_records(p["plant"].parent / run, args.admission_file):
            if len(runs) > 1:
                r["pair_id"] = f"{run}/{r['pair_id']}"
            records.append(r)
    sources = select_sources(args.projects)
    names = {s.name for s in sources}
    records = [r for r in records if r["project"] in names]
    order = {proj: [s.id for s in load_snippets(p["projects"], proj)] for proj in sorted({r["project"] for r in records})}
    excluded: dict[str, str] = {}
    keep: list[dict[str, Any]] = []
    for r in records:
        reasons = admission_reasons(r["admission"], args.gate) if r["admission"] is not None else []
        if not all(j["accept"] for j in r["judges"]):
            excluded[r["pair_id"]] = "rejected by a judge"
        elif r["admission"] is None and not args.allow_unadmitted:
            excluded[r["pair_id"]] = "not yet admitted"
        elif reasons:
            excluded[r["pair_id"]] = "failed admission: " + "; ".join(reasons)
        elif adjacent_in_corpus(order[r["project"]], r["edited_source"], r["partner_source"]):
            excluded[r["pair_id"]] = "halves adjacent in corpus order"
        else:
            keep.append(r)
    families = sorted({j["family"] for r in keep for j in r["judges"]})
    notes = {
        "plant_run": ",".join(str(p["plant"].parent / run) for run in runs),
        "judges": {
            "families": families,
            "second_family": "done"
            if keep and all(r["second_family_judged"] or len({j["family"] for j in r["judges"]}) >= 2 for r in keep)
            else "pending",
        },
        "admission": {
            "file": args.admission_file,
            "done": bool(keep) and all(r["admission"] is not None for r in keep),
            "gate": args.gate or "as admitted",
            "models": sorted({json.dumps(r["admission"]["models"], sort_keys=True) for r in keep if r["admission"]}),
        },
        "excluded": excluded,
    }
    manifest = freeze_instance(
        name=args.name,
        records=keep,
        sources=sources,
        projects_root=p["projects"],
        out_root=p["frozen"],
        level=args.level,
        pairs_per_project=args.pairs_per_project,
        seed=args.seed,
        notes=notes,
    )
    print(dump_json_strict({k: manifest[k] for k in ("name", "corpus_hash", "counts", "dropped", "judges", "admission", "baselines")}, indent=2))
    return 0


def _cmd_baselines(args: argparse.Namespace) -> int:
    from tasks.audit.scoring import constant_baselines
    from tasks.audit.task import ContradictionAuditTask

    task = ContradictionAuditTask.from_frozen(args.instance)
    counts = [int(x) for x in args.reports.split(",") if x.strip()]
    out = constant_baselines(task.num_snippets, [p.key for p in task.pairs], report_counts=counts)
    print(dump_json_strict({"instance": task.name, "num_snippets": task.num_snippets, "num_pairs": len(task.pairs), "baselines": out}, indent=2))
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    p = _paths(args)
    attempts = _read_jsonl(p["plant"] / "attempts.jsonl")
    records = load_plant_records(p["plant"], args.admission_file)
    by_proj: dict[str, Any] = {}
    for a in attempts:
        d = by_proj.setdefault(a["project"], {"attempts": 0, "stages": Counter(), "cost_usd": 0.0})
        d["attempts"] += 1
        d["stages"][f"{a['stage']}:{'accepted' if a['accepted'] else 'rejected'}"] += 1
        d["cost_usd"] += a["usage"]["cost_usd"]
    for d in by_proj.values():
        d["stages"] = dict(d["stages"])
        d["cost_usd"] = round(d["cost_usd"], 4)
    out = {
        "plant_dir": str(p["plant"]),
        "spent_usd": round(sum(a["usage"]["cost_usd"] for a in attempts), 4),
        "projects": by_proj,
        "accepted": {
            proj: dict(Counter(r["kind"] for r in records if r["project"] == proj)) for proj in sorted({r["project"] for r in records})
        },
        "admitted": sum(1 for r in records if r["admission"] and r["admission"]["admitted"]),
        "admission_spent_usd": round(sum(r["admission"]["usage"]["cost_usd"] for r in records if r["admission"]), 4),
    }
    print(dump_json_strict(out, indent=2))
    return 0


def add_audit_parser(sub: argparse._SubParsersAction) -> None:
    """Register `scalemas audit <step>` on the main CLI."""
    p_audit = sub.add_parser("audit", help="Build the contradiction audit (fetch, cut, propose, plant, admit, freeze).")
    steps = p_audit.add_subparsers(dest="audit_step", required=True)

    def step(name: str, help_text: str, fn: Any) -> argparse.ArgumentParser:
        sp = steps.add_parser(name, help=help_text)
        sp.add_argument("--data-dir", default="data/audit")
        sp.set_defaults(audit_func=fn)
        return sp

    for name, fn, help_text in (
        ("fetch", _cmd_fetch, "Clone each project's documentation at its pinned commit."),
        ("cut", _cmd_cut, "Filter files and pack paragraphs into snippets."),
        ("propose", _cmd_propose, "Candidate pairs from shared rare terms."),
    ):
        sp = step(name, help_text, fn)
        sp.add_argument("--projects", default="all", help="Comma-separated project names, or 'all'.")
        if name == "cut":
            sp.add_argument("--target-tokens", type=int, default=1024)
        if name == "propose":
            sp.add_argument("--max-df", type=int, default=8)
            sp.add_argument("--seed", type=int, default=0)
            sp.add_argument("--min-gap", type=int, default=3, help="Least distance in snippets between two halves in one file.")
            sp.add_argument(
                "--novelty",
                action=argparse.BooleanOptionalAction,
                default=True,
                help="Edit only prose written after the cutoff of `scalemas audit novelty` (default on).",
            )
            sp.add_argument("--min-novel-chars", type=int, default=120, help="Least new prose in a snippet to be edited.")
            sp.add_argument("--candidates-file", default="candidates.jsonl", help="Where in each project's directory to write them.")

    sp = step("novelty", "Mark prose written after a cutoff date, absent from a snapshot of that date.", _cmd_novelty)
    sp.add_argument("--projects", default="all", help="Comma-separated project names, or 'all'.")
    sp.add_argument("--cutoff", default="2026-07-01", help="YYYY-MM-DD; after the training data of the models we run.")

    sp = step("plant", "Plant contradictions (model calls; capped by --budget).", _cmd_plant)
    sp.add_argument("--run", required=True, help="Name of the plant run (its state lives in data/audit/plant/<run>).")
    sp.add_argument("--projects", default="all")
    sp.add_argument("--quota-within", type=int, default=6)
    sp.add_argument("--quota-cross", type=int, default=6)
    sp.add_argument("--min-prose-chars", type=int, default=300)
    sp.add_argument("--max-attempts", type=int, default=None, help="Cap on candidates visited per project.")
    sp.add_argument("--budget", type=float, default=5.0, help="Stop launching attempts once this many USD are spent.")
    sp.add_argument("--concurrency", type=int, default=6)
    sp.add_argument("--file-context-tokens", type=int, default=3000)
    sp.add_argument(
        "--screen-model",
        default="claude-haiku-5-5",
        help="A cheap model shown only the two snippets, which skips pairs it is sure share no subject before the "
        "subject step; empty for none.",
    )
    sp.add_argument(
        "--screen-effort", default="medium", help="At low effort the screen dropped 9%% of the pairs with a subject, against 3%% at medium."
    )
    sp.add_argument(
        "--subject-model",
        default=EDITOR,
        help="Model spec (see `_model`): a Claude id, gemini:<model>[:<thinking level>], or vllm:<model-id>[@<base-url>]. "
        "Run at low effort (--subject-effort), since naming shared subjects is easy and the step runs on most candidates.",
    )
    sp.add_argument("--subject-effort", default="low", help="Claude's effort; a Gemini model's thinking level is in its spec.")
    sp.add_argument("--edit-model", default=EDITOR)
    sp.add_argument("--edit-effort", default="high")
    sp.add_argument("--judge-model", default="claude-opus-5-5")
    sp.add_argument("--judge-effort", default="medium")
    sp.add_argument("--judges", type=int, default=2, help="Number of independent judges of --judge-model.")
    sp.add_argument(
        "--other-judges",
        default="gemini:gemini-3.8-flash,gemini:gemini-3.8-flash",
        help="Judges from another family, comma-separated specs; empty for none.",
    )
    sp.add_argument(
        "--gemini-prices",
        default="",
        help="USD per million input and output tokens for every Gemini model, as in,out; by default each model's own "
        "from tasks.audit.llm.TEXT_PRICES (third-party listings, unverified).",
    )
    sp.add_argument(
        "--novelty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use novelty.json where it exists, so that edits stay inside new sentences (default on).",
    )
    sp.add_argument("--candidates-file", default="candidates.jsonl", help="Candidates file in each project's directory.")
    sp.add_argument("--avoid-runs", default="", help="Other plant runs whose snippets this run must not reuse, comma-separated.")
    sp.add_argument(
        "--require-novelty",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Edit only prose written after the novelty cutoff (default on).",
    )
    sp.add_argument("--max-added-words", type=int, default=12, help="Most words an edit may add on balance.")
    sp.add_argument(
        "--near-copy-containment",
        type=float,
        default=0.6,
        help="Reject an edit whose sentence shares this share of word trigrams with the other snippet (above 1 turns it off).",
    )
    sp.add_argument("--near-copy-run", type=int, default=8, help="Reject an edit sharing a run of this many words with the other snippet.")
    sp.add_argument(
        "--recipe",
        choices=["ours", "paper"],
        default="ours",
        help="paper: the paper's edit instruction and judge criteria as a baseline, with no novelty, wording, or model checks.",
    )
    sp.add_argument(
        "--claim-kind",
        choices=["any", "value", "behavior"],
        default="any",
        help="Which kind of claim the editor must change: any, a value, or a behavior.",
    )
    sp.add_argument("--edit-attempts", type=int, default=3, help="Edits tried per candidate, each with feedback.")
    sp.add_argument(
        "--adversaries",
        default="gemini:gemini-3.8-flash,claude-sonnet-5,claude-opus-5-5",
        help="Models that each read an edited snippet alone before the judges, cheapest first; empty for none.",
    )
    sp.add_argument("--adversary-effort", default="medium")
    sp.add_argument(
        "--solver-check",
        default=FLOOR_MODEL,
        help="The weakest model, which must report the pair when shown both snippets, before the judges.",
    )
    sp.add_argument(
        "--solver-trials",
        type=int,
        default=1,
        help="Readings by the solver check, every one of which must report the pair. More readings of a free model "
        "cost nothing and turn away edits it sees only sometimes, which admission (8 of 10) would reject after the "
        "paid checks and judges.",
    )


    sp = step("judge", "Judges from a second model family on accepted pairs.", _cmd_judge)
    sp.add_argument("--run", required=True)
    sp.add_argument("--provider", choices=["openai", "openai_compatible", "gemini"], required=True)
    sp.add_argument("--model", required=True)
    sp.add_argument("--base-url", default=None)
    sp.add_argument(
        "--api-key-env",
        default=None,
        help="Env var holding the key. For Gemini with no key, Vertex AI is used through Application Default "
        "Credentials, in GOOGLE_CLOUD_PROJECT and GOOGLE_CLOUD_LOCATION (default global).",
    )
    sp.add_argument("--judges", type=int, default=2)
    sp.add_argument("--max-tokens", type=int, default=32768, help="Output cap per call, thinking included.")
    sp.add_argument("--concurrency", type=int, default=6, help="Pairs judged at once.")
    sp.add_argument("--limit", type=int, default=None, help="Judge at most this many pairs not yet judged.")
    sp.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens (0 if unknown).")
    sp.add_argument("--price-out", type=float, default=0.0, help="USD per million output tokens, thinking included.")

    sp = step("admit", "Admission trials: solvable, not guessable, unedited pair not reported.", _cmd_admit)
    sp.add_argument("--run", required=True)
    sp.add_argument("--projects", default="all")
    sp.add_argument("--solver", default=FLOOR_MODEL, help="Weakest agent model we run (solvability, unedited control).")
    sp.add_argument("--solver-effort", default="medium")
    sp.add_argument(
        "--guessers",
        default=",".join(BAR_MODELS),
        help="Models whose guess rate is measured, comma-separated (the agent models the runs will use). Admission "
        "stops at the first that guesses the edit, so list them cheapest first with --by-model, or likeliest to "
        "guess first without it.",
    )
    sp.add_argument(
        "--gate",
        default="all",
        help="Guessers whose rates decide admission: 'all', or comma-separated model names.",
    )
    sp.add_argument(
        "--controls",
        default="claude-opus-5-5",
        help="Models that also run the unedited pair, besides the solver, comma-separated; empty for none.",
    )
    sp.add_argument(
        "--see-models",
        default="",
        help="Models that also run the edited pair once a pair is admitted, to record which models can see it; comma-separated.",
    )
    sp.add_argument(
        "--gemini-prices",
        default="",
        help="USD per million input and output tokens for every Gemini model, as in,out; by default each model's own "
        "from tasks.audit.llm.TEXT_PRICES.",
    )
    sp.add_argument("--guesser-effort", default="medium")
    sp.add_argument("--trials", type=int, default=10)
    sp.add_argument("--budget", type=float, default=5.0)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Pairs admitted at once (default 4, or every pair with --batch). The budget is checked as each pair starts.",
    )
    sp.add_argument(
        "--batch",
        action="store_true",
        help="Send Claude's trials through the Message Batches API at half price, many pairs to a batch, which can "
        "take minutes to hours per phase; Gemini and vLLM models are still called directly.",
    )
    sp.add_argument(
        "--by-model",
        action="store_true",
        help="Run each model's conditions together, models in the order they first appear in --guessers, --solver "
        "and --controls, so that cheap models listed first settle most rejections before dear ones are called. By "
        "default every guesser goes first, then the unedited pair, then the edited pair.",
    )
    sp.add_argument(
        "--admission-file",
        default="admission.json",
        help="Results file in the run's admission/ directory, e.g. admission_v2.json for a later bar; its trials go "
        "to the matching trials file (trials_v2.jsonl).",
    )

    sp = step("freeze", "Write a frozen instance from a plant run.", _cmd_freeze)
    sp.add_argument("--run", required=True)
    sp.add_argument("--name", required=True, help="Instance name (written to data/audit/frozen/<name>).")
    sp.add_argument("--projects", default="all")
    sp.add_argument("--level", type=int, default=4, help="Pad each project's planted snippets to level x their number.")
    sp.add_argument("--pairs-per-project", type=int, default=None)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--allow-unadmitted", action="store_true", help="Freeze pairs that have not been through admission.")
    sp.add_argument("--gate", default=None, help="Re-gate admission on another measured guesser (e.g. claude-opus-5-5).")
    sp.add_argument(
        "--admission-file",
        default="admission.json",
        help="Admission results to read in each run's admission/ directory, e.g. admission_v2.json for a later bar.",
    )

    sp = step("baselines", "Constant baselines of a frozen instance.", _cmd_baselines)
    sp.add_argument("instance", type=Path)
    sp.add_argument("--reports", default="10,40", help="Report counts for the random-pairs baseline.")

    sp = step("status", "Summarize a plant run.", _cmd_status)
    sp.add_argument("--run", required=True)
    sp.add_argument("--admission-file", default="admission.json", help="Admission results in the run's admission/ directory.")


def run_audit_command(args: argparse.Namespace) -> int:
    return int(args.audit_func(args))
