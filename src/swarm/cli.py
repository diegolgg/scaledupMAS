"""ScaleMAS CLI runner: experiments, sweeps, dataset prep, replay, STAT 236 analysis & comparisons."""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import re
import sys
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from analysis.compare import compare_runs
from analysis.graphs import export_network_artifacts
from scalemas.io_utils import dump_json_strict
from swarm.llm import (
    AnthropicClient,
    GeminiClient,
    ModelClient,
    OpenAICompatibleClient,
)
from swarm.mock_fixtures import make_mock_policy_for_task
from analysis.network import analyze_run
from scalemas.ranker import VALID_RANKERS, Ranker, build_ranker
from swarm.runner import ScaleMASRunner
from tasks.mock_task import MockInvestigationTask
from tasks.silo_bench import (
    GENERATED_CASES,
    OFFICIAL_CASES,
    OFFICIAL_N_VALUES,
    SiloBenchTask,
    download_silo_bench_case,
)
from scalemas.record import replay
from scalemas.types import (
    RunConfig,
    SubstrateMode,
    TaskAdapter,
)
from swarm.scripted import ScriptedConfig, ScriptedWorld
from analysis.viewer import export_static_site, serve_viewer
from tasks.audit.cli import add_audit_parser, run_audit_command


def _parse_csv_str(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _parse_csv_int(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_json_dict(raw: str | None, *, flag_name: str) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON passed to {flag_name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{flag_name} must be a JSON object, got {type(parsed).__name__}")
    return parsed


def _build_client(
    args: argparse.Namespace,
    *,
    task: TaskAdapter,
    mode: SubstrateMode = SubstrateMode.SHARED,
) -> ModelClient:
    provider = args.provider.strip().lower()
    if provider == "mock":
        return make_mock_policy_for_task(task, mode)

    api_key = os.environ.get(args.api_key_env) if getattr(args, "api_key_env", None) else None
    max_conc = getattr(args, "max_concurrency", 32)
    extra_body = _parse_json_dict(getattr(args, "extra_body", None), flag_name="--extra-body") or None

    if provider in ("openai", "vllm", "sglang", "openai_compatible"):
        base_url = getattr(args, "base_url", None)
        if provider in ("vllm", "sglang") and not base_url:
            raise ValueError(f"Provider '{provider}' requires --base-url (e.g. http://localhost:8000/v1).")
        if not args.model:
            raise ValueError(f"Provider '{provider}' requires --model.")
        return OpenAICompatibleClient(
            model=args.model,
            api_key=api_key,
            base_url=base_url,
            provider_label=provider,
            reasoning_effort=getattr(args, "reasoning_effort", None),
            extra_body=extra_body,
            max_concurrency=max_conc,
        )

    if provider == "anthropic":
        if not args.model:
            raise ValueError("Provider 'anthropic' requires --model (e.g. claude-haiku-5-5).")
        return AnthropicClient(
            model=args.model,
            api_key=api_key,
            effort=getattr(args, "effort", None),
            max_concurrency=max_conc,
        )

    if provider == "gemini":
        if not args.model:
            raise ValueError("Provider 'gemini' requires --model (e.g. gemini-2.5-flash).")
        effort = getattr(args, "reasoning_effort", None)
        return GeminiClient(
            model=args.model,
            api_key=api_key,
            thinking_budget=getattr(args, "thinking_budget", None),
            # --reasoning-effort sets a Gemini model's thinking level, which is otherwise left at its default
            thinking_level=effort if effort in ("minimal", "low", "medium", "high", "xhigh") else None,
            max_concurrency=max_conc,
        )

    raise ValueError(f"Unknown provider '{provider}'. Choose from: mock, openai, vllm, sglang, anthropic, gemini.")


def _resolve_silo_task(args: argparse.Namespace, case_id: str, n: int, seed: int) -> SiloBenchTask:
    source = args.silo_source.strip().lower()
    cache_dir = Path(args.silo_data_dir)
    if source == "generated":
        return SiloBenchTask.from_generated(case_id, n, seed=seed, shard_size=args.silo_shard_size)
    if source == "official":
        return SiloBenchTask.from_official(case_id, n, cache_dir=cache_dir, download=not args.offline)
    # auto: prefer cached official, then downloadable official if N in OFFICIAL_N_VALUES, else generated
    cached = cache_dir / f"{case_id}_n{n}.json"
    if cached.exists():
        return SiloBenchTask.from_official(case_id, n, cache_dir=cache_dir, download=False)
    if not args.offline and n in OFFICIAL_N_VALUES and case_id in OFFICIAL_CASES:
        return SiloBenchTask.from_official(case_id, n, cache_dir=cache_dir, download=True)
    if case_id in GENERATED_CASES:
        return SiloBenchTask.from_generated(case_id, n, seed=seed, shard_size=args.silo_shard_size)
    raise ValueError(
        f"Cannot load Silo-Bench case '{case_id}' for N={n} (offline={args.offline}). "
        f"Official N values are {OFFICIAL_N_VALUES}; offline generated cases are {GENERATED_CASES}."
    )


def _add_audit_args(p_run: argparse.ArgumentParser) -> None:
    """Contradiction-audit selectors for `scalemas run --benchmark audit`."""
    p_run.add_argument(
        "--audit-dir",
        default="data/audit/frozen/audit-v1-x4",
        help="Frozen contradiction-audit instance(s), comma-separated (see `scalemas audit freeze`).",
    )
    p_run.add_argument("--audit-placebo", action="store_true", help="Run on the instance's placebo corpus (nothing planted).")
    p_run.add_argument(
        "--audit-no-publish-hint",
        action="store_true",
        help="Leave out the audit prompt's paragraph on publishing contradictions, so that what agents publish follows "
        "the store's own prompt, as in the paper.",
    )
    p_run.add_argument(
        "--audit-digest-hint",
        action="store_true",
        help="Ask agents to publish a digest of each snippet they read and to search the store for claims on the same "
        "subjects, the sharing that makes agents depend on each other.",
    )
    p_run.add_argument(
        "--audit-shards",
        type=int,
        default=None,
        metavar="S",
        help="Deal the snippets into S shards from the run's seed, the two halves of every planted pair apart. Agent a "
        "holds shard a mod S and can fetch and search only it, so agents find pairs only through the store.",
    )
    p_run.add_argument(
        "--audit-topics",
        default=None,
        metavar="SPEC",
        help="Topic mode: group the projects into topic blocks ('v1', or 'a,b;c;d,e'). Agents hold one block (pure) or "
        "two (mixed), by agent index mod the number of holding sets, a known membership for mixed-membership "
        "estimators. Not with --audit-shards.",
    )
    p_run.add_argument(
        "--audit-mock-policy",
        choices=["scripted", "null", "random"],
        default="scripted",
        help="With --provider mock: scripted swarm, or the constant baselines (report nothing / random pairs).",
    )
    p_run.add_argument("--audit-mock-reports", type=int, default=10, help="Pairs per agent for --audit-mock-policy random.")


def _add_phantomwiki_args(p_run: argparse.ArgumentParser) -> None:
    """PhantomWiki selectors for `scalemas run --benchmark phantomwiki`."""
    p_run.add_argument(
        "--pw-dir",
        default=None,
        help="PhantomWiki instance(s), comma-separated: directories holding articles.json, questions.json and facts.pl.",
    )
    p_run.add_argument(
        "--pw-questions",
        type=int,
        default=100,
        metavar="Q",
        help="Questions every agent gets: a sample spread evenly over templates and, within each, over difficulty.",
    )
    p_run.add_argument(
        "--pw-max-hops",
        type=int,
        default=4,
        metavar="H",
        help="Sample only questions of at most H hops (goals of the Prolog query); 0 for no cap. Depth-20 instances "
        "have questions of up to nine hops, which no agent finishes in 250 actions.",
    )
    p_run.add_argument("--pw-sample-seed", type=int, default=0, help="Seed of the question sample, fixed across runs.")
    p_run.add_argument(
        "--pw-digest-hint",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Ask agents to publish each fact they establish, citing its articles, and to search the store for the "
        "people they work on before reading (on by default).",
    )


def _phantomwiki_label(args: argparse.Namespace, tkey: str) -> str:
    label = f"phantomwiki_{Path(tkey).name}_q{args.pw_questions}"
    label += f"_h{args.pw_max_hops}" if args.pw_max_hops else ""
    label += f"_s{args.pw_sample_seed}" if args.pw_sample_seed else ""
    return label + ("" if args.pw_digest_hint else "_nodigest")


def _build_phantomwiki_task(args: argparse.Namespace, item: dict[str, Any]) -> TaskAdapter:
    from tasks.phantomwiki import PhantomWikiTask

    return PhantomWikiTask.from_dir(
        item["task_key"],
        num_questions=args.pw_questions,
        max_hops=args.pw_max_hops or None,
        sample_seed=args.pw_sample_seed,
        digest_hint=args.pw_digest_hint,
    )


def _audit_task_keys(args: argparse.Namespace) -> list[str]:
    return _parse_csv_str(args.audit_dir)


def _build_audit_task(args: argparse.Namespace, item: dict[str, Any]) -> TaskAdapter:
    from tasks.audit.task import ContradictionAuditTask, parse_topic_blocks

    return ContradictionAuditTask.from_frozen(
        item["task_key"],
        placebo=args.audit_placebo,
        mock_policy=args.audit_mock_policy,
        mock_reports=args.audit_mock_reports,
        shards=args.audit_shards,
        shard_seed=item["seed"],
        publish_hint=not args.audit_no_publish_hint,
        digest_hint=args.audit_digest_hint,
        topic_blocks=parse_topic_blocks(args.audit_topics) if args.audit_topics else None,
    )


async def _cmd_run(args: argparse.Namespace) -> int:
    ns = _parse_csv_int(args.n)
    modes = [SubstrateMode(m) for m in _parse_csv_str(args.mode)]
    ranker_names = _parse_csv_str(args.ranker)
    seeds = _parse_csv_int(args.seeds)
    scripted_params = _parse_json_dict(args.scripted_params, flag_name="--scripted-params")
    ranker_extra = _parse_json_dict(args.ranker_params, flag_name="--ranker-params")

    benchmark = args.benchmark.strip().lower()
    silo_cases: list[str] = []

    if benchmark == "silo":
        silo_cases = _parse_csv_str(args.case)
    elif benchmark == "phantomwiki":
        if not args.pw_dir:
            raise ValueError("--benchmark phantomwiki requires --pw-dir (a PhantomWiki instance directory).")
    elif benchmark not in ("mock", "scripted", "audit"):
        raise ValueError(f"Unknown benchmark '{benchmark}'. Choose from: mock, silo, scripted, audit, phantomwiki.")

    # Build deterministic run plan
    plan: list[dict[str, Any]] = []
    if benchmark == "mock":
        task_keys = _parse_csv_str(args.task_id)
    elif benchmark == "silo":
        task_keys = silo_cases
    elif benchmark == "audit":
        task_keys = _audit_task_keys(args)
    elif benchmark == "phantomwiki":
        task_keys = _parse_csv_str(args.pw_dir)
    else:
        task_keys = [ScriptedWorld(ScriptedConfig(**scripted_params)).task_id]

    # Silo-Bench's single-agent baseline gives one agent the whole input of each size-n instance.
    single_agent = benchmark == "silo" and args.silo_single_agent
    for tkey, n, mode, rname, seed in itertools.product(task_keys, ns, modes, ranker_names, seeds):
        if benchmark == "audit":
            label = f"audit_{Path(tkey).name}" + ("_placebo" if args.audit_placebo else "")
            label += f"_shards{args.audit_shards}" if args.audit_shards is not None else ""
            if args.audit_topics:
                from tasks.audit.task import parse_topic_blocks

                label += f"_topics{len(parse_topic_blocks(args.audit_topics))}"
            label += "_nohint" if args.audit_no_publish_hint else ""
            label += "_digest" if args.audit_digest_hint else ""
        elif benchmark == "phantomwiki":
            label = _phantomwiki_label(args, tkey)
        elif benchmark == "scripted":
            label = tkey
        else:
            label = f"{benchmark}_{tkey}" + (f"_n{n}_single" if single_agent else "")
        safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", label)
        num_agents = 1 if single_agent else n
        single_run = len(task_keys) == len(ns) == len(modes) == len(ranker_names) == len(seeds) == 1
        run_id = args.run_id if (args.run_id and single_run) else f"{safe_key}_N{num_agents}_{mode.value}_{rname}_s{seed}"
        plan.append(
            {
                "benchmark": benchmark,
                "task_key": tkey,
                "n": n,
                "num_agents": num_agents,
                "mode": mode,
                "ranker": rname,
                "seed": seed,
                "run_id": run_id,
            }
        )

    if args.dry_run:
        print(
            dump_json_strict(
                {
                    "dry_run": True,
                    "experiment": args.experiment,
                    "num_runs": len(plan),
                    "runs": [
                        {k: (v.value if hasattr(v, "value") else v) for k, v in item.items()}
                        for item in plan
                    ],
                },
                indent=2,
            )
        )
        return 0

    runs_root = Path(args.runs_root)
    summary_path = runs_root / args.experiment / "sweep_summary.jsonl"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    completed = 0
    skipped = 0
    for item in plan:
        run_dir = runs_root / args.experiment / item["run_id"]
        if args.skip_completed and (run_dir / "eval.json").exists():
            print(f"[skip] {item['run_id']} (eval.json already exists)", file=sys.stderr)
            skipped += 1
            continue
        resume = False
        if args.resume and (run_dir / "manifest.json").exists():
            status = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")).get("status")
            if status == "completed":
                print(f"[skip] {item['run_id']} (already completed)", file=sys.stderr)
                skipped += 1
                continue
            resume = True

        if benchmark == "scripted":
            task: TaskAdapter = ScriptedWorld(ScriptedConfig(**scripted_params))
        elif benchmark == "mock":
            task = MockInvestigationTask(task_id=item["task_key"])
        elif benchmark == "silo":
            task = _resolve_silo_task(args, item["task_key"], item["n"], item["seed"])
            if single_agent:
                task = SiloBenchTask.single_agent(task)
        elif benchmark == "audit":
            task = _build_audit_task(args, item)
        else:
            task = _build_phantomwiki_task(args, item)

        ranker = build_ranker(
            item["ranker"],
            alpha=args.alpha,
            gamma=args.gamma,
            s0=args.s0,
            seed=item["seed"],
            allow_self_citation_weight=not args.no_self_citation_weight,
            extra_params=ranker_extra,
        )
        scripted = isinstance(task, ScriptedWorld)
        client = None if scripted else _build_client(args, task=task, mode=item["mode"])
        cfg = RunConfig(
            experiment=args.experiment,
            run_id=item["run_id"],
            num_agents=item["num_agents"],
            seed=item["seed"],
            substrate_mode=item["mode"],
            search_k=args.search_k,
            visit_k=args.visit_k,
            max_message_tokens=args.max_message_tokens,
            alpha=args.alpha,
            gamma=args.gamma,
            s0=args.s0,
            allow_self_citation_weight=not args.no_self_citation_weight,
            ranker_params=ranker_extra,
            # a scripted agent takes three actions a step, so its budget is set by the steps
            max_actions_per_agent=3 * args.max_steps + 1 if scripted else args.max_actions,
            max_steps=args.max_steps,
            publish_final_answer=not scripted,
            cap_final_answer=not args.uncapped_final_answer,
            enable_summarization=not args.no_summarization,
            temperature=args.temperature,
            max_generation_tokens=args.max_gen_tokens,
            max_concurrent_llm_calls=args.max_concurrency,
            dropout_prob=args.dropout,
            num_failing_agents=args.failing_agents,
            overwrite_run_dir=args.overwrite,
            fsync_trace=args.fsync_trace,
            gzip_record=args.gzip_record,
        )

        runner = ScaleMASRunner(
            task=task,
            config=cfg,
            client=client,
            make_agent=task.make_agent if scripted else None,
            ranker=ranker,
            runs_root=runs_root,
            resume=resume,
        )
        result = await runner.run()
        completed += 1

        replay_ok: bool | None = None
        if args.verify_replay:
            ver = replay(result.run_dir, keep_weights=False)
            replay_ok = ver.exact
            if not ver.exact:
                raise RuntimeError(f"Replay verification failed for {result.run_id}: {ver.mismatches[:3]}")

        net_summary: dict[str, Any] | None = None
        if args.analyze:
            analysis = analyze_run(result.run_dir, save=True, seed=cfg.seed)
            net_summary = analysis["graph_summary"]
        elif args.export_network:
            arts = export_network_artifacts(result.run_dir, save=True)
            net_summary = arts.summary

        rec = {
            "run_id": result.run_id,
            "run_dir": str(result.run_dir),
            "benchmark": task.benchmark_name,
            "task_id": task.task_id,
            "num_agents": cfg.num_agents,
            "substrate_mode": cfg.substrate_mode.value,
            "ranker": ranker.name,
            "seed": cfg.seed,
            "provider": client.provider_name if client is not None else "scripted",
            "model": client.model_name if client is not None else "scripted",
            "steps_executed": result.steps_executed,
            "num_messages": len(result.messages),
            "usage_total": (result.usage_main + result.usage_summarization).to_dict(),
            "evaluation": result.evaluation,
            "replay_exact_match": replay_ok,
            "network_summary": net_summary,
        }
        with summary_path.open("a", encoding="utf-8") as fh:
            fh.write(dump_json_strict(rec, ensure_ascii=False) + "\n")
        print(
            dump_json_strict(
                {
                    "run_id": result.run_id,
                    "num_messages": len(result.messages),
                    "steps": result.steps_executed,
                    "evaluation_headline": {
                        k: v
                        for k, v in result.evaluation.items()
                        if k
                        in (
                            "pass_at_n",
                            "mean_accuracy",
                            "success_rate",
                            "partial_correctness",
                            "unanimous_success",
                            "majority_right",
                            "found_exact",
                            "found_relaxed",
                            "false_report_share",
                            "mean_f1",
                        )
                    },
                    "replay_exact_match": replay_ok,
                }
            )
        )

    print(
        dump_json_strict({"completed": completed, "skipped": skipped, "summary_path": str(summary_path)}),
        file=sys.stderr,
    )
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    bench = args.benchmark.strip().lower()
    if bench == "silo":
        cases = _parse_csv_str(args.cases)
        ns = _parse_csv_int(args.n)
        out_dir = Path(args.data_dir or "data/silo_bench")
        downloaded = []
        for cid in cases:
            for n in ns:
                p = download_silo_bench_case(cid, n, cache_dir=out_dir, force=args.force)
                downloaded.append(str(p))
        print(dump_json_strict({"cache_dir": str(out_dir), "files": downloaded}, indent=2))
        return 0

    raise ValueError(f"Unknown prepare benchmark '{bench}'. Choose from: silo.")


def _cmd_replay(args: argparse.Namespace) -> int:
    ranker: Ranker | None = None
    if args.ranker != "original":
        ranker = build_ranker(
            args.ranker,
            alpha=args.alpha,
            gamma=args.gamma,
            s0=args.s0,
            seed=args.seed,
            allow_self_citation_weight=not args.no_self_citation_weight,
            extra_params=_parse_json_dict(args.ranker_params, flag_name="--ranker-params"),
        )
    ver = replay(args.run_dir, ranker=ranker, keep_weights=False)
    payload = {
        "run_dir": str(args.run_dir),
        "ranker": ver.ranker_name,
        "exact_match": ver.exact,
        "num_messages": ver.num_messages,
        "num_searches": ver.num_searches,
        "num_rank_changes": ver.num_rank_changes,
        "num_top1_changes": ver.num_top1_changes,
        "rank_displacement_rate": round(ver.rank_displacement_rate, 6),
        "mismatch_details": list(ver.mismatches),
    }
    print(dump_json_strict(payload, indent=2))
    if args.ranker == "original" and not ver.exact:
        return 1
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    arts = export_network_artifacts(args.run_dir, save=not args.no_save)
    print(
        dump_json_strict(
            {
                "run_dir": str(args.run_dir),
                "saved": not args.no_save,
                "agent_ids": list(arts.agent_ids),
                "summary": arts.summary,
            },
            indent=2,
        )
    )
    return 0


def _cmd_analyze(args: argparse.Namespace) -> int:
    report = analyze_run(
        args.run_dir,
        num_communities=args.num_communities,
        num_topics=args.num_topics,
        save=not args.no_save,
        seed=args.seed,
    )
    print(dump_json_strict(report, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    pair_on = _parse_csv_str(args.pair_on) if args.pair_on else ()
    report = compare_runs(
        args.runs_root,
        group_by=args.group_by,
        pair_on=pair_on,
        recompute_analysis=args.recompute,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    summary = {
        "num_runs": report["num_runs"],
        "group_by": report["group_by"],
        "groups": report["groups"],
        "num_metrics": len(report["metrics"]),
        "num_pairwise_tests": len(report["pairwise_tests"]),
        "num_scaling_trends": len(report["scaling_trends"]),
        "out_dir": str(args.out_dir) if args.out_dir else None,
    }
    print(dump_json_strict(summary, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    serve_viewer(args.runs_roots or [Path("runs")], host=args.host, port=args.port, curated=args.command == "browse")
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    res = export_static_site(args.runs_root, args.out_dir)
    print(dump_json_strict(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scalemas",
        description="ScaleMAS experiment runner, benchmark prep, deterministic replay, and STAT 236 analysis.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    p_run = sub.add_parser("run", help="Run a single ScaleMAS experiment or parameter sweep.")
    p_run.add_argument(
        "--benchmark", choices=["mock", "silo", "scripted", "audit", "phantomwiki"], required=True
    )
    p_run.add_argument("--experiment", default="default")
    p_run.add_argument("--runs-root", default="runs")
    p_run.add_argument("--run-id", default=None)

    # Task selectors
    p_run.add_argument("--task-id", default="mock_0", help="Mock task ID(s), comma-separated.")
    p_run.add_argument(
        "--scripted-params",
        default=None,
        help="Scripted world and rule as a JSON object of ScriptedConfig fields, e.g. '{\"questions\": 128, \"p_cite_wrong\": 0.05}'.",
    )

    p_run.add_argument("--case", default="I-01", help="Silo-Bench case ID(s), comma-separated (e.g. I-01,II-11,III-21).")
    p_run.add_argument("--silo-source", choices=["auto", "official", "generated"], default="auto")
    p_run.add_argument("--silo-data-dir", default="data/silo_bench")
    p_run.add_argument("--silo-shard-size", type=int, default=8)
    p_run.add_argument(
        "--silo-single-agent",
        action="store_true",
        help="Silo-Bench's baseline: for each --n, one agent holding that instance's whole input (run with --mode none).",
    )
    p_run.add_argument("--offline", action="store_true", help="Never attempt network download for Silo-Bench JSONs.")

    _add_audit_args(p_run)
    _add_phantomwiki_args(p_run)

    # Sweep axes
    p_run.add_argument("--n", default="4", help="Agent count(s), comma-separated (e.g. 1,2,4,8).")
    p_run.add_argument(
        "--mode",
        default="shared",
        help="Substrate mode(s): shared, private (each agent reads only its own messages, the paper's Table 2), none.",
    )
    p_run.add_argument(
        "--ranker",
        default="scalemas",
        help=f"Ranker(s), comma-separated: {', '.join(VALID_RANKERS)}.",
    )
    p_run.add_argument("--ranker-params", default=None, help="Optional JSON dict of extra ranker hyperparameters.")
    p_run.add_argument("--seeds", default="0", help="Random seed(s), comma-separated.")

    # Model / provider
    p_run.add_argument("--provider", choices=["mock", "openai", "vllm", "sglang", "openai_compatible", "anthropic", "gemini"], default="mock")
    p_run.add_argument("--model", default="")
    p_run.add_argument("--base-url", default=None)
    p_run.add_argument("--api-key-env", default=None)
    p_run.add_argument("--temperature", type=float, default=1.0)
    p_run.add_argument("--max-gen-tokens", type=int, default=16384)
    p_run.add_argument("--reasoning-effort", default=None, help="OpenAI-compatible reasoning effort.")
    p_run.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"], help="Claude effort (default: the model's).")
    p_run.add_argument("--thinking-budget", type=int, default=None, help="Gemini thinking budget.")
    p_run.add_argument("--extra-body", default=None, help="JSON dict forwarded via extra_body for vLLM/SGLang.")
    p_run.add_argument("--max-concurrency", type=int, default=32)

    # Substrate & loop params (Table 6 defaults)
    p_run.add_argument("--alpha", type=float, default=0.3)
    p_run.add_argument("--gamma", type=float, default=0.98)
    p_run.add_argument("--s0", type=float, default=0.0)
    p_run.add_argument("--search-k", type=int, default=8)
    p_run.add_argument("--visit-k", type=int, default=8)
    p_run.add_argument("--max-message-tokens", type=int, default=1024)
    p_run.add_argument(
        "--uncapped-final-answer",
        action="store_true",
        help="exempt final answers from --max-message-tokens (for answers that are a whole array, as II-17's)",
    )
    p_run.add_argument("--max-steps", type=int, default=250)
    p_run.add_argument("--max-actions", type=int, default=250)
    p_run.add_argument("--no-summarization", action="store_true")
    p_run.add_argument("--no-self-citation-weight", action="store_true")
    p_run.add_argument("--dropout", type=float, default=0.0)
    p_run.add_argument("--failing-agents", type=int, default=0)

    # Control
    p_run.add_argument("--skip-completed", action="store_true")
    p_run.add_argument("--resume", action="store_true", help="Resume runs that exist and did not complete; skip completed ones.")
    p_run.add_argument("--overwrite", action="store_true", help="Overwrite an existing run directory cleanly.")
    p_run.add_argument("--fsync-trace", action="store_true", help="fsync every trace write for crash-safe large runs.")
    p_run.add_argument("--gzip-record", action="store_true", help="Gzip the record's line files when a run completes.")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--export-network", action="store_true")
    p_run.add_argument("--analyze", action="store_true", help="Run full STAT 236 network + topic + stat analysis after each run.")
    p_run.add_argument("--verify-replay", action="store_true")

    # --- prepare ---
    p_prep = sub.add_parser("prepare", help="Download official Silo-Bench files.")
    p_prep.add_argument("--benchmark", choices=["silo"], required=True)
    p_prep.add_argument("--data-dir", default=None)
    p_prep.add_argument("--cases", default="I-01,I-03,II-11,II-17,III-21,III-23", help="Silo-Bench case IDs.")
    p_prep.add_argument("--n", default="5,10,20", help="Silo-Bench official N values.")
    p_prep.add_argument("--force", action="store_true")

    # --- replay ---
    p_rep = sub.add_parser("replay", help="Replay a run's datastore trace (exact check or counterfactual ranker).")
    p_rep.add_argument("run_dir", type=Path)
    p_rep.add_argument("--ranker", choices=["original", *VALID_RANKERS, "random"], default="original")
    p_rep.add_argument("--ranker-params", default=None)
    p_rep.add_argument("--alpha", type=float, default=0.3)
    p_rep.add_argument("--gamma", type=float, default=0.98)
    p_rep.add_argument("--s0", type=float, default=0.0)
    p_rep.add_argument("--seed", type=int, default=0)
    p_rep.add_argument("--no-self-citation-weight", action="store_true")

    # --- export ---
    p_exp = sub.add_parser("export", help="Export STAT 236 sparse graph matrices, edges, and node tables.")
    p_exp.add_argument("run_dir", type=Path)
    p_exp.add_argument("--no-save", action="store_true")

    # --- analyze ---
    p_an = sub.add_parser("analyze", help="Run full STAT 236 topology, SCORE, Topic-SCORE, drift, and hypothesis tests.")
    p_an.add_argument("run_dir", type=Path)
    p_an.add_argument("--num-communities", type=int, default=None)
    p_an.add_argument("--num-topics", type=int, default=None)
    p_an.add_argument("--seed", type=int, default=0)
    p_an.add_argument("--no-save", action="store_true")

    # --- compare ---
    p_cmp = sub.add_parser("compare", help="Run statistical comparisons across regimes, rankers, and team sizes.")
    p_cmp.add_argument("runs_root", type=Path)
    p_cmp.add_argument("--group-by", default="ranker", help="Column to group runs by (e.g. ranker, regime, num_agents, substrate_mode).")
    p_cmp.add_argument("--pair-on", default="benchmark,task_id,num_agents,substrate_mode,schedule_mode,seed")
    p_cmp.add_argument("--out-dir", type=Path, default=None)
    p_cmp.add_argument("--recompute", action="store_true")
    p_cmp.add_argument("--seed", type=int, default=0)

    # --- serve ---
    p_srv = sub.add_parser("serve", help="Start the localhost run browser over every run in one or more runs directories.")
    p_srv.add_argument("runs_roots", type=Path, nargs="*", help="runs directories (default: runs)")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)

    # --- browse ---
    p_brw = sub.add_parser(
        "browse",
        help="Start the localhost run browser over the final-quality runs of the audit, PhantomWiki and Silo-Bench "
        "(grid_*, loop4-9, pw_*, silo_* with an eval.json; see analysis/browser.py).",
    )
    p_brw.add_argument("runs_roots", type=Path, nargs="*", help="runs directories to search (default: runs)")
    p_brw.add_argument("--host", default="127.0.0.1")
    p_brw.add_argument("--port", type=int, default=8765)

    # --- bundle ---
    p_bnd = sub.add_parser("bundle", help="Export a self-contained static viewer bundle (for the project webpage).")
    p_bnd.add_argument("runs_root", type=Path)
    p_bnd.add_argument("--out-dir", type=Path, required=True)

    # --- audit (build steps of the contradiction audit) ---
    add_audit_parser(sub)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        return asyncio.run(_cmd_run(args))
    if args.command == "prepare":
        return _cmd_prepare(args)
    if args.command == "replay":
        return _cmd_replay(args)
    if args.command == "export":
        return _cmd_export(args)
    if args.command == "analyze":
        return _cmd_analyze(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command in ("serve", "browse"):
        return _cmd_serve(args)
    if args.command == "bundle":
        return _cmd_bundle(args)
    if args.command == "audit":
        return run_audit_command(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
