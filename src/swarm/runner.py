"""The clock: steps, the order of agents within a step, applying each action, and writing the record.

In each step every active agent decides its actions at once (for a model, one call), and then the actions are
applied one agent at a time in an order drawn from the seed. A run is therefore a function of its seed and the
model outputs, which is what makes replay exact and lets a crashed run resume by running again with the recorded
outputs in place of the model.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, UTC
from pathlib import Path
from typing import Any
from collections.abc import Callable

from scalemas.io_utils import write_json_atomic
from scalemas.prompts import (
    NO_SUBSTRATE_SYSTEM_PROMPT,
    SCALEMAS_SUBSTRATE_PROMPT,
    submit_answer_tool_spec,
    substrate_tool_specs,
)
from scalemas.ranker import Ranker, ScaleMASRanker
from scalemas.record import (
    RecordWriter,
    ResumePoint,
    check_resumed_prefix,
    drop_prev,
    dropout_draw,
    resume_point,
    step_order,
)
from scalemas.substrate import Datastore, parse_message_address
from scalemas.types import (
    AgentSubmission,
    Message,
    RunConfig,
    SubstrateMode,
    TaskAdapter,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from swarm.agents import Agent, ModelAgent, Outcome, Plan, ResumeMismatch
from swarm.llm import ModelClient

log = logging.getLogger(__name__)

STORE_TOOLS = frozenset({"publish_message", "search_datastore", "visit_messages"})

# Builds a fixed-rule agent: (index, store, run seed) -> Agent
AgentFactory = Callable[[int, Datastore, int], Agent]


def task_instructions(task: TaskAdapter, mode: SubstrateMode, agent_id: str, index: int, num_agents: int, seed: int) -> str:
    """An agent's task prompt: the task's own, or with no store its `agent_instructions_without_store` where it has one."""
    instructions = task.agent_instructions
    if mode == SubstrateMode.NONE:
        instructions = getattr(task, "agent_instructions_without_store", instructions)
    return instructions(agent_id, index, num_agents, seed)


def _as_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (list, dict)):
        return json.dumps(val, ensure_ascii=False)
    return str(val)


@dataclass(frozen=True)
class RunResult:
    run_id: str
    run_dir: Path
    config: RunConfig
    submissions: dict[str, AgentSubmission]
    messages: tuple[Message, ...]
    evaluation: dict[str, Any]
    usage_main: TokenUsage
    usage_summarization: TokenUsage
    steps_executed: int
    agent_statuses: dict[str, str]


class ScaleMASRunner:
    """Runs N agents, backed by a model or by a fixed rule, over one store, and writes the run record."""

    def __init__(
        self,
        *,
        task: TaskAdapter,
        config: RunConfig,
        client: ModelClient | None = None,
        make_agent: AgentFactory | None = None,
        ranker: Ranker | None = None,
        runs_root: Path | str = "runs",
        resume: bool = False,
    ) -> None:
        if (client is None) == (make_agent is None):
            raise ValueError("Give exactly one of `client` (model-backed agents) or `make_agent` (scripted agents).")
        required = getattr(client, "required_temperature", None)
        if required is not None and config.temperature != required:
            raise ValueError(f"{client.provider_name} models take only temperature {required}, not {config.temperature}.")
        self.task = task
        self.config = config
        self.client = client
        self.make_agent = make_agent
        self.ranker: Ranker = ranker if ranker is not None else ScaleMASRanker(
            alpha=config.alpha,
            gamma=config.gamma,
            s0=config.s0,
            allow_self_citation_weight=config.allow_self_citation_weight,
        )
        self.runs_root = Path(runs_root)
        self.run_id = config.run_id or self._default_run_id()
        self.run_dir = self.runs_root / config.experiment / self.run_id
        self.resume = resume
        self.store = Datastore(
            ranker=self.ranker,
            search_k=config.search_k,
            visit_k=config.visit_k,
            max_citers_shown=config.max_citers_shown,
            max_refs=config.max_refs,
            max_message_tokens=config.max_message_tokens,
            runners_up=config.runners_up,
            bm25_k1=config.bm25_k1,
            bm25_b=config.bm25_b,
            private=config.substrate_mode == SubstrateMode.PRIVATE,
            enforce_seen_refs=config.enforce_seen_refs,
            require_rationale_substance=config.require_rationale_substance,
            resource_validator=task.validate_resource_ref,
            publish_validator=task.validate_publish,
            message_tagger=task.tag_message,
        )
        self._task_tools = {t.name for t in task.tool_specs()}
        self._sem = asyncio.Semaphore(config.max_concurrent_llm_calls)

    def _default_run_id(self) -> str:
        ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        safe_task = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.task.task_id)
        return f"{safe_task}_N{self.config.num_agents}_{self.config.substrate_mode.value}_{self.ranker.name}_s{self.config.seed}_{ts}"

    # ----- setting up -----

    def _tools(self) -> tuple[ToolSpec, ...]:
        """One tool list for every call, the final turn included, since changing it would invalidate earlier thinking."""
        cfg = self.config
        has_store = cfg.substrate_mode != SubstrateMode.NONE
        tools: list[ToolSpec] = []
        if has_store:
            tools.extend(substrate_tool_specs(search_k=cfg.search_k, visit_k=cfg.visit_k, max_refs=cfg.max_refs))
        tools.extend(self.task.tool_specs())
        tools.append(submit_answer_tool_spec(require_refs=has_store, max_refs=cfg.max_refs))
        return tuple(tools)

    def _init_agents(self, point: ResumePoint | None) -> list[Agent]:
        cfg = self.config
        recorded: dict[int, list[dict[str, Any]]] = {}
        for rec in point.outputs if point is not None else ():
            recorded.setdefault(int(rec["agent"]), []).append(rec)
        # A private store keeps the paper's prompt, so that the ablation changes only what the store shows.
        system_prompt = SCALEMAS_SUBSTRATE_PROMPT if cfg.substrate_mode != SubstrateMode.NONE else NO_SUBSTRATE_SYSTEM_PROMPT
        tools = self._tools()
        fail_from = cfg.num_agents - cfg.num_failing_agents
        agents: list[Agent] = []
        for i in range(cfg.num_agents):
            aid = f"agent_{i}"
            self.store.register_agent(aid, initial_resources=self.task.initial_seen_resources(aid, i, cfg.num_agents, cfg.seed))
            if self.make_agent is not None:
                agent = self.make_agent(i, self.store, cfg.seed)
            else:
                assert self.client is not None
                agent = ModelAgent(
                    i,
                    client=self.client,
                    config=cfg,
                    system_prompt=system_prompt,
                    user_prompt=task_instructions(self.task, cfg.substrate_mode, aid, i, cfg.num_agents, cfg.seed),
                    tools=tools,
                    semaphore=self._sem,
                    recorded=recorded.get(i, ()),
                )
            if i >= fail_from:  # an injected crash failure (the paper's Fig. 11): never acts
                agent.done = True
                agent.status = "permanently_failed"
            agents.append(agent)
        return agents

    def _manifest(self, point: ResumePoint | None) -> dict[str, Any]:
        if self.client is not None:
            agents = {"kind": "model", "model": self.client.model_name, "provider": self.client.provider_name}
            settings = getattr(self.client, "settings", None)
            if settings:
                agents["settings"] = dict(settings)
        else:
            agents = {"kind": "scripted"}
        manifest: dict[str, Any] = {
            "run_id": self.run_id,
            "config": self.config.to_dict(),
            "ranker": self.ranker.params(),
            "task": {"benchmark": self.task.benchmark_name, "task_id": self.task.task_id, "metadata": self.task.metadata()},
            "agents": agents,
        }
        if point is not None:
            resumes = list(point.manifest.get("resumes", []))
            resumes.append({"steps_done": point.steps_done, "at_utc": datetime.now(UTC).isoformat()})
            manifest["resumes"] = resumes
        return manifest

    # ----- one step -----

    async def _step(self, step: int, agents: list[Agent], writer: RecordWriter, *, final: bool) -> None:
        cfg = self.config
        active = [a for a in agents if not a.done]
        dropped: set[int] = set()
        if not final and cfg.dropout_prob > 0.0:
            dropped = {a.index for a in active if dropout_draw(cfg.seed, step, a.index) < cfg.dropout_prob}
        acting = [a for a in active if a.index not in dropped]
        order = step_order(cfg.seed, step, [a.index for a in acting])
        writer.step(step, order, sorted(dropped), final=final)
        if not final:
            hook = getattr(self.task, "on_step_start", None)
            event = hook(step) if callable(hook) else None
            if event:
                writer.event(step, event)

        budget = cfg.max_actions_per_agent
        plans = await asyncio.gather(*(a.act(step, final=final or a.actions >= budget) for a in acting))
        for plan in plans:
            for out in plan.outputs:
                writer.output(out)
        writer.flush()  # the model's work for this step is on disk before any of it is applied

        by_index = {a.index: (a, plan) for a, plan in zip(acting, plans)}
        for idx in order:
            agent, plan = by_index[idx]
            if plan.final:
                await self._apply_final(agent, plan, step, writer)
            else:
                await self._apply_plan(agent, plan, step, writer)
            agent.end_step(step)

        self.store.end_step(step)
        writer.end(step)
        writer.flush()

    async def _apply_plan(self, agent: Agent, plan: Plan, step: int, writer: RecordWriter) -> None:
        for call in plan.calls:
            if agent.done:
                break
            if agent.actions >= self.config.max_actions_per_agent:
                outcome = self._invalid(agent, call, step, writer, "Over the action budget, so this call was not applied.")
            else:
                agent.actions += 1
                outcome = await self._apply(agent, call, step, writer)
            agent.observe(call, outcome)

    async def _apply_final(self, agent: Agent, plan: Plan, step: int, writer: RecordWriter) -> None:
        """The last turn: apply the first `submit_answer`, and fall back to the turn's text if there is none."""
        call = next((c for c in plan.calls if c.name == "submit_answer"), None)
        if call is not None:
            agent.actions += 1
            agent.observe(call, await self._apply(agent, call, step, writer, forced=plan.forced, must=True))
        if not agent.done and agent.status != "api_error":
            sub = AgentSubmission(
                agent_id=agent.agent_id,
                answer=plan.text.strip(),
                refs=(),
                rationale="Final turn made no submit_answer call; its text is the answer.",
                step=step,
                forced=True,
                fallback=True,
            )
            self._record_submission(agent, sub, step, writer)

    # ----- one action -----

    def _invalid(self, agent: Agent, call: ToolCall, step: int, writer: RecordWriter, error: str) -> Outcome:
        writer.invalid(step, agent.index, call.name, error)
        return Outcome(op="invalid", ok=False, error=error, text=f"ERROR: {error}")

    async def _apply(
        self,
        agent: Agent,
        call: ToolCall,
        step: int,
        writer: RecordWriter,
        *,
        forced: bool = False,
        must: bool = False,
    ) -> Outcome:
        if call.parse_error is not None:
            return self._invalid(agent, call, step, writer, f"Could not parse arguments for `{call.name}`: {call.parse_error}")
        name, args = call.name, call.arguments
        if name in STORE_TOOLS and self.config.substrate_mode == SubstrateMode.NONE:
            return self._invalid(agent, call, step, writer, "Datastore is disabled in this mode.")
        if name == "publish_message":
            return self._publish(agent, call, args, step, writer)
        if name == "search_datastore":
            return self._search(agent, args, step, writer)
        if name == "visit_messages":
            return self._visit(agent, call, args, step, writer)
        if name == "submit_answer":
            return self._submit(agent, call, args, step, writer, forced=forced, must=must)
        if name in self._task_tools:
            return await self._task_tool(agent, name, args, step, writer)
        return self._invalid(agent, call, step, writer, f"Unknown tool `{name}`.")

    def _publish(self, agent: Agent, call: ToolCall, args: dict[str, Any], step: int, writer: RecordWriter) -> Outcome:
        refs = args.get("refs", [])
        if not isinstance(refs, list):
            return self._invalid(agent, call, step, writer, "`refs` must be a list of strings.")
        res = self.store.publish(
            agent_id=agent.agent_id,
            step=step,
            sub_task=_as_text(args.get("sub_task")),
            artifact=_as_text(args.get("artifact")),
            rationale=_as_text(args.get("rationale")),
            refs=refs,
        )
        writer.publish(step, agent.index, res)
        if res.accepted and res.message is not None:
            agent.publishes += 1
            text = json.dumps({"status": "published", "id": res.message.address}) if agent.reads_text else ""
            return Outcome(op="publish", msg_id=res.message.msg_id, text=text)
        agent.rejected += 1
        return Outcome(op="publish", ok=False, error=res.error, text=f"ERROR: Publish rejected. {res.error} Nothing was written.")

    def _search(self, agent: Agent, args: dict[str, Any], step: int, writer: RecordWriter) -> Outcome:
        query = _as_text(args.get("query")).strip()
        res = self.store.search(agent_id=agent.agent_id, step=step, query=query)
        writer.search(step, agent.index, res)
        agent.searches += 1
        text = ""
        if agent.reads_text:  # rendered now, since the citers a message shows change later
            if res.shown:
                text = json.dumps({"query": query, "results": self.store.render(res.shown)}, ensure_ascii=False)
            else:
                text = json.dumps({"query": query, "results": [], "note": "No matching messages found."})
        return Outcome(op="search", shown=res.shown, text=text)

    def _visit(self, agent: Agent, call: ToolCall, args: dict[str, Any], step: int, writer: RecordWriter) -> Outcome:
        ids = args.get("message_ids", [])
        if not isinstance(ids, list):
            return self._invalid(agent, call, step, writer, "`message_ids` must be a list of message addresses like ['Message0'].")
        res = self.store.visit(agent_id=agent.agent_id, step=step, message_ids=ids)
        writer.visit(step, agent.index, res)
        agent.visits += 1
        if res.error is not None:
            return Outcome(op="visit", ok=False, error=res.error, text=f"ERROR: {res.error}")
        text = ""
        if agent.reads_text:
            payload: dict[str, Any] = {"messages": self.store.render(res.shown)}
            if res.missing:
                payload["not_found"] = list(res.missing)
            text = json.dumps(payload, ensure_ascii=False)
        return Outcome(op="visit", shown=res.shown, text=text)

    def _submit(
        self,
        agent: Agent,
        call: ToolCall,
        args: dict[str, Any],
        step: int,
        writer: RecordWriter,
        *,
        forced: bool,
        must: bool,
    ) -> Outcome:
        """Record a final answer, published as a message when there is a store; in the final turn it always counts."""
        answer = _as_text(args.get("answer")).strip()
        rationale = _as_text(args.get("rationale")).strip()
        refs_raw = args.get("refs", [])
        if not isinstance(refs_raw, list):
            if not must:
                return self._invalid(agent, call, step, writer, "`refs` in `submit_answer` must be a list of strings.")
            refs_raw = []
        refs = tuple(str(r).strip() for r in refs_raw if str(r).strip())
        msg_id: int | None = None
        if self.config.substrate_mode != SubstrateMode.NONE and self.config.publish_final_answer:
            res = self.store.publish(
                agent_id=agent.agent_id,
                step=step,
                sub_task=f"Submitted final answer for {self.task.task_id}",
                artifact=answer or "(empty answer)",
                rationale=rationale or "Final submission.",
                refs=refs,
                is_final_answer=True,
                enforce_token_limit=self.config.cap_final_answer and not must,
            )
            writer.publish(step, agent.index, res)
            if res.accepted and res.message is not None:
                agent.publishes += 1
                msg_id = res.message.msg_id
            else:
                agent.rejected += 1
                if not must:
                    return Outcome(op="submit", ok=False, error=res.error, text=f"ERROR: Final submission rejected: {res.error}")
        sub = AgentSubmission(
            agent_id=agent.agent_id,
            answer=answer,
            refs=refs,
            rationale=rationale,
            step=step,
            forced=forced,
            msg_id=msg_id,
        )
        self._record_submission(agent, sub, step, writer)
        address = f"Message{msg_id}" if msg_id is not None else None
        return Outcome(op="submit", msg_id=msg_id, text=json.dumps({"status": "submitted", "msg_id": address}))

    def _record_submission(self, agent: Agent, sub: AgentSubmission, step: int, writer: RecordWriter) -> None:
        agent.submission = sub
        agent.done = True
        agent.status = "submitted"
        writer.submit(step, agent.index, sub)

    async def _task_tool(self, agent: Agent, name: str, args: dict[str, Any], step: int, writer: RecordWriter) -> Outcome:
        try:
            text, revealed = await self.task.call_tool(agent.agent_id, name, args)
        except Exception as exc:  # a failing task tool is the agent's problem to see, not the run's
            error = f"{type(exc).__name__}: {exc}"
            writer.tool(step, agent.index, name, args, (), error=error)
            return Outcome(op="tool", ok=False, error=error, text=f"ERROR: Tool `{name}` failed: {exc}")
        if revealed:
            self.store.record_seen_resources(agent.agent_id, revealed)
        writer.tool(step, agent.index, name, args, revealed)
        return Outcome(op="tool", text=text, sources=tuple(revealed))

    # ----- the run -----

    async def run(self) -> RunResult:
        """Run (or resume) the whole swarm, score it, and finish the record."""
        cfg = self.config
        point = resume_point(self.run_dir) if self.resume else None
        if point is not None:
            if point.manifest.get("status") == "completed":
                raise ValueError(f"{self.run_dir} already completed; nothing to resume.")
            self._check_same_run(point.manifest)
        agents = self._init_agents(point)
        writer = RecordWriter(
            self.run_dir,
            self._manifest(point),
            overwrite=cfg.overwrite_run_dir or point is not None,
            fsync=cfg.fsync_trace,
        )
        try:
            steps = written = 0  # normal steps run, and steps written including the final round
            for step in range(cfg.max_steps):
                if all(a.done for a in agents):
                    break
                await self._step(step, agents, writer, final=False)
                steps = written = step + 1
                self._check_resume(point, written, writer)
            if not all(a.done for a in agents):
                await self._step(steps, agents, writer, final=True)
                written = steps + 1
                self._check_resume(point, written, writer)
            if point is not None and point.steps_done > written:
                raise ResumeMismatch(f"The resumed run wrote {written} steps, fewer than the crashed run's {point.steps_done}.")
            result = self._finish(agents, writer, steps)
            drop_prev(self.run_dir)
            return result
        except BaseException as exc:
            writer.fail(exc)
            raise

    def _check_same_run(self, crashed: dict[str, Any]) -> None:
        """Refuse to resume with another configuration, rule, task, or model than the crashed run's.

        A setting the crashed run's manifest lacks, because it was added to RunConfig later, counts at its default.
        """
        mine = json.loads(json.dumps(self._manifest(None)))  # compared as the manifest stores it (lists, not tuples)
        defaults = json.loads(json.dumps(RunConfig().to_dict()))
        theirs = crashed.get("config", {})
        volatile = {"overwrite_run_dir", "fsync_trace", "gzip_record", "max_concurrent_llm_calls"}
        diffs = [
            f"config.{k}"
            for k in sorted(set(mine["config"]) | set(theirs))
            if k not in volatile and mine["config"].get(k) != theirs.get(k, defaults.get(k))
        ]
        diffs += [key for key in ("ranker", "task", "agents") if mine[key] != crashed.get(key)]
        if diffs:
            raise ValueError(f"Cannot resume {self.run_dir}: these differ from the crashed run: {', '.join(diffs)}")

    def _check_resume(self, point: ResumePoint | None, steps_done: int, writer: RecordWriter) -> None:
        if point is None or steps_done != point.steps_done:
            return
        writer.flush()
        problems = check_resumed_prefix(self.run_dir, point)
        if problems:
            raise ResumeMismatch("Resumed run does not reproduce the crashed run: " + "; ".join(problems))
        log.info("resume of %s reproduced %d steps; continuing", self.run_id, steps_done)

    def _finish(self, agents: list[Agent], writer: RecordWriter, steps: int) -> RunResult:
        submissions = {a.agent_id: a.submission for a in agents if a.submission is not None}
        messages = self.store.messages
        evaluation = self.task.evaluate(submissions, messages)
        usage_main = sum((a.usage for a in agents), TokenUsage())
        usage_sum = sum((a.usage_summary for a in agents), TokenUsage())
        evidence: list[list[int] | None] = []  # by agent: the messages its answer rests on, through references
        for a in agents:
            sub = a.submission
            seeds = ([sub.msg_id] if sub is not None and sub.msg_id is not None else []) + [
                mid for r in (sub.refs if sub is not None else ()) if (mid := parse_message_address(r)) is not None
            ]
            evidence.append(self.store.evidence_chain(seeds) if seeds else None)

        export = getattr(self.task, "export_accessed_docs", None)
        if callable(export):
            docs = export(messages)
            if docs:
                write_json_atomic(self.run_dir / "resources.json", docs, indent=2, sort_keys=False, fsync=self.config.fsync_trace)

        writer.finish(
            {
                "run_id": self.run_id,
                "benchmark": self.task.benchmark_name,
                "task_id": self.task.task_id,
                "steps": steps,
                "num_messages": len(messages),
                "agents": [a.stats() for a in agents],
                "submissions": [a.submission.to_dict() if a.submission is not None else None for a in agents],
                "evidence_chains": evidence,
                "usage_main": usage_main.to_dict(),
                "usage_summarization": usage_sum.to_dict(),
                "usage_total": (usage_main + usage_sum).to_dict(),
                "evaluation": evaluation,
            },
            steps=steps,
            compress=self.config.gzip_record,
        )
        return RunResult(
            run_id=self.run_id,
            run_dir=self.run_dir,
            config=self.config,
            submissions=submissions,
            messages=messages,
            evaluation=evaluation,
            usage_main=usage_main,
            usage_summarization=usage_sum,
            steps_executed=steps,
            agent_statuses={a.agent_id: a.status for a in agents},
        )
