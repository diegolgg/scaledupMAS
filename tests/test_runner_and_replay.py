"""End-to-end tests of the runner: the step clock, model-backed agents, faults, replay, and resuming a crashed run."""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import pytest

from analysis.graphs import export_network_artifacts
from scalemas.ranker import BM25OnlyRanker
from scalemas.record import load, replay
from scalemas.substrate import Datastore
from scalemas.types import ChatMessage, LLMResponse, RunConfig, SubstrateMode, TokenUsage, ToolCall, ToolSpec
from swarm.agents import Agent, Outcome, Plan
from swarm.llm import MockClient
from scalemas.record import step_order
from swarm.runner import ScaleMASRunner
from tasks.mock_task import MockInvestigationTask


def collaborative_policy(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
    """Fetch a document, publish a digest, search, cite the top hit, submit; agent 0 publishes the key finding."""
    usage = TokenUsage(input_tokens=100, output_tokens=40, cached_input_tokens=20)
    if not tools:  # a summary call
        return LLMResponse(content="Summary: Doc0 and Message0 establish protocol ALPHA.", usage=TokenUsage(input_tokens=80, output_tokens=25))
    if messages and "action or step limit" in messages[-1].content:  # the forced final turn
        return LLMResponse(
            content="",
            tool_calls=(ToolCall(id=f"{agent_id}_force", name="submit_answer", arguments={"answer": "ANSWER_ALPHA", "rationale": "Forced final answer.", "refs": []}),),
            usage=usage,
        )
    idx = int(agent_id.split("_")[1])
    doc = f"Doc{idx % 4}"
    if "publish_message" not in {t.name for t in tools}:  # no store
        if turn == 0:
            return LLMResponse(content="", tool_calls=(ToolCall(id=f"{agent_id}_t0", name="fetch_doc", arguments={"doc_id": doc}),), usage=usage)
        answer = "ANSWER_ALPHA" if idx == 0 else "UNKNOWN"
        return LLMResponse(
            content="",
            tool_calls=(ToolCall(id=f"{agent_id}_sub", name="submit_answer", arguments={"answer": answer, "rationale": f"Checked {doc}.", "refs": [doc]}),),
            usage=usage,
        )
    if turn == 0:
        return LLMResponse(content="", tool_calls=(ToolCall(id=f"{agent_id}_t0", name="fetch_doc", arguments={"doc_id": doc}),), usage=usage)
    if turn == 1:
        return LLMResponse(
            content="",
            tool_calls=(
                ToolCall(
                    id=f"{agent_id}_t1",
                    name="publish_message",
                    arguments={
                        "sub_task": f"I've digested {doc} for Apollo protocol ALPHA",
                        "artifact": f"Digest of {doc} by agent {idx}: protocol ALPHA.",
                        "rationale": f"{doc} supplied the text for this digest.",
                        "refs": [doc],
                    },
                ),
            ),
            usage=usage,
        )
    if turn == 2:
        return LLMResponse(content="", tool_calls=(ToolCall(id=f"{agent_id}_t2", name="search_datastore", arguments={"query": "protocol ALPHA"}),), usage=usage)
    if turn == 3:
        last = next((m.content for m in reversed(messages) if m.role == "tool"), "{}")
        hits = json.loads(last).get("results", []) if last.startswith("{") else []
        if hits:
            cited = hits[0]["id"]
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"{agent_id}_t3",
                        name="publish_message",
                        arguments={
                            "sub_task": f"I've synthesized protocol ALPHA evidence ({idx})",
                            "artifact": "Confirmed ANSWER_ALPHA via datastore search.",
                            "rationale": f"{cited} established protocol ALPHA for Project Apollo.",
                            "refs": [cited],
                        },
                    ),
                ),
                usage=usage,
            )
    return LLMResponse(
        content="",
        tool_calls=(ToolCall(id=f"{agent_id}_sub", name="submit_answer", arguments={"answer": "ANSWER_ALPHA", "rationale": "Confirmed via datastore.", "refs": []}),),
        usage=usage,
    )


async def _run(tmp_path: Path, cfg: RunConfig, policy=collaborative_policy, **kw):
    return await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(policy), config=cfg, runs_root=tmp_path, **kw).run()


async def test_end_to_end_replay_and_graph_export(tmp_path: Path) -> None:
    cfg = RunConfig(experiment="e2e", num_agents=4, seed=7, max_actions_per_agent=20, max_steps=20)
    res = await _run(tmp_path, cfg)
    assert res.evaluation["pass_at_n"] == 1.0 and res.evaluation["mean_accuracy"] == 1.0
    assert len(res.submissions) == 4 and len(res.messages) >= 8
    assert res.usage_main.input_tokens > 0
    for name in ("manifest.json", "ops.jsonl", "messages.jsonl", "exposures.csv", "outputs.jsonl", "eval.json"):
        assert (res.run_dir / name).exists(), name

    rep = replay(res.run_dir)
    assert rep.exact, rep.mismatches
    assert rep.num_messages == len(res.messages) and rep.num_searches >= 3
    cf = replay(res.run_dir, ranker=BM25OnlyRanker())
    assert cf.num_searches == rep.num_searches

    net = export_network_artifacts(res.run_dir, save=True)
    assert net.num_nodes == len(res.messages) and net.num_edges > 0
    assert np.all(np.triu(net.adjacency.toarray()) == 0)  # strictly lower triangular
    C, B = net.cocitation.toarray(), net.bibliographic_coupling.toarray()
    assert np.array_equal(C, C.T) and np.all(np.diag(C) == 0)
    assert np.array_equal(B, B.T) and np.all(np.diag(B) == 0)
    assert int(net.agent_citation_matrix.sum()) == net.num_edges
    assert net.summary["cross_agent_edge_fraction"] > 0.0 and net.summary["replay_exact_match"] is True


async def test_order_is_drawn_from_the_seed_and_logged(tmp_path: Path) -> None:
    cfg = RunConfig(experiment="order", run_id="a", num_agents=12, seed=3, max_steps=6, enable_summarization=False)
    res = await _run(tmp_path, cfg)
    steps = [o for o in load(res.run_dir).ops if o["op"] == "step"]
    orders = [s["order"] for s in steps if not s.get("final")]
    assert all(sorted(o) == sorted(set(o)) for o in orders)
    assert any(o != sorted(o) for o in orders)  # not the index order, which would favor agent 0 every step
    assert orders[0] == step_order(3, 0, range(12))
    assert step_order(3, 1, range(12)) != step_order(3, 0, range(12)) != step_order(4, 0, range(12))

    res2 = await _run(tmp_path, RunConfig(experiment="order", run_id="b", num_agents=12, seed=3, max_steps=6, enable_summarization=False))
    assert (res.run_dir / "ops.jsonl").read_bytes() == (res2.run_dir / "ops.jsonl").read_bytes()


class _ProbeAgent(Agent):
    """Logs when it decides and when it observes, to check that a step's decisions precede all of its actions."""

    log: list[tuple[str, int, int]] = []

    def __init__(self, index: int, store: Datastore, seed: int) -> None:
        super().__init__(index)
        del store, seed
        self._step = -1

    async def act(self, step: int, *, final: bool) -> Plan:
        self._step = step
        _ProbeAgent.log.append(("act", step, self.index))
        if final:
            return Plan([ToolCall(id="s", name="submit_answer", arguments={"answer": "x", "refs": [], "rationale": "done"})], final=True)
        return Plan([ToolCall(id=f"q{step}", name="search_datastore", arguments={"query": "alpha"})])

    def observe(self, call: ToolCall, outcome: Outcome) -> None:
        _ProbeAgent.log.append(("observe", self._step, self.index))


async def test_every_agent_decides_before_any_action_of_the_step_is_applied(tmp_path: Path) -> None:
    _ProbeAgent.log = []
    cfg = RunConfig(experiment="probe", num_agents=5, seed=0, max_steps=4, publish_final_answer=False)
    await ScaleMASRunner(task=MockInvestigationTask(), config=cfg, make_agent=_ProbeAgent, runs_root=tmp_path).run()
    for step in range(5):  # four steps and the final round
        events = [kind for kind, s, _ in _ProbeAgent.log if s == step]
        assert events.count("act") == 5
        assert events.index("observe") == 5  # all five decisions come first


async def test_summarization_and_token_accounting(tmp_path: Path) -> None:
    def long_policy(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        if not tools:
            return LLMResponse(content="Condensed summary preserving Doc0 and Message0.", usage=TokenUsage(input_tokens=50, output_tokens=15))
        if turn < 5:
            return LLMResponse(content="", tool_calls=(ToolCall(id=f"{agent_id}_{turn}", name="fetch_doc", arguments={"doc_id": "Doc0"}),), usage=TokenUsage(input_tokens=40, output_tokens=10))
        return LLMResponse(
            content="",
            tool_calls=(ToolCall(id=f"{agent_id}_done", name="submit_answer", arguments={"answer": "ANSWER_ALPHA", "rationale": "Doc0 verified.", "refs": ["Doc0"]}),),
            usage=TokenUsage(input_tokens=40, output_tokens=10),
        )

    cfg = RunConfig(experiment="sum", num_agents=2, summarize_trigger_turns=4, summarize_keep_recent=2, max_actions_per_agent=20, max_steps=20)
    res = await _run(tmp_path, cfg, long_policy)
    assert res.usage_summarization.input_tokens > 0 and res.usage_summarization.output_tokens > 0
    outputs = load(res.run_dir).outputs
    assert any(o["call"] == "summary" for o in outputs)
    assert all(o["call"] in ("turn", "summary", "final") for o in outputs)


async def test_dropout_failing_agent_and_api_error_isolation(tmp_path: Path) -> None:
    def flaky(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        if agent_id == "agent_0":
            raise ValueError("Non-retryable 400 API failure for agent_0")
        return collaborative_policy(agent_id, turn, messages, tools)

    cfg = RunConfig(experiment="faults", num_agents=4, seed=42, dropout_prob=0.35, num_failing_agents=1, max_actions_per_agent=20, max_steps=30)
    res = await _run(tmp_path, cfg, flaky)
    assert res.agent_statuses == {"agent_0": "api_error", "agent_1": "submitted", "agent_2": "submitted", "agent_3": "permanently_failed"}
    assert res.evaluation["pass_at_n"] == 1.0
    rec = load(res.run_dir)
    assert any(o.get("error_type") == "ValueError" for o in rec.outputs)  # the failed call is recorded
    assert any(s["dropped"] for s in rec.ops if s["op"] == "step")
    assert replay(rec).exact


async def test_forced_submission_and_malformed_tool_args(tmp_path: Path) -> None:
    def stubborn(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        if messages and "action or step limit" in messages[-1].content:
            return LLMResponse(content="", tool_calls=(ToolCall(id="forced", name="submit_answer", arguments={"answer": "ANSWER_ALPHA", "rationale": "Forced end.", "refs": []}),))
        if turn == 0:
            return LLMResponse(content="", tool_calls=(ToolCall(id="bad", name="fetch_doc", arguments={}, raw_arguments="{bad", parse_error="Malformed JSON"),))
        return LLMResponse(content="", tool_calls=(ToolCall(id=f"loop_{turn}", name="fetch_doc", arguments={"doc_id": "Doc0"}),))

    cfg = RunConfig(experiment="forced", num_agents=2, max_actions_per_agent=3, max_steps=10)
    client = MockClient(stubborn)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=client, config=cfg, runs_root=tmp_path).run()
    assert len(res.submissions) == 2 and all(sub.forced for sub in res.submissions.values())
    rec = load(res.run_dir)
    assert any(o["op"] == "invalid" and "parse" in o["error"] for o in rec.ops)
    assert any(o["call"] == "final" for o in rec.outputs)
    # The final turn offers the same tools as every other turn, so that earlier thinking blocks stay valid
    assert len({tuple(c["tool_names"]) for c in client.call_log}) == 1
    assert any(c["tool_choice"] == "submit_answer" for c in client.call_log)


async def test_final_turn_without_submit_falls_back_to_its_text(tmp_path: Path) -> None:
    def chatty(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        if messages and "action or step limit" in messages[-1].content:
            return LLMResponse(content="My answer is ANSWER_ALPHA")
        return LLMResponse(content="", tool_calls=(ToolCall(id=f"f{turn}", name="fetch_doc", arguments={"doc_id": "Doc1"}),))

    res = await _run(tmp_path, RunConfig(experiment="fallback", num_agents=1, max_steps=2), chatty)
    sub = res.submissions["agent_0"]
    assert sub.fallback and sub.forced and sub.answer == "My answer is ANSWER_ALPHA"
    assert any(o["op"] == "submit" and o.get("fallback") for o in load(res.run_dir).ops)


async def test_no_store_mode(tmp_path: Path) -> None:
    client = MockClient(collaborative_policy)
    cfg = RunConfig(experiment="none", num_agents=3, substrate_mode=SubstrateMode.NONE, max_steps=10)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=client, config=cfg, runs_root=tmp_path).run()
    assert len(res.messages) == 0
    assert all("publish_message" not in entry["tool_names"] for entry in client.call_log)
    assert res.evaluation["pass_at_n"] == 1.0
    assert load(res.run_dir).exposures.seq.size == 0


class _Crash(BaseException):
    """Stands in for the process dying; not an Exception, so no per-agent handler absorbs it."""


async def test_crashed_run_resumes_to_the_same_record(tmp_path: Path) -> None:
    cfg = dict(experiment="resume", num_agents=6, seed=5, max_steps=12, summarize_trigger_turns=3, summarize_keep_recent=1)
    whole = await _run(tmp_path, RunConfig(run_id="whole", **cfg))

    calls = {"n": 0}

    def crashing(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        calls["n"] += 1
        if calls["n"] == 20:
            raise _Crash()
        return collaborative_policy(agent_id, turn, messages, tools)

    with pytest.raises(_Crash):
        await _run(tmp_path, RunConfig(run_id="crashed", **cfg), crashing)
    crashed_dir = tmp_path / "resume" / "crashed"
    assert json.loads((crashed_dir / "manifest.json").read_text())["status"] == "failed"
    recorded = len((crashed_dir / "outputs.jsonl").read_text().splitlines())  # the steps that finished their calls
    assert 0 < recorded < 19

    served = {"n": 0}

    def counting(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        served["n"] += 1
        return collaborative_policy(agent_id, turn, messages, tools)

    resumed = await _run(tmp_path, RunConfig(run_id="crashed", **cfg), counting, resume=True)
    for name in ("ops.jsonl", "messages.jsonl", "exposures.csv", "outputs.jsonl"):
        assert (resumed.run_dir / name).read_bytes() == (whole.run_dir / name).read_bytes(), name
    manifest = json.loads((resumed.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed" and len(manifest["resumes"]) == 1
    assert not (resumed.run_dir / ".prev").exists()
    total_calls = len(load(whole.run_dir).outputs)
    assert served["n"] == total_calls - recorded  # recorded outputs were served from the record, not the model
