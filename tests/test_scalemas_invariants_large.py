"""Stress, mathematical-invariant, and fuzz tests of the store and the runner."""

from __future__ import annotations

import json
import math
from pathlib import Path
from collections.abc import Sequence

import numpy as np

from analysis.graphs import export_network_artifacts
from scalemas.ranker import BM25OnlyRanker, RandomMatchingRanker, ScaleMASRanker
from scalemas.record import RecordWriter, load, replay, step_order
from scalemas.substrate import Datastore, TokenCounter
from scalemas.types import ChatMessage, LLMResponse, RunConfig, TokenUsage, ToolCall, ToolSpec
from swarm.llm import MockClient
from swarm.runner import ScaleMASRunner
from tasks.mock_task import MockInvestigationTask


def _final_turn(messages: Sequence[ChatMessage]) -> bool:
    return bool(messages) and "action or step limit" in messages[-1].content


def _call(cid: str, name: str, **arguments) -> LLMResponse:
    return LLMResponse(content="", tool_calls=(ToolCall(id=cid, name=name, arguments=arguments),))


def test_weight_dynamics_closed_form_saturation_and_decay() -> None:
    """Weights follow the closed form over 50 interleaved citations and decays."""
    alpha, gamma = 0.3, 0.98
    ranker = ScaleMASRanker(alpha=alpha, gamma=gamma, s0=0.0)
    ds = Datastore(ranker=ranker, enforce_seen_refs=False)
    ds.publish(agent_id="a0", step=0, sub_task="root", artifact="alpha", rationale="init", refs=[])
    expected = 0.0
    for k in range(1, 11):  # k distinct citations: 1 - (1 - alpha)^k
        ds.publish(agent_id=f"a{k}", step=0, sub_task=f"citer {k}", artifact="confirm", rationale="Message0 verified.", refs=["Message0"])
        expected = 1.0 - (1.0 - alpha) ** k
        assert math.isclose(ranker.weight(0), expected, rel_tol=1e-12, abs_tol=1e-12)
    for step in range(1, 51):
        ds.end_step(step)
        expected *= gamma
        if step % 5 == 0:
            ds.publish(agent_id=f"late_{step}", step=step, sub_task=f"late citer {step}", artifact="reconfirm", rationale="Message0 still valid.", refs=["Message0"])
            expected = expected + alpha * (1.0 - expected)
        assert math.isclose(ranker.weight(0), expected, rel_tol=1e-12, abs_tol=1e-12)
        assert 0.0 <= ranker.weight(0) < 1.0


async def test_counterfactual_rank_flip_reproduces_citation_lift(tmp_path: Path) -> None:
    """A message with weaker relevance overtakes a stronger one through citations, and replay under BM25 alone sees it."""

    def flip_policy(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        idx = int(agent_id.split("_")[1])
        done = _call(f"{agent_id}_sub", "submit_answer", answer="ANSWER_ALPHA", rationale="Done.", refs=[])
        if _final_turn(messages):
            return done
        if idx == 0:  # the strongest match for the later query, never cited
            if turn == 0:
                return _call("a0", "publish_message", sub_task="cobalt catalyst reactor note", artifact="Unverified early guess.", rationale="Initial hypothesis.", refs=[])
            return done
        if idx == 1:  # a weaker match that three agents will cite
            if turn == 0:
                return _call("a1", "publish_message", sub_task="Verified cobalt catalyst log", artifact="Detailed laboratory protocol in chamber nine.", rationale="Careful experimental note.", refs=[])
            return done
        if idx in (2, 3, 4):
            if turn == 0:
                return _call(f"a{idx}_w", "fetch_doc", doc_id="Doc0")
            if turn == 1:
                return _call(f"a{idx}_s", "search_datastore", query="laboratory protocol chamber nine")
            if turn == 2:
                hit = json.loads(next(m.content for m in reversed(messages) if m.role == "tool"))["results"][0]["id"]
                return _call(f"a{idx}_p", "publish_message", sub_task=f"Independent check {idx}", artifact=f"Replica {idx} agrees.", rationale=f"{hit} matched our laboratory measurements.", refs=[hit])
            return done
        if turn < 3:
            return _call(f"a5_w{turn}", "fetch_doc", doc_id="Doc0")
        if turn == 3:
            return _call("a5_s", "search_datastore", query="cobalt catalyst reactor")
        return done

    cfg = RunConfig(experiment="rank_flip", num_agents=6, seed=0, max_steps=15, max_actions_per_agent=15)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(flip_policy), config=cfg, runs_root=tmp_path).run()
    rec = load(res.run_dir)
    target = next(m["msg_id"] for m in rec.messages if "chamber nine" in m["artifact"])
    final_search = [o for o in rec.ops if o["op"] == "search"][-1]
    assert final_search["shown"][0] == target and final_search["rel"][0] < 1.0  # lifted by its weight

    exact = replay(rec)
    assert exact.exact and exact.num_searches == 4
    bm25 = replay(rec, ranker=BM25OnlyRanker())
    assert not bm25.exact and bm25.num_rank_changes == 1 and bm25.num_top1_changes == 1
    assert math.isclose(export_network_artifacts(rec).summary["citation_vs_bm25_displacement_rate"], 0.25)


def test_deep_citation_dag_diamond_evidence_chain_and_exact_matrices(tmp_path: Path) -> None:
    """Exact transitive closure, co-citation A^T A, and coupling A A^T on a hand-built DAG written as a record."""
    edges = {0: [], 1: [], 2: [0], 3: [0, 1], 4: [1], 5: [2, 3], 6: [3, 4], 7: [5, 6], 8: []}
    ds = Datastore(enforce_seen_refs=False)
    writer = RecordWriter(tmp_path / "dag", {"run_id": "dag", "config": {"num_agents": 3}, "ranker": ds.ranker.params()})
    writer.step(0, step_order(0, 0, [0, 1, 2]))
    for mid, parents in edges.items():
        refs = [f"Message{p}" for p in parents]
        res = ds.publish(agent_id=f"agent_{mid % 3}", step=0, sub_task=f"Node {mid}", artifact=f"Val {mid}", rationale=f"Derived from {', '.join(refs)}." if refs else "Base observation.", refs=refs)
        assert res.accepted and res.message is not None and res.message.msg_id == mid
        writer.publish(0, mid % 3, res)
    writer.end(0)
    writer.finish({}, steps=1)

    assert ds.evidence_chain([7]) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert ds.evidence_chain([5]) == [0, 1, 2, 3, 5]
    assert ds.evidence_chain([8]) == [8]
    assert ds.evidence_chain([2, 4]) == [0, 1, 2, 4]

    net = export_network_artifacts(tmp_path / "dag")
    A, C, B = net.adjacency.toarray(), net.cocitation.toarray(), net.bibliographic_coupling.toarray()
    assert net.num_nodes == 9 and net.num_edges == sum(len(v) for v in edges.values())
    assert np.all(np.triu(A) == 0)
    assert C[0, 1] == 1 and C[1, 0] == 1 and C[2, 3] == 1 and C[3, 4] == 1 and C[2, 4] == 0
    assert B[5, 6] == 1 and B[2, 3] == 1 and B[3, 4] == 1 and B[2, 4] == 0
    assert np.all(np.diag(C) == 0) and np.all(np.diag(B) == 0)
    assert net.summary["replay_exact_match"] is True


async def test_64_agents_stress(tmp_path: Path) -> None:
    def stress(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        idx = int(agent_id.split("_")[1])
        doc = f"Doc{idx % 4}"
        usage = TokenUsage(input_tokens=20, output_tokens=5)
        if turn == 0:
            return LLMResponse(content="", tool_calls=(ToolCall(id=f"{agent_id}_0", name="fetch_doc", arguments={"doc_id": doc}),), usage=usage)
        if turn == 1:
            return LLMResponse(
                content="",
                tool_calls=(ToolCall(id=f"{agent_id}_1", name="publish_message", arguments={"sub_task": f"Agent {idx} sweep on Apollo ALPHA", "artifact": f"Snippet from {doc} by {idx}.", "rationale": f"{doc} contained relevant Apollo text.", "refs": [doc]}),),
                usage=usage,
            )
        if turn == 2:
            return LLMResponse(content="", tool_calls=(ToolCall(id=f"{agent_id}_2", name="search_datastore", arguments={"query": "Apollo ALPHA"}),), usage=usage)
        last = next((m.content for m in reversed(messages) if m.role == "tool" and m.tool_name == "search_datastore"), "{}")
        seen_ids = [r["id"] for r in json.loads(last).get("results", [])[:2]]
        refs = [doc, *seen_ids]
        return LLMResponse(
            content="",
            tool_calls=(ToolCall(id=f"{agent_id}_sub", name="submit_answer", arguments={"answer": "ANSWER_ALPHA", "rationale": f"Verified via {', '.join(refs)}.", "refs": refs}),),
            usage=usage,
        )

    cfg = RunConfig(experiment="stress64", num_agents=64, seed=11, max_steps=40, max_actions_per_agent=12, max_concurrent_llm_calls=64, enable_summarization=False)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(stress), config=cfg, runs_root=tmp_path).run()
    assert len(res.submissions) == 64 and res.evaluation["mean_accuracy"] == 1.0
    assert [m.msg_id for m in res.messages] == list(range(len(res.messages)))
    assert all(0 <= r < m.msg_id for m in res.messages for r in m.msg_refs)
    rep = replay(res.run_dir)
    assert rep.exact and rep.num_messages == len(res.messages) and rep.num_searches == 64
    net = export_network_artifacts(res.run_dir)
    assert int(net.agent_citation_matrix.sum()) == net.num_edges and np.all(np.triu(net.adjacency.toarray()) == 0)


async def test_seeded_runs_reproduce_with_dropout_and_random_ranking(tmp_path: Path) -> None:
    def policy(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        idx = int(agent_id.split("_")[1])
        if turn == 0:
            return _call("0", "fetch_doc", doc_id=f"Doc{idx % 4}")
        if turn == 1:
            return _call("1", "publish_message", sub_task="Apollo protocol check", artifact=f"Payload {idx}", rationale=f"Read Doc{idx % 4} directly.", refs=[f"Doc{idx % 4}"])
        if turn == 2:
            return _call("2", "search_datastore", query="Apollo protocol")
        last = next((m.content for m in reversed(messages) if m.role == "tool" and m.tool_name == "search_datastore"), "{}")
        refs = [f"Doc{idx % 4}", *(r["id"] for r in json.loads(last).get("results", [])[:2])]
        return _call("3", "submit_answer", answer="ANSWER_ALPHA", rationale=f"Used {', '.join(refs)}.", refs=refs)

    runs = []
    for tag in ("r1", "r2"):
        cfg = RunConfig(experiment="repro", run_id=tag, num_agents=8, seed=42, dropout_prob=0.25, max_steps=25)
        runs.append(await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(policy), config=cfg, ranker=RandomMatchingRanker(seed=99), runs_root=tmp_path).run())
    for name in ("ops.jsonl", "messages.jsonl", "exposures.csv"):
        assert (runs[0].run_dir / name).read_bytes() == (runs[1].run_dir / name).read_bytes()
    assert replay(runs[0].run_dir).exact


async def test_adversarial_mock_llm_fuzzer(tmp_path: Path) -> None:
    """Malformed arguments, injection strings, several calls per turn, text-only turns, and the final-turn fallback."""

    def chaos(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        if _final_turn(messages):
            if agent_id == "agent_1":
                return LLMResponse(content="ANSWER_ALPHA", tool_calls=())  # no submit_answer call: its text is the answer
            return _call("force_ok", "submit_answer", answer="ANSWER_ALPHA", refs=[], rationale="Forced finish.")
        if agent_id == "agent_0":
            if turn == 0:
                return LLMResponse(
                    content="Trying weird stuff",
                    tool_calls=(
                        ToolCall(id="c1", name="publish_message", arguments={"sub_task": "", "artifact": "x", "rationale": "y", "refs": "not-a-list"}),
                        ToolCall(id="c2", name="publish_message", arguments={"sub_task": "x", "artifact": ["list", "val"], "rationale": "Message999999 used.", "refs": ["Message999999"]}),
                        ToolCall(id="c3", name="publish_message", arguments={"sub_task": "sql", "artifact": "'; DROP TABLE docs;--", "rationale": "Doc999 missing.", "refs": ["'; DROP TABLE docs;--"]}),
                        ToolCall(id="c4", name="visit_messages", arguments={"message_ids": "Message0"}),
                        ToolCall(id="c5", name="visit_messages", arguments={"message_ids": [f"Message{i}" for i in range(20)]}),
                        ToolCall(id="c6", name="fetch_doc", arguments={"doc_id": "Doc0"}),
                    ),
                )
            if turn == 1:
                return LLMResponse(content="Thinking out loud without calling any tool...", tool_calls=())
            if turn == 2:
                return LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(id="bad_sub", name="submit_answer", arguments={"answer": "WRONG", "refs": ["Doc1"], "rationale": "Doc1 unseen!"}),
                        ToolCall(id="good_pub", name="publish_message", arguments={"sub_task": "Clean finding", "artifact": {"protocol": "ALPHA", "verified": True}, "rationale": "Doc0 confirmed protocol ALPHA.", "refs": ["Doc0"]}),
                        # citing the message just published in the same turn is a guess at its address: rejected
                        ToolCall(id="early_sub", name="submit_answer", arguments={"answer": "ANSWER_ALPHA", "refs": ["Doc0", "Message0"], "rationale": "Doc0 and Message0 verified."}),
                    ),
                )
            if turn == 3:
                return _call("good_sub", "submit_answer", answer="ANSWER_ALPHA", refs=["Doc0", "Message0"], rationale="Doc0 and Message0 verified.")
        return _call(f"big_{turn}", "publish_message", sub_task=" ".join(["oversized"] * 60), artifact=" ".join(["payload"] * 60), rationale="Too huge.", refs=[])

    cfg = RunConfig(experiment="fuzz", num_agents=2, max_message_tokens=30, max_actions_per_agent=10, max_steps=10, enable_summarization=False)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(chaos), config=cfg, runs_root=tmp_path).run()
    assert res.agent_statuses == {"agent_0": "submitted", "agent_1": "submitted"}
    assert res.submissions["agent_0"].forced is False and res.submissions["agent_1"].forced is True
    assert res.submissions["agent_1"].fallback and res.submissions["agent_1"].answer == "ANSWER_ALPHA"
    assert res.evaluation["mean_accuracy"] == 1.0
    assert any('"protocol": "ALPHA"' in m.artifact for m in res.messages)  # a dict artifact is serialized as JSON
    rec = load(res.run_dir)
    ops = [o["op"] for o in rec.ops if o.get("agent") == 0]
    assert ops.count("invalid") >= 2 and "visit" in ops  # bad arguments are recorded, a 20-id visit is a rejected visit
    early = [o for o in rec.ops if o["op"] == "publish" and o.get("agent") == 0 and o.get("ref") == "Message0"]
    assert len(early) == 1 and early[0]["step"] == 2  # the same-turn citation of its own new message was refused
    assert replay(rec).exact


async def test_extreme_dropout_and_multiple_failing_agents(tmp_path: Path) -> None:
    callers: set[str] = set()

    def policy(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        callers.add(agent_id)
        if _final_turn(messages) or turn >= 1:
            return _call(f"{agent_id}_sub", "submit_answer", answer="ANSWER_ALPHA", refs=[], rationale="Done.")
        return _call(f"{agent_id}_p", "publish_message", sub_task="Check", artifact=f"From {agent_id}", rationale="Init.", refs=[])

    cfg = RunConfig(experiment="extreme", num_agents=12, seed=7, dropout_prob=0.75, num_failing_agents=4, max_steps=15, max_actions_per_agent=10)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(policy), config=cfg, runs_root=tmp_path).run()
    for i in range(8, 12):
        assert res.agent_statuses[f"agent_{i}"] == "permanently_failed" and f"agent_{i}" not in callers
    for i in range(8):
        assert res.agent_statuses[f"agent_{i}"] == "submitted"
    assert replay(res.run_dir).exact


def test_token_limit_counts_sub_task_and_artifact_only() -> None:
    tc = TokenCounter("o200k_base")
    sub, art = "Subtask header", " ".join(["alpha"] * 12)
    exact_n = tc.count(f"{sub}\n{art}")
    ds_fit = Datastore(max_message_tokens=exact_n, enforce_seen_refs=False)
    assert ds_fit.publish(agent_id="a0", step=0, sub_task=sub, artifact=art, rationale=" ".join(["explanation"] * 200), refs=[]).accepted
    ds_tight = Datastore(max_message_tokens=exact_n - 1, enforce_seen_refs=False)
    r = ds_tight.publish(agent_id="a0", step=0, sub_task=sub, artifact=art, rationale="Short.", refs=[])
    assert not r.accepted and "tokens" in (r.error or "")


async def test_self_citation_weight_disabled_persists_through_replay(tmp_path: Path) -> None:
    def self_cite(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        if turn == 0:
            return _call("0", "publish_message", sub_task="apollo topic", artifact="first", rationale="init", refs=[])
        if turn == 1:
            return _call("1", "publish_message", sub_task="apollo followup", artifact="second", rationale="Message0 gave first pass.", refs=["Message0"])
        if turn == 2:
            return _call("2", "search_datastore", query="apollo")
        return _call("3", "submit_answer", answer="ANSWER_ALPHA", refs=[], rationale="Done.")

    cfg = RunConfig(experiment="no_self_w", num_agents=1, allow_self_citation_weight=False, max_steps=10)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(self_cite), config=cfg, runs_root=tmp_path).run()
    rep = replay(res.run_dir)
    assert rep.exact and rep.weights[-1][0] == 0.0
