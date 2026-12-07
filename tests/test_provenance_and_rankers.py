"""Strict I/O, every ranker's exact replay and viewer payload, orphan detection, and recorded invalid calls."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence

import pytest

from analysis.graphs import export_network_artifacts
from analysis.viewer import build_viewer_run_payload
from scalemas.io_utils import dump_json_strict, read_jsonl_strict, write_json_atomic
from scalemas.ranker import VALID_RANKERS, build_ranker, ranker_from_params
from scalemas.record import load, replay
from scalemas.types import ChatMessage, LLMResponse, RunConfig, ToolCall, ToolSpec
from swarm.llm import MockClient
from swarm.runner import ScaleMASRunner
from swarm.scripted import ScriptedConfig, ScriptedWorld
from tasks.mock_task import MockInvestigationTask


def test_atomic_json_rejects_nan_and_strict_jsonl_reports_line(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        dump_json_strict({"bad": float("nan")})
    with pytest.raises(ValueError):
        write_json_atomic(tmp_path / "x.json", {"bad": float("inf")})
    corrupt = tmp_path / "bad.jsonl"
    corrupt.write_text('{"ok": 1}\n{corrupt_json\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        read_jsonl_strict(corrupt)
    with pytest.raises(FileNotFoundError):
        read_jsonl_strict(tmp_path / "missing.jsonl", allow_missing=False)


def test_ranker_from_params_rejects_parked_and_unknown_rankers() -> None:
    for name in ("nonexistent_ranker", "provenance_decay", "contradiction_aware"):
        with pytest.raises(ValueError, match="Unknown ranker"):
            ranker_from_params({"name": name})
    assert ranker_from_params(build_ranker("random_matching", seed=4).params()).params()["seed"] == 4


@pytest.mark.parametrize("ranker_name", VALID_RANKERS)
async def test_every_ranker_replays_exactly_and_feeds_the_viewer(tmp_path: Path, ranker_name: str) -> None:
    # the scripted world's release at flip_step is the world event the viewer shows
    task = ScriptedWorld(ScriptedConfig(questions=16, domains=4, flip_step=3, flip_fraction=0.25))
    cfg = RunConfig(
        experiment=f"repro_{ranker_name}",
        num_agents=4,
        seed=3,
        max_steps=10,
        max_actions_per_agent=31,
        publish_final_answer=False,
        enable_summarization=False,
    )
    res = await ScaleMASRunner(
        task=task,
        make_agent=task.make_agent,
        config=cfg,
        ranker=build_ranker(ranker_name, seed=3),
        runs_root=tmp_path,
    ).run()
    ver = replay(res.run_dir)
    assert ver.exact, ver.mismatches
    assert export_network_artifacts(res.run_dir, save=True).summary["replay_exact_match"] is True
    assert (res.run_dir / "network" / "edges.jsonl").exists()
    payload = build_viewer_run_payload(res.run_dir)
    assert payload["replay_exact_match"] is True
    assert all("peak_weight" in m and "referenced_by" in m for m in payload["messages"])
    kinds = {e["event_type"] for e in payload["timeline"]}
    assert {"publish_accepted", "search", "step_decay", "final_answer", "world_event"} <= kinds
    assert any(m["tags"].get("right") is not None for m in payload["messages"])  # the task's labels reach the viewer


async def test_replay_reports_messages_without_a_publish_line(tmp_path: Path) -> None:
    def simple(aid: str, turn: int, msgs: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        calls = {
            0: ToolCall(id="0", name="fetch_doc", arguments={"doc_id": "Doc0"}),
            1: ToolCall(id="1", name="publish_message", arguments={"sub_task": "apollo alpha", "artifact": f"from {aid}", "rationale": "Doc0 checked.", "refs": ["Doc0"]}),
            2: ToolCall(id="2", name="search_datastore", arguments={"query": "apollo alpha"}),
        }
        return LLMResponse(content="", tool_calls=(calls.get(turn) or ToolCall(id="3", name="submit_answer", arguments={"answer": "ANSWER_ALPHA", "refs": ["Doc0"], "rationale": "Doc0 ok."}),))

    cfg = RunConfig(experiment="orphan", num_agents=3, max_steps=10, enable_summarization=False)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(simple), config=cfg, runs_root=tmp_path).run()
    assert replay(res.run_dir).exact

    ops_path = res.run_dir / "ops.jsonl"
    lines = ops_path.read_text().splitlines()
    last_publish = max(i for i, line in enumerate(lines) if '"op":"publish","msg"' in line)
    ops_path.write_text("\n".join(lines[:last_publish] + lines[last_publish + 1 :]) + "\n")
    bad = replay(res.run_dir)
    assert not bad.exact and any("no publish line" in d or "seq" in d for d in bad.mismatches)


async def test_malformed_calls_are_recorded_and_never_silent(tmp_path: Path) -> None:
    def noisy(aid: str, turn: int, msgs: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        if turn == 0:
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(id="bad_pub", name="publish_message", arguments={"sub_task": "x", "artifact": "y", "rationale": "z", "refs": "oops"}),
                    ToolCall(id="bad_vis", name="visit_messages", arguments={"message_ids": "Message0"}),
                    ToolCall(id="no_tool", name="teleport", arguments={}),
                ),
            )
        return LLMResponse(content="", tool_calls=(ToolCall(id="sub", name="submit_answer", arguments={"answer": "ANSWER_ALPHA", "refs": [], "rationale": "Done."}),))

    cfg = RunConfig(experiment="noisy", num_agents=6, max_steps=15, enable_summarization=False)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(noisy), config=cfg, runs_root=tmp_path).run()
    rec = load(res.run_dir)
    invalid = [o for o in rec.ops if o["op"] == "invalid"]
    assert len(invalid) == 18 and {o["name"] for o in invalid} == {"publish_message", "visit_messages", "teleport"}
    assert all(a["actions"] == 4 for a in rec.eval["agents"])  # a rejected call still counts as an action (Appendix C.1)
    assert replay(rec).exact
