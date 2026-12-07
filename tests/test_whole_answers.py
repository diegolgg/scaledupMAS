"""Answers that are one list or one mapping for the whole input: the prompt asks for the whole of it, a final answer
may run past the message cap when the run says so, and a run that crashed before that setting existed still resumes."""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Sequence
from typing import Any

import pytest

from scalemas.record import replay
from scalemas.types import ChatMessage, LLMResponse, RunConfig, SubstrateMode, ToolCall, ToolSpec
from swarm.llm import MockClient
from swarm.runner import ScaleMASRunner, task_instructions
from tasks.mock_task import MockInvestigationTask
from tasks.silo_bench import SiloBenchCase, SiloBenchTask, single_agent_case

ARRAY = "Submit the complete result for the whole input as one compact JSON array"
OBJECT = "Submit the complete result for the whole input as one compact JSON object"
SCALAR = "Submit ONLY the final scalar value"


def _case(case_id: str, answer: Any, *, segmented: bool = False) -> SiloBenchCase:
    shards = [[5, 9], [4, 88]]
    return SiloBenchCase.from_dict(
        {
            "case_id": case_id,
            "case_name": "test",
            "paradigm": case_id.split("-")[0],
            "metadata": {"num_agents": 2, "is_segmented": segmented},
            "task_description": "Agent {agent_id} holds {input_shard}. Use submit_result(answer).",
            "agent_configs": [
                {"agent_id": i, "user_prompt": f"Agent {i} holds {s}. Use submit_result(answer).", "input_shard": s}
                for i, s in enumerate(shards)
            ],
            "expected_output": {"type": "distributed", "per_agent_values": [answer, answer], "is_segmented": segmented},
        }
    )


@pytest.mark.parametrize("mode", [SubstrateMode.SHARED, SubstrateMode.NONE])
def test_each_agent_is_asked_for_the_whole_array_or_mapping_and_a_scalar_case_is_unchanged(mode: SubstrateMode) -> None:
    def prompt(case: SiloBenchCase) -> str:
        return task_instructions(SiloBenchTask(case), mode, "agent_1", 1, 2, 0)

    diff = prompt(_case("II-17", [4, -5, 84]))
    assert ARRAY in diff and "scalar" not in diff
    assert OBJECT in prompt(_case("II-18", {"a": 1}))
    assert SCALAR in prompt(_case("I-01", 88))


def test_the_single_agent_is_asked_for_the_whole_array() -> None:
    single = single_agent_case(_case("II-17", [4, -5, 84]))
    assert ARRAY in single.agent_configs[0]["user_prompt"]
    assert "final value (e.g., `42`)" in single_agent_case(_case("I-01", 88)).agent_configs[0]["user_prompt"]


LONG = "ALPHA " * 60


def _long_answer(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
    """Submit an answer longer than the cap, and a short one in the forced final turn."""
    answer = "SHORT" if messages and "action or step limit" in messages[-1].content else LONG
    return LLMResponse(
        content="",
        tool_calls=(ToolCall(id=f"{agent_id}_{turn}", name="submit_answer", arguments={"answer": answer, "rationale": "Done.", "refs": []}),),
    )


async def _run(tmp_path: Path, cfg: RunConfig, policy=_long_answer, **kw):
    return await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(policy), config=cfg, runs_root=tmp_path, **kw).run()


async def test_a_final_answer_past_the_cap_counts_only_when_the_run_lifts_the_cap(tmp_path: Path) -> None:
    capped = await _run(tmp_path, RunConfig(experiment="capped", num_agents=1, max_steps=3, max_message_tokens=16))
    sub = capped.submissions["agent_0"]
    assert sub.forced and sub.answer == "SHORT"  # refused until the final turn, which always counts

    lifted = await _run(
        tmp_path, RunConfig(experiment="lifted", num_agents=1, max_steps=3, max_message_tokens=16, cap_final_answer=False)
    )
    sub = lifted.submissions["agent_0"]
    assert not sub.forced and sub.answer == LONG.strip()
    rep = replay(lifted.run_dir)
    assert rep.exact, rep.mismatches
    assert json.loads((lifted.run_dir / "manifest.json").read_text())["config"]["cap_final_answer"] is False


class _Crash(BaseException):
    """Stands in for the process dying; not an Exception, so no per-agent handler absorbs it."""


async def test_a_run_that_crashed_before_a_setting_existed_resumes_at_its_default(tmp_path: Path) -> None:
    from test_runner_and_replay import collaborative_policy

    cfg = dict(experiment="older", num_agents=3, seed=2, max_steps=8)

    def crash_at(n: int):
        calls = {"n": 0}

        def policy(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
            calls["n"] += 1
            if calls["n"] == n:
                raise _Crash()
            return collaborative_policy(agent_id, turn, messages, tools)

        return policy

    # A manifest written before the setting existed lacks it, and resumes at its default.
    with pytest.raises(_Crash):
        await _run(tmp_path, RunConfig(run_id="old", **cfg), crash_at(7))
    path = tmp_path / "older" / "old" / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["config"]["cap_final_answer"]
    path.write_text(json.dumps(manifest))
    resumed = await _run(tmp_path, RunConfig(run_id="old", **cfg), collaborative_policy, resume=True)
    assert json.loads((resumed.run_dir / "manifest.json").read_text())["status"] == "completed"

    # A manifest that holds another value still refuses.
    with pytest.raises(_Crash):
        await _run(tmp_path, RunConfig(run_id="other", **cfg), crash_at(7))
    path = tmp_path / "older" / "other" / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["config"]["cap_final_answer"] = False
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="config.cap_final_answer"):
        await _run(tmp_path, RunConfig(run_id="other", **cfg), collaborative_policy, resume=True)
