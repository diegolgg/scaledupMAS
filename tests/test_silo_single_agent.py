"""Silo-Bench's single-agent baseline: one agent holding the whole input of an instance answers with no store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scalemas.types import AgentSubmission
from swarm.cli import main as cli_main
from tasks.silo_bench import SiloBenchCase, SiloBenchTask, single_agent_case


def _official(case_id: str, shards: list[Any], answers: list[Any], *, segmented: bool, description: str) -> SiloBenchCase:
    return SiloBenchCase.from_dict(
        {
            "case_id": case_id,
            "case_name": "test",
            "paradigm": case_id.split("-")[0],
            "metadata": {"num_agents": len(shards), "is_segmented": segmented},
            "task_description": description,
            "agent_configs": [
                {"agent_id": i, "user_prompt": "", "input_shard": s, "expected_output": a}
                for i, (s, a) in enumerate(zip(shards, answers))
            ],
            "expected_output": {"type": "distributed", "per_agent_values": answers, "is_segmented": segmented},
        }
    )


def _submit(answer: str) -> dict[str, AgentSubmission]:
    return {"agent_0": AgentSubmission(agent_id="agent_0", answer=answer, refs=(), rationale="", step=0)}


def test_a_global_answer_is_the_agents_common_answer_over_the_joined_input() -> None:
    case = _official("I-01", [[3, 9], [7, 1], [5]], [9, 9, 9], segmented=False,
                     description="Find the max. Agent {agent_id} holds: {input_shard}. Use submit_result(answer).")
    task = SiloBenchTask.single_agent(SiloBenchTask(case))
    assert task.case.num_agents == 1 and task.case.expected_per_agent == (9,)
    assert task.case.agent_configs[0]["input_shard"] == [3, 9, 7, 1, 5]
    prompt = task.agent_instructions("agent_0", 0, 1, 0)
    assert "[3, 9, 7, 1, 5]" in prompt and "all 3 positions" in prompt
    assert "{input_shard}" not in prompt and "submit_result" not in prompt and "Shard0" not in prompt
    assert task.evaluate(_submit("9"), [])["success_rate"] == 1.0


def test_segments_are_joined_and_the_whole_answer_is_scored() -> None:
    case = _official("II-11", [[1, 2], [3], [4, 5]], [[1, 3], [6], [10, 15]], segmented=True,
                     description="Prefix sums. Position {agent_id} of {max_id}: {input_shard}")
    task = SiloBenchTask.single_agent(SiloBenchTask(case))
    assert task.case.expected_per_agent == ([1, 3, 6, 10, 15],)
    assert task.evaluate(_submit("[1, 3, 6, 10, 15]"), [])["success_rate"] == 1.0
    wrong = task.evaluate(_submit("[1, 3, 6, 10, 16]"), [])
    assert wrong["success_rate"] == 0.0 and wrong["partial_correctness"] == 0.8


def test_string_shards_are_joined_and_other_shards_listed_by_position() -> None:
    text = _official("II-13", ["abc", "de"], [3, 3], segmented=False, description="Data: {input_shard}")
    assert single_agent_case(text).agent_configs[0]["input_shard"] == "abcde"
    tables = _official("III-30", [{"a": [1]}, {"b": [2]}], [0, 0], segmented=False, description="Data: {input_shard}")
    single = single_agent_case(tables)
    assert single.agent_configs[0]["input_shard"] == [{"a": [1]}, {"b": [2]}]
    assert "Position 1: {'b': [2]}" in single.agent_configs[0]["user_prompt"]


def test_the_cli_runs_one_agent_per_instance_size(tmp_path: Path) -> None:
    rc = cli_main(
        ["run", "--benchmark", "silo", "--case", "I-01", "--silo-source", "generated", "--silo-shard-size", "4",
         "--n", "4", "--mode", "none", "--silo-single-agent", "--provider", "mock", "--max-steps", "5",
         "--experiment", "base", "--runs-root", str(tmp_path), "--verify-replay"]
    )
    assert rc == 0
    run = tmp_path / "base" / "silo_I-01_n4_single_N1_none_scalemas_s0"
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["config"]["num_agents"] == 1
    evaluation = json.loads((run / "eval.json").read_text())["evaluation"]
    assert evaluation["num_agents"] == 1
