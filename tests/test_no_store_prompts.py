"""The reference condition's prompts say nothing about a store, which its agents do not have, while the prompts of
the store conditions are unchanged, so that runs made with them stay comparable."""

from __future__ import annotations

import pytest

from scalemas.types import SubstrateMode
from swarm.runner import STORE_TOOLS, task_instructions
from tasks.mock_task import MockInvestigationTask
from tasks.silo_bench import SiloBenchCase, SiloBenchTask


def _silo() -> SiloBenchTask:
    shards = [[1, 2], [3], [4, 5]]
    return SiloBenchTask(
        SiloBenchCase.from_dict(
            {
                "case_id": "II-11",
                "case_name": "Prefix Sum",
                "paradigm": "II",
                "metadata": {"num_agents": 3, "is_segmented": True},
                "task_description": "Prefix sums. Position {agent_id}: {input_shard}",
                "agent_configs": [
                    {
                        "agent_id": i,
                        "user_prompt": f"Prefix sums. Position {i}: {s}.\n\n**Communication Protocol:**\n"
                        "Topology: Chain. Communicate with neighbors only.\nUse submit_result(answer).",
                        "input_shard": s,
                    }
                    for i, s in enumerate(shards)
                ],
                "expected_output": {"type": "distributed", "per_agent_values": [[1, 3], [6], [10, 15]], "is_segmented": True},
            }
        )
    )


TASKS = {"silo": _silo, "mock": MockInvestigationTask}


@pytest.mark.parametrize("name", sorted(TASKS))
def test_the_reference_condition_is_told_of_no_store_tool(name: str) -> None:
    prompt = task_instructions(TASKS[name](), SubstrateMode.NONE, "agent_1", 1, 3, 0)
    assert [tool for tool in sorted(STORE_TOOLS) if tool in prompt] == []
    assert "submit_answer" in prompt


def test_the_reference_condition_is_not_told_to_communicate() -> None:
    prompt = task_instructions(_silo(), SubstrateMode.NONE, "agent_1", 1, 3, 0)
    assert "Topology" not in prompt and "Communicate" not in prompt
    assert "**Submission:**\nUse submit_answer(answer)." in prompt


@pytest.mark.parametrize("mode", [SubstrateMode.SHARED, SubstrateMode.PRIVATE])
def test_silo_store_prompts_are_unchanged(mode: SubstrateMode) -> None:
    prompt = task_instructions(_silo(), mode, "agent_1", 1, 3, 0)
    assert prompt == (
        "You are **Agent 1** (0-indexed out of 3 agents: Agent 0 .. Agent 2).\n"
        "Your private input data below is registered as resource reference **`Shard1`**. "
        "When publishing facts derived from your own private data via `publish_message`, cite `Shard1` in `refs` "
        "and name `Shard1` in `rationale`. Other agents cannot read `Shard1` directly; they can only see "
        "what you publish to the shared datastore (and vice versa). Always include your agent index (e.g. `Agent "
        "1`) in `sub_task` or `artifact` so peers know which position your data belongs to.\n\n"
        "Prefix sums. Position 1: [3].\n\n**Communication Protocol:**\n"
        "Topology: Chain. Communicate with neighbors only.\nUse submit_answer(answer).\n\n"
        "**Submission format:** Submit ONLY your own segment as a compact JSON array (e.g., `[1, 2, 3]`) in the "
        "`answer` field of `submit_answer`. Wait until you have gathered the required information from other agents "
        "via `search_datastore` / `visit_messages` before calling `submit_answer`."
    )
