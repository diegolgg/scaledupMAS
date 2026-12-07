"""Deterministic collaborative mock policies for CLI smoke runs and tests.

Moved out of `swarm.cli` so production CLI orchestration stays free of test/demo policy code.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

from swarm.agents import is_final_turn
from swarm.llm import MockClient
from tasks.silo_bench import SiloBenchTask
from scalemas.types import (
    ChatMessage,
    LLMResponse,
    SubstrateMode,
    TaskAdapter,
    TokenUsage,
    ToolCall,
    ToolSpec,
)

log = logging.getLogger(__name__)


def _extract_search_result_ids(messages: Sequence[ChatMessage], limit: int | None = None) -> list[str]:
    """Extract returned message IDs from the most recent `search_datastore` tool output."""
    for m in reversed(messages):
        if m.role == "tool" and m.tool_name == "search_datastore":
            try:
                data = json.loads(m.content)
            except json.JSONDecodeError as exc:
                log.debug("mock policy received non-JSON search output: %s", exc)
                return []
            ids = [str(item["id"]) for item in data.get("results", []) if isinstance(item, dict) and item.get("id")]
            return ids[:limit] if limit is not None else ids
    return []


def make_mock_policy_for_task(task: TaskAdapter, mode: SubstrateMode) -> MockClient:
    """Built-in deterministic collaborative MockClient for zero-cost CLI smoke runs."""
    if isinstance(task, SiloBenchTask):
        expected = task.case.expected_per_agent
        shards = {int(c["agent_id"]): c["input_shard"] for c in task.case.agent_configs}

        def silo_policy(
            agent_id: str,
            turn: int,
            messages: Sequence[ChatMessage],
            tools: Sequence[ToolSpec],
        ) -> LLMResponse:
            idx = int(agent_id.split("_")[1])
            tool_names = {t.name for t in tools}
            ans_str = json.dumps(expected[idx]) if isinstance(expected[idx], (list, dict)) else str(expected[idx])

            if mode == SubstrateMode.NONE or "publish_message" not in tool_names or is_final_turn(messages):
                return LLMResponse(
                    content="Submitting directly.",
                    tool_calls=(
                        ToolCall(
                            id=f"{agent_id}_sub",
                            name="submit_answer",
                            arguments={"answer": ans_str, "refs": [], "rationale": "Direct computation."},
                        ),
                    ),
                    usage=TokenUsage(input_tokens=60, output_tokens=20),
                )

            if turn == 0:
                return LLMResponse(
                    content="Publishing my local shard summary.",
                    tool_calls=(
                        ToolCall(
                            id=f"{agent_id}_t0",
                            name="publish_message",
                            arguments={
                                "sub_task": f"Agent {idx} local shard for {task.case.case_id}",
                                "artifact": f"Agent {idx} shard summary: {json.dumps(shards[idx])[:140]}",
                                "rationale": f"Derived directly from Shard{idx} private data.",
                                "refs": [f"Shard{idx}"],
                            },
                        ),
                    ),
                    usage=TokenUsage(input_tokens=80, output_tokens=30),
                )
            if turn == 1:
                return LLMResponse(
                    content="Searching peer shards.",
                    tool_calls=(
                        ToolCall(
                            id=f"{agent_id}_t1",
                            name="search_datastore",
                            arguments={"query": f"{task.case.case_id} Agent shard"},
                        ),
                    ),
                    usage=TokenUsage(input_tokens=100, output_tokens=20),
                )

            seen_msg_refs = _extract_search_result_ids(messages, limit=3)
            refs = [f"Shard{idx}", *seen_msg_refs]
            rationale = f"Combined Shard{idx}" + (
                f" with peer findings {', '.join(seen_msg_refs)}." if seen_msg_refs else "."
            )
            return LLMResponse(
                content="Submitting coordinated answer.",
                tool_calls=(
                    ToolCall(
                        id=f"{agent_id}_t2",
                        name="submit_answer",
                        arguments={"answer": ans_str, "refs": refs, "rationale": rationale},
                    ),
                ),
                usage=TokenUsage(input_tokens=120, output_tokens=30),
            )

        return MockClient(silo_policy, model_name="mock-silo-collaborative")

    # A task that ships its own mock policy (the audit and PhantomWiki)
    if hasattr(task, "build_mock_client"):
        return task.build_mock_client(mode=mode)

    # Default MockInvestigationTask policy
    def mock_policy(
        agent_id: str,
        turn: int,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
    ) -> LLMResponse:
        idx = int(agent_id.split("_")[1])
        tool_names = {t.name for t in tools}
        doc = f"Doc{idx % 4}"
        final = is_final_turn(messages)
        if turn == 0 and "fetch_doc" in tool_names and not final:
            return LLMResponse(
                content="",
                tool_calls=(ToolCall(id=f"{agent_id}_0", name="fetch_doc", arguments={"doc_id": doc}),),
                usage=TokenUsage(input_tokens=50, output_tokens=15),
            )
        if turn == 1 and "publish_message" in tool_names and mode != SubstrateMode.NONE and not final:
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"{agent_id}_1",
                        name="publish_message",
                        arguments={
                            "sub_task": "Protocol investigation",
                            "artifact": f"Findings from {doc}: protocol ALPHA check",
                            "rationale": f"Read {doc} directly via fetch_doc.",
                            "refs": [doc],
                        },
                    ),
                ),
                usage=TokenUsage(input_tokens=70, output_tokens=25),
            )
        if turn == 2 and "search_datastore" in tool_names and mode != SubstrateMode.NONE and not final:
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"{agent_id}_2",
                        name="search_datastore",
                        arguments={"query": "protocol ALPHA"},
                    ),
                ),
                usage=TokenUsage(input_tokens=80, output_tokens=15),
            )
        seen_msgs = _extract_search_result_ids(messages, limit=2)
        refs = ([doc, *seen_msgs]) if mode != SubstrateMode.NONE else []
        rationale = f"Synthesized answer from {', '.join(refs)}." if refs else "Direct answer."
        return LLMResponse(
            content="",
            tool_calls=(
                ToolCall(
                    id=f"{agent_id}_sub",
                    name="submit_answer",
                    arguments={"answer": "ANSWER_ALPHA", "refs": refs, "rationale": rationale},
                ),
            ),
            usage=TokenUsage(input_tokens=90, output_tokens=20),
        )

    return MockClient(mock_policy, model_name="mock-default")
