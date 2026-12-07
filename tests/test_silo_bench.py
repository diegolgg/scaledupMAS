"""Comprehensive unit and end-to-end tests for the Silo-Bench TaskAdapter."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import pytest

from swarm.llm import MockClient
from swarm.runner import ScaleMASRunner
from tasks.silo_bench import (
    GENERATED_CASES,
    SiloBenchCase,
    SiloBenchTask,
    compute_silo_metrics,
    generate_silo_bench_case,
    normalize_silo_value,
)
from analysis.graphs import export_network_artifacts
from scalemas.record import replay
from scalemas.types import (
    ChatMessage,
    LLMResponse,
    RunConfig,
    TokenUsage,
    ToolCall,
    ToolSpec,
)


def test_official_silo_json_schema_parsing_scalar_and_segmented(tmp_path: Path) -> None:
    """Verify exact parsing of upstream jwyjohn/acl26-silo-bench JSON schema (Level I & Level II)."""
    official_i01 = {
        "case_id": "I-01",
        "case_name": "Global Max",
        "paradigm": "Paradigm I",
        "metadata": {
            "num_agents": 3,
            "optimal_topology": "Star",
            "is_segmented": False,
            "output_type": "distributed",
        },
        "task_description": "Find global max and call submit_result(answer).",
        "agent_configs": [
            {"agent_id": 0, "user_prompt": "Data: [10, 50]. Use submit_result(answer).", "input_shard": [10, 50], "expected_output": 99},
            {"agent_id": 1, "user_prompt": "Data: [99, 2]. Use submit_result(answer).", "input_shard": [99, 2], "expected_output": 99},
            {"agent_id": 2, "user_prompt": "Data: [7, 8]. Use submit_result(answer).", "input_shard": [7, 8], "expected_output": 99},
        ],
        "expected_output": {
            "type": "distributed",
            "per_agent_values": [99, 99, 99],
            "is_segmented": False,
        },
    }
    p = tmp_path / "I-01_n3.json"
    p.write_text(json.dumps(official_i01), encoding="utf-8")
    case = SiloBenchCase.from_json_file(p)
    task = SiloBenchTask(case)

    assert case.paradigm == "I"
    assert case.num_agents == 3
    assert case.is_segmented is False
    assert case.expected_per_agent == (99, 99, 99)
    assert task.initial_seen_resources("agent_1", 1, 3, 0) == {"Shard1"}
    instr = task.agent_instructions("agent_1", 1, 3, 0)
    assert "submit_answer" in instr
    assert "submit_result" not in instr
    assert "Shard1" in instr


@pytest.mark.parametrize("case_id", GENERATED_CASES)
@pytest.mark.parametrize("num_agents", [2, 5, 11])
def test_generated_silo_cases_ground_truth_math(case_id: str, num_agents: int) -> None:
    """Independently re-derive ground truth for all 8 offline generated cases across arbitrary N."""
    case = generate_silo_bench_case(case_id, num_agents, seed=13, shard_size=6)
    assert case.num_agents == num_agents
    assert len(case.agent_configs) == num_agents
    assert len(case.expected_per_agent) == num_agents
    shards = [c["input_shard"] for c in case.agent_configs]

    if case_id == "I-01":
        expected_max = max(x for s in shards for x in s)
        assert list(case.expected_per_agent) == [expected_max] * num_agents
    elif case_id == "I-04":
        expected_sum = sum(x for s in shards for x in s)
        assert list(case.expected_per_agent) == [expected_sum] * num_agents
    elif case_id == "I-03":
        counts = Counter(x for s in shards for x in s)
        top2 = counts.most_common(2)
        if len(top2) == 2:
            assert top2[0][1] > top2[1][1]  # Unique mode guaranteed
        assert list(case.expected_per_agent) == [top2[0][0]] * num_agents
    elif case_id == "I-05":
        low, high = case.extra_metadata["range"]
        cnt = sum(1 for s in shards for x in s if low <= x <= high)
        assert list(case.expected_per_agent) == [cnt] * num_agents
    elif case_id == "II-11":
        flat = [x for s in shards for x in s]
        cum = np.cumsum(flat).tolist()
        recon = [x for seg in case.expected_per_agent for x in seg]
        assert recon == cum
    elif case_id == "II-17":
        flat = [x for s in shards for x in s]
        diffs = [flat[0]] + [flat[i] - flat[i - 1] for i in range(1, len(flat))]
        recon = [x for seg in case.expected_per_agent for x in seg]
        assert recon == diffs
    elif case_id == "III-21":
        flat = sorted(x for s in shards for x in s)
        recon = [x for seg in case.expected_per_agent for x in seg]
        assert recon == flat
        assert all(len(seg) == 6 for seg in case.expected_per_agent)
    elif case_id == "III-23":
        nv = case.extra_metadata["num_vertices"]
        adj: dict[int, set[int]] = {v: set() for v in range(nv)}
        for s in shards:
            for u, v in s:
                adj[u].add(v)
                adj[v].add(u)
        seen: set[int] = set()
        comps = 0
        for v in range(nv):
            if v in seen:
                continue
            comps += 1
            stack = [v]
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                stack.extend(adj[cur] - seen)
        assert list(case.expected_per_agent) == [comps] * num_agents


def test_silo_metrics_exact_level_i_ii_iii_and_consensus_failure() -> None:
    """Verify exact S, P (Levels I/II/III), consensus failure, code fences, and prose extraction."""
    # Code fence normalization
    assert normalize_silo_value("```json\n[1, 2, 3]\n```") == [1, 2, 3]
    assert normalize_silo_value("  42 ") == 42

    # Level I: 1% tolerance boundary & consensus failure
    m1 = compute_silo_metrics(
        {0: "100", 1: "101", 2: "102", 3: "100"},
        [100, 100, 100, 100],
        paradigm="I",
        is_segmented=False,
    )
    assert math.isclose(m1["success_rate"], 0.5)  # agents 0 & 3 exact
    assert math.isclose(m1["partial_correctness"], 0.75)  # agents 0, 1 (1% tol), 3
    assert math.isclose(m1["gap_p_minus_s"], 0.25)
    assert m1["unanimous_success"] is False
    assert m1["consensus_failure"] is True

    # Level I: unanimous wrong answer -> S=0, consensus_failure=False
    m1_unanimous_wrong = compute_silo_metrics(
        {0: "999", 1: "999"},
        [100, 100],
        paradigm="I",
        is_segmented=False,
    )
    assert m1_unanimous_wrong["success_rate"] == 0.0
    assert m1_unanimous_wrong["consensus_failure"] is False
    assert m1_unanimous_wrong["consensus_rate"] == 1.0

    # Level II: element-wise segment match fraction
    m2 = compute_silo_metrics(
        {0: "[1, 2, 99, 4]", 1: "[5, 6, 7, 8]"},
        [[1, 2, 3, 4], [5, 6, 7, 8]],
        paradigm="II",
        is_segmented=True,
    )
    assert math.isclose(m2["success_rate"], 0.5)
    assert math.isclose(m2["partial_correctness"], (0.75 + 1.0) / 2.0)

    # Level III: LIS partial correctness
    m3 = compute_silo_metrics(
        {0: "[10, 30, 20, 40]", 1: "[50, 60, 70, 80]"},
        [[10, 20, 30, 40], [50, 60, 70, 80]],
        paradigm="III",
        is_segmented=True,
    )
    assert math.isclose(m3["success_rate"], 0.5)
    assert math.isclose(m3["partial_correctness"], (0.75 + 1.0) / 2.0)

    # Prose wrapping: strict fails, fallback extraction succeeds
    m_strict = compute_silo_metrics(
        {0: "After coordinating, the global max is 100"},
        [100],
        paradigm="I",
        is_segmented=False,
        use_fallback_extraction=False,
    )
    m_ext = compute_silo_metrics(
        {0: "After coordinating, the global max is 100"},
        [100],
        paradigm="I",
        is_segmented=False,
        use_fallback_extraction=True,
    )
    assert m_strict["success_rate"] == 0.0
    assert m_ext["success_rate"] == 1.0


async def test_silo_shard_privacy_enforced_by_substrate() -> None:
    """Agent 1 cannot directly cite Agent 0's Shard0; must cite Agent 0's published Message0."""
    task = SiloBenchTask.from_generated("I-01", num_agents=3, seed=0, shard_size=4)
    # Valid own shard
    assert task.validate_resource_ref("agent_0", "Shard0", {"Shard0"}, enforce_seen=True) is None
    # Forbidden peer shard
    err = task.validate_resource_ref("agent_1", "Shard0", {"Shard1"}, enforce_seen=True)
    assert err is not None and "private shard" in err
    # Out of range shard
    err_oob = task.validate_resource_ref("agent_0", "Shard99", {"Shard0"}, enforce_seen=True)
    assert err_oob is not None and "out of range" in err_oob
    # inspect_my_shard tool returns exact shard and reveals only own Shard ref
    out, refs = await task.call_tool("agent_2", "inspect_my_shard", {})
    parsed = json.loads(out)
    assert parsed["agent_index"] == 2
    assert parsed["input_shard"] == task.case.agent_configs[2]["input_shard"]
    assert refs == ("Shard2",)


async def test_silo_end_to_end_level_ii_chain_recovers_exact_chain_dag(tmp_path: Path) -> None:
    """End-to-end Prefix Sum (II-11) run where Agent i cites Agent i-1: verify chain_forward_edge_fraction == 1.0."""
    n = 5
    task = SiloBenchTask.from_generated("II-11", num_agents=n, seed=5, shard_size=4)
    shards = [c["input_shard"] for c in task.case.agent_configs]
    expected = task.case.expected_per_agent

    def chain_policy(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        idx = int(agent_id.split("_")[1])
        if idx == 0:
            if turn == 0:
                total0 = sum(shards[0])
                return LLMResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="a0_pub",
                            name="publish_message",
                            arguments={
                                "sub_task": "Prefix cumulative total after Agent 0",
                                "artifact": f"CUMSUM_AGENT_0={total0}",
                                "rationale": f"Summed Shard0 elements to get {total0}.",
                                "refs": ["Shard0"],
                            },
                        ),
                    ),
                    usage=TokenUsage(input_tokens=50, output_tokens=20),
                )
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id="a0_sub",
                        name="submit_answer",
                        arguments={
                            "answer": json.dumps(expected[0]),
                            "rationale": "Computed directly from Shard0.",
                            "refs": ["Shard0"],
                        },
                    ),
                ),
                usage=TokenUsage(input_tokens=50, output_tokens=20),
            )

        # Agent idx > 0 searches for CUMSUM_AGENT_{idx-1} until it appears, then publishes CUMSUM_AGENT_{idx} citing it!
        prev_marker = f"CUMSUM_AGENT_{idx - 1}="
        found_prev_msg: str | None = None
        found_prev_val: int | None = None
        for m in reversed(messages):
            if m.role == "tool" and m.tool_name == "search_datastore":
                try:
                    for item in json.loads(m.content).get("results", []):
                        if prev_marker in item.get("artifact", ""):
                            found_prev_msg = item["id"]
                            found_prev_val = int(item["artifact"].split("=")[1])
                            break
                except (json.JSONDecodeError, ValueError):
                    pass
            if found_prev_msg is not None:
                break

        if found_prev_msg is None:
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"a{idx}_s{turn}",
                        name="search_datastore",
                        arguments={"query": f"CUMSUM_AGENT_{idx - 1}"},
                    ),
                ),
                usage=TokenUsage(input_tokens=50, output_tokens=15),
            )

        # Check if we already published our cumulative sum
        published_own = any(
            m.role == "tool" and m.tool_name == "publish_message" and '"published"' in m.content
            for m in messages
        )
        if not published_own:
            assert found_prev_val is not None
            my_cum = found_prev_val + sum(shards[idx])
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"a{idx}_pub",
                        name="publish_message",
                        arguments={
                            "sub_task": f"Prefix cumulative total after Agent {idx}",
                            "artifact": f"CUMSUM_AGENT_{idx}={my_cum}",
                            "rationale": f"Added Shard{idx} to predecessor total from {found_prev_msg}.",
                            "refs": [f"Shard{idx}", found_prev_msg],
                        },
                    ),
                ),
                usage=TokenUsage(input_tokens=60, output_tokens=25),
            )

        return LLMResponse(
            content="",
            tool_calls=(
                ToolCall(
                    id=f"a{idx}_sub",
                    name="submit_answer",
                    arguments={
                        "answer": json.dumps(expected[idx]),
                        "rationale": f"Offset Shard{idx} using {found_prev_msg}.",
                        "refs": [f"Shard{idx}", found_prev_msg],
                    },
                ),
            ),
            usage=TokenUsage(input_tokens=60, output_tokens=25),
        )

    cfg = RunConfig(
        experiment="silo_chain",
        num_agents=n,
        seed=0,
        max_steps=25,
        max_actions_per_agent=25,
        enable_summarization=False,
    )
    res = await ScaleMASRunner(task=task, client=MockClient(chain_policy), config=cfg, runs_root=tmp_path).run()

    ev = res.evaluation
    assert ev["success_rate"] == 1.0
    assert ev["partial_correctness"] == 1.0
    assert ev["unanimous_success"] is True
    assert ev["chain_forward_edge_fraction"] == 1.0
    assert ev["neighbor_edge_fraction"] == 1.0
    assert ev["cross_agent_citation_edges"] >= n - 1

    # Exact replay and STAT 236 agent_citation_matrix must be strictly sub-diagonal (i citing i-1)!
    rep = replay(res.run_dir)
    assert rep.exact is True
    net = export_network_artifacts(res.run_dir, save=True)
    W = net.agent_citation_matrix
    for i in range(n):
        for j in range(n):
            if i == j + 1:
                assert W[i, j] >= 1
            elif i != j:
                assert W[i, j] == 0
