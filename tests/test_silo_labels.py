"""Silo-Bench labels: what a message claims and whether it is right, read from the instance, and merged on load."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scalemas.record import LABELS, _merge_labels
from tasks.silo_labels import label_run


def _run(case_id: str, shards: list[Any], expected: list[Any], *, segmented: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    n = len(shards)
    manifest = {"task": {"benchmark": "silo_bench", "metadata": {
        "case_id": case_id, "num_agents": n, "is_segmented": segmented,
        "agent_shards": {f"agent_{k}": s for k, s in enumerate(shards)},
    }}}
    evaluation = {"per_agent": {f"agent_{k}": {"expected": e} for k, e in enumerate(expected)}}
    return manifest, evaluation


def _msg(i: int, author: int, sub_task: str, artifact: str, *, final: bool = False) -> dict[str, Any]:
    return {"msg_id": i, "author": author, "step": i, "sub_task": sub_task, "artifact": artifact, "is_final_answer": final}


def _labels(case: tuple[dict[str, Any], dict[str, Any]], messages: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [(x["question"], x["domain"], x["right"]) for x in label_run(case[0], messages, case[1])]


def test_global_max_labels_local_and_global_claims() -> None:
    case = _run("I-01", [[3, 9, 4], [7, 1, 8], [2, 5, 6]], [9, 9, 9], segmented=False)
    msgs = [
        _msg(0, 0, "Agent 0 computed local maximum", "Local maximum is 9"),
        _msg(1, 1, "I've computed local maximum for Agent 1", "Local maximum for Agent 1: 7"),
        _msg(2, 2, "Agent 2 relays Agent 1's local maximum", "Agent 1 local max: 8"),
        _msg(3, 2, "I've determined global maximum across known agents", "Global maximum = 8"),
        _msg(4, 1, "Agent 1 waiting for others", "Awaiting Agent 2's local maximum"),
        _msg(5, 1, "Submitted final answer", "9", final=True),
    ]
    assert _labels(case, msgs) == [
        ("max:0", "local", True),
        ("max:1", "local", False),
        ("max:1", "local", True),  # a relay is labelled with the fact it states
        ("answer", "combined", False),
        (None, None, None),  # a request asserts nothing
        ("answer", "combined", True),
    ]


def test_prefix_sum_tells_local_sums_from_adjusted_segments() -> None:
    case = _run("II-11", [[1, 2], [3, 4]], [[1, 3], [6, 10]], segmented=True)
    msgs = [
        _msg(0, 1, "Agent 1 computed local prefix sum", "[3, 7]"),
        _msg(1, 1, "Agent 1 computed adjusted prefix sum segment", "[6, 10]"),
        _msg(2, 1, "Agent 1 computed adjusted prefix sum segment", "[5, 9]"),  # the wrong offset
        _msg(3, 0, "I've computed total sum for Agent 0 segment", "3"),
        _msg(4, 1, "Submitted final answer", "[6, 11]", final=True),
    ]
    assert _labels(case, msgs) == [
        ("local_prefix:1", "local", True),
        ("segment:1", "combined", True),
        ("segment:1", "combined", False),
        ("sum:0", "local", True),
        ("segment:1", "combined", False),
    ]


def test_vote_counts_compare_as_counts_and_partial_tallies_stay_unjudged() -> None:
    case = _run("I-03", [["A_x", "A_y", "A_x"], ["A_y", "A_y"]], ["A_y", "A_y"], segmented=False)
    msgs = [
        _msg(0, 0, "Agent 0 counted local votes", "A_x=2, A_y=1, A_z=0"),
        _msg(1, 1, "Agent 1 aggregated global votes so far", "Aggregated counts (partial): A_x=2, A_y=9"),
        _msg(2, 1, "Agent 1 determined the winner", "The winner is A_y"),
    ]
    labels = label_run(case[0], msgs, case[1])
    assert [(x["question"], x["right"]) for x in labels] == [("counts:0", True), (None, None), ("answer", True)]
    assert labels[0]["claim"] == json.dumps({"A_x": 2, "A_y": 1}, separators=(",", ":"))  # zero counts dropped


def test_load_merges_labels_written_after_the_run(tmp_path: Path) -> None:
    messages = [{"msg_id": 0, "labels": {"case_id": "I-01"}}, {"msg_id": 1, "labels": {}}]
    (tmp_path / LABELS).write_text(json.dumps({"msg_id": 1, "question": "answer", "right": False}) + "\n")
    merged = _merge_labels(messages, tmp_path)
    assert merged[0]["labels"] == {"case_id": "I-01"}
    assert merged[1]["labels"] == {"question": "answer", "right": False}


def test_global_max_reads_verbose_messages_by_their_claim_not_their_data() -> None:
    case = _run("I-01", [[-122, 930, 5], [649, -3, 12], [1000, 2, 7]], [1000, 1000, 1000], segmented=False)
    msgs = [
        _msg(0, 0, "Agent 0 has computed local shard maximum", "Agent 0 local maximum = 930 (max of [-122, 930, 5])"),
        _msg(1, 1, "Agent 1 verified global maximum = 1000", "Global maximum = 1000, held by Agent 2 (Message2, Shard2). My own local max (Message1, 649) is far below."),
        _msg(2, 1, "Agent 1 determined global maximum", "GLOBAL MAXIMUM = 999. My local max is 649 (Shard1)."),
        _msg(3, 2, "Agent 2 computed local maximum of Shard2", "Agent 2 local max of Shard2 [1000, 2, 7] is 1000"),
        _msg(4, 0, "Agent 0 determined global maximum", "Global maximum across all 3 agents = 1000 (held by Agent 2)."),
    ]
    assert _labels(case, msgs) == [
        ("max:0", "local", True),
        ("answer", "combined", True),  # the global answer, though it also names its author's own maximum
        ("answer", "combined", False),
        ("max:2", "local", True),
        ("answer", "combined", True),  # the 3 of "all 3 agents" is not the claim
    ]


def test_prefix_sum_and_components_read_verbose_messages_by_the_phrase_that_states_each_number() -> None:
    prefix = _run("II-11", [[1, 2], [3, 4], [5, 6]], [[1, 3], [6, 10], [15, 21]], segmented=True)
    msgs = [
        _msg(0, 2, "Agent 2 has its local sum and is waiting for the cumulative through agent 1",
             "Agent 2: local segment = [5, 6]; local sum = 11."),
        _msg(1, 1, "Agent 1 computed cumulative through agent 1", "Cumulative total through Agent 1 = 10 (from Message0)"),
        _msg(2, 1, "Agent 1 ledger update", "Running ledger: A0=3, A1=7, A2=11"),
    ]
    assert _labels(prefix, msgs) == [("sum:2", "local", True), ("cum:1", "combined", True), (None, None, None)]
    graph = _run("III-23", [[[0, 1]], [[1, 2]], [[3, 4]]], [2, 2, 2], segmented=False)
    msgs = [
        _msg(0, 0, "Agent 0 posted the global result", "Global connected-components result: 2. One large component of 3 nodes {0,1,2} plus {3,4}."),
        _msg(1, 1, "CORRECTION of the final answer", "CORRECTION to Message0: the true answer is 3."),
    ]
    assert _labels(graph, msgs) == [("answer", "combined", True), ("answer", "combined", False)]


def test_a_request_sentence_beside_a_claim_does_not_hide_the_claim() -> None:
    case = _run("II-11", [[1, 2], [3, 4]], [[1, 3], [6, 10]], segmented=True)
    msgs = [
        _msg(0, 1, "Agent 1 computed its local sum", "Agent 1 local sum: 7. Waiting for Agent 0 cumulative sum."),
        _msg(1, 1, "Agent 1 asked for data", "Agent 0, please provide your raw data segment (2 integers) so I can offset mine."),
    ]
    assert _labels(case, msgs) == [("sum:1", "local", True), (None, None, None)]


def test_placeholders_and_queries_stay_unjudged_and_a_local_value_is_not_the_global_answer() -> None:
    diff = _run("II-17", [[5, 9, 4], [88, 30, 7]], [[4, -5, 84, -58, -23]] * 2, segmented=False)
    msgs = [_msg(0, 1, "Agent 1 computed its differences", "diff_Agent1 = [?, -58, -23] where ? = 88 - last_element_from_Agent0")]
    assert _labels(diff, msgs) == [(None, None, None)]
    gmax = _run("I-01", [[3, 9], [7, 1]], [9, 9], segmented=False)
    msgs = [
        _msg(0, 0, "Agent 0 queries the global range", "Agent 0 queries global range: min=?, max=? for 2 agents"),
        _msg(1, 1, "Agent 1 reports while waiting for the global maximum", "Agent 1's local maximum: 7 submitted. Requesting confirmation."),
    ]
    assert _labels(gmax, msgs) == [(None, None, None), ("max:1", "local", True)]
