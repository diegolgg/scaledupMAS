"""Silo-Bench's scores for answers that broke the evaluation: values that are lists, and an answer of "nan"."""

from __future__ import annotations

import json

from tasks.silo_bench import compute_silo_metrics, normalize_silo_value


def test_answers_whose_values_are_lists_are_scored_by_order() -> None:
    expected = [[[1, 2], [3, 4], [5, 6]]]  # one agent's answer, a list of centroids
    got = compute_silo_metrics({0: "[[1, 2], [5, 6], [3, 4]]"}, expected, "III", is_segmented=False)
    assert got["per_agent"]["agent_0"]["partial_score"] == round(2 / 3, 6)  # the longest run in order is 2 of 3
    assert got["success_rate"] == 0.0


def test_an_answer_of_nan_is_kept_as_text_so_the_evaluation_can_be_written() -> None:
    assert normalize_silo_value("nan") == "nan" and normalize_silo_value("4.5") == 4.5
    got = compute_silo_metrics({0: "nan"}, [4.5], "I", is_segmented=False)
    json.dumps(got, allow_nan=False)
    assert got["success_rate"] == 0.0
