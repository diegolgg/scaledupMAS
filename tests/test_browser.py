"""The run browser: which runs it lists, how it groups their seeds, and each run's graph payload."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from analysis.browser import browse_experiment, build_browse_index, build_graph_payload, curated_run_dirs
from swarm.cli import main as cli_main


def _silo_runs(root: Path, experiment: str, capsys) -> None:
    rc = cli_main(
        [
            "run", "--benchmark", "silo", "--case", "I-01", "--silo-source", "generated",
            "--experiment", experiment, "--runs-root", str(root),
            "--n", "4", "--mode", "shared,none", "--seeds", "0,1",
            "--provider", "mock", "--max-steps", "6",
        ]
    )  # fmt: skip
    assert rc == 0
    capsys.readouterr()


def test_browse_experiment_names() -> None:
    for name in ("grid_sd_qwen27", "loop4sd_qwen27", "loop9sd_hydrogen", "pw_on_qwen27", "silo_opus_medium", "silo_qwen27b_medium"):
        assert browse_experiment(name), name
    for name in ("loop3sd_qwen27", "loop0", "shard_smoke", "probe_hydrogen", "smoke_topics_qwen27", "_excluded", "silo_qwen27b"):
        assert not browse_experiment(name), name


def test_curated_index_groups_seeds_and_payload_draws_the_graph(tmp_path: Path, capsys) -> None:
    _silo_runs(tmp_path, "silo_mock", capsys)
    _silo_runs(tmp_path, "probe_mock", capsys)  # a probe: never listed
    # a run without eval.json is left out
    shared = sorted((tmp_path / "silo_mock").glob("*_shared_*"))
    unfinished = tmp_path / "silo_mock" / (shared[0].name.replace("_s0", "_s7"))
    shutil.copytree(shared[0], unfinished)
    (unfinished / "eval.json").unlink()

    dirs = curated_run_dirs([tmp_path])
    names = sorted(d.name for d in dirs)
    # only the shared-store runs: the no-store runs have no messages, the probe and the unfinished run are dropped
    assert names == sorted(d.name for d in shared), names

    idx = build_browse_index(dirs)
    assert len(idx["configs"]) == 1
    cfg = idx["configs"][0]
    assert cfg["task"] == "silo" and cfg["n"] == 4 and cfg["store"] == "shared"
    assert [idx["runs"][i]["seed"] for i in cfg["runs"]] == [0, 1]

    g = build_graph_payload(dirs[0])
    msgs = g["messages"]
    assert g["n"] == 4 and len(msgs["id"]) > 0
    assert all(len(msgs[k]) == len(msgs["id"]) for k in ("author", "step", "refs", "sub_task"))
    assert all(0 <= j < len(msgs["id"]) for refs in msgs["refs"] for j in refs)
    facts = dict(g["facts"])
    assert facts["Agents (N)"] == "4" and facts["Messages"] == f"{len(msgs['id']):,}"
    assert facts["Citations"] == f"{sum(len(r) for r in msgs['refs']):,}"
    answer = next(c for c in g["colourings"] if c["key"] == "answer")
    assert answer["agent"]["type"] == "cat" and len(answer["agent"]["values"]) == 4
    assert g["task_info"]["prompt"]
    json.dumps(g)  # the page receives it as JSON
