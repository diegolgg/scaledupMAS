"""The run record: the format the analysis reads (docs/system.md, Section 3), reading, and replay's checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scalemas.ranker import BM25OnlyRanker
from scalemas.record import EXPOSURE_HEADER, RecordWriter, load, replay
from scalemas.types import RunConfig
from swarm.llm import MockClient
from swarm.runner import ScaleMASRunner
from swarm.scripted import ScriptedConfig, ScriptedWorld
from tasks.mock_task import MockInvestigationTask
from test_runner_and_replay import collaborative_policy


@pytest.fixture
async def model_run(tmp_path: Path) -> Path:
    cfg = RunConfig(experiment="fmt", num_agents=5, seed=1, max_steps=10, summarize_trigger_turns=3)
    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(collaborative_policy), config=cfg, runs_root=tmp_path).run()
    return res.run_dir


@pytest.fixture
async def scripted_run(tmp_path: Path) -> Path:
    world = ScriptedWorld(ScriptedConfig(questions=16, domains=4, flip_step=4, flip_fraction=0.25))
    cfg = RunConfig(experiment="fmt", num_agents=24, seed=2, max_steps=8, max_actions_per_agent=100, publish_final_answer=False)
    res = await ScaleMASRunner(task=world, config=cfg, make_agent=world.make_agent, runs_root=tmp_path).run()
    return res.run_dir


def _check_format(run_dir: Path) -> None:
    rec = load(run_dir)
    m = rec.manifest
    assert m["schema"] == "scalemas.v3" and m["status"] == "completed"
    assert {"run_id", "config", "ranker", "task", "agents", "counts"} <= set(m)
    assert m["counts"]["ops"] == len(rec.ops) and m["counts"]["messages"] == len(rec.messages)
    assert m["counts"]["exposures"] == len(rec.exposures)

    # ops.jsonl: seq is the line number; every step opens with `step` and closes with `end`; agents are integers
    assert [o["seq"] for o in rec.ops] == list(range(len(rec.ops)))
    open_step = None
    for o in rec.ops:
        if o["op"] == "step":
            assert open_step is None and sorted(o["order"]) == sorted(set(o["order"]))
            open_step = o["step"]
        elif o["op"] == "end":
            assert open_step == o["step"]
            open_step = None
        else:
            assert open_step == o["step"]
            if "agent" in o:
                assert isinstance(o["agent"], int)
    assert open_step is None

    # messages.jsonl: contiguous addresses, each pointing at its publish line; labels present
    by_seq = {o["seq"]: o for o in rec.ops}
    assert [msg["msg_id"] for msg in rec.messages] == list(range(len(rec.messages)))
    for msg in rec.messages:
        line = by_seq[msg["seq"]]
        assert line["op"] == "publish" and line["msg"] == msg["msg_id"] and line["agent"] == msg["author"]
        assert line["step"] == msg["step"] and all(j < msg["msg_id"] for j in msg["msg_refs"])
        assert {"sub_task", "artifact", "rationale", "refs", "resource_refs", "labels", "is_final_answer"} <= set(msg)

    # exposures.csv: the header, one row per shown message of every search and visit, and one per publish
    assert (run_dir / "exposures.csv").read_text().split("\n", 1)[0] == EXPOSURE_HEADER
    expected = []
    for o in rec.ops:
        if o["op"] in ("search", "visit"):
            expected += [(o["seq"], o["step"], o["agent"], o["op"], pos, mid) for pos, mid in enumerate(o["shown"])]
        elif o["op"] == "publish" and "msg" in o:
            expected.append((o["seq"], o["step"], o["agent"], "publish", 0, o["msg"]))
    ex = rec.exposures
    got = list(zip(ex.seq.tolist(), ex.step.tolist(), ex.agent.tolist(), ex.op.tolist(), ex.pos.tolist(), ex.msg.tolist()))
    assert got == expected

    # every citation rests on an exposure to its author at an earlier step (publishing shows an author its message)
    first_shown: dict[tuple[int, int], int] = {}
    for _, t, a, _, _, j in got:
        first_shown[(a, j)] = min(first_shown.get((a, j), t), t)
    for msg in rec.messages:
        for j in msg["msg_refs"]:
            assert first_shown.get((msg["author"], j), 10**9) < msg["step"]

    # search lines: shown, runners-up, and aligned weights and relevance, best first
    for o in rec.ops:
        if o["op"] == "search":
            n = len(o["shown"]) + len(o["runners_up"])
            assert len(o["w"]) == len(o["rel"]) == n and o["matches"] >= n
            scores = [w + r for w, r in zip(o["w"], o["rel"])]
            assert scores == sorted(scores, reverse=True)


async def test_model_run_record_format(model_run: Path) -> None:
    _check_format(model_run)
    rec = load(model_run)
    assert rec.outputs and all({"agent", "step", "call"} <= set(o) for o in rec.outputs)
    assert rec.eval is not None and len(rec.eval["agents"]) == 5 and len(rec.eval["submissions"]) == 5


async def test_scripted_run_record_format_and_events(scripted_run: Path) -> None:
    _check_format(scripted_run)
    rec = load(scripted_run)
    assert rec.outputs == []  # a scripted agent's actions are a function of the seed
    events = [o for o in rec.ops if o["op"] == "event"]
    assert len(events) == 1 and events[0]["step"] == 4 and events[0]["event"]["kind"] == "release"
    flips = events[0]["event"]["flips"]
    assert flips and all({"question", "old_claim", "new_claim"} == set(f) for f in flips)
    for msg in rec.messages:
        lab = msg["labels"]
        assert set(lab) == {"question", "domain", "claim", "right"} and lab["domain"] == lab["question"] % 4


async def test_replay_regenerates_every_line_and_catches_tampering(model_run: Path) -> None:
    rep = replay(model_run)
    assert rep.exact and rep.mismatches == ()
    assert len(rep.weights) == sum(1 for o in load(model_run).ops if o["op"] == "end")
    assert all(len(w) <= rep.num_messages for w in rep.weights)

    ops_path = model_run / "ops.jsonl"
    lines = ops_path.read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if '"op":"search"' in line and '"w":[' in line and '"shown":[]' not in line)
    tampered = json.loads(lines[i])
    tampered["w"][0] += 1e-9
    ops_path.write_text("\n".join([*lines[:i], json.dumps(tampered, separators=(",", ":")), *lines[i + 1 :]]) + "\n")
    bad = replay(model_run)
    assert not bad.exact and any("search differs" in d for d in bad.mismatches)


async def test_counterfactual_replay_counts_changed_searches(scripted_run: Path) -> None:
    cf = replay(scripted_run, ranker=BM25OnlyRanker())
    assert cf.num_searches > 0 and cf.ranker_name == "bm25_only"
    assert 0 <= cf.num_top1_changes <= cf.num_rank_changes <= cf.num_searches


async def test_load_tolerates_a_torn_last_line_only_when_partial(model_run: Path) -> None:
    ops_path = model_run / "ops.jsonl"
    ops_path.write_text(ops_path.read_text() + '{"seq": 99999, "step": 3, "op": "sea')
    with pytest.raises(ValueError, match="Corrupt JSONL"):
        load(model_run)
    assert load(model_run, partial=True).ops[-1]["op"] == "end"


def test_writer_refuses_to_overwrite_and_marks_failures(tmp_path: Path) -> None:
    w = RecordWriter(tmp_path / "r", {"run_id": "r", "ranker": {"name": "scalemas"}})
    w.finish({"ok": True}, steps=0)
    with pytest.raises(FileExistsError):
        RecordWriter(tmp_path / "r", {"run_id": "r"})
    w2 = RecordWriter(tmp_path / "r", {"run_id": "r"}, overwrite=True, fsync=True)
    w2.step(0, [0])
    w2.fail(RuntimeError("Simulated GPU OOM"))
    manifest = json.loads((tmp_path / "r" / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["error_type"] == "RuntimeError" and "OOM" in manifest["error"]
    assert load(tmp_path / "r").ops[0]["op"] == "step"  # what was written before the failure is kept


def test_exposures_load_as_integer_columns(tmp_path: Path) -> None:
    w = RecordWriter(tmp_path / "r", {"run_id": "r"})
    w.finish({}, steps=0)
    ex = load(tmp_path / "r").exposures
    assert len(ex) == 0 and ex.msg.dtype == np.int64


async def test_replay_under_bm25_alone_gives_what_each_search_would_have_shown(scripted_run: Path) -> None:
    """The counterfactual of 'shown or chosen': the shown list of every search under relevance alone, from on_op."""
    counterfactual: dict[int, list[int]] = {}

    def collect(line, store, result) -> None:
        if line["op"] == "search":
            counterfactual[line["seq"]] = list(result.shown)

    replay(scripted_run, ranker=BM25OnlyRanker(), keep_weights=False, on_op=collect)
    checked = 0
    for o in load(scripted_run).ops:
        if o["op"] != "search":
            continue
        ranked = o["shown"] + o["runners_up"]
        if o["matches"] <= len(ranked):  # every match was logged, so the relevance-only order can be rebuilt
            by_rel = sorted(range(len(ranked)), key=lambda k: (-o["rel"][k], ranked[k]))
            assert counterfactual[o["seq"]] == [ranked[k] for k in by_rel][: len(o["shown"])]
            checked += 1
    assert checked > 50


async def test_gzipped_record_reads_and_replays_the_same(tmp_path: Path) -> None:
    world = ScriptedWorld(ScriptedConfig(questions=16, domains=4))
    runs = {}
    for gz in (False, True):
        cfg = RunConfig(experiment="gz", run_id=f"gz{gz}", num_agents=24, seed=2, max_steps=8, max_actions_per_agent=100, publish_final_answer=False, gzip_record=gz)
        runs[gz] = (await ScaleMASRunner(task=world, config=cfg, make_agent=world.make_agent, runs_root=tmp_path).run()).run_dir
    assert not (runs[True] / "ops.jsonl").exists() and (runs[True] / "ops.jsonl.gz").exists()
    plain, packed = load(runs[False]), load(runs[True])
    assert packed.manifest["compressed"] is True
    assert plain.ops == packed.ops and plain.messages == packed.messages
    assert np.array_equal(plain.exposures.msg, packed.exposures.msg)
    assert replay(packed).exact


def test_load_refuses_a_record_in_another_format(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text('{"run_id": "old", "schema_version": "1"}')
    (tmp_path / "messages.jsonl").write_text('{"msg_id": 0}\n')
    with pytest.raises(ValueError, match="not a scalemas.v3 record"):
        load(tmp_path)
