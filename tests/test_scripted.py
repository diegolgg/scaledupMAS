"""Scripted agents: a world with known truth, a planted rule that the record recovers, and the run at scale."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from scalemas.record import load, replay
from scalemas.types import RunConfig
from swarm.runner import ScaleMASRunner
from swarm.scripted import ScriptedConfig, ScriptedWorld


async def _scripted(tmp_path: Path, run_id: str, n: int, steps: int, seed: int = 0, **world) -> Path:
    w = ScriptedWorld(ScriptedConfig(**world))
    cfg = RunConfig(
        experiment="scripted",
        run_id=run_id,
        num_agents=n,
        seed=seed,
        max_steps=steps,
        max_actions_per_agent=3 * steps + 1,
        publish_final_answer=False,
    )
    res = await ScaleMASRunner(task=w, config=cfg, make_agent=w.make_agent, runs_root=tmp_path).run()
    return res.run_dir


def test_the_world_is_fixed_by_its_own_seed() -> None:
    a, b = ScriptedWorld(ScriptedConfig(world_seed=1)), ScriptedWorld(ScriptedConfig(world_seed=1))
    assert a.metadata() == b.metadata()
    assert ScriptedWorld(ScriptedConfig(world_seed=2)).metadata()["questions"] != a.metadata()["questions"]
    q = a.metadata()["questions"][5]
    assert q["domain"] == 5 % a.config.domains and 0 <= q["right"] < a.config.claims


async def test_same_seed_same_record_and_other_seed_other_record(tmp_path: Path) -> None:
    r1 = await _scripted(tmp_path, "a", 32, 8, seed=0)
    r2 = await _scripted(tmp_path, "b", 32, 8, seed=0)
    r3 = await _scripted(tmp_path, "c", 32, 8, seed=1)
    for name in ("ops.jsonl", "messages.jsonl", "exposures.csv"):
        assert (r1 / name).read_bytes() == (r2 / name).read_bytes()
    assert (r1 / "messages.jsonl").read_bytes() != (r3 / "messages.jsonl").read_bytes()
    assert load(r1).manifest["task"] == load(r3).manifest["task"]  # one world, two runs of it


async def test_labels_answers_and_flips_match_the_truth(tmp_path: Path) -> None:
    run = await _scripted(tmp_path, "truth", 48, 10, questions=24, domains=4, flip_step=5, flip_fraction=0.25)
    rec = load(run)
    meta = rec.manifest["task"]["metadata"]
    questions = meta["questions"]

    def truth(q: int, step: int) -> int:
        flip = questions[q]["flip"]
        return flip["right"] if flip is not None and step >= flip["step"] else questions[q]["right"]

    for m in rec.messages:
        lab = m["labels"]
        assert lab["claim"] == questions[lab["question"]]["claims"].index(m["artifact"].split(" answer is ")[1].split(".")[0])
        assert lab["right"] == (lab["claim"] == truth(lab["question"], m["step"]))
    flipped = {f["question"] for o in rec.ops if o["op"] == "event" for f in o["event"]["flips"]}
    assert flipped == {q for q, info in enumerate(questions) if info["flip"] is not None} and len(flipped) == 6

    ev = rec.eval["evaluation"]
    assert len(ev["answers"]) == 48 and all(len(row) == 24 for row in ev["answers"])
    for row, right in zip(ev["answers"], ev["right"]):
        for q, claim in enumerate(row):
            assert right[q] == int(claim is not None and claim == truth(q, 10**6))
    assert 0.0 < ev["mean_accuracy"] < ev["pass_at_n"] <= 1.0


async def test_the_record_recovers_the_planted_citation_rates(tmp_path: Path) -> None:
    """The rule cites a message shown at the last step with probability p_cite_right or p_cite_wrong; E and A recover them."""
    run = await _scripted(tmp_path, "rates", 96, 16, questions=32, domains=4, p_cite_right=0.6, p_cite_wrong=0.15, p_publish=0.7)
    rec = load(run)
    questions = rec.manifest["task"]["metadata"]["questions"]
    claims = {m["msg_id"]: m["labels"]["claim"] for m in rec.messages}
    question_of = {m["msg_id"]: m["labels"]["question"] for m in rec.messages}
    shown: dict[tuple[int, int], list[int]] = {}  # (agent, step) -> messages its search showed
    ex = rec.exposures
    for agent, step, op, msg in zip(ex.agent.tolist(), ex.step.tolist(), ex.op.tolist(), ex.msg.tolist()):
        if op == "search":
            shown.setdefault((agent, step), []).append(msg)
    cited = {True: [0, 0], False: [0, 0]}  # right now -> [cited, shown]
    for m in rec.messages:
        q, t = m["labels"]["question"], m["step"]
        right_now = questions[q]["right"]
        for j in shown.get((m["author"], t - 1), []):
            if question_of[j] != q:
                continue
            key = claims[j] == right_now
            cited[key][1] += 1
            cited[key][0] += int(j in m["msg_refs"])
    rate_right = cited[True][0] / cited[True][1]
    rate_wrong = cited[False][0] / cited[False][1]
    assert cited[True][1] > 2000 and cited[False][1] > 300
    assert abs(rate_right - 0.6) < 0.04 and abs(rate_wrong - 0.15) < 0.04


async def test_division_of_labor_is_planted_by_home_domain(tmp_path: Path) -> None:
    run = await _scripted(tmp_path, "labor", 40, 10, questions=40, domains=4, focus=0.9)
    rec = load(run)
    home = sum(1 for m in rec.messages if m["labels"]["domain"] == m["author"] % 4)
    assert home / len(rec.messages) > 0.85  # focus 0.9, plus a quarter of the rest landing at home by chance


@pytest.mark.scale
async def test_1024_scripted_agents_pass_ten_thousand_messages(tmp_path: Path) -> None:
    """The done criterion: 1,024 scripted agents past 10^4 messages, in sensible time and disk, replaying exactly."""
    t0 = time.monotonic()
    run = await _scripted(tmp_path, "scale", 1024, 25)
    run_s = time.monotonic() - t0
    rec = load(run)
    assert len(rec.messages) > 10_000
    disk_mb = sum(p.stat().st_size for p in run.iterdir() if p.is_file()) / 1e6
    t1 = time.monotonic()
    rep = replay(rec, keep_weights=False)
    replay_s = time.monotonic() - t1
    assert rep.exact, rep.mismatches
    assert disk_mb < 60, disk_mb
    assert run_s < 120 and replay_s < 120, (run_s, replay_s)
