"""Edge cases of the run record: resume, address aliases, same-step citations, B at the end, replay's checks,
errors after the files close, torn rows, and the manifest's history."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from scalemas.record import load, replay
from scalemas.substrate import Datastore, parse_message_address
from scalemas.types import RunConfig
from swarm.agents import ResumeMismatch
from swarm.llm import MockClient
from swarm.runner import ScaleMASRunner
from swarm.scripted import ScriptedConfig, ScriptedWorld
from tasks.mock_task import MockInvestigationTask
from test_runner_and_replay import collaborative_policy


class _Crash(BaseException):
    pass


class _CrashingWorld(ScriptedWorld):
    def __init__(self, config: ScriptedConfig, crash_at: int | None) -> None:
        super().__init__(config)
        self.crash_at = crash_at

    def on_step_start(self, step: int):
        if step == self.crash_at:
            raise _Crash()
        return super().on_step_start(step)


def _cfg(run_id: str, **kw) -> RunConfig:
    base = dict(experiment="fix", run_id=run_id, num_agents=8, seed=1, max_steps=10, max_actions_per_agent=100, publish_final_answer=False)
    base.update(kw)
    return RunConfig(**base)


def _runner(tmp: Path, run_id: str, world: ScriptedWorld, *, resume: bool = False, agent_seed_shift: int = 0, **kw) -> ScaleMASRunner:
    def make(i, store, seed):
        return world.make_agent(i, store, seed + agent_seed_shift)

    return ScaleMASRunner(task=world, config=_cfg(run_id, **kw), make_agent=make, runs_root=tmp, resume=resume)


WORLD = ScriptedConfig(questions=8, domains=2)


async def test_a_failed_resume_does_not_replace_the_crashed_record(tmp_path: Path) -> None:
    whole = await _runner(tmp_path, "whole", ScriptedWorld(WORLD)).run()
    with pytest.raises(_Crash):
        await _runner(tmp_path, "r", _CrashingWorld(WORLD, crash_at=8)).run()
    run_dir = tmp_path / "fix" / "r"
    crashed_ops = (run_dir / "ops.jsonl").read_text()

    for _ in range(2):  # agents that behave differently cannot catch up, however often the resume is tried
        with pytest.raises(ResumeMismatch):
            await _runner(tmp_path, "r", ScriptedWorld(WORLD), resume=True, agent_seed_shift=1).run()
        assert (run_dir / ".prev" / "ops.jsonl").read_text() == crashed_ops

    await _runner(tmp_path, "r", ScriptedWorld(WORLD), resume=True).run()
    assert (run_dir / "ops.jsonl").read_bytes() == (whole.run_dir / "ops.jsonl").read_bytes()
    assert len(json.loads((run_dir / "manifest.json").read_text())["resumes"]) == 3  # every attempt is kept


async def test_resume_refuses_another_configuration(tmp_path: Path) -> None:
    with pytest.raises(_Crash):
        await _runner(tmp_path, "r", _CrashingWorld(WORLD, crash_at=5)).run()
    with pytest.raises(ValueError, match="config.alpha"):
        await _runner(tmp_path, "r", ScriptedWorld(WORLD), resume=True, alpha=0.5).run()


async def test_a_torn_exposure_row_does_not_break_a_resume(tmp_path: Path) -> None:
    whole = await _runner(tmp_path, "whole", ScriptedWorld(WORLD)).run()
    with pytest.raises(_Crash):
        await _runner(tmp_path, "r", _CrashingWorld(WORLD, crash_at=6)).run()
    exposures = tmp_path / "fix" / "r" / "exposures.csv"
    exposures.write_text(exposures.read_text() + "5,0,3,search,0,")  # a row torn mid-write, with an early seq
    await _runner(tmp_path, "r", ScriptedWorld(WORLD), resume=True).run()
    assert exposures.read_bytes() == (whole.run_dir / "exposures.csv").read_bytes()


def test_an_address_has_one_spelling() -> None:
    assert parse_message_address("Message00") is None and parse_message_address("Message0") == 0
    ds = Datastore()
    ds.publish(agent_id="a", step=0, sub_task="x", artifact="y", rationale="z", refs=[])
    ds.visit(agent_id="b", step=0, message_ids=["Message0"])
    aliases = ["Message0", "Message00", "Message000"]
    res = ds.publish(agent_id="b", step=1, sub_task="x", artifact="y", rationale=f"{' '.join(aliases)} gave it.", refs=aliases)
    assert not res.accepted and res.offending_ref == "Message00"
    assert ds.weight(0) == 0.0


def test_a_citation_needs_an_exposure_before_its_step() -> None:
    ds = Datastore()
    ds.publish(agent_id="a", step=0, sub_task="x", artifact="y", rationale="z", refs=[])
    ds.visit(agent_id="b", step=1, message_ids=["Message0"])
    same = ds.publish(agent_id="b", step=1, sub_task="x", artifact="y", rationale="Message0 gave it.", refs=["Message0"])
    assert not same.accepted  # decided in the same step as the visit, so the visit cannot have informed it
    assert ds.publish(agent_id="b", step=2, sub_task="x", artifact="y", rationale="Message0 gave it.", refs=["Message0"]).accepted
    own = ds.publish(agent_id="c", step=3, sub_task="mine", artifact="y", rationale="z", refs=[])
    assert own.message is not None
    ref = own.message.address
    assert not ds.publish(agent_id="c", step=3, sub_task="x", artifact="y", rationale=f"{ref} first.", refs=[ref]).accepted
    assert ds.publish(agent_id="c", step=4, sub_task="x", artifact="y", rationale=f"{ref} first.", refs=[ref]).accepted


async def test_b_ignores_a_flip_the_run_never_reached(tmp_path: Path) -> None:
    late = await _runner(tmp_path, "late", ScriptedWorld(ScriptedConfig(questions=8, domains=2, flip_step=50, flip_fraction=0.5))).run()
    none = await _runner(tmp_path, "none", ScriptedWorld(WORLD)).run()
    assert not any(o["op"] == "event" for o in load(late.run_dir).ops)
    assert late.evaluation["right"] == none.evaluation["right"]


async def test_replay_catches_tampering_beyond_the_store_lines(tmp_path: Path) -> None:
    res = await _runner(tmp_path, "t", ScriptedWorld(WORLD), dropout_prob=0.3).run()
    run = res.run_dir
    assert replay(run).exact
    pristine = {name: (run / name).read_text() for name in ("ops.jsonl", "messages.jsonl", "exposures.csv")}

    def tamper(name: str, edit) -> list[str]:
        for n, text in pristine.items():
            (run / n).write_text(text)
        (run / name).write_text(edit(pristine[name]))
        rep = replay(run)
        assert not rep.exact
        return list(rep.mismatches)

    def edit_line(text: str, pred, change) -> str:
        lines = text.splitlines()
        i = next(k for k, line in enumerate(lines) if pred(line))
        lines[i] = change(lines[i])
        return "\n".join(lines) + "\n"

    def swap_order(line: str) -> str:
        o = json.loads(line)
        o["order"] = o["order"][1:] + o["order"][:1]
        return json.dumps(o, separators=(",", ":"))

    def drop_more(line: str) -> str:
        o = json.loads(line)
        o["dropped"], o["order"] = o["dropped"] + o["order"][:1], o["order"][1:]
        return json.dumps(o, separators=(",", ":"))

    def other_author(line: str) -> str:
        o = json.loads(line)
        o["agent"] = (o["agent"] + 1) % 8
        return json.dumps(o, separators=(",", ":"))

    is_step = lambda line: '"op":"step"' in line and '"order":[' in line and '"order":[]' not in line  # noqa: E731
    assert any("order" in d for d in tamper("ops.jsonl", lambda t: edit_line(t, is_step, swap_order)))
    assert any("dropouts" in d for d in tamper("ops.jsonl", lambda t: edit_line(t, is_step, drop_more)))
    assert any("author" in d for d in tamper("ops.jsonl", lambda t: edit_line(t, lambda x: '"op":"publish","msg"' in x, other_author)))
    assert any("no end line" in d for d in tamper("ops.jsonl", lambda t: "\n".join(t.splitlines()[:-1]) + "\n"))
    assert any("exposures.csv" in d for d in tamper("exposures.csv", lambda t: edit_line(t, lambda x: ",search," in x, lambda x: x.rsplit(",", 1)[0] + f",{int(x.rsplit(',', 1)[1]) + 1}")))
    assert any("exposures.csv" in d for d in tamper("exposures.csv", lambda t: t + "999999,0,0,search,0,0\n"))
    assert any("repeat" in d for d in tamper("messages.jsonl", lambda t: t.splitlines()[0] + "\n" + t))
    for n, text in pristine.items():
        (run / n).write_text(text)
    assert replay(run).exact


class _BadEvalTask(MockInvestigationTask):
    def evaluate(self, submissions, messages):
        return {"count": np.int64(len(submissions))}  # not JSON-serializable


async def test_an_error_while_finishing_is_reported_as_itself(tmp_path: Path) -> None:
    cfg = RunConfig(experiment="fin", run_id="f", num_agents=2, max_steps=6)
    with pytest.raises(TypeError, match="int64"):
        await ScaleMASRunner(task=_BadEvalTask(), client=MockClient(collaborative_policy), config=cfg, runs_root=tmp_path).run()
    manifest = json.loads((tmp_path / "fin" / "f" / "manifest.json").read_text())
    assert manifest["status"] == "failed" and manifest["error_type"] == "TypeError"


async def test_git_sha_is_the_code_s_and_a_null_query_is_empty(tmp_path: Path) -> None:
    def policy(agent_id, turn, messages, tools):
        from scalemas.types import LLMResponse, ToolCall

        if turn == 0:
            return LLMResponse(content="", tool_calls=(ToolCall(id="q", name="search_datastore", arguments={"query": None}),))
        return LLMResponse(content="", tool_calls=(ToolCall(id="s", name="submit_answer", arguments={"answer": "x", "refs": [], "rationale": "done"}),))

    res = await ScaleMASRunner(task=MockInvestigationTask(), client=MockClient(policy), config=RunConfig(experiment="g", num_agents=1, max_steps=3), runs_root=tmp_path).run()
    rec = load(res.run_dir)
    here = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).parent, text=True).strip()
    assert rec.manifest["git_sha"] == here  # the run directory is outside the repository
    search = next(o for o in rec.ops if o["op"] == "search")
    assert search["query"] == "" and search["matches"] == 0
