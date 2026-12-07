"""The private store (the paper's Table 2 ablation): each agent reads only its own messages, ranked as in a store
holding nothing else, and one agent cannot tell it from the shared store."""

from __future__ import annotations

from pathlib import Path

from scalemas.record import load, replay
from scalemas.substrate import Datastore
from scalemas.types import RunConfig, SubstrateMode
from swarm.runner import RunResult, ScaleMASRunner
from swarm.scripted import ScriptedConfig, ScriptedWorld

WORLD = ScriptedConfig(questions=4, domains=2)


async def _run(tmp: Path, run_id: str, *, mode: SubstrateMode, num_agents: int = 8) -> RunResult:
    world = ScriptedWorld(WORLD)
    cfg = RunConfig(
        experiment="private",
        run_id=run_id,
        num_agents=num_agents,
        seed=1,
        max_steps=12,
        max_actions_per_agent=100,
        publish_final_answer=False,
        substrate_mode=mode,
    )
    return await ScaleMASRunner(task=world, config=cfg, make_agent=world.make_agent, runs_root=tmp).run()


def _publish(ds: Datastore, agent: str, step: int, text: str, refs: tuple[str, ...] = ()) -> int:
    rationale = " ".join(f"{r} gave the figure." for r in refs) or "Read it in the source."
    res = ds.publish(agent_id=agent, step=step, sub_task=text, artifact="noted", rationale=rationale, refs=list(refs))
    assert res.accepted and res.message is not None, res.error
    return res.message.msg_id


def test_an_agent_reads_and_cites_only_its_own_messages() -> None:
    ds = Datastore(private=True)
    mine = [_publish(ds, "a", 0, "alpha one"), _publish(ds, "a", 0, "alpha three")]
    theirs = _publish(ds, "b", 0, "alpha two")
    found = ds.search(agent_id="a", step=1, query="alpha")
    assert set(found.shown) == set(mine) and found.matches == 2
    assert ds.search(agent_id="b", step=1, query="alpha").shown == (theirs,)
    seen = ds.visit(agent_id="a", step=1, message_ids=[f"Message{theirs}", f"Message{mine[1]}"])
    assert seen.shown == (mine[1],) and seen.missing == (f"Message{theirs}",)
    cross = ds.publish(agent_id="a", step=2, sub_task="s", artifact="x", rationale=f"Message{theirs} said so.", refs=[f"Message{theirs}"])
    assert not cross.accepted and cross.error is not None and "does not exist" in cross.error
    _publish(ds, "a", 2, "summary", (f"Message{mine[0]}",))
    assert ds.weight(mine[0]) > 0.0  # its own citation raises the weight, as it would in a store of its own


def test_ranking_is_that_of_a_store_holding_only_the_agents_messages() -> None:
    mine = ["deep sea vents host bacteria", "bacteria near vents eat sulfur", "sulfur bacteria and deep vents"]
    theirs = ["bacteria bacteria everywhere", "vents of every kind and size", "more bacteria near the sea"]
    private, alone, shared = Datastore(private=True), Datastore(), Datastore()
    ids: list[int] = []
    for step, (m, t) in enumerate(zip(mine, theirs)):
        ids.append(_publish(private, "a", step, m))
        _publish(alone, "a", step, m)
        _publish(shared, "a", step, m)
        _publish(private, "b", step, t)
        _publish(shared, "b", step, t)
        for ds in (private, alone, shared):
            ds.end_step(step)
    ids.append(_publish(private, "a", 3, "vents summary", (f"Message{ids[0]}",)))
    _publish(alone, "a", 3, "vents summary", ("Message0",))
    _publish(shared, "a", 3, "vents summary", (f"Message{ids[0]}",))

    query = "bacteria vents sulfur"
    p = private.search(agent_id="a", step=4, query=query)
    q = alone.search(agent_id="a", step=4, query=query)
    position = {msg_id: k for k, msg_id in enumerate(ids)}
    assert [position[m] for m in p.shown] == list(q.shown)
    assert (p.rel, p.w, p.matches) == (q.rel, q.w, q.matches)
    s = shared.search(agent_id="a", step=4, query=query)
    assert any(shared.message(m).author == "b" for m in s.shown)  # the shared store would show the other agent's


async def test_one_agent_cannot_tell_a_private_store_from_a_shared_one(tmp_path: Path) -> None:
    shared = await _run(tmp_path, "shared", mode=SubstrateMode.SHARED, num_agents=1)
    private = await _run(tmp_path, "private", mode=SubstrateMode.PRIVATE, num_agents=1)
    assert load(shared.run_dir).messages  # the comparison below is not of two empty runs
    for name in ("ops.jsonl", "messages.jsonl", "exposures.csv"):
        assert (shared.run_dir / name).read_bytes() == (private.run_dir / name).read_bytes(), name


async def test_a_private_run_never_crosses_authors_and_replays_exactly(tmp_path: Path) -> None:
    for mode, crosses in ((SubstrateMode.SHARED, True), (SubstrateMode.PRIVATE, False)):
        res = await _run(tmp_path, mode.value, mode=mode)
        rec = load(res.run_dir)
        author = [int(m["author"]) for m in rec.messages]
        shown = list(zip(rec.exposures.agent.tolist(), rec.exposures.msg.tolist()))
        cites = [(i, j) for i, m in enumerate(rec.messages) for j in m.get("msg_refs", ())]
        assert shown and cites, mode
        assert any(author[m] != a for a, m in shown) is crosses, mode
        assert any(author[i] != author[j] for i, j in cites) is crosses, mode
        assert replay(res.run_dir).exact, mode
