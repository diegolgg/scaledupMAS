"""ContradictionAuditTask: tools, validation, labels, scorer, constant baselines, and end-to-end runs (no model)."""

from __future__ import annotations

import asyncio
import collections
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from audit_fixtures import TOY, toy_record, write_toy_projects
from scalemas.types import AgentSubmission, Message, RunConfig, SubstrateMode
from swarm.cli import main as cli_main
from swarm.runner import ScaleMASRunner
from tasks.audit.freeze import freeze_instance
from tasks.audit.scoring import (
    PairKey,
    constant_baselines,
    parse_pairs,
    random_pairs_expectation,
    random_pairs_simulation,
    score_reports,
)
from tasks.audit.task import (
    FINAL_ANSWER_PREFIX,
    AuditSnippet,
    ContradictionAuditTask,
    PlantedPair,
    extract_quotes,
    format_ranges,
)


@pytest.fixture()
def instance(tmp_path: Path) -> Path:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    freeze_instance(name="toy", records=[toy_record(snippets)], sources=[TOY], projects_root=projects, out_root=tmp_path / "frozen", level=3)
    return tmp_path / "frozen" / "toy"


def _msg(sub_task: str = "s", artifact: str = "a", rationale: str = "r", resource_refs: tuple[str, ...] = ()) -> Message:
    """A stand-in carrying only what `tag_message` reads, so that it does not depend on Message's other fields."""
    stub = SimpleNamespace(resource_refs=resource_refs, index_text=f"{sub_task}\n{artifact}\n{rationale}")
    return stub  # type: ignore[return-value]


# -- tools -------------------------------------------------------------------------------------


def test_fetch_reveals_and_search_does_not(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance)
    out, revealed = asyncio.run(task.call_tool("agent_0", "fetch_snippet", {"index": 1}))
    data = json.loads(out)
    assert revealed == ("Snippet1",) and data["text"].startswith("File: toy/")
    out, revealed = asyncio.run(task.call_tool("agent_0", "search_snippet", {"text": "IDLE   connections"}))
    data = json.loads(out)
    assert revealed == () and data["total_matching_snippets"] >= 2 and "idle connections" in data["results"][0]["context"]
    err, _ = asyncio.run(task.call_tool("agent_0", "fetch_snippet", {"index": 999}))
    assert "error" in json.loads(err)
    assert json.loads(asyncio.run(task.call_tool("agent_0", "search_snippet", {"text": "ab"}))[0])["error"]


def test_start_positions_are_seeded(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance)
    a = [task.start_position(i, 8, 0) for i in range(8)]
    assert a == [task.start_position(i, 8, 0) for i in range(8)]
    assert all(0 <= x < task.num_snippets for x in a)
    assert "Start reading at snippet" in task.agent_instructions("agent_0", 0, 8, 0)


# -- validation --------------------------------------------------------------------------------


def test_validate_resource_ref(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance)
    assert task.validate_resource_ref("agent_0", "Snippet2", {"Snippet2"}, True) is None
    assert "not been fetched" in task.validate_resource_ref("agent_0", "Snippet2", set(), True)
    assert "exactly as Snippet2" in task.validate_resource_ref("agent_0", "snippet 2", {"Snippet2"}, True)
    assert "not a snippet" in task.validate_resource_ref("agent_0", "Doc7", set(), False)


def test_report_must_cite_both_and_quote_both_verbatim(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance)
    p = task.pairs[0]
    e, q = p.edited, p.partner
    art = 'Contradiction found: {"pair": [%d, %d], "reason": "ten vs twenty"}' % (e, q)
    good = (
        f'Snippet{e} says "The pool keeps at most twenty idle connections per engine by default." whereas '
        f'Snippet{q} says "The pool keeps at most ten idle connections per engine unless".'
    )
    refs = (f"Snippet{e}", f"Snippet{q}")
    assert task.validate_publish("agent_0", "I've checked", art, good, refs) is None
    assert "cite both" in task.validate_publish("agent_0", "I've checked", art, good, refs[:1])
    bad = good.replace("twenty idle", "20 idle")
    assert "not verbatim" in task.validate_publish("agent_0", "I've checked", art, bad, refs)
    one_side = f'Snippet{e} says "The pool keeps at most twenty idle connections per engine by default." Snippet{q} disagrees.'
    assert "both" in task.validate_publish("agent_0", "I've checked", art, one_side, refs)
    # Digests and final answers are not quote-checked.
    assert task.validate_publish("agent_0", "I've digested Snippet1", "notes", "Snippet1 gave it.", ("Snippet1",)) is None
    assert task.validate_publish("agent_0", FINAL_ANSWER_PREFIX + "x", art, "done", ()) is None


def test_quotes_that_contain_quotes() -> None:
    norm = {0: 'it is possible to "detach" objects from a session, and to continue using them.'}
    good, bad = extract_quotes('Snippet0 says "It is possible to "detach" objects from a Session", fine.', norm)
    assert not bad and good and all(src == {0} for _q, src in good)
    _, bad = extract_quotes('Snippet0 says "objects can never be detached from a session".', norm)
    assert bad


# -- labels ------------------------------------------------------------------------------------


def test_labels(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance)
    p = task.pairs[0]
    e, q = p.edited, p.partner
    report = task.tag_message(
        _msg(artifact='Contradiction found: {"pair": [%d, %d]}' % (q, e), resource_refs=(f"Snippet{e}", f"Snippet{q}"))
    )
    assert (report["question"], report["claim"], report["right"], report["domain"]) == (p.pair_id, "report", True, "toy")
    carry = task.tag_message(_msg(artifact="The pool keeps at most twenty idle connections.", resource_refs=(f"Snippet{e}",)))
    assert (carry["question"], carry["claim"], carry["right"]) == (p.pair_id, "edit", False)
    other = (set(range(task.num_snippets)) - {e, q}).pop()
    false = task.tag_message(_msg(artifact='{"pair": [%d, %d]}' % (other, q), resource_refs=()))
    assert (false["claim"], false["right"]) == ("false_report", False)
    plain = task.tag_message(_msg(artifact="Nothing to see.", resource_refs=(f"Snippet{other}",)))
    assert plain["question"] is None and plain["claim"] is None and plain["cites_gold"] is False


# -- scorer ------------------------------------------------------------------------------------


def test_parse_pairs_formats() -> None:
    assert parse_pairs('[{"pair": [3, 17], "reason": "x"}, {"pair": [17, 3]}]') == [(3, 17)]
    assert parse_pairs('Found: "pair": [5, 2] and "pair": [Snippet9, Snippet1]') == [(2, 5), (1, 9)]
    assert parse_pairs("```json\n[[1, 2], [4, 3]]\n```") == [(1, 2), (3, 4)]
    assert parse_pairs("Snippet 4 and 9: (4, 9)") == [(4, 9)]
    assert parse_pairs('[{"pair": [3, 3]}, {"pair": [1, 99]}]', num_snippets=10) == []
    assert parse_pairs("[]") == [] and parse_pairs("") == []


def test_score_reports() -> None:
    keys = [PairKey("a", edited=1, partner=5), PairKey("b", edited=7, partner=2)]
    s = score_reports([(1, 5), (7, 9), (0, 3)], keys)
    assert s["found_exact"] == 0.5 and s["found_relaxed"] == 1.0
    assert (s["true_reports"], s["edited_hit_reports"], s["false_reports"]) == (1, 1, 1)
    assert s["false_report_share"] == pytest.approx(1 / 3)
    placebo = score_reports([(1, 5)], keys, placebo=True)
    assert placebo["false_report_share"] == 1.0 and placebo["precision_exact"] == 0.0


def test_constant_baselines_match_simulation() -> None:
    keys = [PairKey(f"p{i}", edited=2 * i, partner=2 * i + 7) for i in range(10)]
    for r in (10, 60):
        exp = random_pairs_expectation(80, r)
        sim = random_pairs_simulation(80, r, keys, trials=400, seed=1)
        assert sim["found_exact"] == pytest.approx(exp["found_exact"], abs=0.02)
        assert sim["found_relaxed"] == pytest.approx(exp["found_relaxed"], abs=0.04)
    base = constant_baselines(80, keys, report_counts=(10,))
    assert base["nothing"]["found_exact"] == 0.0 and base["nothing"]["found_relaxed"] == 0.0
    # Covering every snippet scores 1.0 under the paper's relaxed criterion and 0 under ours.
    assert base["cover"]["found_relaxed"] == 1.0 and base["cover"]["found_exact"] == 0.0
    assert base["adjacent"]["found_relaxed"] == 1.0


def test_evaluate_shapes(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance)
    p = task.pairs[0]
    sub = lambda aid, ans: AgentSubmission(agent_id=aid, answer=ans, refs=(), rationale="", step=0)  # noqa: E731
    subs = {
        "agent_1": sub("agent_1", json.dumps([{"pair": [p.partner, p.edited]}])),
        "agent_0": sub("agent_0", "[]"),
        "agent_2": sub("agent_2", json.dumps([{"pair": [p.edited, (p.edited + 1) % task.num_snippets]}])),
    }
    ev = task.evaluate(subs, [])
    assert ev["agents"] == ["agent_0", "agent_1", "agent_2"] and ev["questions"] == [p.pair_id]
    assert ev["right"] == [[0], [1], [0]] and ev["answers"] == [[None], ["exact"], ["edited"]]
    assert ev["found_exact"] == 1.0 and ev["mean_found_exact"] == pytest.approx(1 / 3) and ev["majority_found_exact"] == 0.0


def test_task_rejects_bad_pairs() -> None:
    snippets = [AuditSnippet(0, "p", "p/a.md", "x"), AuditSnippet(1, "p", "p/b.md", "y")]
    with pytest.raises(ValueError):
        ContradictionAuditTask(snippets, [PlantedPair("p0", "p", "cross", edited=0, partner=0)])


# -- end to end --------------------------------------------------------------------------------


def test_scripted_policy_submits_on_a_final_turn_that_keeps_every_tool(instance: Path) -> None:
    from scalemas.prompts import FORCED_SUBMISSION_PROMPT, substrate_tool_specs, submit_answer_tool_spec
    from scalemas.types import ChatMessage

    task = ContradictionAuditTask.from_frozen(instance)
    policy = task.build_mock_client(mode=SubstrateMode.SHARED)._policy
    tools = (*substrate_tool_specs(), *task.tool_specs(), submit_answer_tool_spec())
    msgs = [
        ChatMessage(role="system", content="s"),
        ChatMessage(role="user", content=task.agent_instructions("agent_0", 0, 2, 0)),
        ChatMessage(role="user", content=FORCED_SUBMISSION_PROMPT),
    ]
    resp = policy("agent_0", 0, msgs, tools)
    assert [c.name for c in resp.tool_calls] == ["submit_answer"]
    # On an ordinary turn with the same tools, the agent starts reading instead.
    resp = policy("agent_1", 0, msgs[:2], tools)
    assert [c.name for c in resp.tool_calls] == ["fetch_snippet"]


def test_scripted_policy_answers_summarization_without_spending_an_action(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance)
    policy = task.build_mock_client(mode=SubstrateMode.SHARED)._policy
    resp = policy("agent_0", 0, [], ())
    assert resp.content and not resp.tool_calls
    assert policy.state == {}  # no agent state was touched


def _scripted_run(instance: Path, tmp_path: Path, mode: SubstrateMode) -> tuple[ContradictionAuditTask, object]:
    task = ContradictionAuditTask.from_frozen(instance, mock_reads=6)
    cfg = RunConfig(experiment="e", run_id=f"r_{mode.value}", num_agents=3, seed=0, substrate_mode=mode, max_steps=60)
    res = asyncio.run(ScaleMASRunner(task=task, client=task.build_mock_client(mode=mode), config=cfg, runs_root=tmp_path / "runs").run())
    return task, res


@pytest.mark.parametrize("mode", [SubstrateMode.SHARED, SubstrateMode.NONE])
def test_scripted_run_end_to_end(instance: Path, tmp_path: Path, mode: SubstrateMode) -> None:
    """Checks through the task and the run result only, which do not depend on the record format."""
    task, res = _scripted_run(instance, tmp_path, mode)
    ev = res.evaluation
    assert ev["num_submissions"] == 3 and ev["found_exact"] == 1.0
    assert ev["snippets_fetched_share"] > 0 and sum(ev["searches"].values()) > 0  # both task tools were used
    if mode == SubstrateMode.SHARED:
        labels = [task.tag_message(m) for m in res.messages]
        assert any(t["claim"] == "report" and t["right"] for t in labels)
        assert ev["store_reports"]["found_exact"] == 1.0
        assert (res.run_dir / "resources.json").exists()


def test_scripted_run_record(instance: Path, tmp_path: Path) -> None:
    """Checks that read the run record itself (ops.jsonl, messages.jsonl, and its replay)."""
    from scalemas.record import replay

    task, res = _scripted_run(instance, tmp_path, SubstrateMode.SHARED)
    ops = [json.loads(x) for x in (res.run_dir / "ops.jsonl").read_text().splitlines()]
    assert not [x for x in ops if x["op"] == "publish" and "error" in x], "every scripted report passes the quote check"
    assert {x["name"] for x in ops if x["op"] == "tool"} == {"fetch_snippet", "search_snippet"}
    assert replay(res.run_dir).exact
    labels = [json.loads(x)["labels"] for x in (res.run_dir / "messages.jsonl").read_text().splitlines()]
    assert any(t and t.get("claim") == "report" and t.get("right") for t in labels)


@pytest.mark.parametrize(("policy", "found"), [("null", 0.0), ("random", None)])
def test_constant_policies_through_the_cli(instance: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], policy: str, found: float | None) -> None:
    rc = cli_main(
        [
            "run", "--benchmark", "audit", "--audit-dir", str(instance), "--audit-mock-policy", policy,
            "--audit-mock-reports", "3", "--provider", "mock", "--n", "2", "--mode", "shared",
            "--runs-root", str(tmp_path / "runs"), "--experiment", policy, "--max-steps", "5", "--verify-replay",
        ]
    )
    assert rc == 0
    rec = json.loads((tmp_path / "runs" / policy / "sweep_summary.jsonl").read_text().splitlines()[0])
    assert rec["benchmark"] == "contradiction_audit" and rec["replay_exact_match"] is True
    if found is not None:
        assert rec["evaluation"]["found_exact"] == found
    else:
        assert rec["evaluation"]["num_reports"] >= 3


def test_cli_audit_build_commands(instance: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["audit", "baselines", str(instance), "--reports", "5"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["num_pairs"] == 1 and "random_5" in out["baselines"]
    plant_dir = tmp_path / "data" / "plant" / "r"
    plant_dir.mkdir(parents=True)
    assert cli_main(["audit", "status", "--run", "r", "--data-dir", str(tmp_path / "data")]) == 0
    assert json.loads(capsys.readouterr().out)["spent_usd"] == 0


# -- sharded mode ------------------------------------------------------------------------------


def _synthetic_task(shards: int, seed: int) -> ContradictionAuditTask:
    """Five projects of uneven size and pairs within each, one project with every snippet in a pair."""
    snippets: list[AuditSnippet] = []
    pairs: list[PlantedPair] = []
    for name, size in (("alpha", 4), ("beta", 9), ("gamma", 13), ("delta", 24), ("eps", 31)):
        first = len(snippets)
        snippets += [AuditSnippet(first + k, name, f"{name}/f{k}.md", f"{name} text {k}") for k in range(size)]
        for k in range(size // 2 if name == "alpha" else size // 5):
            pairs.append(PlantedPair(f"{name}-{k}", name, "within", edited=first + 2 * k, partner=first + 2 * k + 1))
    return ContradictionAuditTask(snippets, pairs, name="synthetic", shards=shards, shard_seed=seed)


@pytest.mark.parametrize("shards", [2, 3, 5, 8])
def test_shards_keep_pair_halves_apart_and_are_balanced(shards: int) -> None:
    for seed in range(4):
        task = _synthetic_task(shards, seed)
        of = task.snippet_shard
        assert len(of) == task.num_snippets
        assert all(of[p.edited] != of[p.partner] for p in task.pairs)
        sizes = [len(task.held_snippets(a)) for a in range(shards)]
        assert sum(sizes) == task.num_snippets and max(sizes) - min(sizes) <= 1
        for project in {s.project for s in task.snippets}:
            counts = collections.Counter(of[s.index] for s in task.snippets if s.project == project)
            per_shard = [counts.get(k, 0) for k in range(shards)]
            assert max(per_shard) - min(per_shard) <= 1  # spread over the shards, so no shard holds a whole project
        assert _synthetic_task(shards, seed).snippet_shard == of  # drawn from the seed
    assert len({_synthetic_task(shards, seed).snippet_shard for seed in range(4)}) > 1
    with pytest.raises(ValueError):
        _synthetic_task(1, 0)


def test_sharded_fetch_outside_the_shard_is_refused(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance, shards=3)
    held = task.held_snippets(0)
    outside = next(i for i in range(task.num_snippets) if i not in held)
    out, revealed = asyncio.run(task.call_tool("agent_0", "fetch_snippet", {"index": outside}))
    assert revealed == () and "held by other agents" in json.loads(out)["error"]
    out, revealed = asyncio.run(task.call_tool("agent_3", "fetch_snippet", {"index": held[0]}))  # agent 3 also holds shard 0
    assert revealed == (f"Snippet{held[0]}",) and json.loads(out)["index"] == held[0]
    assert "held by other agents" in task.validate_resource_ref("agent_0", f"Snippet{outside}", set(), True)
    assert task.evaluate({}, [])["shards"]["refused_fetches"] == {"agent_0": 1}


def test_sharded_search_covers_only_the_shard(instance: Path) -> None:
    def search(task: ContradictionAuditTask, agent_id: str) -> dict:
        return json.loads(asyncio.run(task.call_tool(agent_id, "search_snippet", {"text": "idle connections"}))[0])

    everywhere = {r["index"] for r in search(ContradictionAuditTask.from_frozen(instance), "agent_0")["results"]}
    task = ContradictionAuditTask.from_frozen(instance, shards=3)
    assert len(everywhere) >= 2
    for a in range(3):
        data = search(task, f"agent_{a}")
        expected = everywhere & set(task.held_snippets(a))
        assert {r["index"] for r in data["results"]} == expected and data["total_matching_snippets"] == len(expected)


def test_sharded_prompt_lists_the_agents_snippets(instance: Path) -> None:
    plain = ContradictionAuditTask.from_frozen(instance)
    task = ContradictionAuditTask.from_frozen(instance, shards=3)
    for a in range(6):
        text = task.agent_instructions(f"agent_{a}", a, 6, 0)
        held = task.held_snippets(a)
        assert f"You hold {len(held)} of the snippets, namely {format_ranges(held)}. Other agents hold the rest" in text
        assert task.start_position(a, 6, 0) in held
        assert "You hold" not in plain.agent_instructions(f"agent_{a}", a, 6, 0)
    assert format_ranges([7, 0, 1, 2, 5, 8]) == "0-2, 5, 7-8"
    with pytest.raises(ValueError):
        task.agent_instructions("agent_0", 0, 6, 1)  # the shards were drawn for seed 0
    placebo = ContradictionAuditTask.from_frozen(instance, placebo=True, shards=3)
    assert placebo.snippet_shard == task.snippet_shard and placebo.task_id == "audit_toy_placebo_shards3"


def test_unsharded_prompt_and_scripted_run_are_unchanged(instance: Path, tmp_path: Path) -> None:
    """Pinned to the output of the code before sharded mode (commit 0c913a1), which an unsharded run must keep byte for byte."""

    def digest(obj: object) -> str:
        text = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    task = ContradictionAuditTask.from_frozen(instance)
    assert task.agent_instructions("agent_0", 0, 3, 0) == (
        "Audit a corpus of software documentation for contradictions.\n\n"
        "The corpus holds 6 snippets of the documentation of toy, numbered 0 to 5. Each snippet begins with a line "
        "naming the file it comes from. A contradiction is a pair of snippets that make claims which cannot both be "
        "true. Find as many such pairs as you can.\n\n"
        "Tools:\n"
        "- `fetch_snippet(index)` returns a snippet in full. You may cite a snippet only after fetching it, as "
        "`Snippet<index>` (e.g. `Snippet12`).\n"
        "- `search_snippet(text)` is an exact, case-insensitive text search over all snippets, returning up to 10 "
        "matching snippets with the context of each match.\n\n"
        "You are one of 3 agents. Start reading at snippet 3.\n\n"
        "If you have `publish_message`, publish every contradiction you find as a message whose artifact is "
        '`Contradiction found: {"pair": [i, j], "reason": "<why the two cannot both be true>"}`, whose refs include '
        "`Snippet<i>` and `Snippet<j>`, and whose rationale quotes the conflicting text of both snippets verbatim, "
        "each quote in double quotes. A quote that is not verbatim text of the cited snippets is rejected.\n\n"
        "Your final answer (`submit_answer`) is a JSON list of every pair you are confident of, e.g. "
        '`[{"pair": [3, 17], "reason": "..."}]`, or `[]` if you found none.'
    )
    prompts = "".join(task.agent_instructions(f"agent_{a}", a, n, s) for n in (1, 3, 8) for s in (0, 1, 2) for a in range(n))
    assert digest(prompts) == "5bb485d134a5737c5ba55c3902a0810e91c56ea81b3a9d585c0f146ed4f7e751"
    assert digest([t.__dict__ for t in task.tool_specs()]) == "595d299e8238635133880b99967787b19ade24e45a6fe5caa5e575c878f1c301"
    assert digest(task.metadata()) == "143b8f44fb4f39bf7463529d8d0c6eaa05b21f4b58e6f46134bfd045579cf77c"
    for mode, expected in (
        (SubstrateMode.SHARED, "c52cc579bf546b7454ad06561421c46b92ded5f2aafd76d5fcc577c8518b181d"),
        (SubstrateMode.NONE, "7c2377e2daee2a0273ead3d0ce177bdf49b034ef11aa38b2b1ccfd3c25fe82ce"),
    ):
        _task, res = _scripted_run(instance, tmp_path, mode)
        assert digest(res.evaluation) == expected, mode


def test_sharded_report_quotes_a_half_held_by_others_from_a_message(instance: Path) -> None:
    task = ContradictionAuditTask.from_frozen(instance, shards=3)
    p = task.pairs[0]
    e, q = p.edited, p.partner
    holder = next(a for a in range(3) if e in task.held_snippets(a))
    assert q not in task.held_snippets(holder)
    said_q = "The pool keeps at most ten idle connections per engine unless pool_size is given."
    said_e = "The pool keeps at most twenty idle connections per engine, always."  # not the snippet's words

    def digest(msg_id: int, k: int, said: str, cites: bool = True) -> Message:
        refs = (f"Snippet{k}",) if cites else ()
        return Message(msg_id, "agent_9", 1, f"I've digested Snippet{k}", f"Snippet{k} states: {said}", "From it.", refs, (), refs)

    for m in (digest(0, q, said_q), digest(1, q, said_q, cites=False), digest(2, e, said_e)):
        task.tag_message(m)
    art = 'Contradiction found: {"pair": [%d, %d], "reason": "ten vs twenty"}' % (e, q)
    quote_e = "The pool keeps at most twenty idle connections per engine by default."
    good = f'Snippet{e} says "{quote_e}", whereas Message0 quotes Snippet{q} as saying "{said_q}"'
    refs = (f"Snippet{e}", "Message0")

    def check(rationale: str, refs: tuple[str, ...]) -> str | None:
        return task.validate_publish(f"agent_{holder}", "I've checked", art, rationale, refs)

    assert check(good, refs) is None
    assert "not verbatim" in check(good.replace("ten idle", "10 idle"), refs)
    assert "held by other agents" in check(good.replace("Message0", "Message1"), (f"Snippet{e}", "Message1"))
    assert "both" in check(f'Snippet{e} says "{quote_e}". Message0 disagrees.', refs)
    # A half the author holds is quoted from the snippet itself, never through a message about it.
    laundered = f'Message2 quotes Snippet{e} as saying "{said_e}", whereas Message0 quotes Snippet{q} as saying "{said_q}"'
    assert "add Snippet" in check(laundered, ("Message2", "Message0"))
    assert "no such quote" in check(laundered, (f"Snippet{e}", "Message2", "Message0"))
    # Without shards the same report must cite both snippets themselves.
    plain = ContradictionAuditTask.from_frozen(instance)
    assert "cite both" in plain.validate_publish(f"agent_{holder}", "I've checked", art, good, refs)


@pytest.mark.parametrize("num_agents", [3, 6])
def test_sharded_scripted_run_finds_pairs_only_through_the_store(instance: Path, tmp_path: Path, num_agents: int) -> None:
    from scalemas.record import replay

    for mode in (SubstrateMode.SHARED, SubstrateMode.NONE):
        task = ContradictionAuditTask.from_frozen(instance, mock_reads=6, shards=3)
        cfg = RunConfig(experiment="e", run_id=f"r_{mode.value}", num_agents=num_agents, seed=0, substrate_mode=mode, max_steps=60)
        res = asyncio.run(ScaleMASRunner(task=task, client=task.build_mock_client(mode=mode), config=cfg, runs_root=tmp_path / "runs").run())
        ev = res.evaluation
        assert not any(c["both_fetched_by_one_agent"] for c in ev["coverage"].values())
        assert all(c["edited_shard"] != c["partner_shard"] for c in ev["coverage"].values())
        assert ev["shards"]["agent_shard"] == {f"agent_{a}": a % 3 for a in range(num_agents)}
        assert ev["shards"]["refused_fetches"] == {"agent_0": 1}
        if mode == SubstrateMode.NONE:
            assert ev["found_exact"] == 0.0  # no agent holds both halves of a pair
            continue
        assert ev["found_exact"] == 1.0 and ev["store_reports"]["found_exact"] == 1.0
        reports = [m for m in res.messages if not m.is_final_answer and m.labels.get("claim") == "report"]
        assert reports and all(len(m.resource_refs) == 1 and len(m.msg_refs) == 1 for m in reports)  # one half via a message
        ops = [json.loads(x) for x in (res.run_dir / "ops.jsonl").read_text().splitlines()]
        assert not [x for x in ops if x["op"] == "publish" and "error" in x], "every scripted report passes the check"
        meta = json.loads((res.run_dir / "manifest.json").read_text())["task"]["metadata"]["shards"]
        assert meta["num_shards"] == 3 and meta["snippet_shard"] == list(task.snippet_shard)
        assert replay(res.run_dir).exact


def test_sharded_run_through_the_cli(instance: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(
        [
            "run", "--benchmark", "audit", "--audit-dir", str(instance), "--audit-shards", "3", "--provider", "mock",
            "--n", "3", "--mode", "shared", "--runs-root", str(tmp_path / "runs"), "--experiment", "sharded",
            "--max-steps", "60", "--verify-replay",
        ]
    )
    assert rc == 0
    rec = json.loads((tmp_path / "runs" / "sharded" / "sweep_summary.jsonl").read_text().splitlines()[0])
    assert rec["run_id"] == "audit_toy_shards3_N3_shared_scalemas_s0" and rec["task_id"] == "audit_toy_shards3"
    assert rec["replay_exact_match"] is True and rec["evaluation"]["found_exact"] == 1.0


def _topic_task(blocks: tuple[tuple[str, ...], ...]) -> ContradictionAuditTask:
    base = _synthetic_task(2, 0)
    return ContradictionAuditTask(base.snippets, base.pairs, name="synthetic", topic_blocks=blocks, shard_seed=0)


def test_topic_mode_holds_one_block_or_two() -> None:
    blocks = (("alpha", "beta"), ("gamma",), ("delta",), ("eps",))
    task = _topic_task(blocks)
    assert task.shards == 4 + 6 and task.task_id == "audit_synthetic_topics4"
    block_snips = [{s.index for s in task.snippets if s.project in b} for b in blocks]
    for a in range(20):
        held = set(task.held_snippets(a))
        want = task.shard_blocks[a % 10]
        assert len(want) == (1 if a % 10 < 4 else 2)
        assert held == set().union(*(block_snips[k] for k in want))
    assert all(task.snippet_shard[p.edited] == task.snippet_shard[p.partner] for p in task.pairs)  # pairs lie within a block
    for a in range(20):
        task.agent_instructions(f"agent_{a}", a, 20, 0)
    member = task.evaluate({}, [])["shards"]["agent_membership"]
    assert member["agent_0"] == [1.0, 0.0, 0.0, 0.0] and member["agent_4"] == [0.5, 0.5, 0.0, 0.0]
    assert member["agent_19"] == [0.0, 0.0, 0.5, 0.5] and len(member) == 20
    meta = task.metadata()["shards"]
    assert meta["topic_blocks"][1] == ["gamma"] and meta["shard_blocks"][9] == [2, 3]
    with pytest.raises(ValueError):
        _topic_task((("alpha", "beta"), ("gamma",)))  # delta and eps in no block
    with pytest.raises(ValueError):
        ContradictionAuditTask(task.snippets, task.pairs, shards=2, topic_blocks=blocks)

