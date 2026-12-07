"""PhantomWiki on a wiki of nine people in two families: the tools match PhantomWiki's harness, refs need a retrieval,
labels read right and wrong off the database, answers are scored by PhantomWiki's F1, and a mock run goes end to end."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scalemas.types import AgentSubmission, Message
from swarm.cli import main as cli_main
from tasks.phantomwiki import (
    BUILTIN_RULES,
    NO_ARTICLE,
    NO_MATCH,
    PhantomWikiTask,
    answer_f1,
    f1,
    parse_answer_map,
    parse_rules,
    sample_questions,
)

MOTHER_FATHER = {"Cal Lee": ("Ann Lee", "Bob Lee"), "Dee Lee": ("Ann Lee", "Bob Lee"), "Gus Lee": ("Fay Lee", "Cal Lee"), "Jo Moss": ("Ivy Moss", "Hal Moss")}
GENDER = {
    "Ann Lee": "female", "Bob Lee": "male", "Cal Lee": "male", "Dee Lee": "female", "Fay Lee": "female",
    "Gus Lee": "male", "Hal Moss": "male", "Ivy Moss": "female", "Jo Moss": "female",
}
FRIENDS = {("Dee Lee", "Jo Moss")}
HOBBY = {"Dee Lee": "chess", "Jo Moss": "rowing"}
PEOPLE = list(GENDER)


def _facts(x: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if x in MOTHER_FATHER:
        m, f = MOTHER_FATHER[x]
        sibs = [y for y in PEOPLE if y != x and MOTHER_FATHER.get(y) == MOTHER_FATHER[x]]
        out += [("sister" if GENDER[y] == "female" else "brother", y) for y in sibs]
        out += [("mother", m), ("father", f)]
    kids = [c for c, mf in MOTHER_FATHER.items() if x in mf]
    out += [("son" if GENDER[c] == "male" else "daughter", c) for c in kids]
    spouses = sorted({p for c in kids for p in MOTHER_FATHER[c] if p != x})
    out += [("wife" if GENDER[s] == "female" else "husband", s) for s in spouses]
    out += [("friend", b if a == x else a) for a, b in FRIENDS if x in (a, b)]
    out += [("dob", f"0900-01-{PEOPLE.index(x) + 1:02d}"), ("job", "farmer"), ("hobby", HOBBY.get(x, "knitting")), ("gender", GENDER[x])]
    return out


def _article(x: str) -> dict:
    facts = _facts(x)
    phrase = {"dob": "date of birth", "job": "occupation"}
    fam = [f"The {r} of {x} is {y}." for r, y in facts if r not in ("friend", "dob", "job", "hobby", "gender")]
    fr = [f"The friend of {x} is {y}." for r, y in facts if r == "friend"]
    attrs = [f"The {phrase.get(r, r)} of {x} is {y}." for r, y in facts if r in ("dob", "job", "hobby", "gender")]
    text = f"# {x}\n\n## Family\n" + "\n".join(fam) + "\n\n## Friends\n" + "\n".join(fr) + "\n\n## Attributes\n" + "\n".join(attrs) + "\n"
    return {"title": x, "article": text, "facts": [f'{r}("{x}", "{y}").' for r, y in facts]}


def _q(qid: str, text: str, answer: list[str], query: list[str], traces: list[dict], qtype: int, difficulty: int) -> dict:
    return {
        "id": qid, "question": text, "answer": answer, "prolog": {"query": query, "answer": "Y_2"},
        "template": [f"template {qtype}"], "type": qtype, "difficulty": difficulty, "is_aggregation_question": False,
        "solution_traces": json.dumps(traces),
    }


QUESTIONS = [
    _q("a", "Who is the nephew of Dee Lee?", ["Gus Lee"], ['nephew("Dee Lee", Y_2)'], [{"Y_2": "Gus Lee"}], 0, 2),
    _q("b", "Who is the friend of Dee Lee?", ["Jo Moss"], ['friend("Dee Lee", Y_2)'], [{"Y_2": "Jo Moss"}], 1, 1),
    _q("c", "Who is the child of Ann Lee?", ["Cal Lee", "Dee Lee"], ['child("Ann Lee", Y_2)'], [{"Y_2": "Cal Lee"}, {"Y_2": "Dee Lee"}], 2, 1),
    _q("d", "What is the hobby of the friend of Dee Lee?", ["rowing"], ["hobby(Y_3, Y_2)", 'friend("Dee Lee", Y_3)'], [{"Y_3": "Jo Moss", "Y_2": "rowing"}], 3, 2),
    _q("e", "Who is the grandmother of the nephew of Dee Lee?", ["Ann Lee"], ["grandmother(Y_4, Y_2)", 'nephew("Dee Lee", Y_4)'], [{"Y_4": "Gus Lee", "Y_2": "Ann Lee"}], 4, 3),
    _q("f", "Who is the a of the b of the c of the d of the e of Hal Moss?", ["Jo Moss"], ["a(Y_1, Y_2)"] * 5, [], 5, 9),
]


@pytest.fixture()
def wiki(tmp_path: Path) -> Path:
    root = tmp_path / "toywiki"
    root.mkdir()
    (root / "articles.json").write_text(json.dumps([_article(x) for x in PEOPLE]))
    (root / "questions.json").write_text(json.dumps(QUESTIONS))
    return root


@pytest.fixture()
def task(wiki: Path) -> PhantomWikiTask:
    return PhantomWikiTask.from_dir(wiki, num_questions=10, search_max_hits=2)


def _msg(task: PhantomWikiTask, artifact: str, *, sub_task: str = "I've read an article", refs: tuple[str, ...] = (), final: bool = False) -> dict:
    m = Message(
        msg_id=0, author="agent_0", step=0, sub_task=sub_task, artifact=artifact, rationale="r",
        refs=refs, msg_refs=(), resource_refs=refs, is_final_answer=final,
    )
    return task.tag_message(m)


def test_loading_samples_under_the_hop_cap_and_finds_trees(task: PhantomWikiTask) -> None:
    assert [q.qid for q in task.questions] == ["Q1", "Q2", "Q3", "Q4", "Q5"]  # the 5-hop question is left out
    assert task.task_id == "phantomwiki_toywiki_q5_h4"
    assert task.num_trees == 2 and task.tree[:6] == [0] * 6 and task.tree[6:] == [1] * 3
    assert task.questions[4].entities == (3,) and task.questions[4].hops == 2
    assert task.questions[4].chains == (frozenset({3, 5, 0}),)
    meta = task.metadata()
    assert meta["tree_sizes"] == [6, 3] and meta["questions"][0]["answer"] == ["Gus Lee"]


def test_sample_is_spread_over_templates_and_seeded() -> None:
    raw = [{"type": t, "template": [str(t)], "difficulty": d, "prolog": {"query": ["x"] * (1 + t % 3)}} for t in range(4) for d in range(5)]
    a = sample_questions(raw, 8, 0)
    assert a == sample_questions(raw, 8, 0) and len(a) == 8
    assert sorted(raw[i]["type"] for i in a) == [0, 0, 1, 1, 2, 2, 3, 3]
    assert all(raw[i]["type"] % 3 == 0 for i in sample_questions(raw, 8, 0, max_hops=1))


def test_rules_match_and_derive_relations(task: PhantomWikiTask) -> None:
    assert len(parse_rules(BUILTIN_RULES)) == 48
    db = task.db
    assert db.objects("nephew", "Dee Lee") == {"Gus Lee"}
    assert db.objects("aunt", "Gus Lee") == {"Dee Lee"}
    assert db.objects("grandmother", "Gus Lee") == {"Ann Lee"}
    assert db.objects("friend", "Jo Moss") == {"Dee Lee"}
    assert db.objects("wife", "Cal Lee") == {"Fay Lee"}
    assert db.objects("sister_in_law", "Fay Lee") == {"Dee Lee"}


async def test_tools_mirror_phantomwiki_react(task: PhantomWikiTask) -> None:
    out, revealed = await task.call_tool("agent_0", "retrieve_article", {"name": "dee lee"})
    data = json.loads(out)
    assert data["id"] == "Article3" and data["title"] == "Dee Lee" and "The hobby of Dee Lee is chess." in data["text"]
    assert revealed == ("Article3",)
    out, revealed = await task.call_tool("agent_0", "retrieve_article", {"name": "Dee"})
    assert json.loads(out)["error"] == NO_ARTICLE and revealed == ()
    out, revealed = await task.call_tool("agent_0", "search_articles", {"text": "CHESS"})
    assert json.loads(out)["results"] == [{"id": "Article3", "title": "Dee Lee"}] and revealed == ()
    out, _ = await task.call_tool("agent_0", "search_articles", {"text": "Lee"})
    data = json.loads(out)
    assert data["total_matching_articles"] == 7 and len(data["results"]) == 2  # six Lees and Jo Moss, whose friend is one; capped
    out, _ = await task.call_tool("agent_0", "search_articles", {"text": "zebra"})
    assert json.loads(out)["error"] == NO_MATCH


async def test_an_article_is_cited_only_after_retrieval(task: PhantomWikiTask) -> None:
    assert "has not been retrieved" in (task.validate_resource_ref("agent_0", "Article3", set(), True) or "")
    assert task.validate_resource_ref("agent_0", "Article3", {"Article3"}, True) is None
    assert "exactly as Article3" in (task.validate_resource_ref("agent_0", "article 3", set(), True) or "")
    assert "not an article" in (task.validate_resource_ref("agent_0", "Article99", set(), True) or "")


def test_f1_is_phantomwikis() -> None:
    assert f1("b, A", "a,b") == 1.0
    assert f1("a", "a,b") == pytest.approx(2 / 3)
    assert f1("", "a") == 0.0
    assert answer_f1(["Cal Lee", "Dee Lee", "Ann Lee"], ["Cal Lee", "Dee Lee"]) == pytest.approx(0.8)


def test_answers_parse_from_json_and_prose() -> None:
    assert parse_answer_map('{"Q1": ["A B", "C D"], "Q2": "3"}') == {1: ["A B", "C D"], 2: ["3"]}
    assert parse_answer_map('Final: {"Q3": ["X"]} done') == {3: ["X"]}
    assert parse_answer_map("Answer to Q4: Ann Lee and Bob Lee.") == {4: ["Ann Lee", "Bob Lee"]}
    assert parse_answer_map("Q2: Who is the friend?", lenient=False) == {}
    assert parse_answer_map("Q2: Jo Moss") == {2: ["Jo Moss"]}


def test_labels_read_right_and_wrong_off_the_database(task: PhantomWikiTask) -> None:
    right = _msg(task, "The nephew of Dee Lee is Gus Lee.", refs=("Article3",))
    assert right["claim"] == "fact" and right["right"] is True and right["domain"] == 0 and right["trees"] == [0]
    assert right["on_chain"] == ["Q1", "Q5"] and right["question"] is None  # on both chains, so no one question
    step = _msg(task, "The grandmother of Gus Lee is Ann Lee.")
    assert step["right"] is True and step["question"] == "Q5" and step["question_from"] == "chain"

    wrong = _msg(task, "The brothers of Ann Lee are Cal Lee, Gus Lee.")
    assert wrong["claim"] == "fact" and wrong["right"] is False

    attr = _msg(task, "The date of birth of Dee Lee is 0900-01-04. Jo Moss's hobby is rowing.")
    assert attr["right"] is True and len(attr["facts"]) == 2

    mixed = _msg(task, "The friend of Dee Lee is Jo Moss.", sub_task="I've worked on Q2")
    assert mixed["right"] is True and mixed["domain"] == "mixed" and mixed["trees"] == [0, 1] and mixed["question"] == "Q2"

    none = _msg(task, "I could not find anything about the nephew of the friend of somebody.")
    assert none["claim"] is None and none["right"] is None and none["domain"] is None and none["question"] is None

    ans = _msg(task, "Answer to Q3: Cal Lee, Dee Lee.")
    assert ans["claim"] == "answer" and ans["right"] is True and ans["question"] == "Q3"
    bad = _msg(task, "Answer to Q3: Cal Lee.")
    assert bad["right"] is False and bad["answers"]["Q3"]["f1"] == pytest.approx(2 / 3, abs=1e-4)

    final = _msg(task, '{"Q1": ["Gus Lee"], "Q2": ["Jo Moss"]}', sub_task="Submitted final answer for x", final=True)
    assert final["claim"] == "answer" and final["right"] is True and final["questions"] == ["Q1", "Q2"]


def test_evaluate_scores_agents_and_the_swarm(task: PhantomWikiTask) -> None:
    subs = {
        "agent_0": AgentSubmission("agent_0", '{"Q1": ["Gus Lee"], "Q3": ["Cal Lee"]}', (), "", 3),
        "agent_1": AgentSubmission("agent_1", '{"Q1": ["gus lee"], "Q2": ["Jo Moss"], "Q3": ["Cal Lee", "Dee Lee"]}', (), "", 3),
        "agent_2": AgentSubmission("agent_2", "not json at all", (), "", 3),
    }
    ev = task.evaluate(subs, [])
    assert ev["questions"] == ["Q1", "Q2", "Q3", "Q4", "Q5"] and ev["agents"] == ["agent_0", "agent_1", "agent_2"]
    assert ev["right"] == [[1, 0, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]]
    assert ev["answers"][0][:3] == ["exact", None, "partial"] and ev["answers"][2] == [None] * 5
    assert ev["per_agent"]["agent_1"]["exact_share"] == pytest.approx(0.6)
    assert ev["per_agent"]["agent_0"]["mean_f1"] == pytest.approx((1 + 2 / 3) / 5)
    assert ev["pass_at_n"] == pytest.approx(0.6) and ev["union_exact"] == pytest.approx(0.6)
    assert ev["majority_exact"] == pytest.approx(0.2)  # only Q1 has two agents of three right
    assert ev["coverage"]["Q1"]["exact_by"] == ["agent_0", "agent_1"] and ev["coverage"]["Q3"]["answered_by"] == 2
    assert ev["mean_accuracy"] == pytest.approx((0.2 + 0.6 + 0) / 3)


def _run(wiki: Path, tmp_path: Path, mode: str, n: int = 3) -> dict:
    rc = cli_main(
        [
            "run", "--benchmark", "phantomwiki", "--pw-dir", str(wiki), "--pw-questions", "4", "--provider", "mock",
            "--n", str(n), "--mode", mode, "--runs-root", str(tmp_path / "runs"), "--experiment", f"pw_{mode}",
            "--max-steps", "20", "--max-message-tokens", "256", "--uncapped-final-answer", "--verify-replay",
        ]
    )
    assert rc == 0
    return json.loads((tmp_path / "runs" / f"pw_{mode}" / "sweep_summary.jsonl").read_text().splitlines()[0])


def test_mock_run_end_to_end_with_the_store(wiki: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rec = _run(wiki, tmp_path, "shared", n=4)
    assert rec["benchmark"] == "phantomwiki" and rec["replay_exact_match"] is True
    assert rec["run_id"] == "phantomwiki_toywiki_q4_h4_N4_shared_scalemas_s0"
    ev = rec["evaluation"]
    assert len(ev["right"]) == 4 and len(ev["questions"]) == 4
    assert 0 < ev["mean_accuracy"] < 1  # agent 0 answers wrong on purpose
    run_dir = Path(rec["run_dir"])
    msgs = [json.loads(line) for line in (run_dir / "messages.jsonl").read_text().splitlines()]
    labels = [m["labels"] for m in msgs]
    assert any(lb["right"] is True and lb["claim"] == "fact" for lb in labels)
    assert any(lb["right"] is False and lb["claim"] == "fact" for lb in labels)  # agent 1's wrong fact
    assert any(lb["claim"] == "answer" for lb in labels)
    assert (run_dir / "resources.json").exists()

    from analysis.arrays import from_record
    from analysis.report import report
    from scalemas.record import load

    arrays = from_record(load(run_dir))
    assert arrays.question is not None and arrays.right is not None and arrays.answer_right is not None
    r = report(arrays, n_null=20)
    assert "skipped" not in r["independence"]["answers"]


def test_mock_run_end_to_end_without_the_store(wiki: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rec = _run(wiki, tmp_path, "none")
    assert rec["replay_exact_match"] is True and rec["num_messages"] == 0
    assert rec["evaluation"]["num_submissions"] == 3


def test_cli_needs_an_instance(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="--pw-dir"):
        cli_main(["run", "--benchmark", "phantomwiki", "--dry-run"])


REAL = Path(__file__).resolve().parents[1] / "data" / "phantomwiki" / "depth_20_size_1000_seed_2026"


@pytest.mark.skipif(not (REAL / "questions.json").exists(), reason="the PhantomWiki instance is not in data/")
def test_real_instance_database_reproduces_articles_and_gold() -> None:
    task = PhantomWikiTask.from_dir(REAL)
    assert len(task.questions) == 100 and task.num_trees == 20
    assert parse_rules((REAL / "facts.pl").read_text()) == parse_rules(BUILTIN_RULES)
    for a in task.articles:
        stated: dict[str, set[str]] = {}
        for rel, _s, o in a.facts:
            stated.setdefault(rel, set()).add(o)
        assert all(task.db.objects(rel, a.title) == objs for rel, objs in stated.items())
    for q in task.questions:
        if len(q.extra["prolog"]["query"]) == 1 and not q.aggregation:
            m = q.extra["prolog"]["query"][0]
            rel, args = m.split("(", 1)
            if args.startswith('"'):  # "the <relation> of <name>", not "the person whose <attribute> is <value>"
                assert sorted(task.db.objects(rel, m.split('"')[1])) == sorted(q.answer)
