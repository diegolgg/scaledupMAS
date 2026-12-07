"""Contradiction-audit rules that make pairs harder: novel prose, distance, wording, and the stricter gates (no model)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

from audit_fixtures import TOY, find, toy_record, toy_snippets, write_toy_projects
from tasks.audit.admit import Flag, FlagsOut, Report, ReportsOut, admit_pair
from tasks.audit.cut import Snippet
from tasks.audit.edits import Replacement, added_words, near_copy_of
from tasks.audit.freeze import spacers_for
from tasks.audit.llm import Answer, Usage
from tasks.audit.novelty import merge_spans, novel_spans
from tasks.audit.plant import EditOut, JudgeOut, PlantConfig, Planter, ReplacementOut, Subject, SubjectOut
from tasks.audit.propose import propose_candidates, write_candidates


def _snip(sid: str, text: str, *, path: str = "a.rst", chunk: int = 0) -> Snippet:
    return Snippet(
        id=sid,
        project="toy",
        path=f"docs/{path}",
        doc_path=f"toy/{path}",
        file_index=0,
        chunk=chunk,
        n_chunks=1,
        tokens=20,
        text=text,
        prose=[(0, len(text))],
    )


# -- novelty -----------------------------------------------------------------------------------


def test_novel_spans_ignore_moved_and_lightly_reworded_sentences() -> None:
    old = [_snip("toy/0", "The pool keeps at most ten idle connections per engine by default. Sessions are cheap to create.")]
    text = (
        "Sessions are cheap to create. The pool keeps at most ten idle connections per engine by default, as before. "
        "Write-only collections never load their members unless they are iterated explicitly."
    )
    spans = novel_spans([_snip("toy/1", text)], old)
    assert [text[s:e] for s, e in spans["toy/1"]] == [
        "Write-only collections never load their members unless they are iterated explicitly."
    ]


def test_merge_spans_joins_spans_across_whitespace_only() -> None:
    text = "First new one. Second new one. Old one. Third new one."
    assert merge_spans(text, [(0, 14), (15, 30), (40, 54)]) == [(0, 30), (40, 54)]


def test_near_copy_and_added_words() -> None:
    partner = "Intro. If no such condition is found, the status of the condition is defaulted to False. More."
    assert near_copy_of("If no such condition is found, the status of the condition is defaulted to Unknown.", partner)
    assert near_copy_of("The collections package understands lists, sets and dicts.", "The ORM instruments dict-like methods.") is None
    assert added_words([Replacement("ten idle", "twenty idle"), Replacement("is kept", "is kept unless pool_size is given")]) == 4
    # A copy with a clause dropped is still a copy, though under half of the union of trigrams is shared.
    copy = "The container runtime (such as containerd or CRI-O) must support the `mount_options` field in the CRI `Mount` message."
    assert near_copy_of(copy, "Note. The container runtime must also support the `mount_options` field in the CRI `Mount` message.")


# -- candidates --------------------------------------------------------------------------------


def test_propose_keeps_halves_apart_and_edits_only_new_prose() -> None:
    s0 = _snip("toy/0", "Zephyr pools recycle quorum handles after ninety seconds of idleness.", path="x.rst", chunk=0)
    s1 = _snip("toy/1", "Zephyr pools never recycle quorum handles while a transaction holds them.", path="x.rst", chunk=1)
    s2 = _snip("toy/2", "Quorum handles held by zephyr pools expire after two minutes of idleness.", path="y.rst")
    s3 = _snip("toy/3", "Quorum handles held by zephyr pools expire after two minutes of idleness, too.", path="z.rst")
    novel = {"toy/2": [(0, len(s2.text))]}
    cands = propose_candidates([s0, s1, s2, s3], min_shared=2, min_gap=3, novel=novel, min_novel_chars=40)
    got = {(c.a, c.b): c for c in cands}
    assert ("toy/0", "toy/1") not in got  # one file, adjacent
    assert ("toy/2", "toy/3") not in got  # the only new sentence is repeated nearly word for word
    assert got[("toy/0", "toy/2")].editable == ("toy/2",) and got[("toy/0", "toy/2")].kind == "cross"
    # Without novelty both snippets may be edited, and without a gap close halves are kept.
    plain = {(c.a, c.b): c for c in propose_candidates([s0, s1, s2, s3], min_shared=2)}
    assert plain[("toy/0", "toy/1")].editable == ("toy/0", "toy/1") and plain[("toy/0", "toy/1")].adjacent


# -- planting ----------------------------------------------------------------------------------

NOVEL = "This protects applications against servers that drop idle sockets silently."


class _Stub:
    """Subject, edit, and judge stub; with `obey`, the edit changes the first listed editable sentence."""

    family = "stub"

    def __init__(self, name: str, *, obey: bool = True) -> None:
        self.name = name
        self.obey = obey

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        usage = Usage(cost_usd=0.01)
        if schema is SubjectOut:
            a = re.search(r'<snippet id="A">\n(.*?)\n</snippet>', user, re.S).group(1)
            b = re.search(r'<snippet id="B">\n(.*?)\n</snippet>', user, re.S).group(1)
            ev = lambda t: " ".join(t.split()[:3])  # noqa: E731
            return Answer(SubjectOut(subjects=[Subject(subject="s", evidence_a=ev(a), evidence_b=ev(b))]), usage, self.name)
        if schema is EditOut:
            listed = re.search(r"Editable sentences of snippet ([AB]) [^\n]*\n1\. ([^\n]+)", user)
            if self.obey and listed:
                label, sentence = listed.group(1), listed.group(2)
            else:
                label = "A"
                body = re.search(r'<snippet id="A" file="[^"]+">\n(.*?)\n</snippet>', user, re.S).group(1)
                # The first unindented prose line, wherever it is: usually not a new sentence.
                sentence = next(ln for ln in body.split("\n") if len(ln) >= 25 and ln[0].isalpha() and "==" not in ln)
            new = sentence.replace(" is ", " is never ", 1) if " is " in sentence else sentence[:-1] + " never."
            out = EditOut(edit_snippet=label, subject="s", replacements=[ReplacementOut(old=sentence, new=new)], conflict="c", partner_quote="")
            return Answer(out, usage, self.name)
        return Answer(JudgeOut(reads_naturally=True, not_from_memory=True, self_consistent=True, true_conflict=True, notes=""), usage, self.name)


class _Adversary:
    """Reads a snippet alone: `knows` flags the edited sentence only; otherwise it flags the new sentence in either version."""

    family = "stub"
    name = "adversary"

    def __init__(self, *, knows: bool) -> None:
        self.knows = knows

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        flat = " ".join(user.split())
        edited = NOVEL[:-1] + " never." in flat
        flags = []
        if edited or not self.knows:
            quote = NOVEL[:-1] + " never." if edited else NOVEL
            flags.append(Flag(quote=quote, reason="Servers that drop sockets are why recycling exists."))
        return Answer(FlagsOut(flags=flags), Usage(cost_usd=0.02), self.name)


class _Blind:
    """A solver that never sees a contradiction."""

    family = "stub"
    name = "blind"

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        return Answer(ReportsOut(reports=[]), Usage(cost_usd=0.001), self.name)


def _plant_novel(
    tmp_path: Path, edit: _Stub, adversary: _Adversary | None = None, solver: _Blind | None = None
) -> tuple[list[dict], list[dict], Snippet]:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    holder = find(snippets, NOVEL)
    # The sentence's offsets in the hard-wrapped text.
    m = re.search(r"\s+".join(map(re.escape, NOVEL.split())), holder.text)
    assert m is not None
    novelty = {"cutoff": "2026-07-01", "snippets": {holder.id: [[m.start(), m.end()]]}}
    (projects / "toy" / "novelty.json").write_text(json.dumps(novelty))
    cands = propose_candidates(snippets, max_df=8, min_shared=1, novel={holder.id: [(m.start(), m.end())]}, min_novel_chars=40)
    assert cands and all(c.editable == (holder.id,) for c in cands)
    write_candidates(projects / "toy" / "candidates.jsonl", cands)
    cfg = PlantConfig(
        run_dir=tmp_path / "plant",
        projects_root=projects,
        min_prose_chars=40,
        quota_within=1,
        quota_cross=1,
        concurrency=1,
        edit_attempts=1,
        require_novelty=True,
        max_attempts_per_project=4,
    )
    planter = Planter(
        cfg,
        subject_model=_Stub("subj"),
        edit_model=edit,
        judges=[_Stub("judge")],
        adversaries=[adversary] if adversary else [],
        solver=solver,
    )
    asyncio.run(planter.run([TOY]))
    read = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []  # noqa: E731
    return read(cfg.run_dir / "attempts.jsonl"), read(cfg.run_dir / "accepted.jsonl"), holder


def test_planter_edits_only_new_sentences(tmp_path: Path) -> None:
    attempts, accepted, holder = _plant_novel(tmp_path, _Stub("edit"))
    assert accepted, [a["reason"] for a in attempts]
    for rec in accepted:
        assert rec["edited_source"] == holder.id and rec["novelty"] is True
        assert [r["old"] for r in rec["replacements"]] == [NOVEL]


def test_planter_rejects_edits_outside_new_sentences(tmp_path: Path) -> None:
    attempts, accepted, _ = _plant_novel(tmp_path, _Stub("edit", obey=False))
    assert not accepted and attempts
    assert all(a["stage"] == "checks" and "editable" in a["reason"] for a in attempts), [a["reason"] for a in attempts]


def test_planter_rejects_edits_a_strong_model_spots_alone(tmp_path: Path) -> None:
    attempts, accepted, _ = _plant_novel(tmp_path, _Stub("edit"), _Adversary(knows=True))
    assert not accepted and attempts
    assert all("strong model reading the edited snippet alone" in a["reason"] for a in attempts)
    log = attempts[0]["edit_attempts"][0]["model_checks"]["adversaries"][0]
    assert log["flags"] and "flags_original_too" not in log


def test_planter_keeps_edits_whose_original_a_strong_model_doubts_too(tmp_path: Path) -> None:
    attempts, accepted, _ = _plant_novel(tmp_path, _Stub("edit"), _Adversary(knows=False))
    assert accepted, [a["reason"] for a in attempts]
    assert attempts[0]["edit_attempts"][0]["model_checks"]["adversaries"][0]["flags_original_too"] is True


def test_planter_rejects_edits_a_weak_reader_does_not_see(tmp_path: Path) -> None:
    attempts, accepted, _ = _plant_novel(tmp_path, _Stub("edit"), solver=_Blind())
    assert not accepted and attempts
    assert all("did not report a contradiction" in a["reason"] for a in attempts)
    assert attempts[0]["edit_attempts"][0]["model_checks"]["solver"] == {"model": "blind", "hit": False, "error": None}


def test_planter_requires_novelty_when_asked(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    write_toy_projects(projects)
    write_candidates(projects / "toy" / "candidates.jsonl", propose_candidates(toy_snippets(), min_shared=1))
    cfg = PlantConfig(run_dir=tmp_path / "plant", projects_root=projects, require_novelty=True)
    planter = Planter(cfg, subject_model=_Stub("s"), edit_model=_Stub("e"), judges=[_Stub("j")])
    with pytest.raises(FileNotFoundError, match="novelty"):
        asyncio.run(planter.run([TOY]))


# -- admission ---------------------------------------------------------------------------------


class _Model:
    family = "stub"

    def __init__(self, name: str, *, guess: bool = False, report_original: bool = False, unfamiliar: bool = False) -> None:
        self.name = name
        self.guess = guess
        self.report_original = report_original
        self.unfamiliar = unfamiliar  # flags the sentence about the pool limit in either version

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        if schema is FlagsOut:
            quote = "Example"
            if self.guess and "twenty idle" in user:
                quote = "The pool keeps at most twenty idle connections per engine by default."
            elif self.unfamiliar:
                n = "twenty" if "twenty idle" in user else "ten"
                quote = f"The pool keeps at most {n} idle connections per engine by default."
            return Answer(FlagsOut(flags=[Flag(quote=quote, reason="r")]), Usage(cost_usd=0.001), self.name)
        idx = [int(x) for x in re.findall(r'<snippet index="(\d+)"', user)]
        hit = "twenty idle connections" in user or self.report_original
        reports = [Report(snippet_a=idx[0], snippet_b=idx[1], quote_a="q", quote_b="q", reason="r")] if hit else []
        return Answer(ReportsOut(reports=reports), Usage(cost_usd=0.001), self.name)


@pytest.mark.parametrize(
    ("strong_guesses", "control_reports", "admitted"),
    [(False, False, True), (True, False, False), (False, True, False)],
)
def test_admission_gates_on_every_guesser_and_control(strong_guesses: bool, control_reports: bool, admitted: bool) -> None:
    snippets = toy_snippets()
    rec = toy_record(snippets)
    by_id = {s.id: s for s in snippets}
    summary, log = asyncio.run(
        admit_pair(
            rec,
            by_id[rec["partner_source"]],
            by_id[rec["edited_source"]],
            solver=_Model("weak"),
            guessers=[_Model("weak"), _Model("strong", guess=strong_guesses)],
            controls=[_Model("strong", report_original=control_reports)],
            gate="all",
            trials=5,
        )
    )
    assert summary["admitted"] is admitted, summary["reasons"]
    assert summary["models"]["gate"] == ["weak", "strong"] and summary["models"]["controls"] == ["strong"]
    assert set(summary["original_by_model"]) == {"weak", "strong"}
    # Every trial runs for an admitted pair. A guesser that flags the edit is also shown the unedited
    # snippet, and a failing control stops after two hits.
    expected = {(False, False): 25, (True, False): 5 + 5 + 5, (False, True): 10 + 5 + 2}
    assert len(log) == expected[(strong_guesses, control_reports)]


# -- freeze ------------------------------------------------------------------------------------


def test_spacers_keep_the_stretch_between_halves_of_one_file() -> None:
    same = [_snip(f"toy/{k}", f"Paragraph {k} of one file.", path="x.rst", chunk=k) for k in range(5)]
    other = _snip("toy/5", "Another file.", path="y.rst")
    snippets = [*same, other]
    assert spacers_for(snippets, [("toy/0", "toy/4")], {"toy/0", "toy/4"}) == {"toy/1", "toy/2", "toy/3"}
    # Across files, one snippet after the first half suffices.
    assert spacers_for(snippets, [("toy/2", "toy/5")], {"toy/2", "toy/5"}) == {"toy/3"}


def test_admission_discounts_flags_that_the_original_gets_too() -> None:
    """A guesser that flags the sentence in both versions does not know which is right, so it does not guess the edit."""
    snippets = toy_snippets()
    rec = toy_record(snippets)
    by_id = {s.id: s for s in snippets}
    summary, log = asyncio.run(
        admit_pair(
            rec,
            by_id[rec["partner_source"]],
            by_id[rec["edited_source"]],
            solver=_Model("weak"),
            guessers=[_Model("unfamiliar", unfamiliar=True)],
            gate="all",
            trials=5,
        )
    )
    g = summary["edited_only"]["unfamiliar"]
    assert g["rate"] == 1.0 and g["original_rate"] == 1.0 and g["excess"] == 0.0
    assert summary["admitted"], summary["reasons"]
    assert sum(1 for r in log if r["condition"] == "original_only") == 5


def test_claim_kind_adds_its_rule_to_the_edit_prompt() -> None:
    from tasks.audit.plant import CLAIM_KINDS, edit_prompt

    a, b = toy_snippets()[:2]
    plain = edit_prompt(a, b, [], None)
    behavior = edit_prompt(a, b, [], None, claim_kind="behavior")
    assert CLAIM_KINDS["behavior"].strip() in behavior and "10." not in plain
    assert "Change a value" in edit_prompt(a, b, [], None, claim_kind="value")


def test_paper_recipe_uses_the_papers_instruction_and_criteria() -> None:
    from tasks.audit.plant import PAPER_EDIT_RULES, Replacement, edit_prompt, judge_prompt

    a, b = toy_snippets()[:2]
    paper = edit_prompt(a, b, [], None, recipe="paper")
    assert "Rewrite the prose of" in paper and "equally plausible" not in paper and PAPER_EDIT_RULES
    reps = [Replacement("x", "y")]
    assert "non-trivial" in judge_prompt("p", a, b, b.text, reps, "c", recipe="paper")
    assert "same case" in judge_prompt("p", a, b, b.text, reps, "c")


def test_see_models_record_who_can_see_an_admitted_conflict() -> None:
    snippets = toy_snippets()
    rec = toy_record(snippets)
    by_id = {s.id: s for s in snippets}

    class _Blindish(_Model):
        async def ask(self, system: str, user: str, schema: type) -> Answer:
            if schema is FlagsOut:
                return await super().ask(system, user, schema)
            return Answer(ReportsOut(reports=[]), Usage(cost_usd=0.001), self.name)

    summary, log = asyncio.run(
        admit_pair(
            rec,
            by_id[rec["partner_source"]],
            by_id[rec["edited_source"]],
            solver=_Model("strong"),
            guessers=[_Model("strong")],
            gate="all",
            trials=5,
            see_models=[_Model("strong"), _Blindish("weak")],
        )
    )
    assert summary["admitted"], summary["reasons"]
    assert summary["both"]["rate"] == 1.0  # the solver's own rate, not mixed with the other models
    assert summary["both_by_model"]["strong"]["rate"] == 1.0 and summary["both_by_model"]["weak"]["rate"] == 0.0


def test_snapshot_cut_keeps_files_that_today_excludes(tmp_path: Path) -> None:
    from tasks.audit.cut import cut_project, load_snippets

    docs = tmp_path / "sources" / TOY.name / TOY.doc_root
    docs.mkdir(parents=True)
    body = "A paragraph long enough to be kept as prose in a snippet of its own, with several words.\n"
    (docs / "guide.rst").write_text("Guide\n=====\n\n" + body)
    (docs / "release-notes.rst").write_text("Notes\n=====\n\n" + body.replace("A paragraph", "One paragraph"))
    cut_project(TOY, tmp_path / "sources", tmp_path / "now")
    cut_project(TOY, tmp_path / "sources", tmp_path / "snap", filter_files=False)
    assert {s.path for s in load_snippets(tmp_path / "now", TOY.name)} == {"docs/guide.rst"}
    assert {s.path for s in load_snippets(tmp_path / "snap", TOY.name)} == {"docs/guide.rst", "docs/release-notes.rst"}


def test_avoid_runs_keeps_sibling_runs_from_sharing_snippets(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    (projects / TOY.name / "candidates.jsonl").write_text("")
    sibling = tmp_path / "plant" / "sibling"
    sibling.mkdir(parents=True)
    used = {"project": TOY.name, "edited_source": snippets[0].id, "partner_source": snippets[1].id}
    (sibling / "accepted.jsonl").write_text(json.dumps(used) + "\n")
    cfg = PlantConfig(run_dir=tmp_path / "plant" / "mine", projects_root=projects, avoid_runs=("sibling",))
    planter = Planter(cfg, subject_model=_Stub("s"), edit_model=_Stub("e"), judges=[_Stub("j")])
    assert {snippets[0].id, snippets[1].id} <= planter._state(TOY).used
