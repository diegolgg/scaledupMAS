"""Contradiction-audit builder: markup, cut, propose, edit checks, plant walk, admission, and freeze (no model, no network)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from audit_fixtures import TOY, claude_message, find, mock_claude_client, toy_record, toy_snippets, write_toy_projects
from swarm.cli import main as cli_main
from tasks.audit.admit import admit_pair, overlaps_edit
from tasks.audit.cli import load_plant_records
from tasks.audit.cut import cut_file, included_files, pack_paragraphs
from tasks.audit.edits import (
    Replacement,
    apply_replacements,
    check_edit,
    diff_stats,
    formatting_only,
    normalize_for_match,
)
from tasks.audit.freeze import freeze_instance, select_pairs
from tasks.audit.llm import Answer, BatchClaudeJSON, CachedPrefix, ClaudeJSON, MessageBatcher, Usage, cost_of
from tasks.audit.markup import classify_lines, prose_spans, split_paragraphs
from tasks.audit.plant import (
    SCREEN_TASK,
    EditOut,
    JudgeOut,
    PlantConfig,
    Planter,
    ReplacementOut,
    ScreenOut,
    Subject,
    SubjectOut,
    quoted_in,
    screen_prompt,
    subject_prompt,
)
from tasks.audit.propose import propose_candidates, terms_of, write_candidates
from tasks.audit.sources import SOURCES, exclusion_reason
from tasks.audit.task import ContradictionAuditTask

# -- markup ------------------------------------------------------------------------------------

RST = """Title
=====

Some prose that may be edited. It continues
on a second line::

    code_block = 1

.. note::

   Admonition prose is editable too.

.. code-block:: python

   x = 2

- a list item
  continued

+-----+-----+
| a   | b   |
+-----+-----+

:param x: a field

>>> doctest()
1
"""

MD = """---
title: T
---

# Heading

Prose line one
and two.

```bash
echo hi
```

| a | b |
|---|---|
| 1 | 2 |

- item
lazy continuation

{{< note >}}
Note prose.
{{< /note >}}
"""


def _labels(text: str, fmt: str) -> dict[str, str]:
    lines = text.split("\n")
    return {line.strip(): lab for line, lab in zip(lines, classify_lines(lines, fmt)) if line.strip()}


def test_rst_classifier_marks_only_prose() -> None:
    lab = _labels(RST, "rst")
    assert lab["Title"] == "heading" and lab["====="] == "heading"
    assert lab["Some prose that may be edited. It continues"] == "prose"
    assert lab["code_block = 1"] == "code"
    assert lab["Admonition prose is editable too."] == "prose"
    assert lab["x = 2"] == "code"
    assert lab["- a list item"] == "list" and lab["continued"] == "list"
    assert lab["| a   | b   |"] == "table"
    assert lab[":param x: a field"] == "field"
    assert lab[">>> doctest()"] == "code" and lab["1"] == "code"


def test_md_classifier_marks_only_prose() -> None:
    lab = _labels(MD, "md")
    assert lab["title: T"] == "meta"
    assert lab["# Heading"] == "heading"
    assert lab["Prose line one"] == "prose" and lab["and two."] == "prose"
    assert lab["echo hi"] == "code"
    assert lab["| 1 | 2 |"] == "table"
    assert lab["- item"] == "list" and lab["lazy continuation"] == "list"
    assert lab["{{< note >}}"] == "directive" and lab["Note prose."] == "prose"


def test_prose_spans_cover_consecutive_prose_lines() -> None:
    text = "a b\nc d\n\n    code\n\ne f"
    spans = prose_spans(text, ["prose", "prose", "blank", "code", "blank", "prose"])
    assert [text[s:e] for s, e in spans] == ["a b\nc d", "e f"]


# -- cut ---------------------------------------------------------------------------------------


def test_pack_paragraphs_closes_after_reaching_target() -> None:
    assert pack_paragraphs([400, 500, 300, 900, 100], 1024) == [[0, 1, 2], [3, 4]]
    assert pack_paragraphs([2000], 1024) == [[0]]


def test_cut_file_never_splits_paragraphs_and_skips_long_ones() -> None:
    text = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(6))
    pieces, skip = cut_file(text, fmt="rst", target=80)
    assert skip is None and len(pieces) > 1
    rejoined = "\n\n".join(body for body, _prose, _tok in pieces)
    assert split_paragraphs(rejoined.split("\n")) and rejoined == text
    _, skip = cut_file("word " * 400, fmt="rst", target=80)
    assert skip == "paragraph_over_twice_target"


def test_exclusion_rules() -> None:
    numpy = next(s for s in SOURCES if s.name == "numpy")
    assert exclusion_reason("release/2.0.0-notes.rst", numpy) == "release_notes"
    assert exclusion_reason("dev/index.rst", numpy) == "project_specific"
    assert exclusion_reason("numpy_2_0_migration_guide.rst", numpy) == "migration"
    assert exclusion_reason("_templates/autosummary/base.rst", numpy) == "tooling"
    assert exclusion_reason("reference/arrays.ndarray.rst", numpy) is None
    assert exclusion_reason("user/whatsnew.rst", numpy) == "release_notes"


def test_included_files_are_detected(tmp_path: Path) -> None:
    (tmp_path / "a.rst").write_text("Intro\n\n.. include:: parts/b.rst\n")
    (tmp_path / "parts").mkdir()
    (tmp_path / "parts" / "b.rst").write_text("Fragment\n")
    assert included_files(tmp_path, ["a.rst", "parts/b.rst"]) == {"parts/b.rst"}


# -- propose -----------------------------------------------------------------------------------


def test_terms_and_candidates() -> None:
    assert terms_of("The pool_size is 10 and SQL") == {"pool_size", "10"}
    snippets = toy_snippets()
    cands = propose_candidates(snippets, max_df=8, min_shared=2)
    assert cands, "the toy corpus shares rare terms"
    assert [c.rank for c in cands] == list(range(len(cands)))
    assert all(cands[i].shared >= cands[i + 1].shared for i in range(len(cands) - 1))
    by_id = {s.id: s for s in snippets}
    for c in cands:
        assert (c.kind == "within") == (by_id[c.a].path == by_id[c.b].path)


# -- edits -------------------------------------------------------------------------------------


def test_check_edit_accepts_a_small_prose_edit_and_finds_its_sentence() -> None:
    snippets = toy_snippets()
    rec = toy_record(snippets)
    assert rec["sentences"] == ["The pool keeps at most twenty idle connections per engine by default."]
    assert "most twenty" in rec["markers"]
    assert rec["places"] == 1 and rec["changed_fraction"] < 0.1


def test_check_edit_rejections() -> None:
    snippets = toy_snippets()
    s = find(snippets, "The pool keeps at most ten idle connections per engine by default.")
    others = [normalize_for_match(x.text) for x in snippets if x.id != s.id]
    heading = check_edit(s.text, [Replacement("Connection Pooling", "Connection Caching")], s.prose, others)
    assert not heading.ok and "not natural-language prose" in heading.error
    code_snippet = find(snippets, 'create_engine("toy://", pool_size=10)')
    code = check_edit(code_snippet.text, [Replacement('pool_size=10', 'pool_size=20')], code_snippet.prose, others)
    assert not code.ok and "not natural-language prose" in code.error
    missing = check_edit(s.text, [Replacement("text that is not there", "x")], s.prose, others)
    assert not missing.ok and "not found" in missing.error
    fmt = check_edit(s.text, [Replacement("by default.", "by default .")], s.prose, others)
    assert not fmt.ok and "only formatting" in fmt.error
    big = check_edit(
        s.text,
        [Replacement("The pool keeps at most ten idle connections per engine by default.", "Everything here changes " * 30)],
        s.prose,
        others,
    )
    assert not big.ok and "changes" in big.error
    # A sentence that also occurs elsewhere in the corpus cannot be located unambiguously.
    dup_others = others + [normalize_for_match("The pool keeps at most seven idle connections per engine by default.")]
    dup = check_edit(
        s.text,
        [Replacement("The pool keeps at most ten idle connections per engine by default.", "The pool keeps at most seven idle connections per engine by default.")],
        s.prose,
        dup_others,
    )
    assert not dup.ok and "exactly once" in dup.error


def test_replacement_across_a_line_break_is_rewrapped() -> None:
    text = "Alpha beta gamma delta epsilon zeta eta theta iota kappa\nlambda mu nu xi omicron pi rho sigma tau upsilon phi\nchi psi omega."
    out, err = apply_replacements(text, [Replacement("kappa lambda mu", "KAPPA LAMBDA MU")], [(0, len(text))])
    assert err is None
    assert "KAPPA LAMBDA MU" in " ".join(out.split()) and max(len(line) for line in out.split("\n")) <= 56
    changed, places = diff_stats(text, out)
    assert places == 1 and 0 < changed < 0.3
    assert formatting_only("a  b\nc", "a b c")


# -- plant walk --------------------------------------------------------------------------------


class _Stub:
    family = "stub"

    def __init__(self, name: str, reject_every: int = 0) -> None:
        self.name = name
        self.calls = 0
        self.reject_every = reject_every

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        self.calls += 1
        usage = Usage(cost_usd=0.01)
        if schema is SubjectOut:
            a = re.search(r'<snippet id="A">\n(.*?)\n</snippet>', user, re.S).group(1)
            b = re.search(r'<snippet id="B">\n(.*?)\n</snippet>', user, re.S).group(1)
            ev = lambda t: " ".join(t.split()[:3])  # noqa: E731
            return Answer(SubjectOut(subjects=[Subject(subject="s", evidence_a=ev(a), evidence_b=ev(b))]), usage, self.name)
        if schema is EditOut:
            a = re.search(r'<snippet id="A" file="[^"]+">\n(.*?)\n</snippet>', user, re.S).group(1)
            sentence = next(
                (m.group(0) for m in re.finditer(r"[A-Z][^.\n]{20,}\.", a)),
                None,
            )
            if sentence is None:
                return Answer(None, usage, self.name, "no sentence")
            new = sentence.replace(" is ", " is never ", 1) if " is " in sentence else sentence[:-1] + " never."
            out = EditOut(edit_snippet="A", subject="s", replacements=[ReplacementOut(old=sentence, new=new)], conflict="c", partner_quote="")
            return Answer(out, usage, self.name)
        accept = not (self.reject_every and self.calls % self.reject_every == 0)
        return Answer(JudgeOut(reads_naturally=True, not_from_memory=accept, self_consistent=True, true_conflict=True, notes=""), usage, self.name)


def _plant(
    tmp_path: Path,
    judges: list[_Stub],
    *,
    screen: object = None,
    subject: _Stub | None = None,
    edit: _Stub | None = None,
    **kw: object,
) -> tuple[dict, list[dict], list[dict]]:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    write_candidates(projects / "toy" / "candidates.jsonl", propose_candidates(snippets, max_df=8, min_shared=1))
    cfg = PlantConfig(run_dir=tmp_path / "plant", projects_root=projects, min_prose_chars=40, **kw)  # type: ignore[arg-type]
    planter = Planter(
        cfg, subject_model=subject or _Stub("subj"), edit_model=edit or _Stub("edit"), judges=judges, screen_model=screen  # type: ignore[arg-type]
    )
    summary = asyncio.run(planter.run([TOY]))
    read = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []  # noqa: E731
    return summary, read(cfg.run_dir / "attempts.jsonl"), read(cfg.run_dir / "accepted.jsonl")


def test_plant_walk_respects_quotas_and_never_reuses_a_snippet(tmp_path: Path) -> None:
    summary, attempts, accepted = _plant(tmp_path, [_Stub("j1"), _Stub("j2", reject_every=2)], quota_within=1, quota_cross=1, concurrency=3)
    assert accepted, "the stub models accept some pairs"
    assert any(not a["accepted"] for a in attempts), "and the second judge rejects some"
    kinds = [r["kind"] for r in accepted]
    assert kinds.count("within") <= 1 and kinds.count("cross") <= 1
    used = [s for r in accepted for s in (r["edited_source"], r["partner_source"])]
    assert len(used) == len(set(used))
    assert all(r["edited_text"] != r["original_text"] for r in accepted)
    assert summary["spent_usd"] == pytest.approx(sum(a["usage"]["cost_usd"] for a in attempts))
    # Resuming spends nothing once the quotas are met, and never revisits a candidate.
    again, attempts2, _ = _plant(tmp_path, [_Stub("j1")], quota_within=1, quota_cross=1, concurrency=3)
    if all(p["done"] for p in summary["projects"].values()):
        assert len(attempts2) == len(attempts)
    assert len({(a["a"], a["b"]) for a in attempts2}) == len(attempts2)


def test_plant_stops_at_budget(tmp_path: Path) -> None:
    summary, attempts, _ = _plant(tmp_path, [_Stub("j1", reject_every=1)], quota_within=5, quota_cross=5, concurrency=1, budget_usd=0.05)
    assert summary["spent_usd"] <= 0.05 + 0.04  # at most one attempt in flight past the cap
    assert attempts


class _Screen:
    """The screen before the subject step: says whether two snippets share a subject, or fails to answer."""

    family = "stub"
    name = "screen"

    def __init__(self, shared: bool | None) -> None:
        self.shared = shared
        self.prompts: list[str] = []

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        assert schema is ScreenOut
        self.prompts.append(user)
        if self.shared is None:
            return Answer(None, Usage(cost_usd=0.001), self.name, "overloaded")
        return Answer(ScreenOut(subject="s" if self.shared else "", shared=self.shared), Usage(cost_usd=0.001), self.name)


def test_screen_ends_attempts_it_is_sure_of_before_the_subject_step(tmp_path: Path) -> None:
    subject = _Stub("subj")
    summary, attempts, accepted = _plant(
        tmp_path, [_Stub("j1")], screen=_Screen(shared=False), subject=subject, quota_within=1, quota_cross=1, max_attempts_per_project=4
    )
    assert attempts and not accepted and subject.calls == 0
    for a in attempts:
        assert (a["stage"], a["reason"], a["subjects"]) == ("subject", "no shared subject (screen)", [])
        assert a["usage"]["cost_usd"] == pytest.approx(0.001)  # the screen's call is paid for in the attempt
        assert a["models"]["screen"] == "screen" and a["screen"] == {"output": {"subject": "", "shared": False}, "error": None}
    assert summary["spent_usd"] == pytest.approx(0.001 * len(attempts))


@pytest.mark.parametrize("shared", [True, None])
def test_screen_lets_through_pairs_it_is_not_sure_of(tmp_path: Path, shared: bool | None) -> None:
    subject = _Stub("subj")
    _, attempts, accepted = _plant(tmp_path, [_Stub("j1")], screen=_Screen(shared=shared), subject=subject, quota_within=1, quota_cross=1)
    assert accepted and subject.calls == len(attempts)
    assert all(a["reason"] != "no shared subject (screen)" for a in attempts)
    # The screen costs 0.001 and every other stub call 0.01, so each attempt's cost in thousandths ends in 1.
    assert all(round(a["usage"]["cost_usd"] * 1000) % 10 == 1 for a in attempts)
    assert all(a["screen"]["error"] == (None if shared else "overloaded") for a in attempts)


def test_screen_prompt_shows_the_two_snippets_without_their_files() -> None:
    snippets = toy_snippets()
    by_path: dict[str, list] = {}
    for s in snippets:
        by_path.setdefault(s.path, []).append(s)
    a, neighbor = next(v[:2] for v in by_path.values() if len(v) >= 2)
    b = next(s for s in snippets if s.path != a.path)
    prompt = screen_prompt(a, b)
    assert a.text in prompt and b.text in prompt and neighbor.text not in prompt
    assert subject_prompt(a, b, by_path, 3000).count(neighbor.text) == 1  # the subject step does show the file
    assert prompt.endswith(SCREEN_TASK) and "If you are unsure, answer true." in prompt


class _RecordingEdit(_Stub):
    """An editor that first quotes text its snippet does not have, then edits as `_Stub` does, keeping every prompt."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.prompts: list[str] = []

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        if schema is EditOut:
            self.prompts.append(user)
            if len(self.prompts) % 2 == 1:
                bad = [ReplacementOut(old="text that is not in the snippet", new="x")]
                return Answer(EditOut(edit_snippet="A", subject="s", replacements=bad, conflict="c", partner_quote=""), Usage(), self.name)
        return await super().ask(system, user, schema)


def test_edit_retries_send_the_first_prompt_again_marked_for_the_cache(tmp_path: Path) -> None:
    edit = _RecordingEdit("edit")
    _, attempts, accepted = _plant(tmp_path, [_Stub("j1")], edit=edit, quota_within=1, quota_cross=1, concurrency=1, edit_attempts=2)
    assert accepted and len(edit.prompts) == 2 * sum(1 for a in attempts if "edit_attempts" in a)
    for first, retry in zip(edit.prompts[::2], edit.prompts[1::2]):
        assert isinstance(first, CachedPrefix) and first.cache_prefix == len(first)
        assert isinstance(retry, CachedPrefix) and retry.cache_prefix == len(first) and retry.startswith(first)
        assert retry[len(first) :].startswith("\n\nYour previous edit was rejected by a mechanical check:")


def test_a_cached_prefix_reaches_claude_as_two_blocks_of_the_same_text() -> None:
    bodies: list[dict] = []
    model = ClaudeJSON("claude-opus-5-5", client=mock_claude_client(lambda b: claude_message('{"subjects": []}', b["model"]), bodies))
    text = "Both snippets and the rules.\n\nYour previous edit was rejected by a mechanical check: it was not found."
    n = len("Both snippets and the rules.")

    async def ask_all() -> list[Answer]:
        return [await model.ask("sys", user, SubjectOut) for user in (text, CachedPrefix(text, n), CachedPrefix(text[:n], n))]

    assert all(a.error is None for a in asyncio.run(ask_all()))
    plain, split, whole = (b["messages"][0]["content"] for b in bodies)
    assert plain == text  # prompts that are not marked go out as before
    assert split == [{"type": "text", "text": text[:n], "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": text[n:]}]
    assert "".join(block["text"] for block in split) == text
    assert whole == [{"type": "text", "text": text[:n], "cache_control": {"type": "ephemeral"}}]
    batched = BatchClaudeJSON("claude-opus-5-5", batcher=MessageBatcher(object()))
    assert batched.params("sys", CachedPrefix(text, n), SubjectOut)["messages"][0]["content"] == split
    with pytest.raises(ValueError):
        CachedPrefix(text, 0)


def test_cache_reads_and_writes_are_priced_at_their_own_rates() -> None:
    usages = iter(
        [
            {"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 5000},
            {"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 5000, "cache_creation_input_tokens": 0},
        ]
    )
    model = ClaudeJSON("claude-opus-5-5", client=mock_claude_client(lambda b: claude_message('{"subjects": []}', b["model"], next(usages))))

    async def ask_twice() -> list[Answer]:
        return [await model.ask("sys", CachedPrefix("u" * 10, 10), SubjectOut) for _ in range(2)]

    write, read = asyncio.run(ask_twice())
    assert (write.usage.cache_write_tokens, read.usage.cache_read_tokens) == (5000, 5000)
    # Input $4, output $20, cache write $5 (5-minute TTL), and cache read $0.20 per million tokens.
    assert write.usage.cost_usd == pytest.approx((1000 * 4.00 + 100 * 20.00 + 5000 * 5.00) / 1e6)
    assert read.usage.cost_usd == pytest.approx((1000 * 4.00 + 100 * 20.00 + 5000 * 0.20) / 1e6)


def test_quoted_in_ignores_markup_and_ellipses() -> None:
    assert quoted_in("pool_size is given", "unless ``pool_size`` is\ngiven, in which case")
    assert quoted_in("The pool keeps ... unless pool_size", "The pool keeps at most ten idle connections unless ``pool_size`` is")
    assert not quoted_in("a claim nobody wrote", "The pool keeps at most ten")


def test_cost_of_known_models() -> None:
    assert cost_of("claude-opus-5-5", 1_000_000, 1_000_000) == pytest.approx(24.0)
    assert cost_of("claude-haiku-5-5", 1_000_000, 0) == pytest.approx(0.10)


# -- admission ---------------------------------------------------------------------------------


class _Solver:
    family = "stub"
    name = "solver"

    def __init__(self, report_original: bool) -> None:
        self.report_original = report_original

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        from tasks.audit.admit import Report, ReportsOut

        idx = [int(x) for x in re.findall(r'<snippet index="(\d+)"', user)]
        edited = "twenty idle connections" in user
        hit = edited or self.report_original
        reports = [Report(snippet_a=idx[0], snippet_b=idx[1], quote_a="q", quote_b="q", reason="r")] if hit else []
        return Answer(ReportsOut(reports=reports), Usage(cost_usd=0.001), self.name)


class _Guesser:
    family = "stub"
    name = "guesser"

    def __init__(self, guess: bool) -> None:
        self.guess = guess

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        from tasks.audit.admit import Flag, FlagsOut

        knows = self.guess and "twenty idle" in user  # it recognizes the edited value when it sees it
        quote = "The pool keeps at most twenty idle connections per engine by default." if knows else "Example"
        return Answer(FlagsOut(flags=[Flag(quote=quote, reason="r")]), Usage(cost_usd=0.002), self.name)


@pytest.mark.parametrize(
    ("report_original", "guess", "admitted"),
    [(False, False, True), (True, False, False), (False, True, False)],
)
def test_admission_gates(report_original: bool, guess: bool, admitted: bool) -> None:
    snippets = toy_snippets()
    rec = toy_record(snippets)
    by_id = {s.id: s for s in snippets}
    strong = _Guesser(True)
    strong.name = "strong"
    summary, log = asyncio.run(
        admit_pair(
            rec,
            by_id[rec["partner_source"]],
            by_id[rec["edited_source"]],
            solver=_Solver(report_original),
            guessers=[_Guesser(guess), strong],
            gate="guesser",
            trials=5,
        )
    )
    assert summary["admitted"] is admitted, summary["reasons"]
    if admitted:
        assert summary["both"]["rate"] == 1.0 and len(log) == 20
        # The strong guesser always flags the edit, but only the gate model decides admission.
        assert summary["edited_only"]["strong"]["rate"] == 1.0
    else:
        # Admission stops at the first condition that fails and does not run the rest.
        assert len(log) < 20 and "not run after an earlier failure" in summary["reasons"][-1]


def test_freeze_can_regate_on_another_guesser() -> None:
    from tasks.audit.cli import admission_reasons

    adm = {
        "reasons": [],
        "both": {"rate": 1.0},
        "original": {"rate": 0.0},
        "edited_only": {"haiku": {"rate": 0.0}, "opus": {"rate": 1.0}},
    }
    assert admission_reasons(adm, None) == [] and admission_reasons(adm, "haiku") == []
    assert "guessed by opus" in admission_reasons(adm, "opus")[0]
    assert "not measured" in admission_reasons(adm, "sonnet")[0]
    # Gating on every measured guesser fails on the strongest one.
    assert [r.split(" in ")[0] for r in admission_reasons(adm, "all")] == ["guessed by opus"]
    # A control model that reports the unedited pair fails it as well.
    adm["original_by_model"] = {"haiku": {"rate": 0.0}, "opus": {"rate": 0.4}}
    assert admission_reasons(adm, "haiku") == ["unedited pair reported by opus in 0.4 of trials (max 0.2)"]


def test_overlaps_edit() -> None:
    sent = ["The pool keeps at most twenty idle connections per engine by default."]
    assert overlaps_edit("keeps at most twenty idle connections", sent)
    assert overlaps_edit("the pool keeps twenty idle connections per engine", sent)
    assert not overlaps_edit("Closing a session releases its connection back to the pool.", sent)


# -- freeze ------------------------------------------------------------------------------------


def test_freeze_writes_corpus_placebo_pairs_and_manifest(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    rec = toy_record(snippets)
    m1 = freeze_instance(name="t", records=[rec], sources=[TOY], projects_root=projects, out_root=tmp_path / "frozen", level=3)
    d = tmp_path / "frozen" / "t"
    corpus = [json.loads(x) for x in (d / "corpus.jsonl").read_text().splitlines()]
    placebo = [json.loads(x) for x in (d / "placebo.jsonl").read_text().splitlines()]
    pairs = json.loads((d / "pairs.json").read_text())["pairs"]
    assert len(corpus) == len(placebo) == 6 and m1["counts"]["pairs"] == 1
    assert [r["index"] for r in corpus] == list(range(6))
    p = pairs[0]
    assert corpus[p["edited"]]["text"] == rec["edited_text"]
    assert placebo[p["edited"]]["text"] == rec["original_text"]
    assert sum(a["text"] != b["text"] for a, b in zip(corpus, placebo)) == 1
    assert m1["files"]["corpus.jsonl"] == m1["corpus_hash"]
    # Freezing again gives the same corpus, hence the same hash.
    m2 = freeze_instance(name="t", records=[rec], sources=[TOY], projects_root=projects, out_root=tmp_path / "frozen", level=3)
    assert m2["corpus_hash"] == m1["corpus_hash"]
    task = ContradictionAuditTask.from_frozen(d)
    assert task.num_snippets == 6 and task.pairs[0].pair_id == "toy-000"


def test_freeze_keeps_halves_apart_that_are_apart_in_the_corpus(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    rec = toy_record(snippets)
    order = [s.id for s in snippets]
    assert abs(order.index(rec["edited_source"]) - order.index(rec["partner_source"])) > 1
    # Level 1 keeps no random distractors, so only the spacer can sit between the halves.
    freeze_instance(name="t", records=[rec], sources=[TOY], projects_root=projects, out_root=tmp_path / "frozen", level=1)
    pair = json.loads((tmp_path / "frozen" / "t" / "pairs.json").read_text())["pairs"][0]
    assert abs(pair["edited"] - pair["partner"]) > 1 and pair["adjacent"] is False


def test_freeze_refuses_a_stale_cut(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    rec = toy_record(snippets)
    rec["original_text"] = rec["original_text"] + " changed"
    with pytest.raises(ValueError, match="changed since planting"):
        freeze_instance(name="t", records=[rec], sources=[TOY], projects_root=projects, out_root=tmp_path / "frozen")


def test_select_pairs_balances_kinds() -> None:
    recs = [{"pair_id": str(i), "kind": k} for i, k in enumerate(["within"] * 5 + ["cross"] * 2)]
    picked = select_pairs(recs, 4)
    assert [r["kind"] for r in picked].count("cross") == 2 and len(picked) == 4


# -- second-family judges ----------------------------------------------------------------------


class _GeminiStub:
    """Stands in for swarm.llm.GeminiClient: its first reply is not JSON, and later ones accept or reject."""

    calls = 0
    reject = False
    provider_name = "gemini"
    backend = "vertex"

    def __init__(self, model: str, **kwargs: object) -> None:
        self.model_name = model

    async def complete(self, messages: list, tools: tuple = (), **kwargs: object) -> SimpleNamespace:
        type(self).calls += 1
        usage = SimpleNamespace(input_tokens=100, output_tokens=10, reasoning_tokens=5)
        if type(self).calls == 1:
            return SimpleNamespace(content="I cannot answer in JSON.", usage=usage)
        verdict = {"reads_naturally": True, "not_from_memory": not type(self).reject, "self_consistent": True, "true_conflict": True, "notes": ""}
        return SimpleNamespace(content="```json\n" + json.dumps(verdict) + "\n```", usage=usage)


def test_judge_step_writes_complete_verdicts_and_retries_failed_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import swarm.llm

    monkeypatch.setattr(swarm.llm, "GeminiClient", _GeminiStub)
    monkeypatch.setattr(_GeminiStub, "calls", 0)
    monkeypatch.setattr(_GeminiStub, "reject", False)
    monkeypatch.chdir(tmp_path)  # so that no real .env is loaded
    data = tmp_path / "data"
    snippets = write_toy_projects(data / "projects")
    plant = data / "plant" / "r"
    plant.mkdir(parents=True)
    recs = [toy_record(snippets, "toy-000"), toy_record(snippets, "toy-001")]
    (plant / "accepted.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    argv = ["audit", "judge", "--run", "r", "--data-dir", str(data), "--provider", "gemini", "--model", "g"]
    argv += ["--concurrency", "1", "--price-in", "1", "--price-out", "2"]

    assert cli_main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["backend"] == "vertex" and out["judged"] == 1 and out["accepted"] == 1
    assert list(out["failed_will_retry"]) == ["toy-000"]
    # Every call that answered is paid for, and Gemini's thinking is billed as output.
    assert out["usage"]["cost_usd"] == pytest.approx(4 * (100 * 1 + (10 + 5) * 2) / 1e6)
    written = [json.loads(x) for x in (plant / "judges_second_family.jsonl").read_text().splitlines()]
    assert [v["pair_id"] for v in written] == ["toy-001"]

    monkeypatch.setattr(_GeminiStub, "reject", True)
    assert cli_main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["already_judged"] == 1 and out["judged"] == 1
    assert out["rejected"] == {"toy-000": ["not_from_memory"]}
    records = {r["pair_id"]: r for r in load_plant_records(plant)}
    assert all(r["second_family_judged"] for r in records.values())
    assert len(records["toy-000"]["judges"]) == 3 and not all(j["accept"] for j in records["toy-000"]["judges"])
    assert all(j["accept"] for j in records["toy-001"]["judges"])


def test_keep_rescues_product_pages_that_generic_rules_would_drop() -> None:
    from tasks.audit.sources import source_by_name

    docker, linux = source_by_name("docker"), source_by_name("linux")
    assert exclusion_reason("manuals/ai/governance/_index.md", docker) is None
    assert exclusion_reason("manuals/subscription-billing/desktop-license.md", docker) == "contributor_governance_license"
    assert exclusion_reason("mm/page_migration.rst", linux) is None
    assert exclusion_reason("translations/zh_CN/mm/page_migration.rst", linux) == "migration"


def test_transformers_autodoc_lines_are_not_prose() -> None:
    lines = ["Some prose about the model and what it does well.", "", "[[autodoc]] BertModel", "    - forward"]
    labels = classify_lines(lines, "md")
    assert labels[0] == "prose" and labels[2] == "directive"
