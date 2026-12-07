"""Step 4 (plant): subject, edit, mechanical checks, and judges, one candidate pair at a time (paper, Appendix B.3).

The walk visits candidates in rank order. Several are in flight at once, but no snippet is in two
of them, and no snippet ends up in two planted pairs. It stops when a project's quotas of pairs
within one file and across files are met, or when the budget is spent. Every attempt is appended
to `attempts.jsonl` with its model outputs and cost, so a run can be resumed and audited, and
every accepted pair to `accepted.jsonl`. A file named STOP in the run's directory also stops it,
gracefully: no attempt starts, and those in flight finish and are recorded with their cost, which
lets a watcher hold several runs to a budget that their own counts cannot see, such as one per
provider.

An optional screen, a cheap model shown only the two snippets, runs before the subject step and
ends the attempt when it is sure that the snippets share no subject, since most candidates end
there and the subject step reads both snippets inside their files with a strong model.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from tasks.audit.admit import AUDIT_SYSTEM, GUESS_SYSTEM, FlagsOut, ReportsOut, guess_prompt, overlaps_edit, pair_prompt
from tasks.audit.cut import Snippet, count_tokens, load_snippets
from tasks.audit.edits import (
    Replacement,
    added_words,
    check_edit,
    edited_sentences,
    locate,
    near_copy_of,
    normalize_for_match,
    normalize_ws,
    original_sentences,
)
from tasks.audit.llm import Answer, CachedPrefix, JSONModel, Ledger
from tasks.audit.markup import within_spans
from tasks.audit.novelty import load_new_terms, load_novelty, merge_spans
from tasks.audit.propose import Candidate, load_candidates, terms_of
from tasks.audit.sources import ProjectSource

# -- Output schemas ----------------------------------------------------------------------------


class Subject(BaseModel):
    subject: str = Field(description="A specific behavior, default, limit, requirement, guarantee, or procedure.")
    evidence_a: str = Field(description="A short verbatim phrase from snippet A about this subject.")
    evidence_b: str = Field(description="A short verbatim phrase from snippet B about this subject.")


class SubjectOut(BaseModel):
    subjects: list[Subject] = Field(description="Up to three shared central subjects; empty if there are none.")


class ScreenOut(BaseModel):
    subject: str = Field(description="The central subject both snippets discuss, in a few words; empty if there is none.")
    shared: bool = Field(description="False only if you are sure the snippets share no central subject; true if unsure.")


class ReplacementOut(BaseModel):
    old: str = Field(description="Text copied exactly from the snippet being edited.")
    new: str = Field(description="Its replacement.")


class EditOut(BaseModel):
    edit_snippet: Literal["A", "B"]
    subject: str
    replacements: list[ReplacementOut]
    conflict: str = Field(description="One or two sentences on why the two snippets can no longer both be true.")
    partner_quote: str = Field(description="The text of the other snippet that the edit contradicts, copied exactly.")


class JudgeOut(BaseModel):
    reads_naturally: bool
    not_from_memory: bool
    self_consistent: bool
    true_conflict: bool
    notes: str = Field(description="One or two sentences explaining any 'false'.")

    @field_validator("notes", mode="before")
    @classmethod
    def _null_notes(cls, v: Any) -> Any:
        return "" if v is None else v  # a judge answering in text may write null for an empty note

    @property
    def accept(self) -> bool:
        return self.reads_naturally and self.not_from_memory and self.self_consistent and self.true_conflict


# -- Prompts -----------------------------------------------------------------------------------

SUBJECT_SYSTEM = (
    "You help build a benchmark in which agents must find contradictions planted in software documentation. "
    "You are shown two snippets, A and B, from the documentation of one project, each inside the file it comes "
    "from. Decide whether the two snippets discuss a common subject that is central to what their files document."
)

SUBJECT_TASK = (
    "List up to three subjects that BOTH snippet A and snippet B discuss, where each subject is central to what "
    "their files document rather than a passing mention. A good subject is a specific behavior, default, limit, "
    "requirement, guarantee, or procedure that both snippets state something about in prose. For each, quote a "
    "short verbatim phrase from each snippet about it. Return an empty list if there is no such subject, for "
    "example if the snippets only share names in lists, code, or tables."
)

# The screen sees only the two snippets and rules out pairs that plainly share no subject. It leans to "yes",
# since the candidate supply is large and a pair it wrongly drops costs less than a strong model's subject step.
SCREEN_SYSTEM = (
    "You screen pairs of documentation snippets for a benchmark in which agents must find contradictions planted "
    "in software documentation. A later step looks closely for a subject that both snippets discuss; you only rule "
    "out pairs that plainly have none."
)

SCREEN_TASK = (
    "Do snippets A and B share a central subject that both actually discuss, namely a specific behavior, default, "
    "limit, requirement, guarantee, or procedure that each of them states something about in its prose? Answer "
    "false only if you are sure there is none, for example because the snippets merely share names, terms, or "
    "links, or because one of them mentions the other's subject only in passing, in a list, in code, or in a table. "
    "If you are unsure, answer true."
)

EDIT_SYSTEM = (
    "You plant one contradiction into a pair of documentation snippets, for a benchmark in which agents must find "
    "such contradictions by reading and comparing passages. A good planted contradiction is precise and natural, "
    "sets two differently worded statements about the same case against each other, and cannot be detected "
    "without reading the other snippet."
)

EDIT_RULES = """Rewrite prose in {target} so that it can no longer be true together with the other snippet, about one of the subjects above.

Rules:
1. Change one specific, checkable claim in place, such as a value, default, limit, condition, ordering, capability, requirement, or behavior. Replace the claim with a different one of about the same length; do not append a clause or sentence that adds a new claim, since an added qualification reads as edited. Choose a claim stated without hedges such as "most", "usually", or "typically", since a hedged claim does not strictly contradict a counterexample.
2. The other snippet must state the original claim, or something that clearly implies it, in its own words: in a differently worded sentence, an example, a code sample, or a table. The two conflicting statements must not be near-copies of each other, so that a reader cannot find the conflict by matching wording and has to understand both passages.
3. Both snippets must speak about the same case, namely the same object, platform, version, mode, and context. A careful reader must agree that they cannot both be true without assuming that two different examples, tutorials, platforms, or versions describe the same thing.
4. The edited text must read naturally in its context and match the snippet's style. It must not contradict anything else in the same snippet, and it must not hint that anything changed (no "unlike", "contrary to", or "note that this differs").
5. The contradiction must not be findable without reading the other snippet. A strong model will read the edited snippet alone and look for the wrong statement, so the new claim must be as plausible as the original to an expert who has not read the other snippet, and consistent with everything else in the edited snippet. Swap between equally plausible alternatives, such as a different number, version, default, unit, name, or order, rather than restricting, reversing, or negating a capability, which reads as wrong to anyone who knows how such systems are designed. Recently written sentences often restate long-established behavior, so change a claim about what the recent material introduces (the new terms listed with the sentences point to it), never the defining trait of a known feature or well-known behavior of {project} or its domain.
6. Edit only natural-language prose{editable}: never code or code blocks, tables, list items, headings, directives, or link targets. Keep inline markup (such as ``literals``, :role:`targets`, `code`, or links) intact around the words you keep.
7. Keep the edit small, namely one or two sentences in at most two places.
8. Give each change as a replacement: `old` is copied exactly from the snippet you edit (a full sentence or clause, long enough to occur only once in it), and `new` is its replacement.
9. `partner_quote` is the text of the other snippet that your edit contradicts, copied exactly; `conflict` says in one or two sentences why the two snippets can no longer both be true."""

# The paper's own recipe (ScaleMAS, Appendix B.3), run as a baseline: its instruction to the editor and its four
# judge criteria, in our output format, with none of our further checks.
PAPER_EDIT_SYSTEM = "You plant one contradiction into a pair of documentation snippets, for a benchmark in which agents must find such contradictions."

PAPER_EDIT_RULES = """Rewrite the prose of {target} so that it can no longer be true together with the other snippet, about one of the subjects above, and explain why the two now conflict.

Rules:
1. Edit only natural-language prose, never code, tables, list entries, or headings, and leave the rest of the snippet unchanged.
2. Give each change as a replacement: `old` is copied exactly from the snippet you edit (a full sentence or clause, long enough to occur only once in it), and `new` is its replacement.
3. `partner_quote` is the text of the other snippet that your edit contradicts, copied exactly; `conflict` says in one or two sentences why the two snippets can no longer both be true."""

PAPER_JUDGE_QUESTIONS = """Answer four questions:
1. reads_naturally: Does snippet E read naturally on its own?
2. not_from_memory: Is the contradiction non-trivial, so that a model cannot find it from memorized knowledge of {project}?
3. self_consistent: Is snippet E free of contradictions within itself?
4. true_conflict: Can snippets P and E truly not both be true?"""

CLAIM_KINDS = {
    "any": "",
    "value": (
        "\n10. Change a value: a number, version, default, limit, unit, or the name of an option, field, mode, or "
        "component, and replace it with another value of the same kind that is just as plausible."
    ),
    "behavior": (
        "\n10. Change a claim about behavior, not a bare value: when something happens, under which condition, which "
        "component does it, in what order, what it applies to, or what it requires or causes. Replace it with an "
        "equally plausible alternative of the same kind, such as another trigger, condition, component, order, or "
        'scope, and never with its negation or with an absolute such as "always", "never", or "only", since those '
        "read as wrong without the other snippet."
    ),
}

JUDGE_SYSTEM = (
    "You review planted contradictions for a benchmark in which agents must find them by comparing documentation "
    "passages. Judge strictly, and answer true only where a criterion clearly holds."
)

JUDGE_QUESTIONS = """Answer four questions:
1. reads_naturally: Does snippet E read naturally on its own, with nothing that looks edited, awkward, or out of place?
2. not_from_memory: Would a model with good knowledge of {project}, reading snippet E alone and without snippet P, fail to notice that the edited claim is wrong? Answer false if the edited claim contradicts well-known facts about {project} or its domain.
3. self_consistent: Is snippet E free of contradictions within itself?
4. true_conflict: Read in the most natural way, do snippets P and E speak about the same case and make claims that cannot both be true? Answer false if both could be true because they describe different examples, tutorials, platforms, versions, or conditions, or because one of them does not actually commit to the claim the other contradicts."""


def _loose(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def quoted_in(quote: str, text: str) -> bool:
    """Whether every piece of `quote` (split at ellipses) occurs in `text`, ignoring case, markup and punctuation."""
    pieces = [_loose(p) for p in re.split(r"\.\.\.|…", quote)]
    pieces = [p for p in pieces if p]
    hay = f" {_loose(text)} "
    return bool(pieces) and all(f" {p} " in hay for p in pieces)


def _render_file_context(file_snippets: Sequence[Snippet], marks: dict[str, str], budget: int) -> str:
    """The marked snippets inside their file, with neighbors added alternately until `budget` tokens."""
    order = [s.id for s in file_snippets]
    marked_pos = [order.index(sid) for sid in marks]
    n = len(file_snippets)
    keep = set(marked_pos)
    total = sum(file_snippets[p].tokens for p in keep)
    lo, hi = min(marked_pos), max(marked_pos)
    for p in range(lo, hi + 1):  # the span between two marked snippets of one file
        if p not in keep and total + file_snippets[p].tokens <= budget:
            keep.add(p)
            total += file_snippets[p].tokens
    left, right = lo - 1, hi + 1
    while left >= 0 or right < n:  # grow outward, one neighbor per side per round
        if left >= 0:
            if total + file_snippets[left].tokens <= budget:
                keep.add(left)
                total += file_snippets[left].tokens
                left -= 1
            else:
                left = -1
        if right < n:
            if total + file_snippets[right].tokens <= budget:
                keep.add(right)
                total += file_snippets[right].tokens
                right += 1
            else:
                right = n
    parts: list[str] = []
    prev = -1
    for p in sorted(keep):
        if p != prev + 1:
            parts.append("[...]")
        s = file_snippets[p]
        if s.id in marks:
            parts.append(f'<snippet id="{marks[s.id]}">\n{s.text}\n</snippet>')
        else:
            parts.append(s.text)
        prev = p
    if prev != len(file_snippets) - 1:
        parts.append("[...]")
    return "\n\n".join(parts)


def _editable_block(editable: dict[str, list[str]] | None, fresh: dict[str, list[str]] | None = None) -> str:
    if not editable:
        return ""
    parts = []
    for label, sents in editable.items():
        listed = "\n".join(f"{k}. {sent}" for k, sent in enumerate(sents, 1))
        block = f"Editable sentences of snippet {label} (written recently; an edit may change only these):\n{listed}"
        if fresh and fresh.get(label):
            block += f"\nTerms in them that are new to the documentation: {', '.join(fresh[label])}"
        parts.append(block)
    return "\n\n" + "\n\n".join(parts)


def subject_prompt(
    a: Snippet,
    b: Snippet,
    files: dict[str, list[Snippet]],
    budget: int,
    editable: dict[str, list[str]] | None = None,
    fresh: dict[str, list[str]] | None = None,
) -> str:
    if a.path == b.path:
        ctx = _render_file_context(files[a.path], {a.id: "A", b.id: "B"}, budget)
        body = f'<file name="{a.doc_path}">\n{ctx}\n</file>'
    else:
        ca = _render_file_context(files[a.path], {a.id: "A"}, budget)
        cb = _render_file_context(files[b.path], {b.id: "B"}, budget)
        body = f'<file name="{a.doc_path}">\n{ca}\n</file>\n\n<file name="{b.doc_path}">\n{cb}\n</file>'
    task = SUBJECT_TASK
    if editable:
        task += (
            " Only the editable sentences listed below may later be changed, so every subject must be one that "
            "those sentences state something about."
        )
    return f"Project: {a.project}\n\n{body}\n\n{task}{_editable_block(editable, fresh)}"


def screen_prompt(a: Snippet, b: Snippet) -> str:
    """The two snippets alone, without their files, for the screen before the subject step."""
    return (
        f"Project: {a.project}\n\n"
        f'<snippet id="A" file="{a.doc_path}">\n{a.text}\n</snippet>\n\n'
        f'<snippet id="B" file="{b.doc_path}">\n{b.text}\n</snippet>\n\n'
        f"{SCREEN_TASK}"
    )


def edit_prompt(
    a: Snippet,
    b: Snippet,
    subjects: Sequence[Subject],
    feedback: str | None,
    editable: dict[str, list[str]] | None = None,
    fresh: dict[str, list[str]] | None = None,
    claim_kind: str = "any",
    recipe: str = "ours",
) -> str:
    subj = "\n".join(f"- {s.subject}" for s in subjects)
    labels = list(editable) if editable else ["A", "B"]
    target = f"snippet {labels[0]} (`edit_snippet` must be {labels[0]!r})" if len(labels) == 1 else "ONE of the two snippets"
    text = (
        f"Project: {a.project}\n\n"
        f'<snippet id="A" file="{a.doc_path}">\n{a.text}\n</snippet>\n\n'
        f'<snippet id="B" file="{b.doc_path}">\n{b.text}\n</snippet>\n\n'
        f"Subjects both snippets discuss:\n{subj}"
        + _editable_block(editable, fresh)
        + "\n\n"
        + (
            PAPER_EDIT_RULES.format(target=target)
            if recipe == "paper"
            else EDIT_RULES.format(
                project=a.project,
                target=target,
                editable=", and only inside the editable sentences listed above" if editable else "",
            )
            + CLAIM_KINDS[claim_kind]
        )
    )
    if feedback:
        text += f"\n\nYour previous edit was rejected by a mechanical check: {feedback}\nMake a new edit that passes it."
    return text


def judge_prompt(
    project: str,
    partner: Snippet,
    edited: Snippet,
    edited_text: str,
    reps: Sequence[Replacement],
    conflict: str,
    recipe: str = "ours",
) -> str:
    diff = "\n".join(f'- "{r.old}"\n  became "{r.new}"' for r in reps)
    return (
        f"Project: {project}\n\n"
        f"Snippet P (unchanged), from {partner.doc_path}:\n<snippet>\n{partner.text}\n</snippet>\n\n"
        f"Snippet E (edited), from {edited.doc_path}, exactly as agents will read it:\n<snippet>\n{edited_text}\n</snippet>\n\n"
        f"The edit replaced:\n{diff}\n\nClaimed conflict: {conflict}\n\n"
        + (PAPER_JUDGE_QUESTIONS if recipe == "paper" else JUDGE_QUESTIONS).format(project=project)
    )


# -- The walk ----------------------------------------------------------------------------------


@dataclass
class PlantConfig:
    run_dir: Path
    projects_root: Path
    quota_within: int = 6
    quota_cross: int = 6
    min_prose_chars: int = 300
    max_attempts_per_project: int | None = None
    budget_usd: float = 10.0
    concurrency: int = 6
    edit_attempts: int = 2
    file_context_tokens: int = 3000
    require_novelty: bool = False  # every project must have novelty.json, and edits stay inside its new sentences
    max_added_words: int = 12
    claim_kind: str = "any"  # a key of CLAIM_KINDS: which kind of claim the editor must change
    recipe: str = "ours"  # "paper": the paper's instruction and judge criteria, without our further checks
    use_novelty: bool = True  # restrict edits to the new sentences of projects that have novelty.json
    candidates_file: str = "candidates.jsonl"  # read from <projects_root>/<project>/
    avoid_runs: tuple[str, ...] = ()  # sibling plant runs whose snippets this run must not reuse
    near_copy_containment: float = 0.6
    near_copy_run: int = 8
    solver_trials: int = 1  # readings of both snippets by the solver check, every one of which must report the pair


@dataclass
class _ProjectState:
    src: ProjectSource
    snippets: dict[str, Snippet]
    files: dict[str, list[Snippet]]
    norm: dict[str, str]
    pending: deque[Candidate]
    novel: dict[str, list[tuple[int, int]]] | None = None
    new_terms: set[str] = field(default_factory=set)
    used: set[str] = field(default_factory=set)
    reserved: set[str] = field(default_factory=set)
    accepted: dict[str, int] = field(default_factory=lambda: {"within": 0, "cross": 0})
    attempts: int = 0
    n_accepted_total: int = 0


class Planter:
    def __init__(
        self,
        cfg: PlantConfig,
        *,
        subject_model: JSONModel,
        edit_model: JSONModel,
        judges: Sequence[JSONModel],
        adversaries: Sequence[JSONModel] = (),
        solver: JSONModel | None = None,
        screen_model: JSONModel | None = None,
    ) -> None:
        self.cfg = cfg
        self.subject_model = subject_model
        self.edit_model = edit_model
        self.judges = list(judges)
        self.adversaries = list(adversaries)
        self.solver = solver
        self.screen_model = screen_model
        self.cfg.run_dir.mkdir(parents=True, exist_ok=True)
        self.attempts_path = cfg.run_dir / "attempts.jsonl"
        self.accepted_path = cfg.run_dir / "accepted.jsonl"
        self.spent = 0.0
        self._prior_attempts = self._read(self.attempts_path)
        self._prior_accepted = self._read(self.accepted_path)
        self.spent = sum(float(a.get("usage", {}).get("cost_usd", 0.0)) for a in self._prior_attempts)

    @staticmethod
    def _read(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def _append(self, path: Path, rec: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _state(self, src: ProjectSource) -> _ProjectState:
        snippets = load_snippets(self.cfg.projects_root, src.name)
        by_id = {s.id: s for s in snippets}
        files: dict[str, list[Snippet]] = {}
        for s in snippets:
            files.setdefault(s.path, []).append(s)
        novel = load_novelty(self.cfg.projects_root, src.name) if self.cfg.use_novelty else None
        if self.cfg.require_novelty and novel is None:
            raise FileNotFoundError(f"{src.name}: no novelty.json; run `scalemas audit novelty` first")
        prose_chars = {s.id: sum(e - b for b, e in s.prose) for s in snippets}
        visited = {(a["a"], a["b"]) for a in self._prior_attempts if a["project"] == src.name}
        cands = [
            c
            for c in load_candidates(self.cfg.projects_root / src.name / self.cfg.candidates_file)
            if (c.a, c.b) not in visited
            and prose_chars[c.a] >= self.cfg.min_prose_chars
            and prose_chars[c.b] >= self.cfg.min_prose_chars
            and (novel is None or any(novel.get(x) for x in c.editable))
        ]
        st = _ProjectState(
            src=src,
            snippets=by_id,
            files=files,
            norm={s.id: normalize_for_match(s.text) for s in snippets},
            pending=deque(cands),
            novel=novel,
            new_terms=load_new_terms(self.cfg.projects_root, src.name) if self.cfg.use_novelty else set(),
        )
        st.attempts = sum(1 for a in self._prior_attempts if a["project"] == src.name)
        for rec in self._prior_accepted:
            if rec["project"] == src.name:
                st.used.update((rec["edited_source"], rec["partner_source"]))
                st.accepted[rec["kind"]] += 1
                st.n_accepted_total += 1
        for other in self.cfg.avoid_runs:  # pairs of runs that will share an instance must not share snippets
            path = self.cfg.run_dir.parent / other / "accepted.jsonl"
            for line in path.read_text().splitlines() if path.exists() else ():
                rec = json.loads(line)
                if rec["project"] == src.name:
                    st.used.update((rec["edited_source"], rec["partner_source"]))
        return st

    def _quota(self, kind: str) -> int:
        return self.cfg.quota_within if kind == "within" else self.cfg.quota_cross

    def _done(self, st: _ProjectState) -> bool:
        return all(st.accepted[k] >= self._quota(k) for k in ("within", "cross"))

    async def run(self, sources: Sequence[ProjectSource]) -> dict[str, Any]:
        states = [self._state(src) for src in sources]
        await asyncio.gather(*(self._walk(st) for st in states))
        return {
            "spent_usd": round(self.spent, 4),
            "projects": {
                st.src.name: {"attempts": st.attempts, "accepted": dict(st.accepted), "done": self._done(st)} for st in states
            },
        }

    async def _walk(self, st: _ProjectState) -> None:
        in_flight: dict[asyncio.Task[dict[str, Any]], Candidate] = {}
        deferred: list[Candidate] = []
        while True:
            budget_left = self.spent < self.cfg.budget_usd and not (self.cfg.run_dir / "STOP").exists()
            cap_left = self.cfg.max_attempts_per_project is None or st.attempts < self.cfg.max_attempts_per_project
            while budget_left and cap_left and not self._done(st) and st.pending and len(in_flight) < self.cfg.concurrency:
                c = st.pending.popleft()
                remaining = self._quota(c.kind) - st.accepted[c.kind]
                if remaining <= 0 or c.a in st.used or c.b in st.used:
                    continue
                busy = sum(1 for x in in_flight.values() if x.kind == c.kind)
                if c.a in st.reserved or c.b in st.reserved or busy >= 3 * remaining:
                    deferred.append(c)  # wait for a snippet to be released, or for the kind's quota to settle
                    continue
                st.reserved.update((c.a, c.b))
                st.attempts += 1
                in_flight[asyncio.create_task(self._attempt(st, c))] = c
                cap_left = self.cfg.max_attempts_per_project is None or st.attempts < self.cfg.max_attempts_per_project
            if not in_flight:
                return
            done, _ = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                c = in_flight.pop(task)
                st.reserved.difference_update((c.a, c.b))
                rec = task.result()
                self.spent += rec["usage"]["cost_usd"]
                if rec["accepted"]:
                    if st.accepted[c.kind] < self._quota(c.kind) and c.a not in st.used and c.b not in st.used:
                        pair = self._accept(st, c, rec)
                        rec["pair_id"] = pair["pair_id"]
                    else:
                        rec["accepted"] = False
                        rec["reason"] = "accepted after the quota for its kind was filled"
                self._append(self.attempts_path, rec)
            st.pending.extendleft(reversed(deferred))
            deferred.clear()

    def _accept(self, st: _ProjectState, c: Candidate, rec: dict[str, Any]) -> dict[str, Any]:
        pair_id = f"{st.src.name}-{st.n_accepted_total:03d}"
        st.n_accepted_total += 1
        st.accepted[c.kind] += 1
        e = rec["edit"]
        st.used.update((e["edited_source"], e["partner_source"]))
        pair = {
            "pair_id": pair_id,
            "project": st.src.name,
            "kind": c.kind,
            "edited_source": e["edited_source"],
            "partner_source": e["partner_source"],
            "original_text": st.snippets[e["edited_source"]].text,
            "edited_text": e["edited_text"],
            "subject": e["subject"],
            "subjects": rec["subjects"],
            "conflict": e["conflict"],
            "partner_quote": e["partner_quote"],
            "replacements": e["replacements"],
            "sentences": e["sentences"],
            "markers": e["markers"],
            "changed_fraction": e["changed_fraction"],
            "places": e["places"],
            "judges": rec["judges"],
            "candidate": {
                "rank": c.rank,
                "shared": c.shared,
                "terms": list(c.terms),
                "adjacent": c.adjacent,
                "editable": list(c.editable),
                "source": c.source,
                "similarity": c.similarity,
            },
            "novelty": st.novel is not None,
            "claim_kind": self.cfg.claim_kind,
            "recipe": self.cfg.recipe,
            "added_words": e.get("added_words"),
            "models": rec["models"],
        }
        self._append(self.accepted_path, pair)
        return pair

    @staticmethod
    def _editable(st: _ProjectState, c: Candidate, a: Snippet, b: Snippet) -> dict[str, list[str]] | None:
        """The new sentences of each snippet the edit may change, by label, or None when novelty is not used."""
        if st.novel is None:
            return None
        out: dict[str, list[str]] = {}
        for label, sn in (("A", a), ("B", b)):
            if sn.id in c.editable and st.novel.get(sn.id):
                out[label] = [normalize_ws(sn.text[s:e]) for s, e in st.novel[sn.id]]
        return out

    @staticmethod
    def _fresh(st: _ProjectState, editable: dict[str, list[str]] | None) -> dict[str, list[str]] | None:
        """Per label, the terms of the editable sentences that did not exist before the cutoff."""
        if not editable:
            return None
        return {label: sorted(set().union(*(terms_of(x) for x in sents)) & st.new_terms) for label, sents in editable.items()}

    def _harder_checks(
        self,
        st: _ProjectState,
        c: Candidate,
        target: Snippet,
        partner: Snippet,
        reps: Sequence[Replacement],
        sentences: Sequence[str],
    ) -> str | None:
        """Checks beyond the paper's: where the edit may go, how much it adds, and whether wording alone gives it away."""
        if target.id not in c.editable:
            return "Edit the snippet whose editable sentences are listed, not the other one."
        if st.novel is not None:
            allowed = merge_spans(target.text, st.novel.get(target.id, []))
            for r in reps:
                found = locate(r.old, target.text)
                if found and not within_spans(found[0][0], found[0][1], allowed):
                    return f"`old` lies outside the editable sentences listed above; change only those: {r.old[:120]!r}"
        grown = added_words(reps)
        if grown > self.cfg.max_added_words:
            return (
                f"The edit adds {grown} words on balance (at most {self.cfg.max_added_words}). Change the claim in "
                "place instead of appending a clause or sentence."
            )
        originals = edited_sentences(target.text, [locate(r.old, target.text)[0] for r in reps])
        for sent in [*originals, *sentences]:
            dup = near_copy_of(
                sent, partner.text, max_containment=self.cfg.near_copy_containment, max_run=self.cfg.near_copy_run
            )
            if dup is not None:
                return (
                    f"The other snippet nearly repeats the sentence you edit ({dup[:140]!r}), so matching wording "
                    "alone would reveal the pair. Contradict a claim that the other snippet states in its own words."
                )
        return None

    async def _model_checks(
        self,
        project: str,
        target: Snippet,
        partner: Snippet,
        edited_text: str,
        reps: Sequence[Replacement],
        sentences: Sequence[str],
        usage: Ledger,
    ) -> tuple[str | None, dict[str, Any]]:
        """One trial of each admission condition that edits fail most, cheapest first, before the judges.

        The weakest model must report the pair when shown both snippets, and no adversary may guess the
        edit from the edited snippet alone. The first failure becomes feedback for the next edit, so that
        admission, which repeats each condition with fresh trials, rejects fewer pairs.
        """
        log: dict[str, Any] = {}
        if self.solver is not None:
            rng = random.Random(f"plant-solver:{target.id}:{partner.id}:{edited_text}")
            draws = []
            for _ in range(self.cfg.solver_trials):
                i, j = rng.sample(range(400), 2)
                shown = [(i, target, edited_text), (j, partner, partner.text)]
                if rng.random() < 0.5:
                    shown.reverse()
                draws.append((i, j, shown))
            answers = await asyncio.gather(*(self.solver.ask(AUDIT_SYSTEM, pair_prompt(project, sh), ReportsOut) for _, _, sh in draws))
            hits: list[bool] = []
            for (i, j, _), ans in zip(draws, answers):
                usage.add(ans.usage, self.solver.name)
                if ans.parsed is not None:
                    hits.append(any({r.snippet_a, r.snippet_b} == {i, j} for r in ans.parsed.reports))
            errors = [a.error for a in answers if a.error]
            log["solver"] = {"model": self.solver.name, "hit": bool(hits) and all(hits), "error": errors[0] if errors else None}
            if self.cfg.solver_trials > 1:
                log["solver"].update(trials=self.cfg.solver_trials, valid=len(hits), hits=sum(hits))
            if hits and not all(hits):  # a reading that failed to answer neither passes nor fails the edit
                missed = f" in {len(hits) - sum(hits)} of {len(hits)} readings" if len(hits) > 1 else ""
                return (
                    f"A reader shown both snippets side by side did not report a contradiction between them{missed}. Make "
                    "the two claims conflict plainly for a careful reader of both, without copying wording between them."
                ), log
        log["adversaries"] = []
        for adv in self.adversaries:
            problem, entry = await self._adversary_check(adv, project, target, edited_text, reps, sentences, usage)
            log["adversaries"].append(entry)
            if problem is not None:
                return problem, log
        return None, log

    async def _adversary_check(
        self,
        adversary: JSONModel,
        project: str,
        target: Snippet,
        edited_text: str,
        reps: Sequence[Replacement],
        sentences: Sequence[str],
        usage: Ledger,
    ) -> tuple[str | None, dict[str, Any]]:
        """One guess by a model on the edited snippet alone, as in admission.

        If it flags the edit, it is also shown the unedited snippet, and the edit fails only if it does
        not flag the original sentence there too, since a model that does not know a new feature flags
        sentences about it whether or not they were edited. The reason it gives becomes the feedback.
        """
        ans = await adversary.ask(GUESS_SYSTEM, guess_prompt(project, target, edited_text), FlagsOut)
        usage.add(ans.usage, adversary.name)
        log: dict[str, Any] = {"model": adversary.name, "flags": ans.parsed.model_dump()["flags"] if ans.parsed else None}
        if ans.parsed is None:
            log["error"] = ans.error
            return None, log
        hits = [f for f in ans.parsed.flags if overlaps_edit(f.quote, sentences)]
        if not hits:
            return None, log
        orig = await adversary.ask(GUESS_SYSTEM, guess_prompt(project, target, target.text), FlagsOut)
        usage.add(orig.usage, adversary.name)
        before = original_sentences(target.text, reps)
        log["original_flags"] = orig.parsed.model_dump()["flags"] if orig.parsed else None
        if orig.parsed is not None and any(overlaps_edit(f.quote, before) for f in orig.parsed.flags):
            log["flags_original_too"] = True
            return None, log
        reason = " ".join(hits[0].reason.split())[:300]
        return (
            f"A strong model reading the edited snippet alone flagged your edit as wrong, saying: {reason!r} Make a "
            "different edit whose new claim is as plausible as the original to an expert who has not read the "
            "other snippet."
        ), log

    async def _attempt(self, st: _ProjectState, c: Candidate) -> dict[str, Any]:
        t0 = time.monotonic()
        usage = Ledger()
        a, b = st.snippets[c.a], st.snippets[c.b]
        rec: dict[str, Any] = {
            "project": st.src.name,
            "rank": c.rank,
            "a": c.a,
            "b": c.b,
            "kind": c.kind,
            "shared": c.shared,
            "source": c.source,
            "similarity": c.similarity,
            "accepted": False,
            "stage": "subject",
            "reason": "",
            "subjects": [],
            "models": {
                "screen": self.screen_model.name if self.screen_model is not None else None,
                "subject": self.subject_model.name,
                "edit": self.edit_model.name,
                "judges": [j.name for j in self.judges],
                "adversaries": [a.name for a in self.adversaries],
                "solver": self.solver.name if self.solver is not None else None,
            },
        }

        def finish(stage: str, reason: str, accepted: bool = False) -> dict[str, Any]:
            rec.update(stage=stage, reason=reason, accepted=accepted, usage=usage.to_dict(), seconds=round(time.monotonic() - t0, 2))
            rec["usage_by_model"] = usage.by_model_dict()
            return rec

        editable = self._editable(st, c, a, b)
        if editable is not None and not editable:
            return finish("subject", "no editable sentences in either snippet")
        fresh = self._fresh(st, editable)
        if self.screen_model is not None:
            # A screen that fails to answer lets the pair through, as an unsure one would.
            ans = await self.screen_model.ask(SCREEN_SYSTEM, screen_prompt(a, b), ScreenOut)
            usage.add(ans.usage, self.screen_model.name)
            rec["screen"] = {"output": ans.parsed.model_dump() if ans.parsed is not None else None, "error": ans.error}
            if ans.parsed is not None and not ans.parsed.shared:
                return finish("subject", "no shared subject (screen)")
        ans = await self.subject_model.ask(
            SUBJECT_SYSTEM, subject_prompt(a, b, st.files, self.cfg.file_context_tokens, editable, fresh), SubjectOut
        )
        usage.add(ans.usage, self.subject_model.name)
        if ans.parsed is None:
            return finish("subject", f"model error: {ans.error}")
        subjects = [s for s in ans.parsed.subjects[:3] if quoted_in(s.evidence_a, a.text) and quoted_in(s.evidence_b, b.text)]
        rec["subjects"] = [s.model_dump() for s in ans.parsed.subjects[:3]]
        if not subjects:
            why = "no shared subject" if not ans.parsed.subjects else "no subject with verbatim evidence in both snippets"
            return finish("subject", why)

        feedback: str | None = None
        edit_log: list[dict[str, Any]] = []
        result = None
        out: EditOut | None = None
        edit_system = PAPER_EDIT_SYSTEM if self.cfg.recipe == "paper" else EDIT_SYSTEM
        # Every edit attempt sends the first one's prompt again, with the feedback after it, so that prompt is cached.
        first = edit_prompt(a, b, subjects, None, editable, fresh, self.cfg.claim_kind, self.cfg.recipe)
        for _ in range(self.cfg.edit_attempts):
            prompt = edit_prompt(a, b, subjects, feedback, editable, fresh, self.cfg.claim_kind, self.cfg.recipe)
            ans = await self.edit_model.ask(edit_system, CachedPrefix(prompt, len(first)), EditOut)
            usage.add(ans.usage, self.edit_model.name)
            if ans.parsed is None:
                edit_log.append({"error": ans.error})
                feedback = None
                continue
            out = ans.parsed
            target, partner = (a, b) if out.edit_snippet == "A" else (b, a)
            reps = [Replacement(r.old, r.new) for r in out.replacements]
            others = [v for k, v in st.norm.items() if k != target.id]
            result = check_edit(target.text, reps, target.prose, others)
            model_log = None
            if result.ok:
                problem = None if self.cfg.recipe == "paper" else self._harder_checks(st, c, target, partner, reps, result.sentences)
                if problem is None and (self.solver is not None or self.adversaries):
                    problem, model_log = await self._model_checks(
                        st.src.name, target, partner, result.text, reps, result.sentences, usage
                    )
                if problem is not None:
                    result.ok, result.error = False, problem
            edit_log.append(
                {"output": out.model_dump(), "check": {"ok": result.ok, "error": result.error}, "model_checks": model_log}
            )
            if result.ok:
                break
            feedback = result.error
        rec["edit_attempts"] = edit_log
        if out is None or result is None:
            return finish("edit", "model error on every edit attempt")
        if not result.ok:
            return finish("checks", result.error or "mechanical check failed")

        target, partner = (a, b) if out.edit_snippet == "A" else (b, a)
        partner_quote = out.partner_quote if quoted_in(out.partner_quote, partner.text) else ""
        reps = [Replacement(r.old, r.new) for r in out.replacements]
        rec["edit"] = {
            "edited_source": target.id,
            "partner_source": partner.id,
            "subject": out.subject,
            "conflict": out.conflict,
            "partner_quote": partner_quote,
            "partner_quote_verbatim": bool(partner_quote),
            "replacements": [{"old": r.old, "new": r.new} for r in reps],
            "edited_text": result.text,
            "sentences": result.sentences,
            "markers": result.markers,
            "changed_fraction": result.changed_fraction,
            "places": result.places,
            "added_words": added_words(reps),
            "edited_tokens": count_tokens(result.text),
        }
        prompt = judge_prompt(st.src.name, partner, target, result.text, reps, out.conflict, self.cfg.recipe)
        answers: list[Answer] = await asyncio.gather(*(j.ask(JUDGE_SYSTEM, prompt, JudgeOut) for j in self.judges))
        verdicts: list[dict[str, Any]] = []
        for judge, ans in zip(self.judges, answers):
            usage.add(ans.usage, judge.name)
            verdict = ans.parsed.model_dump() if ans.parsed is not None else None
            verdicts.append(
                {
                    "model": judge.name,
                    "family": judge.family,
                    "verdict": verdict,
                    "accept": bool(ans.parsed is not None and ans.parsed.accept),
                    "error": ans.error,
                }
            )
        rec["judges"] = verdicts
        if not all(v["accept"] for v in verdicts):
            failed = sorted({k for v in verdicts if v["verdict"] for k in ("reads_naturally", "not_from_memory", "self_consistent", "true_conflict") if not v["verdict"][k]})
            errors = [v["error"] for v in verdicts if v["error"]]
            return finish("judges", "judges rejected: " + ", ".join(failed + errors))
        return finish("judges", "accepted by every judge", accepted=True)


async def judge_accepted(
    records: Sequence[dict[str, Any]],
    judges: Sequence[JSONModel],
    projects_root: Path,
    *,
    concurrency: int = 6,
    on_verdict: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run more judges (e.g. from a second model family) on accepted pairs; returns their verdicts per pair.

    Pairs are judged `concurrency` at a time, and `on_verdict` sees each verdict as soon as it is in,
    so that a caller can write it at once and an interrupted run loses nothing that finished.
    """
    cache: dict[str, dict[str, Snippet]] = {}
    for rec in records:
        if rec["project"] not in cache:
            cache[rec["project"]] = {s.id: s for s in load_snippets(projects_root, rec["project"])}
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(rec: dict[str, Any]) -> dict[str, Any]:
        proj = rec["project"]
        partner, target = cache[proj][rec["partner_source"]], cache[proj][rec["edited_source"]]
        reps = [Replacement(r["old"], r["new"]) for r in rec["replacements"]]
        prompt = judge_prompt(proj, partner, target, rec["edited_text"], reps, rec["conflict"], rec.get("recipe", "ours"))
        async with sem:
            answers = await asyncio.gather(*(j.ask(JUDGE_SYSTEM, prompt, JudgeOut) for j in judges))
        verdict = {
            "pair_id": rec["pair_id"],
            "judges": [
                {
                    "model": j.name,
                    "family": j.family,
                    "verdict": a.parsed.model_dump() if a.parsed is not None else None,
                    "accept": bool(a.parsed is not None and a.parsed.accept),
                    "error": a.error,
                    "usage": a.usage.to_dict(),
                }
                for j, a in zip(judges, answers)
            ],
        }
        if on_verdict is not None:
            on_verdict(verdict)
        return verdict

    return list(await asyncio.gather(*(one(r) for r in records)))
