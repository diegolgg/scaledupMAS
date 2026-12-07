"""Step 3 (propose): candidate pairs of snippets from shared rare terms (paper, Appendix B.3).

A term is a lowercased word of at least four characters or one containing a digit, and a term
is rare if at most eight snippets of the project contain it. Two snippets of one project are a
candidate pair if they share at least two rare terms. Candidates are visited in decreasing order
of shared terms, with ties broken by a fixed seed. Only snippet bodies count, never the file
header, so that two snippets of one file are not paired for sharing a path.

Two further rules make pairs harder than shared vocabulary alone would. Two snippets of one file
must be at least `min_gap` snippets apart, since one agent reading a file in order meets both
halves of a closer pair without the store, and for the same reason the last snippet of one file
and the first of the next, which are consecutive in the corpus, are not a pair. With novelty
(see `novelty.py`), a snippet may be the edited half only if it has at least `min_novel_chars`
of prose written after the cutoff, and only if one of those new sentences contains a shared rare
term (its anchor) and is not nearly repeated by the other snippet, so that the pair is linked
through what is new and a conflict cannot be found by matching wording. A pair with no snippet
that may be edited is not a candidate, and pairs whose anchors include terms that did not exist
before the cutoff are visited first, since a claim about something new cannot be known from
memory.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


from tasks.audit.cut import Snippet
from tasks.audit.edits import near_copy_of

_WORD = re.compile(r"[a-z0-9_]+")

LEXICAL, SEMANTIC = "lexical", "semantic"


def terms_of(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _WORD.findall(text.lower()):
        w = raw.strip("_")
        if len(w) >= 4 or any(c.isdigit() for c in w):
            out.add(w)
    return out


@dataclass(frozen=True)
class Candidate:
    rank: int
    a: str
    b: str
    shared: int
    terms: tuple[str, ...]
    kind: str  # "within" (same file) or "cross"
    adjacent: bool  # consecutive snippets of one file
    editable: tuple[str, ...] = ()  # the snippets the edit may change; both when novelty is not used
    anchor: tuple[str, ...] = ()  # shared rare terms inside the new sentences of an editable snippet
    fresh: tuple[str, ...] = ()  # anchor terms that did not exist before the cutoff
    source: str = LEXICAL  # how the pair was found (always LEXICAL, shared rare terms, in this build)
    similarity: float | None = None  # kept for the format of candidate files; unset by this build

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["terms"] = list(self.terms)
        d["editable"] = list(self.editable)
        d["anchor"] = list(self.anchor)
        d["fresh"] = list(self.fresh)
        # Written only when set, so that files written without semantic candidates are unchanged.
        if self.source == LEXICAL:
            del d["source"]
        if self.similarity is None:
            del d["similarity"]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Candidate:
        return cls(
            rank=int(d["rank"]),
            a=str(d["a"]),
            b=str(d["b"]),
            shared=int(d["shared"]),
            terms=tuple(d["terms"]),
            kind=str(d["kind"]),
            adjacent=bool(d["adjacent"]),
            editable=tuple(d.get("editable") or (d["a"], d["b"])),
            anchor=tuple(d.get("anchor", ())),
            fresh=tuple(d.get("fresh", ())),
            source=str(d.get("source", LEXICAL)),
            similarity=None if d.get("similarity") is None else float(d["similarity"]),
        )


def propose_candidates(
    snippets: list[Snippet],
    *,
    max_df: int = 8,
    min_shared: int = 2,
    seed: int = 0,
    min_gap: int = 1,
    novel: dict[str, list[tuple[int, int]]] | None = None,
    min_novel_chars: int = 120,
    new_terms: set[str] | None = None,
) -> list[Candidate]:
    by_id = {s.id: s for s in snippets}
    pos = {s.id: k for k, s in enumerate(snippets)}

    def anchor_of(x: Snippet, other: Snippet, terms: set[str]) -> set[str] | None:
        """Shared terms in the new sentences of `x` that `other` does not nearly repeat; None if `x` may not be edited."""
        if novel is None:
            return set()
        spans = novel.get(x.id, [])
        if sum(e - s for s, e in spans) < min_novel_chars:
            return None
        anchor: set[str] = set()
        for s, e in spans:
            hit = terms_of(x.text[s:e]) & terms
            if hit and near_copy_of(x.text[s:e], other.text) is None:
                anchor |= hit
        return anchor or None

    term_sets = {s.id: terms_of(s.text) for s in snippets}
    df: Counter[str] = Counter()
    for ts in term_sets.values():
        df.update(ts)
    postings: dict[str, list[str]] = defaultdict(list)
    for sid in by_id:  # snippet order, so postings are sorted
        for t in term_sets[sid]:
            if 2 <= df[t] <= max_df:
                postings[t].append(sid)
    shared: dict[tuple[str, str], list[str]] = defaultdict(list)
    for t, ids in postings.items():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                shared[(ids[i], ids[j])].append(t)

    def tiebreak(pair: tuple[str, str]) -> str:
        return hashlib.sha256(f"{seed}:{pair[0]}:{pair[1]}".encode()).hexdigest()

    fresh_terms = new_terms or set()
    found: list[tuple[tuple[int, int, int, str], Candidate]] = []
    for (a, b), ts_list in shared.items():
        if len(ts_list) < min_shared:
            continue
        sa, sb = by_id[a], by_id[b]
        same_file = sa.path == sb.path
        if same_file and abs(sa.chunk - sb.chunk) < min_gap:
            continue
        if not same_file and abs(pos[a] - pos[b]) == 1:  # consecutive in the corpus, across a file boundary
            continue
        terms = set(ts_list)
        anchors = {x.id: anchor_of(x, y, terms) for x, y in ((sa, sb), (sb, sa))}
        sides = tuple(sid for sid in (a, b) if anchors[sid] is not None)
        if not sides:
            continue
        anchor = set().union(*(anchors[sid] or set() for sid in sides))
        fresh = anchor & fresh_terms
        ts = sorted(ts_list, key=lambda t: (df[t], t))
        cand = Candidate(
            rank=0,
            a=a,
            b=b,
            shared=len(ts),
            terms=tuple(ts[:16]),
            kind="within" if same_file else "cross",
            adjacent=same_file and abs(sa.chunk - sb.chunk) == 1,
            editable=sides,
            anchor=tuple(sorted(anchor)),
            fresh=tuple(sorted(fresh)),
        )
        found.append(((-len(fresh), -len(anchor), -len(ts), tiebreak((a, b))), cand))
    found.sort(key=lambda kc: kc[0])
    return [replace(c, rank=k) for k, (_, c) in enumerate(found)]


def prose_text(s: Snippet) -> str:
    """The prose of a snippet, without its code, tables, lists, or headings."""
    return "\n".join(s.text[a:b] for a, b in s.prose)


def new_text(s: Snippet, spans: Sequence[tuple[int, int]]) -> str:
    """The new sentences of a snippet, one per line."""
    return "\n".join(" ".join(s.text[a:b].split()) for a, b in spans)


def write_candidates(path: Path | str, candidates: list[Candidate]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for c in candidates:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_candidates(path: Path | str) -> list[Candidate]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [Candidate.from_dict(json.loads(line)) for line in fh if line.strip()]
