"""Applying a planted edit to a snippet, and the mechanical checks on it (paper, Appendix B.3).

The model does not rewrite the whole snippet. It returns replacements of verbatim spans, which
we apply, so the rest of the snippet is copied unchanged by construction. An edit is rejected if
a span is missing, ambiguous, or outside prose, if it changes more than 30% of the snippet or
more than eight separate places, if it changes only formatting, or if a sentence it touches does
not occur exactly once in the corpus.
"""

from __future__ import annotations

import difflib
import re
import textwrap
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from tasks.audit.markup import within_spans

MAX_CHANGED_FRACTION = 0.30
MAX_PLACES = 8

_TOKEN = re.compile(r"\w+|[^\w\s]")
_SENT_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[`*_A-Z0-9:])|\n[ \t]*\n")


@dataclass(frozen=True)
class Replacement:
    old: str
    new: str


@dataclass
class EditResult:
    ok: bool
    error: str | None = None
    text: str = ""
    changed_fraction: float = 0.0
    places: int = 0
    spans: list[tuple[int, int]] = field(default_factory=list)  # changed regions in the edited text
    sentences: list[str] = field(default_factory=list)  # whitespace-normalized sentences containing an edit
    markers: list[str] = field(default_factory=list)  # bigrams that the edit introduced


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_for_match(text: str) -> str:
    """Case-folded, whitespace-collapsed text with unified quotes and dashes (verbatim checks, search)."""
    t = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("–", "-").replace("—", "-").replace(" ", " ")
    return normalize_ws(t).lower()


def _flexible_pattern(old: str) -> re.Pattern[str]:
    parts = [re.escape(p) for p in old.split()]
    return re.compile(r"\s+".join(parts))


def locate(old: str, text: str) -> list[tuple[int, int]]:
    """Spans of `old` in `text`: exact matches, or else matches with any whitespace between words."""
    if not old.strip():
        return []
    spans = [(m.start(), m.start() + len(old)) for m in re.finditer(re.escape(old), text)]
    if spans:
        return spans
    return [(m.start(), m.end()) for m in _flexible_pattern(old.strip()).finditer(text)]


def _paragraph_bounds(text: str, pos: int) -> tuple[int, int]:
    start = text.rfind("\n\n", 0, pos)
    start = 0 if start < 0 else start + 2
    end = text.find("\n\n", pos)
    return start, (len(text) if end < 0 else end)


def hard_wrapped(lines: Sequence[str]) -> bool:
    """A paragraph filled to a fixed width (every line but the last near the widest), not one line per sentence."""
    if len(lines) < 2:
        return False
    width = max(len(line) for line in lines)
    return width >= 40 and all(len(line) >= 0.7 * width for line in lines[:-1])


def _rewrap(paragraph: str, width: int) -> str:
    lines = paragraph.split("\n")
    first_indent = lines[0][: len(lines[0]) - len(lines[0].lstrip())]
    rest_indent = lines[1][: len(lines[1]) - len(lines[1].lstrip())] if len(lines) > 1 else first_indent
    return textwrap.fill(
        normalize_ws(paragraph),
        width=width,
        initial_indent=first_indent,
        subsequent_indent=rest_indent,
        break_long_words=False,
        break_on_hyphens=False,
    )


def apply_replacements(
    text: str,
    replacements: Sequence[Replacement],
    prose: Sequence[tuple[int, int]],
) -> tuple[str, str | None]:
    """Apply replacements of verbatim prose spans, re-wrapping hard-wrapped paragraphs they touch."""
    if not replacements:
        return text, "The edit has no replacements."
    located: list[tuple[int, int, str]] = []
    for r in replacements:
        if not r.old.strip():
            return text, "A replacement has an empty `old`."
        if re.search(r"\n[ \t]*\n", r.new):
            return text, "A replacement may not add a paragraph break."
        spans = locate(r.old, text)
        if not spans:
            return text, f"`old` text not found verbatim in the snippet: {r.old[:120]!r}"
        if len(spans) > 1:
            return text, f"`old` text occurs {len(spans)} times in the snippet; quote a longer span: {r.old[:120]!r}"
        s, e = spans[0]
        if not within_spans(s, e, prose):
            return text, (
                f"`old` text is not natural-language prose (code, tables, lists, headings and directives "
                f"may not be edited): {r.old[:120]!r}"
            )
        located.append((s, e, r.new))
    located.sort()
    for (_s1, e1, _), (s2, _e2, _) in zip(located, located[1:]):
        if s2 < e1:
            return text, "Two replacements overlap."

    # Hard-wrapped paragraphs (several lines, all prose) are re-wrapped to their original width,
    # so that an edited sentence does not stand out as one long line.
    wrapped: dict[tuple[int, int], int] = {}
    for s, _e, _ in located:
        ps, pe = _paragraph_bounds(text, s)
        lines = text[ps:pe].split("\n")
        if hard_wrapped(lines) and within_spans(ps, pe, prose):
            wrapped[(ps, pe)] = max(len(line) for line in lines)

    out = text
    for s, e, new in reversed(located):
        out = out[:s] + new + out[e:]
    if wrapped:
        # Recompute paragraph bounds in the edited text from the end, so offsets stay valid.
        shift_points = sorted(located)
        for (ps, pe), width in sorted(wrapped.items(), reverse=True):
            delta_before = sum(len(n) - (e - s) for s, e, n in shift_points if e <= ps)
            delta_inside = sum(len(n) - (e - s) for s, e, n in shift_points if ps <= s and e <= pe)
            nps, npe = ps + delta_before, pe + delta_before + delta_inside
            out = out[:nps] + _rewrap(out[nps:npe], max(width, 40)) + out[npe:]
    return out, None


def diff_stats(original: str, edited: str, *, merge_gap: int = 2) -> tuple[float, int]:
    """Changed share of tokens and the number of separate changed places (gaps of <= merge_gap tokens merge)."""
    a, b = _TOKEN.findall(original), _TOKEN.findall(edited)
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    matched = sum(block.size for block in sm.get_matching_blocks())
    changed = 1.0 - matched / max(1, max(len(a), len(b)))
    places = 0
    last_end: int | None = None
    for tag, i1, i2, _j1, _j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if last_end is None or i1 - last_end > merge_gap:
            places += 1
        last_end = i2
    return changed, places


def formatting_only(original: str, edited: str) -> bool:
    def words(t: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()

    return words(original) == words(edited)


def changed_spans(original: str, edited: str) -> list[tuple[int, int]]:
    """Character spans of `edited` whose tokens differ from `original`; whitespace changes are ignored.

    A pure deletion is marked by the tokens on either side of it, so its sentence still counts as edited.
    """
    a = _TOKEN.findall(original)
    bm = list(_TOKEN.finditer(edited))
    b = [m.group() for m in bm]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    spans: list[tuple[int, int]] = []
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert") and j2 > j1:
            spans.append((bm[j1].start(), bm[j2 - 1].end()))
        elif tag == "delete" and bm:
            left = bm[j1 - 1].start() if j1 > 0 else 0
            right = bm[j1].end() if j1 < len(bm) else len(edited)
            spans.append((left, right))
    return spans


def sentence_bounds(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    pos = 0
    for m in _SENT_BOUNDARY.finditer(text):
        out.append((pos, m.start()))
        pos = m.end()
    out.append((pos, len(text)))
    return [(s, e) for s, e in out if text[s:e].strip()]


def edited_sentences(text: str, spans: Sequence[tuple[int, int]]) -> list[str]:
    out: list[str] = []
    for s, e in sentence_bounds(text):
        if any(s < se and ss < e for ss, se in spans):
            sent = normalize_ws(text[s:e])
            if sent not in out:
                out.append(sent)
    return out


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def edit_markers(original: str, sentences: Sequence[str], *, limit: int = 12) -> list[str]:
    """Bigrams of the edited sentences that contain a new word and are absent from the original snippet."""
    orig_words = set(_words(original))
    orig_text = " ".join(_words(original))
    out: list[str] = []
    for sent in sentences:
        w = _words(sent)
        for x, y in zip(w, w[1:]):
            bigram = f"{x} {y}"
            if (x not in orig_words or y not in orig_words) and bigram not in orig_text and bigram not in out:
                out.append(bigram)
    if not out:  # only reordering or negation of known words: fall back to any new bigram
        for sent in sentences:
            w = _words(sent)
            for x, y in zip(w, w[1:]):
                bigram = f"{x} {y}"
                if bigram not in orig_text and bigram not in out:
                    out.append(bigram)
    return out[:limit]


def original_sentences(text: str, replacements: Sequence[Replacement]) -> list[str]:
    """The sentences of `text` that the replacements touch, as they read before the edit."""
    spans = [found[0] for r in replacements if (found := locate(r.old, text))]
    return edited_sentences(text, spans)


def word_trigrams(text: str) -> set[tuple[str, ...]]:
    w = _words(text)
    return {tuple(w[i : i + 3]) for i in range(len(w) - 2)}


def near_copy_of(sentence: str, text: str, *, max_containment: float = 0.6, max_run: int = 8) -> str | None:
    """The part of `text` that nearly repeats `sentence`, or None.

    A sentence of `text` nearly repeats it if at least `max_containment` of the word trigrams of the
    shorter of the two occur in the longer, and `text` also repeats it if it contains a run of
    `max_run` of its words in order, so that matching wording alone would connect the two passages.
    Containment rather than overlap of the union, since a sentence copied with a clause added or
    dropped is still a copy.
    """
    words = _words(sentence)
    grams = word_trigrams(sentence)
    if not words:
        return None
    if len(grams) >= 3:
        for s, e in sentence_bounds(text):
            other = word_trigrams(text[s:e])
            if len(other) >= 3 and len(grams & other) / min(len(grams), len(other)) >= max_containment:
                return normalize_ws(text[s:e])
    tw = _words(text)
    m = difflib.SequenceMatcher(None, words, tw, autojunk=False).find_longest_match(0, len(words), 0, len(tw))
    if m.size >= max_run:
        return " ".join(tw[m.b : m.b + m.size])
    return None


def added_words(replacements: Sequence[Replacement]) -> int:
    """Words an edit adds on balance, so that an appended qualification can be told from a claim changed in place."""
    return sum(len(_words(r.new)) - len(_words(r.old)) for r in replacements)


def count_occurrences(sentence: str, normalized_texts: Iterable[str]) -> int:
    """Occurrences of `sentence` in texts already passed through `normalize_for_match`."""
    needle = normalize_for_match(sentence)
    return sum(t.count(needle) for t in normalized_texts)


def check_edit(
    original: str,
    replacements: Sequence[Replacement],
    prose: Sequence[tuple[int, int]],
    other_texts_normalized: Iterable[str],
    *,
    max_changed: float = MAX_CHANGED_FRACTION,
    max_places: int = MAX_PLACES,
) -> EditResult:
    """Apply the replacements and run every mechanical check.

    `other_texts_normalized` is every other snippet of the corpus, passed through `normalize_for_match`.
    """
    edited, err = apply_replacements(original, replacements, prose)
    if err is not None:
        return EditResult(ok=False, error=err)
    if formatting_only(original, edited):
        return EditResult(ok=False, error="The edit changes only formatting.", text=edited)
    changed, places = diff_stats(original, edited)
    spans = changed_spans(original, edited)
    sentences = edited_sentences(edited, spans)
    result = EditResult(
        ok=True,
        text=edited,
        changed_fraction=round(changed, 4),
        places=places,
        spans=spans,
        sentences=sentences,
        markers=edit_markers(original, sentences),
    )
    if changed > max_changed:
        result.ok, result.error = False, f"The edit changes {changed:.0%} of the snippet (max {max_changed:.0%})."
        return result
    if places > max_places:
        result.ok, result.error = False, f"The edit is spread over {places} places (max {max_places})."
        return result
    edited_norm = normalize_for_match(edited)
    others = other_texts_normalized if isinstance(other_texts_normalized, list) else list(other_texts_normalized)
    for sent in sentences:
        n = count_occurrences(sent, [edited_norm, *others])
        if n != 1:
            result.ok = False
            result.error = f"An edited sentence occurs {n} times in the corpus (must be exactly once): {sent[:120]!r}"
            return result
    return result
