"""Novel prose: sentences of the pinned documentation that a snapshot taken at a cutoff date does not have.

A model trained on text up to the cutoff cannot have memorized these sentences, so an edit confined
to them cannot be recognized from memory of the documentation, only by comparing it with the passage
it contradicts. The snapshot is the last commit before the cutoff on the first-parent history of the
pinned commit, fetched like the pin and cut with every file kept, since a sentence in a page that
is excluded today was still there to be read. A prose sentence of at least six words is novel
if no sentence of the snapshot shares half of its word trigrams (Jaccard), so that a moved or lightly
reworded sentence does not count as new.

A new sentence may still restate long-established behavior, which a model knows from other
sources, so we also record the new terms, namely terms (as in `propose.terms_of`) that occur
nowhere in the snapshot. They name what the documentation added after the cutoff, such as a new
feature, parameter, or type, and a claim about them cannot be known from before the cutoff.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from tasks.audit.cut import Snippet, cut_project, load_snippets
from tasks.audit.edits import normalize_for_match, sentence_bounds
from tasks.audit.fetch import _git, fetch_source
from tasks.audit.propose import terms_of
from tasks.audit.sources import ProjectSource

MIN_WORDS = 6
MAX_JACCARD = 0.5
_WORD = re.compile(r"[a-z0-9_]+")

Span = tuple[int, int]


def _trigrams(words: Sequence[str]) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + 3]) for i in range(max(0, len(words) - 2))}


def snapshot_commit(src: ProjectSource, history_dir: Path, cutoff: str) -> tuple[str, str]:
    """The last first-parent ancestor of `src.commit` committed before `cutoff` (YYYY-MM-DD), and its date.

    Only commits are fetched, never trees or files: first the commits since a month before the cutoff,
    then deeper history only if that does not reach it. A date window keeps busy histories small, where
    a depth from the tip can pull in years of history through back-merges.
    """
    repo = Path(history_dir) / src.name
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        _git(["init", "-q", "."], repo)
        _git(["remote", "add", "origin", src.repo], repo)
    if not _git(["rev-parse", "--verify", "--quiet", f"{src.commit}^{{commit}}"], repo, check=False):
        # Fetch only once: fetching a shallow history again at a smaller depth trips a git bug.
        since = (date.fromisoformat(cutoff) - timedelta(days=30)).isoformat()
        _git(["fetch", "-q", "--filter=tree:0", f"--shallow-since={since}", "origin", src.commit], repo)
    before = f"--before={cutoff}T00:00:00Z"
    for _ in range(60):
        found = _git(["rev-list", "-1", "--first-parent", before, src.commit], repo, check=False).strip()
        if found:
            return found, _git(["log", "-1", "--format=%cI", found], repo).strip()
        _git(["fetch", "-q", "--filter=tree:0", "--deepen=1000", "origin", src.commit], repo)
    raise RuntimeError(f"{src.name}: no commit before {cutoff} within the fetched history")


def novel_spans(
    current: Sequence[Snippet],
    snapshot: Sequence[Snippet],
    *,
    min_words: int = MIN_WORDS,
    max_jaccard: float = MAX_JACCARD,
) -> dict[str, list[Span]]:
    """Character spans, per snippet of `current`, of prose sentences that `snapshot` does not have."""
    exact: set[str] = set()
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    old: list[set[tuple[str, ...]]] = []
    for sn in snapshot:
        for a, b in sentence_bounds(sn.text):
            sent = sn.text[a:b]
            exact.add(normalize_for_match(sent))
            grams = _trigrams(_WORD.findall(sent.lower()))
            if grams:
                for g in grams:
                    index[g].append(len(old))
                old.append(grams)
    out: dict[str, list[Span]] = {}
    for sn in current:
        spans: list[Span] = []
        for ps, pe in sn.prose:
            for a, b in sentence_bounds(sn.text[ps:pe]):
                sent = sn.text[ps + a : ps + b]
                words = _WORD.findall(sent.lower())
                if len(words) < min_words or normalize_for_match(sent) in exact:
                    continue
                grams = _trigrams(words)
                shared: dict[int, int] = defaultdict(int)
                for g in grams:
                    for k in index.get(g, ()):
                        shared[k] += 1
                best = max((c / len(grams | old[k]) for k, c in shared.items()), default=0.0)
                if best < max_jaccard:
                    spans.append((ps + a, ps + b))
        if spans:
            out[sn.id] = spans
    return out


def merge_spans(text: str, spans: Sequence[Span]) -> list[Span]:
    """Join spans separated only by whitespace, so that an edit may run across consecutive novel sentences."""
    merged: list[Span] = []
    for s, e in sorted(spans):
        if merged and not text[merged[-1][1] : s].strip():
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def novelty_path(projects_root: Path | str, project: str) -> Path:
    return Path(projects_root) / project / "novelty.json"


def load_novelty(projects_root: Path | str, project: str) -> dict[str, list[Span]] | None:
    """The novel spans of a project's snippets, or None if novelty was never computed for it."""
    path = novelty_path(projects_root, project)
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return {sid: [(int(s), int(e)) for s, e in spans] for sid, spans in data["snippets"].items()}


def new_terms(current: Sequence[Snippet], snapshot: Sequence[Snippet]) -> set[str]:
    """Terms of the current documentation that occur nowhere in the snapshot."""
    old: set[str] = set()
    for sn in snapshot:
        old |= terms_of(sn.text)
    cur: set[str] = set()
    for sn in current:
        cur |= terms_of(sn.text)
    return cur - old


def load_new_terms(projects_root: Path | str, project: str) -> set[str]:
    path = novelty_path(projects_root, project)
    return set(json.loads(path.read_text()).get("new_terms", [])) if path.exists() else set()


def compute_novelty(
    src: ProjectSource,
    *,
    projects_root: Path | str,
    snapshots_root: Path | str,
    cutoff: str,
) -> dict[str, Any]:
    """Fetch and cut the snapshot before `cutoff`, and write `<projects_root>/<name>/novelty.json`."""
    snap_root = Path(snapshots_root) / cutoff
    commit, date = snapshot_commit(src, snap_root / "history", cutoff)
    snap_src = replace(src, commit=commit)
    fetch_source(snap_src, snap_root / "sources")
    cut_project(snap_src, snap_root / "sources", snap_root / "projects", filter_files=False)
    current = load_snippets(projects_root, src.name)
    snapshot = load_snippets(snap_root / "projects", src.name)
    spans = novel_spans(current, snapshot)
    fresh = new_terms(current, snapshot)
    chars = {sid: sum(e - s for s, e in sp) for sid, sp in spans.items()}
    summary = {
        "project": src.name,
        "pin": src.commit,
        "cutoff": cutoff,
        "snapshot_commit": commit,
        "snapshot_date": date,
        "min_words": MIN_WORDS,
        "max_jaccard": MAX_JACCARD,
        "snapshot_files": "all",  # the snapshot is cut without exclusions
        "counts": {
            "snippets": len(current),
            "novel_sentences": sum(len(sp) for sp in spans.values()),
            "snippets_with_novel_prose": len(spans),
            "snippets_with_300_novel_chars": sum(1 for c in chars.values() if c >= 300),
            "new_terms": len(fresh),
        },
    }
    path = novelty_path(projects_root, src.name)
    path.write_text(json.dumps({**summary, "new_terms": sorted(fresh), "snippets": spans}, ensure_ascii=False) + "\n")
    return summary
