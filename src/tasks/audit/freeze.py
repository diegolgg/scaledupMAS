"""Step 6 (freeze): write one instance, namely the corpus, its placebo, the planted pairs, and a manifest.

Per project, the instance keeps the snippets of the chosen pairs and pads them with distractors
to `level` times their number (paper, Appendix B.4), drawn first from snippets that form a whole
file. Where the two halves of a pair are not consecutive in the corpus, the snippet after the
first half is always kept, so that the halves are not consecutive in the instance either, and
for two halves in one file every snippet between them is kept, so that their distance in the
instance is their distance in the file. Halves that are consecutive in the corpus would stay
consecutive, so `scalemas audit freeze` excludes such pairs (`adjacent_in_corpus`).
Projects follow the order of `sources.SOURCES`, snippets keep their corpus order, and the pooled
corpus is numbered from zero. The placebo is the same corpus with every edit undone. The
corpus is identified by the SHA-256 of `corpus.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scalemas.io_utils import write_json_atomic
from tasks.audit.cut import Snippet, load_snippets
from tasks.audit.edits import count_occurrences, normalize_for_match
from tasks.audit.scoring import PairKey, constant_baselines
from tasks.audit.sources import ProjectSource


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git_info() -> dict[str, Any]:
    repo = Path(__file__).resolve().parents[3]

    def run(*args: str) -> str:
        try:
            return subprocess.check_output(["git", *args], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
        except (subprocess.SubprocessError, OSError):
            return ""

    return {
        "git_sha": run("rev-parse", "HEAD") or None,
        "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
        "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
    }


def select_pairs(records: Sequence[dict[str, Any]], k: int | None) -> list[dict[str, Any]]:
    """Up to k pairs in acceptance order, half within one file and half across files where possible."""
    if k is None or k >= len(records):
        return list(records)
    within = [r for r in records if r["kind"] == "within"]
    cross = [r for r in records if r["kind"] != "within"]
    take_w = min(len(within), (k + 1) // 2)
    take_c = min(len(cross), k - take_w)
    take_w = min(len(within), k - take_c)
    chosen = {id(r) for r in within[:take_w] + cross[:take_c]}
    return [r for r in records if id(r) in chosen]


def adjacent_in_corpus(order: Sequence[str], a: str, b: str) -> bool:
    """Whether two snippets are consecutive in a project's corpus order (`order`, its snippet ids in order).

    Freezing keeps such halves consecutive, as no snippet between them can be kept, so one agent reading in
    order meets both without the store. Halves in one file are kept apart when pairs are proposed, but the
    last snippet of one file and the first of the next can still be a pair, so freezing excludes them.
    """
    pos = {sid: k for k, sid in enumerate(order)}
    return a in pos and b in pos and abs(pos[a] - pos[b]) == 1


def spacers_for(
    snippets: Sequence[Snippet],
    pairs: Sequence[tuple[str, str]],
    planted: set[str],
    *,
    max_within: int = 8,
) -> set[str]:
    """Snippets to keep so that two halves that are not consecutive in the corpus are not consecutive in the instance.

    Without them, dropping the snippets between two halves would put the halves side by side, and
    one agent reading in order would meet both. Between two halves of one file, up to `max_within`
    snippets, all are kept.
    """
    pos = {s.id: k for k, s in enumerate(snippets)}
    out: set[str] = set()
    for x, y in pairs:
        a, b = sorted((pos[x], pos[y]))
        if b - a <= 1:
            continue
        same_file = snippets[a].path == snippets[b].path
        between = range(a + 1, b) if same_file and b - a - 1 <= max_within else range(a + 1, a + 2)
        out.update(snippets[k].id for k in between if snippets[k].id not in planted)
    return out


def pick_distractors(snippets: Sequence[Snippet], planted: set[str], n: int, rng: random.Random) -> list[str]:
    pool_whole = [s.id for s in snippets if s.whole_file and s.id not in planted]
    pool_rest = [s.id for s in snippets if not s.whole_file and s.id not in planted]
    rng.shuffle(pool_whole)
    rng.shuffle(pool_rest)
    return (pool_whole + pool_rest)[: max(0, n)]


def freeze_instance(
    *,
    name: str,
    records: Sequence[dict[str, Any]],
    sources: Sequence[ProjectSource],
    projects_root: Path | str,
    out_root: Path | str,
    level: int = 4,
    pairs_per_project: int | None = None,
    seed: int = 0,
    notes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and write an instance from accepted pair records; returns its manifest."""
    if level < 1:
        raise ValueError("level must be >= 1")
    rng = random.Random(f"audit-freeze:{name}:{seed}")
    out_dir = Path(out_root) / name
    out_dir.mkdir(parents=True, exist_ok=True)

    chosen: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    project_rows: list[dict[str, Any]] = []
    for src in sources:
        recs = [r for r in records if r["project"] == src.name]
        picked = select_pairs(recs, pairs_per_project)
        if not picked:
            continue
        snippets = load_snippets(projects_root, src.name)
        by_id = {s.id: s for s in snippets}
        planted: set[str] = set()
        for r in picked:
            for sid in (r["edited_source"], r["partner_source"]):
                if sid not in by_id:
                    raise ValueError(f"{r['pair_id']}: snippet {sid} is not in the current cut of {src.name}")
                if sid in planted:
                    raise ValueError(f"{r['pair_id']}: snippet {sid} is in two planted pairs")
                planted.add(sid)
            if by_id[r["edited_source"]].text != r["original_text"]:
                raise ValueError(f"{r['pair_id']}: the cut of {r['edited_source']} changed since planting")
        spacers = spacers_for(snippets, [(r["edited_source"], r["partner_source"]) for r in picked], planted)
        extra = pick_distractors(snippets, planted | spacers, len(planted) * (level - 1) - len(spacers), rng)
        keep = planted | spacers | set(extra)
        kept = [s for s in snippets if s.id in keep]
        edited_text = {r["edited_source"]: r["edited_text"] for r in picked}
        for s in kept:
            rows.append(
                {
                    "project": src.name,
                    "path": s.doc_path,
                    "text": edited_text.get(s.id, s.text),
                    "original": s.text,
                    "source": s.id,
                }
            )
        chosen.extend(picked)
        project_rows.append(
            {
                **{k: v for k, v in src.to_dict().items() if k != "exclude"},
                "snippets": len(kept),
                "planted_pairs": len(picked),
                "corpus_snippets": len(snippets),
            }
        )

    index_of = {row["source"]: i for i, row in enumerate(rows)}
    norm_texts = [normalize_for_match(row["text"]) for row in rows]
    pairs: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for r in chosen:
        bad = [s for s in r["sentences"] if count_occurrences(s, norm_texts) != 1]
        if bad:
            dropped.append({"pair_id": r["pair_id"], "reason": "edited sentence not unique in the instance", "sentence": bad[0]})
            i = index_of[r["edited_source"]]
            rows[i]["text"] = rows[i]["original"]  # undo the edit
            norm_texts[i] = normalize_for_match(rows[i]["text"])
            continue
        e_idx, q_idx = index_of[r["edited_source"]], index_of[r["partner_source"]]
        pairs.append(
            {
                "pair_id": r["pair_id"],
                "project": r["project"],
                "kind": r["kind"],
                "edited": e_idx,
                "partner": q_idx,
                # Consecutive snippets: one agent reading in order meets both halves.
                "adjacent": abs(e_idx - q_idx) == 1,
                "subject": r.get("subject", ""),
                "conflict": r.get("conflict", ""),
                "partner_quote": r.get("partner_quote", ""),
                "sentences": list(r["sentences"]),
                "markers": list(r.get("markers", [])),
                "edited_source": r["edited_source"],
                "partner_source": r["partner_source"],
                "replacements": r.get("replacements", []),
                "changed_fraction": r.get("changed_fraction"),
                "places": r.get("places"),
                "judges": r.get("judges", []),
                "admission": r.get("admission"),
            }
        )

    corpus_path = out_dir / "corpus.jsonl"
    placebo_path = out_dir / "placebo.jsonl"
    with corpus_path.open("w", encoding="utf-8") as fc, placebo_path.open("w", encoding="utf-8") as fp:
        for i, row in enumerate(rows):
            base = {"index": i, "project": row["project"], "path": row["path"], "source": row["source"]}
            fc.write(json.dumps({**base, "text": row["text"]}, ensure_ascii=False) + "\n")
            fp.write(json.dumps({**base, "text": row["original"]}, ensure_ascii=False) + "\n")
    write_json_atomic(out_dir / "pairs.json", {"pairs": pairs}, sort_keys=False)

    keys = [PairKey(p["pair_id"], p["edited"], p["partner"]) for p in pairs]
    files = {f: sha256_file(out_dir / f) for f in ("corpus.jsonl", "placebo.jsonl", "pairs.json")}
    manifest = {
        "name": name,
        "corpus_hash": files["corpus.jsonl"],
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "builder": _git_info(),
        "params": {"level": level, "pairs_per_project": pairs_per_project, "seed": seed},
        "projects": project_rows,
        "counts": {
            "snippets": len(rows),
            "pairs": len(pairs),
            "within_file": sum(1 for p in pairs if p["kind"] == "within"),
            "cross_file": sum(1 for p in pairs if p["kind"] != "within"),
            "adjacent_pairs": sum(1 for p in pairs if abs(p["edited"] - p["partner"]) == 1),
        },
        "dropped": dropped,
        "files": files,
        "baselines": constant_baselines(len(rows), keys, report_counts=(10, max(10, 2 * len(keys)))),
        **(notes or {}),
    }
    write_json_atomic(out_dir / "manifest.json", manifest, sort_keys=False)
    return manifest
