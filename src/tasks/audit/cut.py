"""Step 2 (cut): filter each project's files and pack their paragraphs into snippets (paper, Appendix B.1-B.2).

A paragraph is a run of non-blank lines. Paragraphs are packed greedily into snippets of about
`target_tokens` (tiktoken o200k_base): a snippet closes after the paragraph that brings it to the
target, so a paragraph is never split, and a file holding a paragraph longer than twice the target
is skipped. Snippets never span files, keep the order of their files, and carry the character
spans of their prose lines, which are the only places planting may edit.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import tiktoken

from scalemas.io_utils import write_json_atomic
from tasks.audit.markup import classify_lines, file_format, prose_spans, split_paragraphs
from tasks.audit.sources import ProjectSource, exclusion_reason

TARGET_TOKENS = 1024

_RST_INCLUDE = re.compile(r"^\s*\.\.\s+include::\s*(\S+)")
_MYST_INCLUDE = re.compile(r"^\s*[`:]{3,}\s*\{include\}\s*(\S+)")

_ENC: tiktoken.Encoding | None = None


def count_tokens(text: str) -> int:
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("o200k_base")
    return len(_ENC.encode(text, disallowed_special=()))


@dataclass
class Snippet:
    """One snippet of one project's corpus. `text` is the body; agents see `header` above it."""

    id: str
    project: str
    path: str
    doc_path: str
    file_index: int
    chunk: int
    n_chunks: int
    tokens: int
    text: str
    prose: list[tuple[int, int]] = field(default_factory=list)

    @property
    def header(self) -> str:
        return f"File: {self.doc_path}"

    @property
    def whole_file(self) -> bool:
        return self.n_chunks == 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["prose"] = [list(s) for s in self.prose]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Snippet:
        return cls(
            id=str(d["id"]),
            project=str(d["project"]),
            path=str(d["path"]),
            doc_path=str(d["doc_path"]),
            file_index=int(d["file_index"]),
            chunk=int(d["chunk"]),
            n_chunks=int(d["n_chunks"]),
            tokens=int(d["tokens"]),
            text=str(d["text"]),
            prose=[(int(s), int(e)) for s, e in d.get("prose", [])],
        )


def doc_dir_of(src: ProjectSource, sources_root: Path) -> Path:
    repo = Path(sources_root) / src.name
    return repo if src.doc_root in ("", ".") else repo / src.doc_root


def _read_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def included_files(doc_dir: Path, rel_paths: list[str]) -> set[str]:
    """Doc-root-relative paths of files transcluded verbatim into other pages (`.. include::`, MyST `{include}`)."""
    out: set[str] = set()
    for rel in rel_paths:
        for line in _read_text(doc_dir / rel).split("\n"):
            m = _RST_INCLUDE.match(line) or _MYST_INCLUDE.match(line)
            if not m:
                continue
            target = m.group(1).strip()
            base = doc_dir if target.startswith("/") else (doc_dir / rel).parent
            resolved = (base / target.lstrip("/")).resolve()
            try:
                out.add(resolved.relative_to(doc_dir.resolve()).as_posix())
            except ValueError:
                continue  # points outside the doc root
    return out


def pack_paragraphs(paragraph_tokens: list[int], target: int) -> list[list[int]]:
    """Greedy packing: close a snippet after the paragraph that brings it to `target` tokens."""
    chunks: list[list[int]] = []
    cur: list[int] = []
    total = 0
    for i, t in enumerate(paragraph_tokens):
        cur.append(i)
        total += t
        if total >= target:
            chunks.append(cur)
            cur, total = [], 0
    if cur:
        chunks.append(cur)
    return chunks


def cut_file(
    text: str,
    *,
    fmt: str,
    target: int = TARGET_TOKENS,
) -> tuple[list[tuple[str, list[tuple[int, int]], int]], str | None]:
    """Split one file into (body, prose spans, tokens) snippets, or return a reason to skip it."""
    lines = text.split("\n")
    labels = classify_lines(lines, fmt)
    paragraphs = split_paragraphs(lines)
    if not paragraphs:
        return [], "empty"
    para_text = ["\n".join(lines[s:e]) for s, e in paragraphs]
    para_tokens = [count_tokens(p) for p in para_text]
    if max(para_tokens) > 2 * target:
        return [], "paragraph_over_twice_target"
    out: list[tuple[str, list[tuple[int, int]], int]] = []
    for chunk in pack_paragraphs(para_tokens, target):
        body_lines: list[str] = []
        body_labels: list[str] = []
        for k, p in enumerate(chunk):
            if k:
                body_lines.append("")
                body_labels.append("blank")
            s, e = paragraphs[p]
            body_lines.extend(lines[s:e])
            body_labels.extend(labels[s:e])
        body = "\n".join(body_lines)
        out.append((body, prose_spans(body, body_labels), count_tokens(body)))
    return out, None


def cut_project(
    src: ProjectSource,
    sources_root: Path | str,
    out_root: Path | str,
    *,
    target: int = TARGET_TOKENS,
    filter_files: bool = True,
) -> dict[str, Any]:
    """Write `<out_root>/<name>/snippets.jsonl`, `files.jsonl`, and `cut.json` for one project.

    With `filter_files` false every Markdown and reStructuredText file is kept, which the novelty
    snapshot needs: a sentence that was in a file excluded today was still there to be read.
    """
    doc_dir = doc_dir_of(src, Path(sources_root))
    if not doc_dir.exists():
        raise FileNotFoundError(f"{doc_dir} not found; run `scalemas audit fetch` first.")
    all_files = sorted(
        p.relative_to(doc_dir).as_posix()
        for p in doc_dir.rglob("*")
        if p.is_file() and p.suffix in (".rst", ".md") and ".git" not in p.relative_to(doc_dir).parts
    )
    reasons: dict[str, str] = {}
    for rel in all_files if filter_files else ():
        r = exclusion_reason(rel, src)
        if r is not None:
            reasons[rel] = r
    kept = [r for r in all_files if r not in reasons]
    for rel in included_files(doc_dir, kept) if filter_files else ():
        if rel in kept and rel not in reasons:
            reasons[rel] = "transcluded"
    kept = [r for r in kept if r not in reasons]

    repo_prefix = "" if src.doc_root in ("", ".") else src.doc_root.strip("/") + "/"
    snippets: list[Snippet] = []
    file_rows: list[dict[str, Any]] = []
    file_index = -1
    for rel in all_files:
        if rel in reasons:
            file_rows.append({"path": repo_prefix + rel, "kept": False, "reason": reasons[rel]})
            continue
        pieces, skip = cut_file(_read_text(doc_dir / rel), fmt=file_format(rel), target=target)
        if skip is not None:
            reasons[rel] = skip
            file_rows.append({"path": repo_prefix + rel, "kept": False, "reason": skip})
            continue
        file_index += 1
        for chunk, (body, prose, tokens) in enumerate(pieces):
            snippets.append(
                Snippet(
                    id=f"{src.name}/{len(snippets):05d}",
                    project=src.name,
                    path=repo_prefix + rel,
                    doc_path=f"{src.name}/{rel}",
                    file_index=file_index,
                    chunk=chunk,
                    n_chunks=len(pieces),
                    tokens=tokens,
                    text=body,
                    prose=prose,
                )
            )
        file_rows.append(
            {
                "path": repo_prefix + rel,
                "kept": True,
                "reason": None,
                "snippets": len(pieces),
                "tokens": sum(p[2] for p in pieces),
            }
        )

    out_dir = Path(out_root) / src.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "snippets.jsonl").open("w", encoding="utf-8") as fh:
        for s in snippets:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
    with (out_dir / "files.jsonl").open("w", encoding="utf-8") as fh:
        for row in file_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    tokens = sorted(s.tokens for s in snippets)
    prose_chars = sum(e - s for sn in snippets for s, e in sn.prose)
    summary = {
        **src.to_dict(),
        "target_tokens": target,
        "files_seen": len(all_files),
        "files_kept": sum(1 for r in file_rows if r["kept"]),
        "files_excluded": dict(sorted(Counter(r["reason"] for r in file_rows if not r["kept"]).items())),
        "snippets": len(snippets),
        "whole_file_snippets": sum(1 for s in snippets if s.whole_file),
        "tokens_total": sum(tokens),
        "tokens_median": tokens[len(tokens) // 2] if tokens else 0,
        "tokens_max": tokens[-1] if tokens else 0,
        "prose_char_share": round(prose_chars / max(1, sum(len(s.text) for s in snippets)), 4),
    }
    write_json_atomic(out_dir / "cut.json", summary)
    return summary


def load_snippets(projects_root: Path | str, project: str) -> list[Snippet]:
    path = Path(projects_root) / project / "snippets.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `scalemas audit cut` first.")
    with path.open("r", encoding="utf-8") as fh:
        return [Snippet.from_dict(json.loads(line)) for line in fh if line.strip()]
