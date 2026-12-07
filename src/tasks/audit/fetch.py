"""Step 1 (fetch): shallow, sparse, blob-filtered clones of each project's documentation at a pinned commit.

Only the Markdown and reStructuredText files under the doc root are downloaded. An existing
clone is moved to the pinned commit in place, and nothing is ever deleted.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from tasks.audit.sources import ProjectSource


def _git(args: list[str], cwd: Path, *, check: bool = True) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def head_commit(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    out = _git(["rev-parse", "--verify", "--quiet", "HEAD"], repo_dir, check=False)
    return out or None


def fetch_source(src: ProjectSource, sources_root: Path | str) -> dict[str, Any]:
    """Make `sources_root/<name>` a sparse checkout of `src.commit` and return its provenance."""
    repo_dir = Path(sources_root) / src.name
    repo_dir.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / ".git").exists():
        _git(["init", "-q", "."], repo_dir)
    remotes = _git(["remote"], repo_dir).split()
    if "origin" in remotes:
        _git(["remote", "set-url", "origin", src.repo], repo_dir)
    else:
        _git(["remote", "add", "origin", src.repo], repo_dir)
    _git(["sparse-checkout", "set", "--no-cone", *src.sparse_patterns], repo_dir)

    fetched = False
    if head_commit(repo_dir) != src.commit:
        _git(["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", src.commit], repo_dir)
        _git(["-c", "advice.detachedHead=false", "checkout", "-q", "--detach", "FETCH_HEAD"], repo_dir)
        fetched = True
    head = head_commit(repo_dir)
    if head != src.commit:
        raise RuntimeError(f"{src.name}: checkout is at {head}, expected pinned commit {src.commit}")

    doc_dir = repo_dir if src.doc_root in ("", ".") else repo_dir / src.doc_root
    n_files = sum(1 for p in doc_dir.rglob("*") if p.is_file() and p.suffix in (".rst", ".md"))
    return {
        **src.to_dict(),
        "path": str(repo_dir),
        "fetched": fetched,
        "doc_files": n_files,
    }
