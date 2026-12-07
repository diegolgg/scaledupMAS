"""Atomic JSON/text persistence and strict JSONL parsing helpers for ScaleMAS."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def dump_json_strict(
    obj: Any,
    *,
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = False,
) -> str:
    """Serialize `obj` to JSON while rejecting NaN and +/-Infinity."""
    return json.dumps(
        obj,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        allow_nan=False,
    )


def write_text_atomic(path: Path | str, content: str, *, fsync: bool = False) -> Path:
    """Atomically write UTF-8 text to `path` via same-directory temp file and `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            if fsync:
                os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def write_json_atomic(
    path: Path | str,
    obj: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
    ensure_ascii: bool = False,
    fsync: bool = False,
) -> Path:
    """Atomically write strict JSON (rejecting NaN/Infinity) to `path`."""
    payload = dump_json_strict(obj, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
    return write_text_atomic(path, payload + "\n", fsync=fsync)


def read_json_strict(path: Path | str) -> Any:
    """Read and parse a required JSON file with clear error context."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Required JSON file not found: {target}")
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt JSON file {target}: {exc}") from exc


def read_jsonl_strict(path: Path | str, *, allow_missing: bool = False) -> list[dict[str, Any]]:
    """Read a JSONL file, failing loudly with file and line number on malformed rows."""
    target = Path(path)
    if not target.exists():
        if allow_missing:
            return []
        raise FileNotFoundError(f"Required JSONL trace file not found: {target}")
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupt JSONL at {target}:{lineno}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object at {target}:{lineno}, got {type(parsed).__name__}")
            records.append(parsed)
    return records
