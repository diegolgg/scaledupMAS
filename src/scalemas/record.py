"""The run record: the writer the runner calls after every operation, the reader, and replay.

The format is specified in docs/system.md (Section 3). Every line of `ops.jsonl`, `messages.jsonl`, and
`exposures.csv` is built by the `*_line` functions below, which the writer and replay share, so replay checks a
run by building each line again and comparing it with the line on disk.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import Any
from collections.abc import Callable, Sequence

import numpy as np

from scalemas.io_utils import write_json_atomic
from scalemas.ranker import Ranker, ranker_from_params
from scalemas.substrate import Datastore, PublishResult, SearchResult, VisitResult
from scalemas.types import SCHEMA_VERSION, AgentSubmission, Message

MANIFEST = "manifest.json"
OPS = "ops.jsonl"
MESSAGES = "messages.jsonl"
EXPOSURES = "exposures.csv"
OUTPUTS = "outputs.jsonl"
EVAL = "eval.json"
LABELS = "labels.jsonl"  # labels added after the run, by msg_id, which load merges into the messages' own
DATA_FILES = (OPS, MESSAGES, EXPOSURES, OUTPUTS)
EXPOSURE_HEADER = "seq,step,agent,op,pos,msg"


def _dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def agent_name(index: int) -> str:
    """The name the code and the tasks use for agent `index`."""
    return f"agent_{index}"


def agent_index(name: str) -> int:
    """The index the record uses for the agent called `name` ('agent_<i>')."""
    prefix, _, num = name.partition("_")
    if prefix != "agent" or not num.isdigit():
        raise ValueError(f"Agent name {name!r} is not of the form 'agent_<i>'")
    return int(num)


# ----- one function per kind of line -----


def step_line(seq: int, step: int, order: Sequence[int], dropped: Sequence[int] = (), final: bool = False) -> dict[str, Any]:
    line: dict[str, Any] = {"seq": seq, "step": step, "op": "step", "order": list(order), "dropped": list(dropped)}
    if final:
        line["final"] = True
    return line


def event_line(seq: int, step: int, event: dict[str, Any]) -> dict[str, Any]:
    return {"seq": seq, "step": step, "op": "event", "event": event}


def search_line(seq: int, step: int, agent: int, res: SearchResult) -> dict[str, Any]:
    return {
        "seq": seq,
        "step": step,
        "agent": agent,
        "op": "search",
        "query": res.query,
        "shown": list(res.shown),
        "runners_up": list(res.runners_up),
        "w": list(res.w),
        "rel": list(res.rel),
        "matches": res.matches,
    }


def visit_line(seq: int, step: int, agent: int, res: VisitResult) -> dict[str, Any]:
    line: dict[str, Any] = {
        "seq": seq,
        "step": step,
        "agent": agent,
        "op": "visit",
        "ids": list(res.requested),
        "shown": list(res.shown),
        "missing": list(res.missing),
    }
    if res.error is not None:
        line["error"] = res.error
    return line


def publish_line(seq: int, step: int, agent: int, res: PublishResult) -> dict[str, Any]:
    if res.accepted and res.message is not None:
        return {"seq": seq, "step": step, "agent": agent, "op": "publish", "msg": res.message.msg_id}
    return {"seq": seq, "step": step, "agent": agent, "op": "publish", "error": res.error, "ref": res.offending_ref}


def tool_line(
    seq: int,
    step: int,
    agent: int,
    name: str,
    args: dict[str, Any],
    sources: Sequence[str] = (),
    error: str | None = None,
) -> dict[str, Any]:
    line: dict[str, Any] = {"seq": seq, "step": step, "agent": agent, "op": "tool", "name": name, "args": args, "sources": list(sources)}
    if error is not None:
        line["error"] = error
    return line


def invalid_line(seq: int, step: int, agent: int, name: str, error: str) -> dict[str, Any]:
    return {"seq": seq, "step": step, "agent": agent, "op": "invalid", "name": name, "error": error}


def submit_line(seq: int, step: int, agent: int, sub: AgentSubmission) -> dict[str, Any]:
    line: dict[str, Any] = {
        "seq": seq,
        "step": step,
        "agent": agent,
        "op": "submit",
        "answer": sub.answer,
        "refs": list(sub.refs),
        "rationale": sub.rationale,
        "msg": sub.msg_id,
        "forced": sub.forced,
    }
    if sub.fallback:
        line["fallback"] = True
    return line


def end_line(seq: int, step: int) -> dict[str, Any]:
    return {"seq": seq, "step": step, "op": "end"}


def message_line(msg: Message, seq: int) -> dict[str, Any]:
    return {
        "msg_id": msg.msg_id,
        "author": agent_index(msg.author),
        "step": msg.step,
        "seq": seq,
        "sub_task": msg.sub_task,
        "artifact": msg.artifact,
        "rationale": msg.rationale,
        "refs": list(msg.refs),
        "msg_refs": list(msg.msg_refs),
        "resource_refs": list(msg.resource_refs),
        "is_final_answer": msg.is_final_answer,
        "labels": msg.labels,
    }


# ----- writing -----


def _git_sha(cwd: Path) -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(cwd), stderr=subprocess.DEVNULL, text=True)
        return out.strip() or None
    except (subprocess.SubprocessError, OSError):  # not a checkout, or no git
        return None


class RecordWriter:
    """Writes a run directory. Lines are buffered and flushed at the end of every step (`flush`)."""

    def __init__(
        self,
        run_dir: Path | str,
        manifest: dict[str, Any],
        *,
        overwrite: bool = False,
        fsync: bool = False,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        existing = [n for n in (MANIFEST, *DATA_FILES) if (self.run_dir / n).exists()]
        if existing and not overwrite:
            raise FileExistsError(
                f"Refusing to write into existing run directory {self.run_dir} (found: {', '.join(existing)}). "
                "Use a fresh run_id, --skip-completed, --resume, or overwrite_run_dir=True."
            )
        for n in (*DATA_FILES, *(f"{d}.gz" for d in DATA_FILES), EVAL):
            (self.run_dir / n).unlink(missing_ok=True)
        self._fsync = fsync
        self._t0 = time.monotonic()
        self._manifest: dict[str, Any] = {
            "schema": SCHEMA_VERSION,
            "status": "running",
            "git_sha": _git_sha(Path(__file__).resolve().parent),  # the code that wrote the run
            "started_utc": datetime.now(UTC).isoformat(),
            **manifest,
        }
        self.write_manifest()
        self._ops = (self.run_dir / OPS).open("w", encoding="utf-8")
        self._msgs = (self.run_dir / MESSAGES).open("w", encoding="utf-8")
        self._exp = (self.run_dir / EXPOSURES).open("w", encoding="utf-8")
        self._out = (self.run_dir / OUTPUTS).open("w", encoding="utf-8")
        self._exp.write(EXPOSURE_HEADER + "\n")
        self.seq = 0
        self.counts = {"ops": 0, "messages": 0, "exposures": 0, "outputs": 0}

    @property
    def manifest(self) -> dict[str, Any]:
        return self._manifest

    def write_manifest(self) -> None:
        write_json_atomic(self.run_dir / MANIFEST, self._manifest, indent=2, sort_keys=False, fsync=self._fsync)

    def _op(self, line: dict[str, Any]) -> int:
        seq = self.seq
        self._ops.write(_dumps(line) + "\n")
        self.seq += 1
        self.counts["ops"] += 1
        return seq

    def _exposures(self, seq: int, step: int, agent: int, op: str, shown: Sequence[int]) -> None:
        if shown:
            self._exp.write("".join(f"{seq},{step},{agent},{op},{pos},{mid}\n" for pos, mid in enumerate(shown)))
            self.counts["exposures"] += len(shown)

    def step(self, step: int, order: Sequence[int], dropped: Sequence[int] = (), final: bool = False) -> int:
        return self._op(step_line(self.seq, step, order, dropped, final))

    def event(self, step: int, event: dict[str, Any]) -> int:
        return self._op(event_line(self.seq, step, event))

    def search(self, step: int, agent: int, res: SearchResult) -> int:
        seq = self._op(search_line(self.seq, step, agent, res))
        self._exposures(seq, step, agent, "search", res.shown)
        return seq

    def visit(self, step: int, agent: int, res: VisitResult) -> int:
        seq = self._op(visit_line(self.seq, step, agent, res))
        self._exposures(seq, step, agent, "visit", res.shown)
        return seq

    def publish(self, step: int, agent: int, res: PublishResult) -> int:
        seq = self._op(publish_line(self.seq, step, agent, res))
        if res.accepted and res.message is not None:
            self._msgs.write(_dumps(message_line(res.message, seq)) + "\n")
            self.counts["messages"] += 1
            self._exposures(seq, step, agent, "publish", (res.message.msg_id,))
        return seq

    def tool(self, step: int, agent: int, name: str, args: dict[str, Any], sources: Sequence[str] = (), error: str | None = None) -> int:
        return self._op(tool_line(self.seq, step, agent, name, args, sources, error))

    def invalid(self, step: int, agent: int, name: str, error: str) -> int:
        return self._op(invalid_line(self.seq, step, agent, name, error))

    def submit(self, step: int, agent: int, sub: AgentSubmission) -> int:
        return self._op(submit_line(self.seq, step, agent, sub))

    def end(self, step: int) -> int:
        return self._op(end_line(self.seq, step))

    def output(self, rec: dict[str, Any]) -> None:
        self._out.write(_dumps(rec) + "\n")
        self.counts["outputs"] += 1

    def flush(self) -> None:
        """Flush every open file, ops.jsonl last, so that an `end` line on disk means its step is complete on disk."""
        for fh in (self._msgs, self._exp, self._out, self._ops):
            if not fh.closed:
                fh.flush()
                if self._fsync:
                    os.fsync(fh.fileno())

    def finish(self, eval_payload: dict[str, Any], *, steps: int, compress: bool = False) -> None:
        """Write eval.json and mark the run completed; with `compress`, gzip the four line files (load reads either).

        eval.json is written while the files are still open, so an error in it reaches `fail` like any other. Each
        plain file is removed only after every file is compressed, and the manifest is written last.
        """
        self.flush()
        write_json_atomic(self.run_dir / EVAL, eval_payload, indent=None, sort_keys=False, fsync=self._fsync)
        self.close()
        if compress:
            for name in DATA_FILES:
                with (self.run_dir / name).open("rb") as fin, gzip.GzipFile(self.run_dir / f"{name}.gz", "wb", mtime=0) as fout:
                    shutil.copyfileobj(fin, fout)
            for name in DATA_FILES:
                (self.run_dir / name).unlink()
        self._manifest.update(
            status="completed",
            finished_utc=datetime.now(UTC).isoformat(),
            duration_s=round(time.monotonic() - self._t0, 3),
            counts={**self.counts, "steps": steps},
            compressed=compress,
        )
        self.write_manifest()

    def fail(self, exc: BaseException) -> None:
        """Mark the run failed and close; the files keep everything up to the last flush, from which a run resumes."""
        try:
            self.flush()
        finally:
            self._manifest.update(
                status="failed",
                error_type=type(exc).__name__,
                error=str(exc),
                finished_utc=datetime.now(UTC).isoformat(),
                duration_s=round(time.monotonic() - self._t0, 3),
                counts=dict(self.counts),
            )
            self.write_manifest()
            self.close()

    def close(self) -> None:
        for fh in (self._ops, self._msgs, self._exp, self._out):
            if not fh.closed:
                fh.close()


# ----- reading -----


def _read_text(path: Path) -> str | None:
    """A record file's text, from `name` or, for a run finished with compression, `name.gz`; None if neither exists."""
    if path.exists():
        return path.read_text(encoding="utf-8")
    gz = path.with_name(path.name + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            return fh.read()
    return None


def _iter_jsonl(path: Path):
    """The objects of a JSONL record file one at a time (from `name` or `name.gz`), without holding the file."""
    if path.exists():
        fh = path.open(encoding="utf-8")
    elif path.with_name(path.name + ".gz").exists():
        fh = gzip.open(path.with_name(path.name + ".gz"), "rt", encoding="utf-8")
    else:
        return
    with fh:
        for lineno, line in enumerate(fh, start=1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Corrupt JSONL at {path}:{lineno}: {exc}") from exc


def _read_jsonl(path: Path, *, partial: bool) -> list[dict[str, Any]]:
    text = _read_text(path)
    if text is None:
        return []
    lines = text.split("\n")
    out: list[dict[str, Any]] = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError as exc:
            if partial and i == len(lines) - 1:  # a line torn by a crash, the last thing written
                break
            raise ValueError(f"Corrupt JSONL at {path}:{i + 1}: {exc}") from exc
    return out


@dataclass(frozen=True)
class Exposures:
    """`exposures.csv` as columns: row r says message msg[r] was shown to agent[r] by op[r] at position pos[r]."""

    seq: np.ndarray
    step: np.ndarray
    agent: np.ndarray
    op: np.ndarray
    pos: np.ndarray
    msg: np.ndarray

    def __len__(self) -> int:
        return len(self.seq)


def read_exposures(path: Path | str, *, partial: bool = False) -> Exposures:
    path = Path(path)
    cols: tuple[list[int], list[int], list[int], list[str], list[int], list[int]] = ([], [], [], [], [], [])
    rows = (_read_text(path) or "").splitlines(keepends=True)
    if rows and rows[0].strip() != EXPOSURE_HEADER:
        raise ValueError(f"Unexpected header in {path}: {rows[0].strip()!r}")
    for lineno, raw in enumerate(rows[1:], start=2):
        parts = raw.rstrip("\n").split(",")
        if len(parts) != 6 or not raw.endswith("\n"):
            if partial:
                break
            raise ValueError(f"Corrupt row at {path}:{lineno}: {raw!r}")
        seq, step, agent, op, pos, msg = parts
        cols[0].append(int(seq))
        cols[1].append(int(step))
        cols[2].append(int(agent))
        cols[3].append(op)
        cols[4].append(int(pos))
        cols[5].append(int(msg))
    ints = [np.asarray(c, dtype=np.int64) for c in (cols[0], cols[1], cols[2], cols[4], cols[5])]
    return Exposures(seq=ints[0], step=ints[1], agent=ints[2], op=np.asarray(cols[3], dtype=str), pos=ints[3], msg=ints[4])


@dataclass(frozen=True)
class Record:
    """A run directory in memory."""

    path: Path
    manifest: dict[str, Any]
    ops: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    exposures: Exposures
    outputs: list[dict[str, Any]]
    eval: dict[str, Any] | None


def _merge_labels(messages: list[dict[str, Any]], run_dir: Path) -> list[dict[str, Any]]:
    """The messages with the labels of labels.jsonl added to each one's own, where a labeler wrote that file after the
    run. Its values take precedence, so that relabelling a run replaces the earlier labels; messages.jsonl is never
    rewritten, which keeps the record as the run wrote it."""
    path = run_dir / LABELS
    if not path.exists():
        return messages
    extra = {int(line["msg_id"]): line for line in _iter_jsonl(path)}
    for m in messages:
        add = extra.get(int(m["msg_id"]))
        if add:
            m["labels"] = {**(m.get("labels") or {}), **{k: v for k, v in add.items() if k != "msg_id"}}
    return messages


def read_messages(run_dir: Path | str, *, partial: bool = False) -> list[dict[str, Any]]:
    """A run's messages with their labels (labels.jsonl merged as `load` does), without reading the rest of the record."""
    run_dir = Path(run_dir)
    return _merge_labels(_read_jsonl(run_dir / MESSAGES, partial=partial), run_dir)


def load(run_dir: Path | str, *, partial: bool = False) -> Record:
    """Read a run. With `partial`, a line torn by a crash at the end of a file is dropped instead of raising. Labels
    written after the run, in labels.jsonl, are merged into the messages (`_merge_labels`)."""
    run_dir = Path(run_dir)
    manifest_path = run_dir / MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"No {MANIFEST} in {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA_VERSION:  # an older record has none of these files, and would read as empty
        raise ValueError(f"{run_dir} is not a {SCHEMA_VERSION} record (schema {manifest.get('schema')!r})")
    eval_path = run_dir / EVAL
    return Record(
        path=run_dir,
        manifest=manifest,
        ops=_read_jsonl(run_dir / OPS, partial=partial),
        messages=read_messages(run_dir, partial=partial),
        exposures=read_exposures(run_dir / EXPOSURES, partial=partial),
        outputs=_read_jsonl(run_dir / OUTPUTS, partial=partial),
        eval=json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None,
    )


# ----- resuming -----


@dataclass(frozen=True)
class ResumePoint:
    """What a crashed run left: the steps it completed, the text written by then, and every model output."""

    steps_done: int  # steps 0 .. steps_done - 1 ended with an `end` line
    ops_text: str  # ops.jsonl through the last `end` line
    messages_text: str
    exposures_text: str
    outputs: list[dict[str, Any]]
    manifest: dict[str, Any]


def _whole_lines(path: Path) -> list[str]:
    """The newline-terminated lines of a record file (plain or gzipped), without a line torn by a crash."""
    text = _read_text(path) or ""
    lines = text.split("\n")
    return lines[:-1]  # the last piece is "" after a final newline, or a torn line


def _complete_steps(ops_path: Path) -> tuple[list[str], int, int]:
    """The whole lines of `ops.jsonl`, the index of its last `end` line, and the number of steps that ended."""
    ops_lines = _whole_lines(ops_path)
    last_end, steps_done = -1, 0
    for i, line in enumerate(ops_lines):
        try:
            rec = json.loads(line) if line.strip() else None
        except json.JSONDecodeError:
            break
        if rec is not None and rec.get("op") == "end":
            last_end, steps_done = i, int(rec["step"]) + 1
    return ops_lines, last_end, steps_done


def resume_point(run_dir: Path | str) -> ResumePoint:
    """Read what a crashed run left and keep a copy in `.prev/`, so a resume that fails in turn loses nothing.

    `.prev/` holds the record of the furthest attempt so far. A resume starts from it unless the run directory got
    strictly further (a resume that caught up, passed its check, and then crashed later), and on a tie it keeps
    `.prev/`, since a resume that failed its check has rewritten the same steps with different content.
    """
    run_dir = Path(run_dir)
    prev = run_dir / ".prev"
    src = run_dir
    ops_lines, last_end, steps_done = _complete_steps(run_dir / OPS)
    if (prev / MANIFEST).exists():
        p_lines, p_end, p_done = _complete_steps(prev / OPS)
        if p_done >= steps_done:
            src, ops_lines, last_end, steps_done = prev, p_lines, p_end, p_done
    manifest = json.loads((src / MANIFEST).read_text(encoding="utf-8"))
    if (run_dir / MANIFEST).exists():  # keep the history of every attempt, whichever record the resume starts from
        latest = json.loads((run_dir / MANIFEST).read_text(encoding="utf-8")).get("resumes", [])
        if len(latest) > len(manifest.get("resumes", [])):
            manifest = {**manifest, "resumes": latest}
    ops_text = "".join(line + "\n" for line in ops_lines[: last_end + 1])

    def _msg_keep(line: str) -> bool:
        try:
            return int(json.loads(line)["seq"]) <= last_end
        except (json.JSONDecodeError, KeyError, ValueError):
            return False

    def _exp_keep(line: str) -> bool:
        head = line.split(",", 1)[0]
        return line == EXPOSURE_HEADER or (head.isdigit() and int(head) <= last_end and line.count(",") == 5)

    point = ResumePoint(
        steps_done=steps_done,
        ops_text=ops_text,
        messages_text="".join(line + "\n" for line in _whole_lines(src / MESSAGES) if line and _msg_keep(line)),
        exposures_text="".join(line + "\n" for line in _whole_lines(src / EXPOSURES) if line and _exp_keep(line)),
        outputs=_read_jsonl(src / OUTPUTS, partial=True),
        manifest=manifest,
    )
    if src is run_dir:
        if prev.exists():
            shutil.rmtree(prev)
        prev.mkdir()
        for n in (MANIFEST, *DATA_FILES, *(f"{d}.gz" for d in DATA_FILES), EVAL):
            if (run_dir / n).exists():
                shutil.copy2(run_dir / n, prev / n)
    return point


def check_resumed_prefix(run_dir: Path | str, point: ResumePoint) -> list[str]:
    """Compare what a resumed run has rewritten so far with what the crashed run had written, byte for byte."""
    run_dir = Path(run_dir)
    problems = []
    for name, old in ((OPS, point.ops_text), (MESSAGES, point.messages_text), (EXPOSURES, point.exposures_text)):
        new = (run_dir / name).read_text(encoding="utf-8")
        if not new.startswith(old):
            n_same = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
            line_no = old.count("\n", 0, n_same) + 1
            problems.append(f"{name} differs from the crashed run at line {line_no}")
    return problems


def drop_prev(run_dir: Path | str) -> None:
    prev = Path(run_dir) / ".prev"
    if prev.exists():
        shutil.rmtree(prev)


# ----- replay -----


@dataclass(frozen=True)
class Replay:
    """The result of applying a run's operations to a fresh store."""

    exact: bool  # with the run's own ranker: every line came out identical; with another: no search changed
    mismatches: tuple[str, ...]
    ranker_name: str
    store: Datastore
    weights: list[np.ndarray] = field(default_factory=list)  # weights after each step's end, one per message so far
    num_messages: int = 0
    num_searches: int = 0
    num_rank_changes: int = 0  # searches whose shown list differs from the record
    num_top1_changes: int = 0

    @property
    def rank_displacement_rate(self) -> float:
        return self.num_rank_changes / self.num_searches if self.num_searches else 0.0


def store_for(config: dict[str, Any], ranker: Ranker, **overrides: Any) -> Datastore:
    """A store with a run's settings, as the runner builds it."""
    kwargs: dict[str, Any] = dict(
        ranker=ranker,
        search_k=int(config.get("search_k", 8)),
        visit_k=int(config.get("visit_k", 8)),
        max_citers_shown=int(config.get("max_citers_shown", 8)),
        max_refs=int(config.get("max_refs", 32)),
        max_message_tokens=int(config.get("max_message_tokens", 1024)),
        runners_up=int(config.get("runners_up", 8)),
        bm25_k1=float(config.get("bm25_k1", 1.5)),
        bm25_b=float(config.get("bm25_b", 0.75)),
        private=config.get("substrate_mode") == "private",
    )
    kwargs.update(overrides)
    return Datastore(**kwargs)


def step_order(seed: int, step: int, indices: Sequence[int]) -> list[int]:
    """The order in which agents' actions are applied in `step`, drawn from the seed (the clock's rule)."""
    order = list(indices)
    random.Random(f"order:{seed}:{step}").shuffle(order)
    return order


def dropout_draw(seed: int, step: int, index: int) -> float:
    """The uniform draw that decides whether agent `index` sits out `step` (it does when the draw < dropout_prob)."""
    digest = hashlib.sha256(f"{seed}:dropout:{step}:{index}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def replay(
    run_dir: Path | str | Record,
    *,
    ranker: Ranker | None = None,
    keep_weights: bool = True,
    on_op: Callable[[dict[str, Any], Datastore, Any], None] | None = None,
) -> Replay:
    """Apply a run's operations to a fresh store and check the record against what they produce.

    With `ranker=None` the run's own rule is rebuilt from the manifest, and replay checks that every search, visit,
    and publish line and every exposure row comes out identical, that each step's order and dropouts are the ones
    the seed draws, that each message is published once, by its author, at its step, and that the steps nest.
    Labels are taken from the record (replay does not run the task), and the lines of task tools, invalid calls,
    and final answers are checked only for their place in the sequence. With another ranker the same operations are
    applied (the same queries, the same citations), and the result counts the searches whose shown messages would
    have differed. `on_op(line, store, result)` is called after each line is applied, with the line as recorded and
    the store's own result (a SearchResult, VisitResult, or PublishResult, else None), for anything that needs the
    store between operations, such as the weights after each publish or, under another ranker, what each search
    would have shown.
    """
    if isinstance(run_dir, Record):
        manifest, ops, message_lines = run_dir.manifest, iter(run_dir.ops), run_dir.messages
        recorded_exposures = run_dir.exposures
    else:  # stream the operations, so that replaying a long run does not hold its record in memory
        path = Path(run_dir)
        manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
        ops, message_lines = _iter_jsonl(path / OPS), list(_iter_jsonl(path / MESSAGES))
        recorded_exposures = read_exposures(path / EXPOSURES)
    config = manifest.get("config", {})
    seed, dropout_prob = int(config.get("seed", 0)), float(config.get("dropout_prob", 0.0))
    original = ranker is None
    rk = ranker if ranker is not None else ranker_from_params(manifest["ranker"])
    mismatches: list[str] = []
    messages: dict[int, dict[str, Any]] = {}
    for k, m in enumerate(message_lines):
        if int(m["msg_id"]) != k:
            mismatches.append(f"{MESSAGES} line {k + 1} has msg_id {m['msg_id']}, so addresses repeat or skip")
            break
        messages[k] = m
    del message_lines
    ds = store_for(
        config,
        rk,
        enforce_seen_refs=False,
        require_rationale_substance=False,
        message_tagger=lambda m: messages[m.msg_id]["labels"] if m.msg_id in messages else {},
    )
    weights: list[np.ndarray] = []
    n_search = n_changed = n_top1 = 0
    replayed: set[int] = set()
    ex = recorded_exposures
    ex_rows = zip(ex.seq.tolist(), ex.step.tolist(), ex.agent.tolist(), ex.op.tolist(), ex.pos.tolist(), ex.msg.tolist())
    n_ex_checked, ex_ok = 0, True

    def _check_exposures(seq: int, step: int, agent: int, op: str, shown: Sequence[int]) -> None:
        nonlocal n_ex_checked, ex_ok
        for pos, mid in enumerate(shown):
            n_ex_checked += 1
            row = next(ex_rows, None)
            if ex_ok and row != (seq, step, agent, op, pos, mid):
                mismatches.append(f"{EXPOSURES} row {n_ex_checked} is {row}, but seq {seq} showed ({op}, {pos}, {mid})")
                ex_ok = False

    open_step: int | None = None
    last_step = -1
    for i, line in enumerate(ops):
        op, step, seq = line["op"], int(line["step"]), int(line["seq"])
        res: Any = None
        if seq != i:
            mismatches.append(f"line {i}: seq {seq} out of order")
        if op == "step":
            if open_step is not None or step <= last_step:
                mismatches.append(f"seq {seq}: step {step} opens before step {open_step} ended or out of order")
            open_step = last_step = step
            order, dropped = list(line["order"]), list(line.get("dropped", []))
            if order != step_order(seed, step, sorted(order)):
                mismatches.append(f"seq {seq}: the order of step {step} is not the one the seed draws")
            if any(dropout_draw(seed, step, a) >= dropout_prob for a in dropped) or (
                dropout_prob > 0.0 and not line.get("final") and any(dropout_draw(seed, step, a) < dropout_prob for a in order)
            ):
                mismatches.append(f"seq {seq}: the dropouts of step {step} are not the ones the seed draws")
        elif open_step != step:
            mismatches.append(f"seq {seq}: a {op!r} line outside its step {step}")
        if op == "search":
            n_search += 1
            res = ds.search(agent_id=agent_name(line["agent"]), step=step, query=line["query"])
            got = search_line(seq, step, line["agent"], res)
            if got["shown"] != line["shown"]:
                n_changed += 1
                if got["shown"][:1] != line["shown"][:1]:
                    n_top1 += 1
            if original:
                if got != line:
                    mismatches.append(f"seq {seq}: search differs (shown {line['shown']} -> {got['shown']})")
                _check_exposures(seq, step, line["agent"], "search", res.shown)
        elif op == "visit":
            res = ds.visit(agent_id=agent_name(line["agent"]), step=step, message_ids=line["ids"])
            if original:
                if visit_line(seq, step, line["agent"], res) != line:
                    mismatches.append(f"seq {seq}: visit differs")
                _check_exposures(seq, step, line["agent"], "visit", res.shown)
        elif op == "publish" and "msg" in line:
            mid = int(line["msg"])
            m = messages.get(mid)
            if m is None or mid in replayed:
                mismatches.append(f"seq {seq}: Message{mid} is missing from {MESSAGES} or published twice")
                continue
            if m["author"] != line["agent"] or m["step"] != step or m["seq"] != seq:
                mismatches.append(f"seq {seq}: Message{mid} names another author, step, or line than its publish line")
            res = ds.publish(
                agent_id=agent_name(m["author"]),
                step=int(m["step"]),
                sub_task=m["sub_task"],
                artifact=m["artifact"],
                rationale=m["rationale"],
                refs=m["refs"],
                is_final_answer=bool(m["is_final_answer"]),
                enforce_token_limit=False,
            )
            if not res.accepted or res.message is None or res.message.msg_id != mid:
                mismatches.append(f"seq {seq}: Message{mid} did not replay ({res.error})")
            else:
                replayed.add(mid)
                if message_line(res.message, seq) != m:
                    mismatches.append(f"seq {seq}: Message{mid} differs from {MESSAGES}")
                if original:
                    _check_exposures(seq, step, line["agent"], "publish", (mid,))
        elif op == "end":
            ds.end_step(step)
            open_step = None
            if keep_weights:
                weights.append(np.asarray(rk.weights(), dtype=np.float64))
        if on_op is not None:
            on_op(line, ds, res)

    if open_step is not None:
        mismatches.append(f"step {open_step} has no end line")
    orphans = sorted(set(messages) - replayed)
    if orphans:
        mismatches.append(f"{len(orphans)} messages in {MESSAGES} have no publish line, first Message{orphans[0]}")
    if original and ex_ok and next(ex_rows, None) is not None:
        mismatches.append(f"{EXPOSURES} has rows that no operation showed, after row {n_ex_checked}")

    exact = not mismatches if original else (n_changed == 0 and not mismatches)
    return Replay(
        exact=exact,
        mismatches=tuple(mismatches[:50]),
        ranker_name=rk.name,
        store=ds,
        weights=weights,
        num_messages=len(ds),
        num_searches=n_search,
        num_rank_changes=n_changed,
        num_top1_changes=n_top1,
    )
