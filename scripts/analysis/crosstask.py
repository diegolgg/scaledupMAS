"""One inventory and one message table for the three tasks, so that a measure is computed the same way on each.

    PYTHONPATH=src .venv/bin/python scripts/analysis/crosstask.py --pool POOL --silo DIR [DIR ...] --pw DIR [DIR ...] --out OUT

POOL is the folder `scripts/data/pool_audit_runs.sh` makes (one folder of run links per audit arm), each --silo DIR an
experiment folder of Silo-Bench runs (`silo_qwen27b_medium`, `silo_opus_medium`, ...), and each --pw DIR an experiment
folder of PhantomWiki runs (`pw_on_qwen27`, ...). Only finished runs with a shared store are read, since the other
conditions have no network. It writes

  OUT/runs.csv      one row per run: task, arm, model, case, N, seed, alpha, gamma, steps, messages, score, and how
                    much each message is shown (the vote budget, X3);
  OUT/messages.csv  one row per message: its kind and claim label, whether it is right, when it arrived, how often it was cited by
                    other agents, how often search and visit showed it to other agents, and to how many of them.

The kind of a message is the label within which right and wrong are compared: a
report or a digest in the audit (`claim_kind`), a local fact or a combined claim in Silo-Bench (`domain`), and an
answer or a fact in PhantomWiki (`claim`). The other scripts of this workstream read these two tables.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

AUDIT_KINDS = {"report": "report", "false_report": "report", "report_edited": "report", "edit": "digest", "original": "digest"}
SILO_RE = re.compile(r"^silo_((?:I|II|III)-\d+)_N(\d+)_shared")
SCORES = {"audit": "found_exact", "silo": "success_rate", "pw": "mean_exact"}


def _manifest(path: Path) -> dict[str, Any]:
    return json.loads((path / "manifest.json").read_text(encoding="utf-8"))


def inventory(pool: Path | None, silo: list[Path], pw: list[Path]) -> Iterator[dict[str, Any]]:
    """Finished shared-store runs of the three tasks, with what identifies each."""

    def entry(task: str, arm: str, case: str, path: Path) -> dict[str, Any] | None:
        if not (path / "manifest.json").exists() or not (path / "eval.json").exists():
            return None
        man = _manifest(path)
        cfg = man.get("config", {})
        if man.get("status") != "completed" or cfg.get("substrate_mode") != "shared":
            return None
        ranker = man.get("ranker") or {}
        return {
            "task": task, "arm": arm, "case": case, "model": (man.get("agents") or {}).get("model"),
            "n": int(cfg["num_agents"]), "seed": cfg.get("seed"), "alpha": ranker.get("alpha", cfg.get("alpha")),
            "gamma": ranker.get("gamma", cfg.get("gamma")), "path": path.resolve(),
        }

    if pool is not None:
        for arm in sorted(p for p in pool.iterdir() if p.is_dir()):
            for run in sorted(arm.iterdir()):
                if (e := entry("audit", arm.name, "audit", run)) is not None:
                    yield e
    for root in silo:
        for run in sorted(root.iterdir()):
            m = SILO_RE.match(run.name)
            if m and (e := entry("silo", root.name, m.group(1), run)) is not None:
                yield e
    for root in pw:
        for run in sorted(root.iterdir()):
            if run.is_dir() and (e := entry("pw", root.name, "pw", run)) is not None:
                yield e


def kinds(task: str, run: Any) -> list[str | None]:
    """The kind of each message, the label within which right and wrong are compared."""
    key = {"audit": "claim", "silo": "domain", "pw": "claim"}[task]
    codes = getattr(run, key)
    if codes is None:
        return [None] * run.n_messages
    book = run.truth["labels"].get(key) or []
    names = [book[c] if 0 <= c < len(book) else None for c in codes.tolist()]
    if task == "audit":
        names = [AUDIT_KINDS.get(x) if x is not None else None for x in names]
    return names


def load_run(entry: dict[str, Any]) -> tuple[Any, Any]:
    from analysis.arrays import from_record
    from scalemas.record import load

    rec = load(entry["path"])
    return rec, from_record(rec)


def message_rows(entry: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The run's row and its messages' rows."""
    from analysis.arrays import OP_SEARCH, OP_VISIT

    rec, run = load_run(entry)
    M, N, T = run.n_messages, run.n_agents, run.n_steps
    ev = (rec.eval or {}).get("evaluation") or {}
    head = {k: entry[k] for k in ("task", "arm", "case", "model", "n", "seed", "alpha", "gamma")}
    head["run"] = entry["path"].name
    row = {**head, "steps": T, "messages": M, "score": ev.get(SCORES[entry["task"]])}
    if M == 0:
        return row, []
    A = run.cites.tocoo()
    cross = run.author[A.row] != run.author[A.col]
    d_cross = np.bincount(A.col[cross], minlength=M)
    d_all = np.bincount(A.col, minlength=M)
    n_refs = np.bincount(A.row, minlength=M)
    other = run.shown_agent != run.author[run.shown_msg]  # shown to an agent other than the author
    srch, vis = (run.shown_op == OP_SEARCH) & other, (run.shown_op == OP_VISIT) & other
    e_search = np.bincount(run.shown_msg[srch], minlength=M)
    e_visit = np.bincount(run.shown_msg[vis], minlength=M)
    store = srch | vis
    pairs = np.unique(run.shown_msg[store].astype(np.int64) * N + run.shown_agent[store])
    audience = np.bincount(pairs // N, minlength=M)
    final = np.array([bool(m.get("is_final_answer")) for m in rec.messages])
    kind = kinds(entry["task"], run)
    book = run.truth["labels"].get("claim") or []
    claim = [book[c] if run.claim is not None and 0 <= c < len(book) else None for c in (run.claim.tolist() if run.claim is not None else [-1] * M)]
    judged = run.judged()
    right = np.where(judged, run.right.astype(float), np.nan) if run.right is not None else np.full(M, np.nan)
    n_search_ops = int(len(np.unique(run.shown_call[run.shown_op == OP_SEARCH]))) if run.shown_call is not None else 0
    row.update({
        "citations": int(A.nnz), "cross_citations": int(cross.sum()), "search_slots": int(srch.sum()),
        "searches_with_results": n_search_ops,
        "showings_per_message": float(e_search.mean()), "showings_median": float(np.median(e_search)),
        "audience_per_message": float(audience.mean()), "audience_median": float(np.median(audience)),
        "cross_citations_per_message": float(d_cross.mean()), "share_never_shown": float((e_search == 0).mean()),
        "share_never_cited": float((d_cross == 0).mean()), "messages_per_agent": M / N,
    })
    rows = [
        {**head, "msg": j, "author": int(run.author[j]), "step": int(run.step[j]), "steps": T, "kind": kind[j], "claim": claim[j],
         "right": "" if np.isnan(right[j]) else int(right[j]), "final": int(final[j]), "d_cross": int(d_cross[j]),
         "d_all": int(d_all[j]), "n_refs": int(n_refs[j]), "e_search": int(e_search[j]), "e_visit": int(e_visit[j]),
         "audience": int(audience[j])}
        for j in range(M)
    ]
    return row, rows


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path)
    ap.add_argument("--silo", type=Path, nargs="*", default=[])
    ap.add_argument("--pw", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    entries = list(inventory(args.pool, args.silo, args.pw))
    runs, messages = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for row, rows in ex.map(message_rows, entries, chunksize=4):
            runs.append(row)
            messages += rows
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "runs.csv", runs)
    _write(args.out / "messages.csv", messages)
    print(f"{len(runs)} runs and {len(messages)} messages in {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
