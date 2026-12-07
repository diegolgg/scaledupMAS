"""Label the messages of finished Silo-Bench runs, so that the STAT 236 analyses can read them.

    PYTHONPATH=src .venv/bin/python scripts/data/label_silo_runs.py RUNS...

Each of RUNS is a run directory, an experiment's folder of runs, or a folder of experiments such as runs/. Every finished
Silo-Bench run with messages gets labels.jsonl beside its record, with the question, domain, claim, and right of each
message (src/tasks/silo_labels.py), which `scalemas.record.load` merges into the messages; the record itself is not
changed. A run already labelled by this version of the labeler is skipped unless --force. The summary gives, per case,
the share of messages judged and the share of those that are right.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from scalemas.record import LABELS, load
from tasks.silo_labels import LABELER, label_run


def _runs(paths: list[str]) -> Iterator[Path]:
    for p in map(Path, paths):
        if (p / "manifest.json").exists():
            yield p
            continue
        for d in sorted(p.iterdir()):
            if (d / "manifest.json").exists():
                yield d
            elif d.is_dir():
                yield from (r for r in sorted(d.iterdir()) if (r / "manifest.json").exists())


def _labelled(run: Path) -> bool:
    path = run / LABELS
    if not path.exists():
        return False
    with path.open(encoding="utf-8") as fh:
        first = fh.readline()
    return bool(first) and json.loads(first).get("labeler") == LABELER


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--force", action="store_true", help="relabel runs this version already labelled")
    args = parser.parse_args(argv)
    totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for run in _runs(args.runs):
        if not (run / "eval.json").exists():
            continue
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("task") or {}).get("benchmark") != "silo_bench":
            continue
        row = totals[manifest["task"]["metadata"]["case_id"]]
        if _labelled(run) and not args.force:
            row["skipped"] += 1
            continue
        rec = load(run)
        if not rec.messages:
            continue
        lines = label_run(rec.manifest, rec.messages, rec.eval["evaluation"])
        tmp = run / f".{LABELS}.tmp"
        tmp.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines), encoding="utf-8")
        os.replace(tmp, run / LABELS)
        row["runs"] += 1
        row["messages"] += len(lines)
        row["judged"] += sum(line["right"] is not None for line in lines)
        row["right"] += sum(line["right"] is True for line in lines)
    print(f"{'case':<8} {'runs':>5} {'skipped':>8} {'messages':>9} {'judged':>7} {'right':>6}")
    for case in sorted(totals):
        r = totals[case]
        judged = r["judged"] / r["messages"] if r["messages"] else float("nan")
        right = r["right"] / r["judged"] if r["judged"] else float("nan")
        print(f"{case:<8} {r['runs']:>5} {r['skipped']:>8} {r['messages']:>9} {judged:>7.2f} {right:>6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
