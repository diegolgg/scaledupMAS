"""Publish finished runs to the project's Hugging Face dataset, compressed, with an index of one row per run.

    HF_TOKEN=... python scripts/data/publish_runs.py RUNS [RUNS ...] [--repo scaledupmas-236/scaledupmas-runs] [--dry-run]

RUNS is an experiment's directory (runs/EXPERIMENT), a directory of experiments (runs), or one run. A run is published
once its manifest says completed, at runs/EXPERIMENT/RUN_ID/ in the dataset, with its four data files gzipped as the
runner writes them with --gzip-record, which `scalemas.record.load` and `replay` read. A run already in the dataset is
skipped except for files it has gained since, such as the judge's verdicts or labels, so publishing again uploads only
what is new; --refresh NAME uploads a file again that has changed, as labels.jsonl does when runs are relabelled. The
dataset card (scripts/data/dataset_card.md) is uploaded whenever it differs from the dataset's README. index.parquet gains or updates one row for each run it uploads: model, task, size, condition, seed, steps, the
task's scores, the judge's verdicts, and tokens. The files are staged on disk (--stage) and sent as a folder, which the
hub splits into several commits and resumes when the command is run again after an interruption.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

DATA_FILES = ("ops.jsonl", "messages.jsonl", "exposures.csv", "outputs.jsonl")
INDEX = "index.parquet"
CARD = Path(__file__).with_name("dataset_card.md")
DERIVED = ("analysis.json",)  # what `analysis.report` writes into a run, which anyone can compute again from the record


def find_runs(paths: list[str]) -> Iterator[tuple[str, Path]]:
    """(experiment, run directory) for every run under the given paths."""
    for p in map(Path, paths):
        if (p / "manifest.json").exists():
            yield p.parent.name, p
            continue
        for d in sorted(x for x in p.iterdir() if x.is_dir() and not x.name.startswith(".")):  # not the stage
            if (d / "manifest.json").exists():
                yield p.name, d
            else:
                yield from ((d.name, r) for r in sorted(d.iterdir()) if (r / "manifest.json").exists())


def run_files(run_dir: Path) -> dict[str, bytes]:
    """The files to publish for a run, by name, with the data files gzipped and the manifest marked compressed."""
    out: dict[str, bytes] = {}
    for f in sorted(run_dir.rglob("*")):
        rel = f.relative_to(run_dir)
        if not f.is_file() or rel.parts[0] == ".prev" or f.suffix == ".lock" or str(rel) in DERIVED:
            continue
        data = f.read_bytes()
        if str(rel) in DATA_FILES:
            out[f"{rel}.gz"] = gzip.compress(data, mtime=0)
        else:
            out[str(rel)] = data
    manifest = json.loads(out["manifest.json"])
    if any(f"{name}.gz" in out for name in DATA_FILES):
        manifest["compressed"] = True
        out["manifest.json"] = json.dumps(manifest, ensure_ascii=False).encode()
    return out


def scalar(v: Any) -> bool:
    return v is None or isinstance(v, (bool, int, float, str))


def index_row(experiment: str, files: dict[str, bytes]) -> dict[str, Any]:
    manifest = json.loads(files["manifest.json"])
    ev = json.loads(files.get("eval.json", b"{}"))
    judge = json.loads(files.get("judge_eval.json", b"{}"))
    cfg, agents, task = manifest.get("config", {}), manifest.get("agents", {}), manifest.get("task", {})
    md = task.get("metadata", {})
    row: dict[str, Any] = {
        "experiment": experiment,
        "run_id": manifest["run_id"],
        "path": f"runs/{experiment}/{manifest['run_id']}",
        "benchmark": task.get("benchmark"),
        "task_id": task.get("task_id"),
        "case_id": md.get("case_id"),
        "query_id": md.get("query_id"),
        "paradigm": md.get("paradigm"),
        "single_agent_of": md.get("single_agent_of"),
        "model": agents.get("model"),
        "provider": agents.get("provider"),
        "num_agents": cfg.get("num_agents"),
        "condition": cfg.get("substrate_mode"),
        "ranker": (manifest.get("ranker") or {}).get("name"),
        "seed": cfg.get("seed"),
        "max_steps": cfg.get("max_steps"),
        "max_message_tokens": cfg.get("max_message_tokens"),
        "steps": ev.get("steps"),
        "num_messages": ev.get("num_messages"),
        "started_utc": manifest.get("started_utc"),
        "duration_s": manifest.get("duration_s"),
        "git_sha": manifest.get("git_sha"),
    }
    row.update({f"score_{k}": v for k, v in (ev.get("evaluation") or {}).items() if scalar(v)})
    row.update({k: v for k, v in judge.items() if k.startswith("judge_") and scalar(v)})
    usage = ev.get("usage_total") or {}
    row.update({f"tokens_{k}": usage.get(k) for k in ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")})
    return row


def to_table(rows: list[dict[str, Any]]) -> pa.Table:
    """A column per key, typed bool, float, or string by what its values are, so that runs of every benchmark fit."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    columns = {}
    for k in keys:
        vals = [r.get(k) for r in rows]
        present = [v for v in vals if v is not None]
        if present and all(isinstance(v, bool) for v in present):
            columns[k] = pa.array(vals, pa.bool_())
        elif present and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
            columns[k] = pa.array([None if v is None else float(v) for v in vals], pa.float64())
        else:
            columns[k] = pa.array([None if v is None else str(v) for v in vals], pa.string())
    return pa.table(columns)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--repo", default="scaledupmas-236/scaledupmas-runs")
    ap.add_argument("--stage", type=Path, default=Path("runs/.hub_stage"), help="Where files wait for upload.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--refresh", action="append", default=[], metavar="NAME",
        help="Upload a run's file of this name even if the dataset has one, as after relabelling (e.g. labels.jsonl).",
    )
    args = ap.parse_args()
    api = HfApi(token=os.environ.get("HF_TOKEN"))

    remote = set(api.list_repo_files(args.repo, repo_type="dataset"))
    try:
        old = pq.read_table(hf_hub_download(args.repo, INDEX, repo_type="dataset", token=api.token)).to_pylist()
    except EntryNotFoundError:
        old = []
    index = {r["path"]: r for r in old}

    staged = 0
    changed: set[str] = set()
    skipped = {"unfinished": 0, "unchanged": 0}
    for experiment, run_dir in find_runs(args.runs):
        status = json.loads((run_dir / "manifest.json").read_text()).get("status")
        if status != "completed":
            skipped["unfinished"] += 1
            continue
        files = run_files(run_dir)
        prefix = f"runs/{experiment}/{run_dir.name}"
        new = {name: data for name, data in files.items() if f"{prefix}/{name}" not in remote or name in args.refresh}
        if not new:
            skipped["unchanged"] += 1
            continue
        changed.add(prefix)
        index[prefix] = index_row(experiment, files)
        if not args.dry_run:
            for name, data in new.items():
                target = args.stage / prefix / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                staged += 1

    card_changed = CARD.exists() and (
        "README.md" not in remote
        or Path(hf_hub_download(args.repo, "README.md", repo_type="dataset", token=api.token)).read_bytes() != CARD.read_bytes()
    )
    print(f"{len(changed)} runs to upload; skipped {skipped['unfinished']} unfinished and {skipped['unchanged']} already published."
          + (" The dataset card has changed." if card_changed else ""))
    if args.dry_run or not (changed or card_changed):
        return 0

    args.stage.mkdir(parents=True, exist_ok=True)
    if changed:
        pq.write_table(to_table(sorted(index.values(), key=lambda r: r["path"])), args.stage / INDEX)
    if card_changed:
        shutil.copyfile(CARD, args.stage / "README.md")
    api.upload_folder(
        repo_id=args.repo, folder_path=args.stage, repo_type="dataset",
        commit_message=f"Publish {len(changed)} runs" if changed else "Update the dataset card"
    )
    shutil.rmtree(args.stage)  # uploaded, and the hub keeps them
    print(f"Published {len(changed)} runs ({staged} files) to https://huggingface.co/datasets/{args.repo}; the index has {len(index)} runs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
