"""Build the website's run visualizer over every published run.

    PYTHONPATH=src .venv/bin/python scripts/data/build_site_runs.py hub/runs [--upload] [--repo scaledupmas-236/scaledupmas-runs]

The visualizer lists every run with a store and at least one message (the runs `scalemas browse` shows). The list itself,
website/explore/data/browse.json, is small and lives with the site. Each run's files (its network, its messages for
the Read view, and a note on prompts) are too large for GitHub Pages in total, so they are written to site_build/viewer/ and, with
--upload, uploaded to the dataset under viewer/, from where the page reads them. The two runs on the Overview page
(website/featured.json, picked by experiment and run id) get their network copied into the site as well.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from analysis.browser import build_browse_index, build_graph_payload, curated_run_dirs
from analysis.viewer import STATIC_VIEWER_HTML, build_viewer_run_payload
from scalemas.io_utils import write_json_atomic

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "website"
NO_PROMPTS = {"error": "Prompts are not part of the web copy. Run `scalemas browse` on the downloaded runs to see them."}


def explore_page(data_base: str) -> str:
    """The packaged viewer, reading run files from data_base, with a link back to the site."""
    html = STATIC_VIEWER_HTML.read_text(encoding="utf-8")
    html = html.replace("</head>", f'<meta name="scalemas-data" content="{data_base}">\n</head>', 1)
    html = html.replace("<title>ScaleMAS runs</title>", "<title>Run visualizer · ScaledupMAS</title>", 1)
    html = html.replace('<div class="brand">ScaleMAS runs</div>', '<div class="brand">Run visualizer</div>', 1)
    back = '<a href="../index.html" class="btn-lite" style="text-decoration:none">← Back to the site</a>\n  '
    return html.replace('<div class="brand">', back + '<div class="brand">', 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", type=Path, help="The downloaded runs, e.g. hub/runs.")
    ap.add_argument("--out", type=Path, default=ROOT / "site_build" / "viewer", help="Where each run's files are written.")
    ap.add_argument("--repo", default="scaledupmas-236/scaledupmas-runs")
    ap.add_argument("--upload", action="store_true", help="Upload --out to the dataset under viewer/.")
    args = ap.parse_args()

    dirs = curated_run_dirs([args.runs])
    if not dirs:
        sys.exit(f"No runs found under {args.runs}.")
    for sub in ("graph", "run", "prompts"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(dirs):
        write_json_atomic(args.out / "graph" / f"{i}.json", build_graph_payload(r), indent=None, sort_keys=False)
        write_json_atomic(args.out / "run" / f"{i}.json", build_viewer_run_payload(r), indent=None, sort_keys=False)
        write_json_atomic(args.out / "prompts" / f"{i}.json", NO_PROMPTS, indent=None, sort_keys=False)
        print(f"{i + 1}/{len(dirs)} {r.parent.name}/{r.name}", flush=True)

    base = f"https://huggingface.co/datasets/{args.repo}/resolve/main/viewer/"
    explore = SITE / "explore"
    for sub in ("graph", "run", "prompts"):  # run files of an older, self-contained copy
        shutil.rmtree(explore / "data" / sub, ignore_errors=True)
    (explore / "data").mkdir(parents=True, exist_ok=True)
    (explore / "index.html").write_text(explore_page(base), encoding="utf-8")
    write_json_atomic(explore / "data" / "browse.json", build_browse_index(dirs), indent=None, sort_keys=False)

    featured = json.loads((SITE / "featured.json").read_text())
    where = {(r.parent.name, r.name): i for i, r in enumerate(dirs)}
    for f in featured["runs"]:
        i = where.get((f["experiment"], f["run_id"]))
        if i is None:
            print(f"featured run {f['experiment']}/{f['run_id']} not found; the Overview page shows a preview instead")
            continue
        target = SITE / f["graph"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.out / "graph" / f"{i}.json", target)
    print(f"{len(dirs)} runs: visualizer list in {explore / 'data' / 'browse.json'}, run files in {args.out}")

    if args.upload:
        from huggingface_hub import HfApi

        HfApi(token=os.environ.get("HF_TOKEN")).upload_folder(
            repo_id=args.repo, folder_path=args.out, path_in_repo="viewer", repo_type="dataset",
            commit_message="Run visualizer files for the website",
        )
        print(f"Uploaded {args.out} to https://huggingface.co/datasets/{args.repo}/tree/main/viewer")
    return 0


if __name__ == "__main__":
    sys.exit(main())
