"""The exact prompts a run's agents were given, rebuilt from the code the run ran.

Runs do not store their prompts (outputs.jsonl records what the model returned, not what it was sent), but the prompts
are a function of the code, the task and the agent: the system prompt is a constant of the code, the first user
message is the task's `agent_instructions(agent, index, N, seed)`, and the tools are the store's and the task's.
`rebuild_prompts(run_dir)` takes the source at the manifest's `git_sha` (`git archive`, cached), and in a subprocess
running that code rebuilds the task from the manifest the way that commit's CLI builds it. The prompts are reported
as exact only when the rebuilt task's benchmark, task id and metadata equal the ones the run recorded.

Run as a script, this file is that subprocess: `python run_prompts.py RUN_DIR`, with the old source first on
PYTHONPATH and the working directory at the checkout that holds `data/`. It uses only what every commit of the CLI has.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

CACHE = Path(os.environ.get("SCALEMAS_CODE_CACHE", Path.home() / ".cache" / "scalemas-browser" / "code"))
_memo: dict[str, dict[str, Any]] = {}


def _repo_root() -> Path:
    """The main checkout, which holds data/ (a worktree's git dir is under it)."""
    here = Path(__file__).resolve().parent
    common = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=here, capture_output=True, text=True, check=True).stdout.strip()
    return (here / common).resolve().parent


def _source_at(sha: str, repo: Path) -> Path:
    """src/ as it was at commit `sha`, extracted once into the cache."""
    dest = CACHE / sha
    if (dest / "src").is_dir():
        return dest / "src"
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        tar_path = Path(tmp) / "src.tar"
        with tar_path.open("wb") as fh:
            subprocess.run(["git", "archive", sha, "src"], cwd=repo, stdout=fh, check=True)
        with tarfile.open(tar_path) as tar:
            tar.extractall(Path(tmp) / "x", filter="data")
        (Path(tmp) / "x").rename(dest)
    return dest / "src"


def rebuild_prompts(run_dir: Path | str) -> dict[str, Any]:
    """The run's system prompt, each agent's first user message, its tools and the other fixed prompts, rebuilt with
    the run's own commit; `exact` says whether the rebuilt task matched the recorded one."""
    run_dir = Path(run_dir).resolve()
    key = str(run_dir)
    if key in _memo:
        return _memo[key]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    sha = str(manifest.get("git_sha") or "")
    if not sha:
        return {"error": "This run's manifest records no git commit, so its code cannot be recovered."}
    repo = _repo_root()
    try:
        src = _source_at(sha, repo)
    except (subprocess.CalledProcessError, OSError) as exc:
        return {"error": f"Could not get the code of commit {sha}: {exc}"}
    env = {**os.environ, "PYTHONPATH": str(src)}
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(run_dir)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return {"error": f"Rebuilding the task with commit {sha} failed: " + " | ".join(tail), "git_sha": sha}
    out = json.loads(proc.stdout)
    out["git_sha"] = sha
    _memo[key] = out
    return out


# ----- the subprocess, run with the old commit's source -----


def _normal(x: Any) -> Any:
    return json.loads(json.dumps(x, sort_keys=True, default=str))


def _task_from_manifest(manifest: dict[str, Any]) -> Any:
    """The task as that commit's CLI builds it, from the flags the manifest implies."""
    from swarm import cli  # the old commit's

    cfg = manifest["config"]
    task = manifest["task"]
    bench, tid, meta = task["benchmark"], task["task_id"], task.get("metadata") or {}
    seed, n = int(cfg["seed"]), int(cfg["num_agents"])
    if bench == "contradiction_audit":
        audit_dir = f"data/audit/frozen/{meta['instance']}"
        argv = ["run", "--benchmark", "audit", "--audit-dir", audit_dir]
        words = tid.split("_")
        if any(w.startswith("topics") for w in words):
            argv += ["--audit-topics", "v1"]  # the only topic layout the grid used (scripts/launch/grid.sh)
        elif meta.get("shards"):
            argv += ["--audit-shards", str(meta["shards"]["num_shards"])]
        if meta.get("placebo"):
            argv += ["--audit-placebo"]
        if "digest" in words:
            argv += ["--audit-digest-hint"]
        if "nohint" in words:
            argv += ["--audit-no-publish-hint"]
        args = cli.build_parser().parse_args(argv)
        return cli._build_audit_task(args, {"task_key": audit_dir, "seed": seed, "n": n})
    if bench == "silo_bench":
        case = str(meta.get("case_id"))
        n_case = int(tid.rsplit("_n", 1)[1]) if "_n" in tid else n
        path = Path("data/silo_bench") / f"{case}_n{n_case}.json"
        if not path.exists():
            raise SystemExit(f"Silo-Bench's case file {path} is not on this machine, so this run's task cannot be rebuilt.")
        args = cli.build_parser().parse_args(["run", "--benchmark", "silo", "--case", case, "--offline"])
        built = cli._resolve_silo_task(args, case, n_case, seed)
        if "_single" in tid:
            from tasks.silo_bench import SiloBenchTask

            built = SiloBenchTask.single_agent(built)
        return built
    if bench == "phantomwiki":
        pw_dir = f"data/phantomwiki/{meta['instance']}"
        argv = ["run", "--benchmark", "phantomwiki", "--pw-dir", pw_dir, "--pw-questions", str(meta["num_questions"])]
        argv += ["--pw-max-hops", str(meta.get("max_hops") or 0), "--pw-sample-seed", str(meta.get("sample_seed", 0))]
        argv += ["--pw-digest-hint" if meta.get("digest_hint", True) else "--no-pw-digest-hint"]
        args = cli.build_parser().parse_args(argv)
        return cli._build_phantomwiki_task(args, {"task_key": pw_dir, "seed": seed, "n": n})
    raise SystemExit(f"No prompt rebuilder for benchmark {bench!r}.")


def _tool_json(spec: Any) -> dict[str, Any]:
    d = spec if isinstance(spec, dict) else getattr(spec, "__dict__", {})
    return {
        "name": str(d.get("name", "")),
        "description": str(d.get("description", "")),
        "parameters": _normal(d.get("parameters", d.get("input_schema", {}))),
    }


def _subprocess_main(run_dir: Path) -> None:
    from types import SimpleNamespace

    from scalemas import prompts as P
    from scalemas.types import SubstrateMode
    from swarm import runner as R

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = manifest["config"]
    rec = manifest["task"]
    task = _task_from_manifest(manifest)

    mismatch = []
    if task.benchmark_name != rec["benchmark"]:
        mismatch.append("benchmark")
    if task.task_id != rec["task_id"]:
        mismatch.append("task_id")
    rebuilt_meta, recorded_meta = _normal(task.metadata()), _normal(rec.get("metadata") or {})
    mismatch += sorted(k for k in set(rebuilt_meta) | set(recorded_meta) if rebuilt_meta.get(k) != recorded_meta.get(k))

    mode = SubstrateMode(cfg["substrate_mode"])
    # What the commit's runner gives every agent (Runner._init_agents): the system prompt by store mode, and the task's
    # instructions for that agent.
    system = R.SCALEMAS_SUBSTRATE_PROMPT if mode != SubstrateMode.NONE else R.NO_SUBSTRATE_SYSTEM_PROMPT
    n, seed = int(cfg["num_agents"]), int(cfg["seed"])
    instructions = getattr(R, "task_instructions", None)
    users = []
    for i in range(n):
        aid = f"agent_{i}"
        users.append(instructions(task, mode, aid, i, n, seed) if instructions else task.agent_instructions(aid, i, n, seed))
    try:
        tools = [_tool_json(t) for t in R.ScaleMASRunner._tools(SimpleNamespace(config=SimpleNamespace(**{**cfg, "substrate_mode": mode}), task=task))]
    except Exception as exc:  # a runner whose _tools needs more than this: report rather than guess
        tools = [{"name": "(could not list)", "description": f"{type(exc).__name__}: {exc}", "parameters": {}}]
    other = {
        name: getattr(P, name)
        for name in ("SUMMARIZATION_SYSTEM_PROMPT", "FORCED_SUBMISSION_PROMPT")
        if isinstance(getattr(P, name, None), str)
    }
    json.dump(
        {
            "exact": not mismatch,
            "mismatch": mismatch,
            "system": system,
            "users": users,
            "tools": tools,
            "other": other,
            "summarization": bool(cfg.get("enable_summarization")),
        },
        sys.stdout,
        ensure_ascii=False,
    )


if __name__ == "__main__":
    # Drop this file's own folder from the path, so that only the old commit's source is imported.
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
    _subprocess_main(Path(sys.argv[1]))
