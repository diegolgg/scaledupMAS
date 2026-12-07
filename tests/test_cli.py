"""End-to-end tests for the `scalemas` CLI (sweeps, dry-run, resumability, replay, export, bundle)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from swarm.cli import main as cli_main


def test_cli_dry_run_sweep_grid(capsys) -> None:
    rc = cli_main(
        [
            "run",
            "--benchmark",
            "silo",
            "--case",
            "I-01,II-11",
            "--silo-source",
            "generated",
            "--n",
            "4,8",
            "--mode",
            "shared,none",
            "--ranker",
            "scalemas",
            "--seeds",
            "0,1",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    # 2 cases * 2 N * 2 modes * 1 ranker * 1 schedule * 2 seeds = 16 runs
    assert out["num_runs"] == 16


def test_cli_silo_sweep_resumability_replay_and_export(tmp_path: Path, capsys) -> None:
    common_args = [
        "run",
        "--benchmark",
        "silo",
        "--experiment",
        "silo_pilot",
        "--runs-root",
        str(tmp_path),
        "--case",
        "I-01,II-11",
        "--silo-source",
        "generated",
        "--silo-shard-size",
        "4",
        "--n",
        "4",
        "--mode",
        "shared,none",
        "--ranker",
        "scalemas,bm25_only",
        "--seeds",
        "0",
        "--provider",
        "mock",
        "--max-steps",
        "10",
        "--verify-replay",
        "--export-network",
    ]
    rc1 = cli_main(common_args)
    assert rc1 == 0
    summary_path = tmp_path / "silo_pilot" / "sweep_summary.jsonl"
    lines = [json.loads(x) for x in summary_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    # 2 cases * 2 modes * 2 rankers = 8 completed runs
    assert len(lines) == 8
    assert all(r["replay_exact_match"] is True for r in lines)
    assert all(r["evaluation"]["success_rate"] == 1.0 for r in lines)
    assert all((Path(r["run_dir"]) / "network" / "adjacency.npz").exists() for r in lines)

    # Clear captured output and re-run with --skip-completed: must skip all 8 runs!
    capsys.readouterr()
    rc2 = cli_main([*common_args, "--skip-completed"])
    assert rc2 == 0
    captured = capsys.readouterr()
    assert '"completed": 0' in captured.err
    assert '"skipped": 8' in captured.err

    # Test `scalemas replay` and `scalemas export` on one run dir
    sample_dir = lines[0]["run_dir"]
    rc_rep = cli_main(["replay", sample_dir, "--ranker", "original"])
    assert rc_rep == 0
    rep_json = json.loads(capsys.readouterr().out)
    assert rep_json["exact_match"] is True

    rc_cf = cli_main(["replay", sample_dir, "--ranker", "bm25_only"])
    assert rc_cf == 0
    cf_json = json.loads(capsys.readouterr().out)
    assert cf_json["ranker"] == "bm25_only"

    rc_exp = cli_main(["export", sample_dir])
    assert rc_exp == 0
    exp_json = json.loads(capsys.readouterr().out)
    assert exp_json["saved"] is True
    assert exp_json["summary"]["replay_exact_match"] is True


def test_cli_mock_run_subprocess_replay_and_bundle(tmp_path: Path, capsys) -> None:
    rc = cli_main(
        [
            "run",
            "--benchmark",
            "mock",
            "--experiment",
            "mock_demo",
            "--runs-root",
            str(tmp_path),
            "--n",
            "3",
            "--mode",
            "shared",
            "--provider",
            "mock",
            "--max-steps",
            "12",
            "--verify-replay",
            "--export-network",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    run_dir = tmp_path / "mock_demo" / "mock_mock_0_N3_shared_scalemas_s0"
    assert (run_dir / "eval.json").exists()
    assert (run_dir / "network" / "nodes.json").exists()

    # Also verify invoking the CLI as a module in a subprocess works cleanly
    src = Path(__file__).resolve().parents[1] / "src"
    proc = subprocess.run(
        [sys.executable, "-m", "swarm.cli", "replay", str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(src)},
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["exact_match"] is True

    # Verify static viewer bundle export (`scalemas bundle`)
    bundle_dir = tmp_path / "static_site"
    rc_bnd = cli_main(["bundle", str(tmp_path / "mock_demo"), "--out-dir", str(bundle_dir)])
    assert rc_bnd == 0
    assert (bundle_dir / "index.html").exists()
    idx_json = json.loads((bundle_dir / "data" / "index.json").read_text(encoding="utf-8"))
    assert len(idx_json["runs"]) == 1
    run_bundle = json.loads((bundle_dir / idx_json["runs"][0]["file"]).read_text(encoding="utf-8"))
    assert run_bundle["replay_exact_match"] is True
    assert run_bundle["task_info"]["prompt"]
    assert run_bundle["task_info"]["ground_truth"] == "ANSWER_ALPHA"
    assert len(run_bundle["task_info"]["agent_outcomes"]) == 3
    assert len(run_bundle["external_resources"]) > 0
    assert len(run_bundle["messages"]) > 0
    assert len(run_bundle["timeline"]) > 0
    # Verify search events include annotated_hits and publish events include weights_snapshot
    search_evs = [e for e in run_bundle["timeline"] if e["event_type"] == "search"]
    pub_evs = [e for e in run_bundle["timeline"] if e["event_type"] == "publish_accepted"]
    assert len(search_evs) > 0 and all("annotated_hits" in e for e in search_evs)
    assert len(pub_evs) > 0 and all("weights_snapshot" in e for e in pub_evs)


def test_cli_scripted_run_verifies_replay_and_resume_skips_completed(tmp_path: Path, capsys) -> None:
    args = [
        "run",
        "--benchmark",
        "scripted",
        "--scripted-params",
        '{"questions": 16, "domains": 4, "flip_step": 3, "flip_fraction": 0.25}',
        "--experiment",
        "scripted_cli",
        "--runs-root",
        str(tmp_path),
        "--n",
        "32",
        "--seeds",
        "0,1",
        "--max-steps",
        "6",
        "--verify-replay",
    ]
    assert cli_main(args) == 0
    lines = [json.loads(x) for x in (tmp_path / "scripted_cli" / "sweep_summary.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and all(r["replay_exact_match"] is True and r["model"] == "scripted" for r in lines)
    run_dir = Path(lines[0]["run_dir"])
    assert run_dir.name == "scripted_K16_G4_C3_w0_flip3x0_25_N32_shared_scalemas_s0"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["agents"] == {"kind": "scripted"} and manifest["config"]["publish_final_answer"] is False

    capsys.readouterr()
    assert cli_main([*args, "--resume"]) == 0
    assert '"skipped": 2' in capsys.readouterr().err
