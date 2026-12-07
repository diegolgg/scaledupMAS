"""Lightweight run bundler and localhost server for the ScaleMAS run browser (citation graphs, cards, replay).

Produces clean, self-contained JSON bundles (usable locally via `scalemas serve` OR deployed
statically to the project webpage).
"""

from __future__ import annotations

import http.server
import json
import logging
import shutil
import socketserver
from pathlib import Path
from typing import Any

from analysis.browser import build_browse_index, build_graph_payload, curated_run_dirs
from analysis.graphs import legacy_eval, legacy_manifest
from analysis.run_prompts import rebuild_prompts
from scalemas.io_utils import write_json_atomic
from scalemas.record import load, replay
from scalemas.substrate import Datastore

log = logging.getLogger(__name__)


STATIC_VIEWER_HTML = Path(__file__).resolve().parent / "static" / "viewer.html"


def discover_run_dirs(root: Path | str) -> list[Path]:
    """Find all completed or in-progress ScaleMAS run directories under `root`."""
    base = Path(root)
    if (base / "manifest.json").exists():
        return [base]
    found: list[Path] = []
    if base.exists():
        for mpath in sorted(base.rglob("manifest.json")):
            if ".prev" not in mpath.parent.parts:  # the copy a resumed run keeps of its crashed record
                found.append(mpath.parent)
    return found


def _timeline_event(line: dict[str, Any], prev: dict[int, float], store: Datastore) -> dict[str, Any] | None:
    """One line of ops.jsonl as an event of the viewer's timeline (the event names of the earlier record)."""
    op = line["op"]
    agent = line.get("agent")
    rec: dict[str, Any] = {
        "event_id": int(line["seq"]) + 1,
        "step": int(line["step"]),
        "t_s": 0.0,
        "logical_ts": int(line["seq"]),
        "agent_id": f"agent_{agent}" if agent is not None else None,
    }
    if op == "search":
        n = len(line["shown"]) + len(line["runners_up"])
        ranked = (line["shown"] + line["runners_up"])[:n]
        by_rel = sorted(range(n), key=lambda k: (-line["rel"][k], ranked[k]))
        rel_rank = {ranked[k]: r for r, k in enumerate(by_rel)}
        hits = []
        for pos, mid in enumerate(line["shown"]):
            w, r = line["w"][pos], line["rel"][pos]
            hits.append(
                {
                    "msg_id": mid,
                    "rank": pos + 1,
                    "bm25_rank": rel_rank[mid] + 1,
                    "lifted_by_citations": pos < rel_rank[mid],
                    "citation_weight": round(w, 4),
                    "bm25_norm": round(r, 4),
                    "total_score": round(w + r, 4),
                }
            )
        rec.update(event_type="search", payload={**line, "returned_ids": line["shown"]}, annotated_hits=hits)
    elif op == "visit":
        rec.update(event_type="visit", payload={**line, "requested_ids": line["ids"], "returned_ids": line["shown"], "missing_ids": line["missing"]})
    elif op == "publish" and "msg" in line:
        msg = store.message(int(line["msg"]))
        cur = {i: w for i, w in enumerate(store.ranker.weights())}
        rec.update(
            event_type="publish_accepted",
            payload={**line, "msg_id": msg.msg_id, "msg_refs": list(msg.msg_refs)},
            weight_deltas=[
                {"msg_id": c, "before": round(prev.get(c, 0.0), 4), "after": round(cur.get(c, 0.0), 4)} for c in msg.msg_refs
            ],
            weights_snapshot={str(k): round(v, 4) for k, v in cur.items()},
        )
    elif op == "publish":
        rec.update(event_type="publish_rejected", payload={**line, "offending_ref": line.get("ref")})
    elif op == "tool":
        rec.update(event_type="task_tool", payload={**line, "tool_name": line["name"], "arguments": line["args"], "revealed_resources": line["sources"]})
    elif op == "invalid":
        rec.update(event_type="tool_validation_error", payload={**line, "tool_name": line["name"]})
    elif op == "submit":
        rec.update(event_type="final_answer", payload={**line, "agent_id": rec["agent_id"], "msg_id": line.get("msg")})
    elif op == "end":
        rec.update(
            event_type="step_decay",
            payload=line,
            weights_snapshot={str(k): round(v, 4) for k, v in enumerate(store.ranker.weights())},
        )
    elif op == "event":
        rec.update(event_type="world_event", payload=line["event"])
    else:
        return None
    return rec


def build_viewer_run_payload(run_dir: Path | str) -> dict[str, Any]:
    """Compile a single ScaleMAS run directory into a clean, self-contained viewer JSON object."""
    run_path = Path(run_dir)
    record = load(run_path)
    manifest = legacy_manifest(record.manifest)
    eval_data = legacy_eval(record.eval)
    messages = [{**m, "author": f"agent_{m['author']}", "tags": m.get("labels", {})} for m in record.messages]

    # Replay the operations once, taking the weights the viewer shows after every publish and every step's end.
    timeline: list[dict[str, Any]] = []
    weights_before: dict[int, float] = {}

    def _on_op(line: dict[str, Any], store: Datastore, _result: Any) -> None:
        nonlocal weights_before
        rec = _timeline_event(line, weights_before, store)
        if rec is not None:
            timeline.append(rec)
        if line["op"] in ("publish", "end"):
            weights_before = dict(enumerate(store.ranker.weights()))

    rep = replay(record, on_op=_on_op)
    final_w = rep.weights[-1] if rep.weights else []
    peak: dict[int, float] = {}
    for w in rep.weights:
        for i, v in enumerate(w):
            peak[i] = max(peak.get(i, 0.0), float(v))

    enriched_messages: list[dict[str, Any]] = []
    for m in messages:
        mid = int(m["msg_id"])
        enriched_messages.append(
            {
                **m,
                "referenced_by": [f"Message{c}" for c in rep.store.citers(mid)],
                "final_weight": round(float(final_w[mid]) if mid < len(final_w) else 0.0, 6),
                "peak_weight": round(peak.get(mid, 0.0), 6),
            }
        )

    task_info = _build_task_info(manifest, eval_data, run_path)

    # Load per-run saved document contents (`resources.json`)
    saved_resources: dict[str, dict[str, Any]] = {}
    res_json_path = run_path / "resources.json"
    if res_json_path.exists():
        try:
            saved_resources = json.loads(res_json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("ignoring unreadable %s: %s", res_json_path, exc)
            saved_resources = {}

    # Collect unique external resource refs cited across the run
    external_resources: list[dict[str, Any]] = []
    seen_res: set[str] = set()
    task_meta = manifest.get("task_metadata", {})
    gold_docs = set(task_meta.get("gold_docids", []) or task_meta.get("gold_docs", []))
    evidence_docs = set(task_meta.get("evidence_docids", []))
    agent_shards = task_info.get("agent_shards", {})

    for m in messages:
        for r in m.get("resource_refs", []):
            if r not in seen_res:
                seen_res.add(r)
                is_shard = r.startswith("Shard")
                entry: dict[str, Any] = {
                    "id": r,
                    "is_gold": r in gold_docs,
                    "is_evidence": r in evidence_docs,
                    "kind": "shard" if is_shard else "doc",
                    "url": "",
                    "owner": "",
                    "content": "",
                }
                if is_shard:
                    idx_s = r[len("Shard") :]
                    aid = f"agent_{idx_s}"
                    entry["owner"] = aid
                    if aid in agent_shards:
                        entry["content"] = json.dumps(agent_shards[aid], ensure_ascii=False)
                elif r in saved_resources:
                    entry["url"] = str(saved_resources[r].get("url", ""))
                    entry["content"] = str(saved_resources[r].get("text", ""))
                external_resources.append(entry)

    return {
        "run_id": manifest.get("run_id", run_path.name),
        "manifest": manifest,
        "task_info": task_info,
        "messages": enriched_messages,
        "external_resources": external_resources,
        "timeline": timeline,
        "eval": eval_data,
        "replay_exact_match": rep.exact,
    }


def _find_silo_case_file(case_id: str, num_agents: int, run_path: Path) -> Path | None:
    """Locate cached official Silo-Bench JSON if an older manifest omitted task_description/agent_shards."""
    fname = f"{case_id}_n{num_agents}.json"
    candidates = [
        Path("data/silo_bench") / fname,
        Path(__file__).resolve().parents[2] / "data" / "silo_bench" / fname,
    ]
    for parent in run_path.parents:
        candidates.append(parent / "data" / "silo_bench" / fname)
    for c in candidates:
        if c.exists():
            return c
    return None


def _build_task_info(
    manifest: dict[str, Any],
    eval_data: dict[str, Any] | None,
    run_path: Path,
) -> dict[str, Any]:
    """Assemble human-readable task specification, ground truth, and agent outcomes for the viewer."""
    benchmark = str(manifest.get("benchmark", ""))
    task_id = str(manifest.get("task_id", ""))
    meta = dict(manifest.get("task_metadata", {}) or {})
    ev = (eval_data or {}).get("evaluation", {}) or {}
    subs = (eval_data or {}).get("submissions", {}) or {}

    info: dict[str, Any] = {
        "benchmark": benchmark,
        "task_id": task_id,
        "title": task_id,
        "prompt": "",
        "ground_truth": None,
        "details": [],
        "agent_shards": {},
        "agent_outcomes": [],
    }

    if benchmark == "silo_bench":
        cid = str(meta.get("case_id", ""))
        cname = str(meta.get("case_name", ""))
        paradigm = str(meta.get("paradigm", ""))
        n_agents = int(meta.get("num_agents", manifest.get("config", {}).get("num_agents", 0)))
        info["title"] = f"Silo-Bench · {cid} {cname} (Paradigm {paradigm}, N={n_agents})"

        desc = str(meta.get("task_description", ""))
        shards = dict(meta.get("agent_shards", {}) or {})
        if (not desc or not shards) and cid and n_agents:
            case_file = _find_silo_case_file(cid, n_agents, run_path)
            if case_file is not None:
                try:
                    raw = json.loads(case_file.read_text(encoding="utf-8"))
                    if not desc:
                        desc = str(raw.get("task_description", ""))
                    if not shards:
                        for ac in raw.get("agent_configs", []):
                            shards[f"agent_{ac['agent_id']}"] = ac.get("input_shard")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    log.warning("could not read Silo-Bench case file %s: %s", case_file, exc)

        info["prompt"] = desc.replace("submit_result(", "submit_answer(").replace("submit_result", "submit_answer")
        info["agent_shards"] = shards
        info["details"] = [
            {"label": "Optimal topology", "value": str(meta.get("optimal_topology", ""))},
            {"label": "Output type", "value": "Segmented (per-agent slice)" if meta.get("is_segmented") else "Shared scalar consensus"},
            {"label": "Success / Partial", "value": f"S = {ev.get('success_rate', 0):.2f}, P = {ev.get('partial_correctness', 0):.2f}"},
        ]
        per_agent = ev.get("per_agent", {})
        if not meta.get("is_segmented") and per_agent:
            first_exp = next(iter(per_agent.values())).get("expected")
            info["ground_truth"] = json.dumps(first_exp) if isinstance(first_exp, (list, dict)) else str(first_exp)
        for aid in sorted(per_agent.keys(), key=lambda s: int(s.split("_")[1]) if "_" in s and s.split("_")[1].isdigit() else 999):
            pa = per_agent[aid]
            sub = subs.get(aid, {})
            info["agent_outcomes"].append(
                {
                    "agent_id": aid,
                    "answer": str(sub.get("answer", pa.get("actual", ""))),
                    "expected": json.dumps(pa.get("expected")) if isinstance(pa.get("expected"), (list, dict)) else str(pa.get("expected")),
                    "correct": bool(pa.get("correct", False)),
                    "partial_score": pa.get("partial_score"),
                    "forced": bool(sub.get("forced", False)),
                }
            )
        return info

    # Generic fallback (MockInvestigationTask or future benchmarks)
    info["title"] = f"{benchmark} · {task_id}"
    info["prompt"] = str(meta.get("prompt") or meta.get("description") or json.dumps(meta, indent=2))
    if "gold_answer" in ev:
        info["ground_truth"] = str(ev["gold_answer"])
    per_ok = ev.get("per_agent_correct", {})
    for aid, sub in sorted(subs.items()):
        info["agent_outcomes"].append(
            {
                "agent_id": aid,
                "answer": str(sub.get("answer", "")),
                "correct": per_ok.get(aid),
                "forced": bool(sub.get("forced", False)),
            }
        )
    return info


def export_static_site(runs_root: Path | str, out_dir: Path | str) -> dict[str, Any]:
    """Export a self-contained static, zero-backend bundle of the viewer (for the project webpage or GitHub Pages): the
    page, `data/browse.json`, and for run i its graph `data/graph/i.json`, card payload `data/run/i.json` and rebuilt
    prompts `data/prompts/i.json`."""
    out_path = Path(out_dir)
    data_dir = out_path / "data"
    (data_dir / "graph").mkdir(parents=True, exist_ok=True)
    (data_dir / "run").mkdir(parents=True, exist_ok=True)
    (data_dir / "prompts").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(STATIC_VIEWER_HTML, out_path / "index.html")

    run_dirs = discover_run_dirs(runs_root)
    index_entries: list[dict[str, Any]] = []
    for idx, rdir in enumerate(run_dirs):
        payload = build_viewer_run_payload(rdir)
        write_json_atomic(data_dir / "run" / f"{idx}.json", payload, indent=None, sort_keys=False)
        write_json_atomic(data_dir / "graph" / f"{idx}.json", build_graph_payload(rdir), indent=None, sort_keys=False)
        write_json_atomic(data_dir / "prompts" / f"{idx}.json", rebuild_prompts(rdir), indent=None, sort_keys=False)
        m = payload["manifest"]
        cfg = m.get("config", {})
        index_entries.append(
            {
                "file": f"data/run/{idx}.json",
                "run_id": payload["run_id"],
                "experiment": cfg.get("experiment", ""),
                "benchmark": m.get("benchmark", ""),
                "model": m.get("model", ""),
                "num_agents": cfg.get("num_agents", 0),
                "num_messages": len(payload["messages"]),
            }
        )

    write_json_atomic(data_dir / "index.json", {"runs": index_entries}, indent=2, sort_keys=False)
    write_json_atomic(data_dir / "browse.json", build_browse_index(run_dirs), indent=None, sort_keys=False)
    return {"out_dir": str(out_path), "num_runs": len(index_entries)}


def serve_viewer(
    runs_roots: Path | str | list[Path | str],
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    curated: bool = False,
) -> None:
    """Serve the run browser over one or more `runs/` directories: every run found, or with `curated` only the
    final-quality runs of the three tasks (`browser.curated_run_dirs`). The run list is read again on each page load."""
    roots = [Path(r).resolve() for r in (runs_roots if isinstance(runs_roots, list) else [runs_roots])]

    def find_runs() -> list[Path]:
        if curated:
            return curated_run_dirs(roots)
        return [d for root in roots for d in discover_run_dirs(root)]

    run_dirs: list[Path] = find_runs()

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, obj: Any, status: int = 200) -> None:
            self._send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            nonlocal run_dirs
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_bytes(STATIC_VIEWER_HTML.read_bytes(), "text/html; charset=utf-8")
                return
            if path == "/data/browse.json":
                run_dirs = find_runs()
                self._send_json(build_browse_index(run_dirs))
                return
            for prefix, build in (
                ("/data/graph/", build_graph_payload),
                ("/data/run/", build_viewer_run_payload),
                ("/data/prompts/", rebuild_prompts),
            ):
                if path.startswith(prefix) and path.endswith(".json"):
                    try:
                        idx = int(path[len(prefix) : -len(".json")])
                        self._send_json(build(run_dirs[idx]))
                    except (IndexError, ValueError, FileNotFoundError) as exc:  # no such run
                        self._send_json({"error": str(exc)}, status=404)
                    except Exception as exc:  # a bug building the payload: report it as one, and keep the traceback
                        log.exception("failed to build the viewer payload for %s", path)
                        self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)
                    return
            self._send_bytes(b"Not Found", "text/plain", status=404)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    with socketserver.ThreadingTCPServer((host, port), Handler) as httpd:
        print(f"ScaleMAS run browser at http://{host}:{port}  ({len(run_dirs)} runs under {', '.join(map(str, roots))})", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
