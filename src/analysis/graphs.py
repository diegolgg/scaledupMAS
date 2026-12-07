"""Citation matrices and per-message node tables built from a run record (moved here from scalemas.trace).

`export_network_artifacts` keeps the node and summary keys of the earlier code, so the analyses written against
it (network.py, viewer.py, compare.py) read the new record unchanged. `legacy_manifest` and `legacy_eval` give
those analyses the manifest and eval keys they were written for.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from scalemas.io_utils import dump_json_strict, write_json_atomic
from scalemas.ranker import BM25OnlyRanker
from scalemas.record import Record, load, replay


def text_sha256(text: str) -> str:
    """SHA-256 of whitespace-normalized lowercase text, to find duplicate messages."""
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8")).hexdigest()


def legacy_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """The manifest with the top-level keys of the earlier format (benchmark, task_id, task_metadata, model, provider)."""
    task = manifest.get("task") or {}
    agents = manifest.get("agents") or {}
    out = dict(manifest)
    out.setdefault("benchmark", task.get("benchmark", ""))
    out.setdefault("task_id", task.get("task_id", ""))
    out.setdefault("task_metadata", task.get("metadata", {}) or {})
    out.setdefault("model", agents.get("model", agents.get("kind", "")))
    out.setdefault("provider", agents.get("provider", agents.get("kind", "")))
    return out


def legacy_eval(eval_data: dict[str, Any] | None) -> dict[str, Any] | None:
    """eval.json with submissions and evidence chains keyed by agent name, as the earlier format had them."""
    if eval_data is None:
        return None
    out = dict(eval_data)
    for key in ("submissions", "evidence_chains"):
        val = eval_data.get(key)
        if isinstance(val, list):
            out[key] = {f"agent_{i}": v for i, v in enumerate(val) if v is not None}
    return out


@dataclass(frozen=True)
class NetworkArtifacts:
    """Citation matrices and per-message metadata extracted from a run."""

    num_nodes: int
    num_edges: int
    num_agents: int
    adjacency: sparse.csr_matrix  # A[i, j] = 1 iff message i cites earlier message j (strictly lower triangular)
    adjacency_sym: sparse.csr_matrix  # max(A, A^T)
    cocitation: sparse.csr_matrix  # A^T A with zero diagonal
    bibliographic_coupling: sparse.csr_matrix  # A A^T with zero diagonal
    agent_citation_matrix: np.ndarray  # W[a, b] = citations from agent a's messages to agent b's
    agent_ids: tuple[str, ...]
    nodes: list[dict[str, Any]]
    summary: dict[str, Any]
    edges: list[dict[str, Any]] = field(default_factory=list)


def export_network_artifacts(run_dir: Path | str | Record, *, save: bool = False) -> NetworkArtifacts:
    """Build A, its symmetrization, co-citation, coupling, the agent matrix W, an edge table, and a node table."""
    rec = run_dir if isinstance(run_dir, Record) else load(run_dir)
    run_path = rec.path
    msgs = sorted(rec.messages, key=lambda m: int(m["msg_id"]))
    n = len(msgs)
    num_agents = int(rec.manifest.get("config", {}).get("num_agents", 0))
    agent_set = set(range(num_agents)) | {int(m["author"]) for m in msgs}
    agent_ids = tuple(f"agent_{i}" for i in sorted(agent_set))
    agent_pos = {i: k for k, i in enumerate(sorted(agent_set))}
    n_agents = len(agent_ids)

    rows: list[int] = []
    cols: list[int] = []
    agent_mat = np.zeros((n_agents, n_agents), dtype=np.int64)
    in_deg = np.zeros(n, dtype=np.int64)
    out_deg = np.zeros(n, dtype=np.int64)
    cross_in = np.zeros(n, dtype=np.int64)
    self_in = np.zeros(n, dtype=np.int64)
    dag_depth = np.zeros(n, dtype=np.int64)
    min_root_depth = np.zeros(n, dtype=np.int64)
    ancestors: list[set[int]] = [set() for _ in range(n)]
    descendants: list[set[int]] = [set() for _ in range(n)]
    edges: list[dict[str, Any]] = []
    for m in msgs:
        i = int(m["msg_id"])
        ai = agent_pos[int(m["author"])]
        parents = [int(j) for j in m.get("msg_refs", []) if 0 <= int(j) < i]
        for j in parents:
            rows.append(i)
            cols.append(j)
            out_deg[i] += 1
            in_deg[j] += 1
            aj = agent_pos[int(msgs[j]["author"])]
            agent_mat[ai, aj] += 1
            if ai == aj:
                self_in[j] += 1
            else:
                cross_in[j] += 1
            edges.append(
                {
                    "src_msg_id": i,
                    "dst_msg_id": j,
                    "src_author": f"agent_{m['author']}",
                    "dst_author": f"agent_{msgs[j]['author']}",
                    "is_self_citation": ai == aj,
                    "src_step": int(m["step"]),
                    "dst_step": int(msgs[j]["step"]),
                    "step_lag": int(m["step"]) - int(msgs[j]["step"]),
                    "seq": int(m["seq"]),
                }
            )
        if parents:
            dag_depth[i] = 1 + max(dag_depth[p] for p in parents)
            min_root_depth[i] = 1 + min(min_root_depth[p] for p in parents)
            anc = set(parents)
            for p in parents:
                anc.update(ancestors[p])
            ancestors[i] = anc
            for a in anc:
                descendants[a].add(i)

    A = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n), dtype=np.int8)
    A_sym = ((A + A.T) > 0).astype(np.int8).tocsr()
    C = (A.T.astype(np.int64) @ A.astype(np.int64)).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    B = (A.astype(np.int64) @ A.T.astype(np.int64)).tocsr()
    B.setdiag(0)
    B.eliminate_zeros()

    # Exposure: impressions and top-rank hits from searches, visits, and distinct readers
    ex = rec.exposures
    impressions = np.zeros(n, dtype=np.int64)
    rank1 = np.zeros(n, dtype=np.int64)
    visits = np.zeros(n, dtype=np.int64)
    readers: list[set[int]] = [set() for _ in range(n)]
    for op, pos, mid, agent in zip(ex.op, ex.pos, ex.msg, ex.agent):
        if op == "search":
            impressions[mid] += 1
            rank1[mid] += int(pos == 0)
        elif op == "visit":
            visits[mid] += 1
        else:
            continue
        readers[mid].add(int(agent))

    own = replay(rec)
    bm25 = replay(rec, ranker=BM25OnlyRanker(), keep_weights=False)
    final_w = np.zeros(n)
    peak_w = np.zeros(n)
    for w in own.weights:  # weights after each step's end
        k = min(len(w), n)
        peak_w[:k] = np.maximum(peak_w[:k], w[:k])
    if own.weights:
        last = own.weights[-1]
        final_w[: min(len(last), n)] = last[:n]

    nodes: list[dict[str, Any]] = []
    for m in msgs:
        i = int(m["msg_id"])
        exposures = int(impressions[i] + visits[i])
        peers = len(readers[i] - {int(m["author"])})
        nodes.append(
            {
                **m,
                "author": f"agent_{m['author']}",
                "tags": m.get("labels", {}),
                "author_role": "honest",
                "text_sha256": text_sha256(f"{m['sub_task']}\n{m['artifact']}\n{m['rationale']}"),
                "in_degree": int(in_deg[i]),
                "out_degree": int(out_deg[i]),
                "cross_agent_in_degree": int(cross_in[i]),
                "self_in_degree": int(self_in[i]),
                "dag_depth": int(dag_depth[i]),
                "min_root_depth": int(min_root_depth[i]),
                "ancestor_count": len(ancestors[i]),
                "descendant_count": len(descendants[i]),
                "peak_weight": float(peak_w[i]),
                "final_weight": float(final_w[i]),
                "search_impressions": int(impressions[i]),
                "search_rank1_count": int(rank1[i]),
                "visit_count": int(visits[i]),
                "unique_readers": len(readers[i]),
                "unique_peer_readers": peers,
                "citation_conversion_rate": (
                    float(cross_in[i]) / peers if peers > 0 else (float(in_deg[i]) / exposures if exposures > 0 else 0.0)
                ),
            }
        )

    total_edges = int(A.nnz)
    summary = {
        "num_nodes": n,
        "num_edges": total_edges,
        "num_agents": n_agents,
        "mean_in_degree": float(in_deg.mean()) if n else 0.0,
        "max_in_degree": int(in_deg.max()) if n else 0,
        "max_dag_depth": int(dag_depth.max()) if n else 0,
        "mean_dag_depth": float(dag_depth.mean()) if n else 0.0,
        "cross_agent_edge_fraction": (int(cross_in.sum()) / total_edges) if total_edges else 0.0,
        "cocitation_edges": int(C.nnz // 2),
        "bibliographic_coupling_edges": int(B.nnz // 2),
        "total_searches": own.num_searches,
        "citation_vs_bm25_displacement_rate": bm25.rank_displacement_rate,
        "replay_exact_match": own.exact,
    }
    arts = NetworkArtifacts(
        num_nodes=n,
        num_edges=total_edges,
        num_agents=n_agents,
        adjacency=A,
        adjacency_sym=A_sym,
        cocitation=C,
        bibliographic_coupling=B,
        agent_citation_matrix=agent_mat,
        agent_ids=agent_ids,
        nodes=nodes,
        summary=summary,
        edges=edges,
    )
    if save:
        net_dir = run_path / "network"
        net_dir.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(net_dir / "adjacency.npz", A)
        sparse.save_npz(net_dir / "adjacency_sym.npz", A_sym)
        sparse.save_npz(net_dir / "cocitation.npz", C)
        sparse.save_npz(net_dir / "bibliographic_coupling.npz", B)
        np.save(net_dir / "agent_citation_matrix.npy", agent_mat)
        write_json_atomic(net_dir / "nodes.json", nodes, indent=2, sort_keys=False)
        write_json_atomic(net_dir / "summary.json", summary, indent=2, sort_keys=True)
        (net_dir / "edges.jsonl").write_text("".join(dump_json_strict(e) + "\n" for e in edges), encoding="utf-8")
    return arts
