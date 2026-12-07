"""The 236 report pooled over runs of any task, beside how the agents used the store.

    PYTHONPATH=src .venv/bin/python scripts/analysis/findings.py RUNS... [--out DIR] [--jobs 8] [--null 200] [--match REGEX] [--within KEY] [--by-task]

RUNS are run directories or folders of them: an experiment such as runs/loop3_qwen27, or runs/ itself. For every
finished run the script counts how the agents used the store, per agent (searches, visits, accepted and rejected
publishes, calls to the task's own tools, and citations, all and between agents), and runs `analysis.report` on it
without writing into the run. It writes one row per run to DIR/runs.csv, pools the rows by arm (the experiment
folder), model, N, and store condition into DIR/pooled.csv, and prints both halves of the pooled table. Silo-Bench
runs need their labels first (`scripts/data/label_silo_runs.py`); the audit labels its messages as it runs.

One run is too small for most measures, so read the pooled rows:
1. Curation: the log odds of citing a right message over a wrong one shown in the same place, pooled by inverse
   variance (runs whose estimate separates, |log odds| >= 8, are left out), and the share of runs in which some
   message is preferred to those shown beside it (Higher Criticism, p < 0.05).
2. Division of labor: the share of runs whose citations show more than one community (SgnQ, p < 0.05), and the
   median z of coverage against random workers.
3. Correction: the reproduction number of mistakes (repeats over wrong messages, pooled) and the share of wrong
   messages still uncorrected after 10 steps.
4. Independence: the median echo (messages behind a claim per independent line), and the median correlation of
   agents' right and wrong answers, where the task gives each agent several questions, as the audit does.

In a sharded audit run, where each agent sees only its shard, the script also asks whether the citation network
follows the shards: SCORE communities (K = the number of shards) on the agents' citations W + W' against the shard of
each agent, as ARI and NMI with a permutation p-value, and the share of citations between agents of one shard against
the share expected if citing ignored shards, with its own permutation p-value.

With --within KEY, curation is also measured within each kind of message, since one kind can be both preferred and
more often wrong, which an overall right-over-wrong number mixes up. KEY is a label (`domain` for Silo-Bench's local
facts and combined claims) or `claim_kind`, the audit's claim label grouped into reports and digests. For each kind
the table gives right over wrong among messages of that kind, and with two kinds, the first over the second whatever
their truth, all in the same place in the results and pooled over runs by inverse variance.

With --by-task, each task is pooled apart (for Silo-Bench, each case at each instance size, the single agent's
included), since success and the network differ by case and the cases finished can differ by N.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# The score each task reports, in its evaluation.
SCORES = {"silo_bench": "success_rate", "contradiction_audit": "found_exact", "phantomwiki": "mean_f1"}
# Old experiment names whose model needs a qualifier the manifest does not give.
ARM_MODEL = {"silo_qwen27b": "qwen3.8-27b xhigh"}


def _get(tree: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(tree, dict) or key not in tree:
            return None
        tree = tree[key]
    return tree


def _lines(path: Path) -> list[dict[str, Any]]:
    import gzip

    for p, op in ((path, open), (path.with_name(path.name + ".gz"), gzip.open)):
        if p.exists():
            with op(p, "rt", encoding="utf-8") as fh:
                return [json.loads(line) for line in fh if line.strip()]
    return []


def store_use(run: Path, n: int) -> dict[str, float]:
    """How the agents used the store and the task's tools, per agent."""
    ops = Counter()
    for line in _lines(run / "ops.jsonl"):
        op = line.get("op")
        ops["publish_rejected" if op == "publish" and "error" in line else str(op)] += 1
    msgs = _lines(run / "messages.jsonl")
    author = {int(m["msg_id"]): int(m["author"]) for m in msgs}
    cites = [(int(m["author"]), int(j)) for m in msgs for j in m.get("msg_refs", ())]
    cross = sum(1 for a, j in cites if author.get(j, a) != a)
    k = max(n, 1)
    return {
        "searches": ops["search"] / k, "visits": ops["visit"] / k, "task_calls": ops["tool"] / k,
        "publishes": ops["publish"] / k, "rejected": ops["publish_rejected"] / k,
        "messages": len(msgs) / k, "citations": len(cites) / k, "cross_citations": cross / k,
    }


# The audit's claim labels (tasks/audit/task.py, tag_message), grouped into the two kinds of message that state a pair,
# and PhantomWiki's, which are already two kinds: answers to questions and facts on the way to them.
CLAIM_KINDS = {
    "report": "report", "false_report": "report", "report_edited": "report", "edit": "digest", "original": "digest",
    "answer": "answer", "fact": "fact",
}


def strata(run: Any, key: str) -> Any:
    """The kind of each message under KEY, as names (None where unset)."""
    label = "claim" if key == "claim_kind" else key
    codes = getattr(run, label, None)
    if codes is None:
        return None
    book = run.truth["labels"].get(label) or []
    names = [book[c] if 0 <= c < len(book) else (str(c) if c >= 0 else None) for c in codes.tolist()]
    if key == "claim_kind":
        names = [CLAIM_KINDS.get(n) if n is not None else None for n in names]
    return names


def within(run: Any, key: str) -> dict[str, float]:
    """Right over wrong within each kind under KEY, and the first kind over the second when there are two."""
    from dataclasses import replace

    import numpy as np

    from analysis.properties import chosen_if_right

    names = strata(run, key)
    if names is None or run.right is None:
        return {}
    kinds = sorted({n for n in names if n is not None})
    arr = np.array([n if n is not None else "" for n in names])
    out: dict[str, float] = {}
    for kind in kinds:
        r = chosen_if_right(replace(run, right_known=run.judged() & (arr == kind)))
        if r.get("fitted"):
            out[f"rw_{kind}"], out[f"rw_{kind}_se"] = r["right"], r["right_se"]
    if len(kinds) == 2:  # the first kind over the second, right or wrong, by treating "first kind" as the label
        r = chosen_if_right(replace(run, right=(arr == kinds[0]), right_known=arr != ""))
        if r.get("fitted"):
            out[f"pref_{kinds[0]}_over_{kinds[1]}"], out[f"pref_{kinds[0]}_over_{kinds[1]}_se"] = r["right"], r["right_se"]
    return out


def _ari_nmi(a: Any, b: Any) -> tuple[float, float]:
    """Adjusted Rand index and normalized mutual information of two labelings."""
    import numpy as np

    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(table, (ai, bi), 1)
    n = table.sum()
    comb = lambda x: x * (x - 1) / 2  # noqa: E731
    sum_ij, sum_a, sum_b = comb(table).sum(), comb(table.sum(1)).sum(), comb(table.sum(0)).sum()
    expected = sum_a * sum_b / comb(n) if n > 1 else 0.0
    top = (sum_a + sum_b) / 2 - expected
    ari = float((sum_ij - expected) / top) if top else 0.0
    p = table / n
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum())
    ha, hb = -float((pa[pa > 0] * np.log(pa[pa > 0])).sum()), -float((pb[pb > 0] * np.log(pb[pb > 0])).sum())
    nmi = mi / np.sqrt(ha * hb) if ha > 0 and hb > 0 else 0.0
    return ari, float(nmi)


def shard_structure(run: Any, agent_shard: dict[str, int], *, n_perm: int = 999, seed: int = 0) -> dict[str, float]:
    """Whether the agents' citation network follows the shards they were given."""
    import numpy as np

    from analysis.arrays import agent_matrix, symmetrize
    from analysis.score import score

    N = run.n_agents
    shard = np.array([int(agent_shard.get(f"agent_{a}", -1)) for a in range(N)])
    W = agent_matrix(run.cites, run.author, N)
    np.fill_diagonal(W, 0.0)
    rng = np.random.default_rng(seed)
    out: dict[str, float] = {}
    total = W.sum()
    if total > 0:  # the share of citations within a shard, against shards shuffled over the agents
        same = shard[:, None] == shard[None, :]
        obs = float(W[same].sum() / total)
        null = np.array([W[(lambda s: s[:, None] == s[None, :])(rng.permutation(shard))].sum() / total for _ in range(n_perm)])
        out.update({"within_shard_share": obs, "within_shard_expected": float(null.mean()), "within_shard_p": float((1 + (null >= obs).sum()) / (n_perm + 1))})
    K = len(set(shard.tolist()) - {-1})
    try:
        fit = score(symmetrize(W, how="sum"), K)
    except ValueError:
        return out
    nodes = fit.nodes
    ari, nmi = _ari_nmi(fit.labels[nodes], shard[nodes])
    null_ari = np.array([_ari_nmi(fit.labels[nodes], rng.permutation(shard[nodes]))[0] for _ in range(n_perm)])
    out.update({"shard_ari": ari, "shard_nmi": nmi, "shard_ari_p": float((1 + (null_ari >= ari).sum()) / (n_perm + 1)), "shard_nodes": float(len(nodes))})
    return out


def one_run(args: tuple[str, int, str | None]) -> dict[str, Any] | None:
    """One run's row: what it is, how its agents used the store, its score, and the report's numbers."""
    run_dir, n_null, within_key = args
    from analysis.arrays import from_record
    from analysis.report import report
    from scalemas.record import load

    path = Path(run_dir)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    cfg, task = manifest.get("config", {}), manifest.get("task", {})
    bench = task.get("benchmark") or manifest.get("benchmark")
    n = int(cfg.get("num_agents", 0))
    row: dict[str, Any] = {
        "arm": path.parent.name,
        "model": ARM_MODEL.get(path.parent.name) or _get(manifest, "agents", "model"),
        "benchmark": bench, "task": task.get("task_id"), "n": n,
        "mode": cfg.get("substrate_mode"), "seed": cfg.get("seed"), "run": path.name,
    }
    rec = load(path)
    ev = (rec.eval or {}).get("evaluation") or {}
    row["score"] = ev.get(SCORES.get(bench, ""))
    row.update(store_use(path, n))
    try:
        arrays = from_record(rec)
        if within_key:
            row.update(within(arrays, within_key))
        agent_shard = _get(ev, "shards", "agent_shard")
        if agent_shard:
            row.update(shard_structure(arrays, agent_shard))
        r = report(arrays, n_null=n_null)
    except Exception as exc:  # a run the report cannot read still counts for its score and store use
        row["report_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return row
    row.update({
        "share_right": r["size"]["share_right"],
        "hc_p": _get(r, "curation", "any_message_preferred", "p_value"),
        "right_logodds": _get(r, "curation", "right_chosen_when_shown", "right"),
        "right_logodds_se": _get(r, "curation", "right_chosen_when_shown", "right_se"),
        "share_exposure": _get(r, "curation", "popularity", "share_exposure"),
        "sgnq_p": _get(r, "division", "any_structure", "directed", "p_value"),
        "coverage_z": _get(r, "division", "coverage", "z"),
        "R": _get(r, "correction", "reproduction", "R"),
        "R_n": _get(r, "correction", "reproduction", "n_used"),
        "uncorrected_10": _get(r, "correction", "time_to_correction", "still_uncorrected_after_10_steps"),
        "echo": _get(r, "independence", "echo", "echo_of_all_claims"),
        "answer_rho": _get(r, "independence", "answers", "rho"),
    })
    return row


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The pooled numbers of one group of runs."""

    def vals(key: str) -> list[float]:
        return [x for x in (_num(r.get(key)) for r in rows) if x is not None]

    def mean(key: str) -> float | None:
        v = vals(key)
        return st.mean(v) if v else None

    def median(key: str) -> float | None:
        v = vals(key)
        return st.median(v) if v else None

    est = [(_num(r.get("right_logodds")), _num(r.get("right_logodds_se"))) for r in rows]
    est = [(x, s) for x, s in est if x is not None and s and abs(x) < 8]
    w = [1 / s**2 for _, s in est]
    r_pairs = [(_num(r.get("R")), _num(r.get("R_n"))) for r in rows]
    r_pairs = [(x, k) for x, k in r_pairs if x is not None and k]
    hc, sg = vals("hc_p"), vals("sgnq_p")
    stratified: dict[str, Any] = {}
    for key in sorted({k for r in rows for k in r if (k.startswith("rw_") or k.startswith("pref_")) and not k.endswith("_se")}):
        pairs = [(_num(r.get(key)), _num(r.get(f"{key}_se"))) for r in rows]
        pairs = [(x, s) for x, s in pairs if x is not None and s and abs(x) < 8]
        ws = [1 / s**2 for _, s in pairs]
        stratified[key] = sum(wi * x for wi, (x, _) in zip(ws, pairs)) / sum(ws) if ws else None
        stratified[f"{key}_se"] = 1 / math.sqrt(sum(ws)) if ws else None
        stratified[f"{key}_runs"] = len(pairs)
    return {
        "runs": len(rows),
        **{k: mean(k) for k in ("score", "searches", "visits", "task_calls", "publishes", "rejected", "messages", "citations", "cross_citations", "share_right")},
        "right_logodds": sum(wi * x for wi, (x, _) in zip(w, est)) / sum(w) if w else None,
        "right_logodds_se": 1 / math.sqrt(sum(w)) if w else None,
        "logodds_runs": len(est),
        "hc_share_sig": sum(p < 0.05 for p in hc) / len(hc) if hc else None,
        "share_exposure": median("share_exposure"),
        "sgnq_share_sig": sum(p < 0.05 for p in sg) / len(sg) if sg else None,
        "coverage_z": median("coverage_z"),
        "R": sum(x * k for x, k in r_pairs) / sum(k for _, k in r_pairs) if r_pairs else None,
        "R_wrong": sum(k for _, k in r_pairs),
        "uncorrected_10": mean("uncorrected_10"),
        "echo": median("echo"),
        "answer_rho": median("answer_rho"),
        **{k: mean(k) for k in ("within_shard_share", "within_shard_expected", "shard_ari", "shard_nmi") if vals(k)},
        **{f"{k}_sig": sum(p < 0.05 for p in vals(k)) / len(vals(k)) for k in ("within_shard_p", "shard_ari_p") if vals(k)},
        **stratified,
    }


def _runs(paths: list[str]) -> list[str]:
    """Finished runs under the paths: run directories, or folders of them up to two levels down."""
    found: list[str] = []
    for root in map(Path, paths):
        if (root / "manifest.json").exists():
            candidates = [root]
        else:
            candidates = []
            for d in sorted(root.iterdir()):
                if (d / "manifest.json").exists():
                    candidates.append(d)
                elif d.is_dir():
                    candidates += [r for r in sorted(d.iterdir()) if (r / "manifest.json").exists()]
        found += [str(d) for d in candidates if (d / "eval.json").exists()]
    return found


def _fmt(v: Any, d: int = 2) -> str:
    if v is None:
        return "-"
    return str(v) if isinstance(v, int) else f"{v:.{d}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", type=Path, default=Path("runs/findings"), help="where the tables go (runs/ is not tracked)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--null", type=int, default=200, help="draws from the null of each simulated test")
    ap.add_argument("--match", default=None, help="keep only runs whose directory name matches this regular expression")
    ap.add_argument("--within", default=None, metavar="KEY", help="also measure curation within each kind of message: a label such as domain, or claim_kind for the audit")
    ap.add_argument("--by-task", action="store_true", help="pool each task apart (for Silo-Bench, each case at each instance size)")
    args = ap.parse_args(argv)
    dirs = _runs(args.runs)
    if args.match:
        dirs = [d for d in dirs if re.search(args.match, Path(d).name)]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        rows = [r for r in ex.map(one_run, [(d, args.null, args.within) for d in dirs]) if r]
    if not rows:
        print("No finished runs found.")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
    with (args.out / "runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["benchmark"], r["arm"], r["model"], r["task"] if args.by_task else None, r["n"], r["mode"])].append(r)

    def natural(v: Any) -> list[Any]:  # silo_I-01_n5 before silo_I-01_n10
        return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(v))]

    pooled = [
        {"benchmark": b, "arm": a, "model": m, **({"task": t} if args.by_task else {}), "n": n, "mode": md, **pool(g)}
        for (b, a, m, t, n, md), g in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), str(kv[0][2]), natural(kv[0][3]), kv[0][4] or 0, str(kv[0][5])))
    ]
    with (args.out / "pooled.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for p in pooled for k in p}, key=lambda k: list(pooled[0]).index(k) if k in pooled[0] else 999))
        w.writeheader()
        w.writerows(pooled)
    halves = (
        ("Store use per agent", [("runs", 0), ("score", 2), ("searches", 1), ("visits", 1), ("task_calls", 0), ("publishes", 1), ("rejected", 1), ("messages", 1), ("cross_citations", 2)]),
        ("The 236 measures", [("share_right", 2), ("right_logodds", 2), ("right_logodds_se", 2), ("hc_share_sig", 2), ("sgnq_share_sig", 2), ("coverage_z", 1), ("R", 2), ("uncorrected_10", 2), ("echo", 2), ("answer_rho", 2)]),
    )
    who = "task" if args.by_task else "model"
    for title, cols in halves:
        print(f"\n{title}\n{'arm':<22} {who:<18} {'N':>4} {'mode':<7} " + " ".join(f"{c[:10]:>10}" for c, _ in cols))
        for p in pooled:
            print(f"{str(p['arm'])[:22]:<22} {str(p.get('task') or p['model'])[:18]:<18} {p['n']:>4} {str(p['mode'])[:7]:<7} " + " ".join(f"{_fmt(p[c], d):>10}" for c, d in cols))
    keys = sorted({k for p in pooled for k in p if (k.startswith("rw_") or k.startswith("pref_")) and not k.endswith(("_se", "_runs"))})
    if keys:
        print(f"\nCuration within kinds of message ({args.within}): log odds (s.e., runs)\n{'arm':<22} {who:<18} {'N':>4} {'mode':<7} " + " ".join(f"{k[:24]:>24}" for k in keys))
        for p in pooled:
            cells = [f"{p[k]:+.2f} ({p[k + '_se']:.2f}, {p[k + '_runs']})" if p.get(k) is not None else "-" for k in keys]
            print(f"{str(p['arm'])[:22]:<22} {str(p.get('task') or p['model'])[:18]:<18} {p['n']:>4} {str(p['mode'])[:7]:<7} " + " ".join(f"{c:>24}" for c in cells))
    if any("shard_ari" in r or "within_shard_share" in r for r in rows):
        print("\nDo citations follow the shards? (sharded runs; per run, then pooled)")
        for r in rows:
            if "within_shard_share" in r or "shard_ari" in r:
                print(f"  {r['arm']:<22} seed {r['seed']}: within-shard share {_fmt(r.get('within_shard_share'))} against {_fmt(r.get('within_shard_expected'))} "
                      f"(p {_fmt(r.get('within_shard_p'), 3)}); SCORE ARI {_fmt(r.get('shard_ari'))} (p {_fmt(r.get('shard_ari_p'), 3)}), NMI {_fmt(r.get('shard_nmi'))}")
    errors = sum(1 for r in rows if "report_error" in r)
    print(f"\n{len(rows)} runs ({errors} the report could not read); per run in {args.out / 'runs.csv'}, pooled in {args.out / 'pooled.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
