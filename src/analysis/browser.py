"""The run browser's data: which runs it lists, how it groups them into configurations, and each run's citation graph.

`scalemas browse RUNS...` serves the viewer page over the final-quality runs of the three tasks (`curated_run_dirs`),
grouped by configuration (`build_browse_index`); `scalemas serve RUNS` serves the same page over every run with messages.
A run's graph payload (`build_graph_payload`) is light: its messages, citations, a few facts, and the ways its agents
and messages can be coloured. The heavier card payload of `viewer.build_viewer_run_payload` is fetched only for the
card view.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from analysis.graphs import legacy_eval, legacy_manifest
from scalemas.record import read_messages

# Experiments the browser lists: the audit grid (grid_*) and its older loops at the same regime (loop4 to loop9), the
# PhantomWiki runs (pw_*) and the Silo-Bench runs (silo_*). Left out: silo_qwen27b (the 27B at its default effort,
# whose manifests cannot be told from the medium-effort runs'), the calibration loops (loop0 to loop3), smoke tests,
# probes, and anything superseded or excluded.
_INCLUDE = re.compile(r"^(grid_|loop[4-9]|pw_|silo_)")
_EXCLUDE = re.compile(r"(smoke|probe|superseded|^_|^silo_qwen27b$)")

TASK_ORDER = {"audit": 0, "phantomwiki": 1, "silo": 2}
TASK_TITLES = {"audit": "Contradiction audit", "phantomwiki": "PhantomWiki", "silo": "Silo-Bench"}

_MODEL_NAMES = {
    "qwen3.8-27b": "Qwen3.8-27B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "gpt-oss-120b": "gpt-oss-120b",
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-sonnet-5": "Claude Sonnet 5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
    "gemini-4-hydrogen": "Gemini 4 Hydrogen",
}

_TEXT_CAP = 1500  # characters of a message's artifact sent to the page


def browse_experiment(name: str) -> bool:
    """Whether an experiment folder holds runs the browser lists."""
    return bool(_INCLUDE.search(name)) and not _EXCLUDE.search(name)


def _manifest(run_dir: Path) -> dict[str, Any]:
    return legacy_manifest(json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")))


def _message_count(run_dir: Path, m: dict[str, Any]) -> int:
    counts = m.get("counts") or {}
    if "messages" in counts:
        return int(counts["messages"])
    path = run_dir / "messages.jsonl"
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _run_dirs_under(root: Path) -> list[Path]:
    if (root / "manifest.json").exists():
        return [root]
    return sorted(p.parent for p in root.rglob("manifest.json") if ".prev" not in p.parent.parts)


def curated_run_dirs(roots: list[Path]) -> list[Path]:
    """The final-quality runs under `roots`: listed experiments only, each run with an eval.json, at least one message,
    and not the dropped private store. A run found under two roots is kept once, from the first."""
    out: list[Path] = []
    seen: set[tuple[str, str]] = set()
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        exp_dirs = [root] if browse_experiment(root.name) else [d for d in sorted(root.iterdir()) if d.is_dir() and browse_experiment(d.name)]
        for exp in exp_dirs:
            for rdir in _run_dirs_under(exp):
                if not (rdir / "eval.json").exists():
                    continue
                key = (exp.name, rdir.name)
                if key in seen:
                    continue
                try:
                    m = _manifest(rdir)
                except (OSError, ValueError):
                    continue
                if m.get("config", {}).get("substrate_mode") == "private" or _message_count(rdir, m) == 0:
                    continue
                seen.add(key)
                out.append(rdir)
    return out


def all_run_dirs(roots: list[Path]) -> list[Path]:
    """Every run with at least one message under `roots` (what `scalemas serve` lists)."""
    out: list[Path] = []
    for root in roots:
        for rdir in _run_dirs_under(Path(root)):
            try:
                if _message_count(rdir, _manifest(rdir)) > 0:
                    out.append(rdir)
            except (OSError, ValueError):
                continue
    return out


# ----- configurations -----


def _task(m: dict[str, Any]) -> str:
    b = str(m.get("benchmark", ""))
    return {"contradiction_audit": "audit", "silo_bench": "silo"}.get(b, b)


_AUDIT_TOKENS = [
    (re.compile(r"^shards(\d+)$"), lambda g: f"{g} shards"),
    (re.compile(r"^topics(\d+)$"), lambda g: "topic blocks"),
    (re.compile(r"^digest$"), lambda g: "digests"),
    (re.compile(r"^placebo$"), lambda g: "placebo"),
    (re.compile(r"^nohint$"), lambda g: "no hint"),
]


def _design(m: dict[str, Any]) -> tuple[str, str]:
    """(sort key, label) of the run's task design: the audit's arm, PhantomWiki's instance, or Silo-Bench's case."""
    task = _task(m)
    meta = m.get("task_metadata") or {}
    tid = str(m.get("task_id", ""))
    if task == "audit":
        inst = str(meta.get("instance", ""))
        rest = tid.removeprefix("audit_").removeprefix(inst).strip("_")
        words = []
        for tok in rest.split("_") if rest else []:
            for pat, fmt in _AUDIT_TOKENS:
                hit = pat.match(tok)
                if hit:
                    words.append(fmt(hit.group(1) if hit.groups() else ""))
                    break
            else:
                words.append(tok)
        # The topic design first, then the placebo, then shard counts in order, then no shards.
        order = (0 if "topic blocks" in words else 2 if "placebo" in words else 1, int(re.search(r"shards(\d+)", rest).group(1)) if "shards" in rest else 999)
        return f"{order[0]}-{order[1]:04d}-{rest}", " · ".join(words) or "base"
    if task == "phantomwiki":
        return tid, f"{meta.get('num_questions', '?')} questions, up to {meta.get('max_hops', '?')} hops"
    if task == "silo":
        cid = str(meta.get("case_id", tid))
        roman, _, num = cid.partition("-")
        return f"{len(roman)}{roman}-{num.zfill(3)}", f"{cid} {meta.get('case_name', '')}".strip()
    return tid, tid


def _settings(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "alpha": cfg.get("alpha"),
        "gamma": cfg.get("gamma"),
        "max_message_tokens": cfg.get("max_message_tokens"),
        "max_steps": cfg.get("max_steps"),
    }


_SETTING_LABELS = {"alpha": "α", "gamma": "γ", "max_message_tokens": "tokens", "max_steps": "steps"}


def _model_name(model: str) -> str:
    return _MODEL_NAMES.get(model, model)


def build_browse_index(run_dirs: list[Path]) -> dict[str, Any]:
    """The runs and their configurations: task × design × model × N × store × settings, each with its seeds."""
    runs: list[dict[str, Any]] = []
    for idx, rdir in enumerate(run_dirs):
        try:
            m = _manifest(rdir)
        except (OSError, ValueError) as exc:
            print(f"skipping {rdir}: {exc}")
            continue
        cfg = m.get("config", {})
        design_key, design = _design(m)
        runs.append(
            {
                "i": idx,
                "task": _task(m),
                "design_key": design_key,
                "design": design,
                "model": _model_name(str(m.get("model", ""))),
                "n": int(cfg.get("num_agents", 0)),
                "store": str(cfg.get("substrate_mode", "")),
                "settings": _settings(cfg),
                "seed": cfg.get("seed"),
                "experiment": str(cfg.get("experiment") or rdir.parent.name),
                "run_id": str(m.get("run_id", rdir.name)),
                "messages": _message_count(rdir, m),
            }
        )

    # Label each configuration's settings only where they differ from the task's usual value.
    usual: dict[tuple[str, str], Any] = {}
    for task in {r["task"] for r in runs}:
        for k in _SETTING_LABELS:
            vals = Counter(json.dumps(r["settings"][k]) for r in runs if r["task"] == task)
            usual[(task, k)] = json.loads(vals.most_common(1)[0][0])

    configs: dict[str, dict[str, Any]] = {}
    for r in runs:
        key = json.dumps([r["task"], r["design_key"], r["model"], r["n"], r["store"], r["settings"]], sort_keys=True)
        if key not in configs:
            diffs = [f"{_SETTING_LABELS[k]} {v}" for k, v in r["settings"].items() if v != usual[(r["task"], k)]]
            configs[key] = {
                "task": r["task"],
                "design_key": r["design_key"],
                "design": r["design"],
                "model": r["model"],
                "n": r["n"],
                "store": r["store"],
                "settings": r["settings"],
                "settings_label": ", ".join(diffs),
                "runs": [],
            }
        configs[key]["runs"].append(r["i"])

    by_i = {r["i"]: r for r in runs}
    out_configs = sorted(
        configs.values(),
        key=lambda c: (TASK_ORDER.get(c["task"], 9), c["task"], c["design_key"], c["model"], c["settings_label"], c["n"]),
    )
    for c in out_configs:
        c["runs"].sort(key=lambda i: (by_i[i]["seed"] if isinstance(by_i[i]["seed"], int) else 0, by_i[i]["experiment"]))
    return {"tasks": TASK_TITLES, "runs": runs, "configs": out_configs}


# ----- one run's graph -----


def _fmt_share(x: Any) -> str:
    return f"{100 * float(x):.0f}%" if isinstance(x, (int, float)) else "–"


def _modal(values: list[Any], skip: tuple[Any, ...] = (None, "mixed")) -> Any:
    c = Counter(v for v in values if v not in skip)
    return c.most_common(1)[0][0] if c else None


def _side_cat(
    values: list[Any], *, order: list[Any] | None = None, keep_order: bool = False, null_label: str = "none", status: bool = False
) -> dict[str, Any]:
    """A categorical colouring of agents or messages: category names, most frequent first unless `order` is given,
    and each item's category index (None for no value). With `keep_order` the categories are exactly `order`, so that
    agents and messages coloured by the same thing share category numbers, and so colours."""
    counts = Counter(v for v in values if v is not None)
    if keep_order and order is not None:
        cats = list(order)
    else:
        cats = [c for c in order if c in counts] if order else [c for c, _ in counts.most_common()]
    pos = {c: i for i, c in enumerate(cats)}
    return {
        "type": "cat",
        "cats": [str(c) for c in cats],
        "values": [pos.get(v) for v in values],
        "null_label": null_label,
        "status": status,
    }


def _side_num(values: list[float | None], *, label: str, null_label: str = "none") -> dict[str, Any]:
    return {"type": "num", "values": [None if v is None else round(float(v), 4) for v in values], "label": label, "null_label": null_label}


def _from_agents(side: dict[str, Any], authors: list[int]) -> dict[str, Any]:
    """A message colouring that gives each message its author's value."""
    return {**side, "values": [side["values"][a] if 0 <= a < len(side["values"]) else None for a in authors]}


def _colourings(task: str, m: dict[str, Any], ev: dict[str, Any], msgs: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    authors = [int(x["author"]) for x in msgs]
    labels = [x.get("labels") or {} for x in msgs]
    by_agent: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for a, lab in zip(authors, labels):
        if 0 <= a < n:
            by_agent[a].append(lab)
    out: list[dict[str, Any]] = []

    def add(key: str, label: str, agent: dict[str, Any], message: dict[str, Any]) -> None:
        if any(v is not None for v in agent["values"]) or any(v is not None for v in message["values"]):
            out.append({"key": key, "label": label, "agent": agent, "message": message})

    # The task's own grouping of agents: shards or topic blocks (audit).
    shards = (ev.get("shards") or {}).get("agent_shard") or {}
    if shards:
        word = "topic block" if "topics" in str(m.get("task_id", "")) else "shard"
        vals = [shards.get(f"agent_{a}") for a in range(n)]
        side = _side_cat([None if v is None else f"{word} {v}" for v in vals], order=[f"{word} {i}" for i in range(64)])
        add("shard", "What it can read", side, _from_agents(side, authors))

    # What each message is about: project (audit), family tree (PhantomWiki), local or combined fact (Silo-Bench).
    dom_msg = [lab.get("domain") for lab in labels]
    if task == "phantomwiki":
        dom_msg = [None if d is None else (d if d == "mixed" else f"tree {d}") for d in dom_msg]
    dom_side = _side_cat(dom_msg, null_label="unlabelled")
    dom_agent = [_modal([dom_msg[i] for i, a in enumerate(authors) if a == ag]) for ag in range(n)]
    add("domain", "Topic", _side_cat(dom_agent, order=dom_side["cats"], keep_order=True, null_label="none"), dom_side)

    # Right or wrong: each message's label; an agent's share of its judged messages that are right.
    right = [lab.get("right") for lab in labels]
    msg_right = _side_cat(["right" if r is True else "wrong" if r is False else None for r in right], order=["right", "wrong"], null_label="no claim judged", status=True)
    shares: list[float | None] = []
    for ag in range(n):
        judged = [lab.get("right") for lab in by_agent[ag] if lab.get("right") is not None]
        shares.append(sum(1 for r in judged if r) / len(judged) if judged else None)
    add("right", "Correct?", _side_num(shares, label="share of its judged messages that are right", null_label="none judged"), msg_right)

    # The final answer's score per agent, where eval.json has one.
    per = ev.get("per_agent") or {}
    if task == "silo" and per:
        vals = []
        for ag in range(n):
            pa = per.get(f"agent_{ag}") or {}
            vals.append(None if not pa.get("submitted", True) else ("right" if pa.get("correct") else "wrong"))
        side = _side_cat(vals, order=["right", "wrong"], null_label="no answer", status=True)
        add("answer", "Final answer", side, _from_agents(side, authors))
    elif task == "phantomwiki" and per:
        side = _side_num([(per.get(f"agent_{ag}") or {}).get("exact_share") for ag in range(n)], label="share of questions answered exactly", null_label="no answers")
        add("answer", "Final answer", side, _from_agents(side, authors))

    # The kind of claim a message makes (audit and PhantomWiki).
    if task in ("audit", "phantomwiki"):
        claim = _side_cat([lab.get("claim") for lab in labels], null_label="no claim")
        add("claim", "Message type", {**_side_cat([None] * n), "null_label": "–"}, claim)
    return out


def _facts(task: str, m: dict[str, Any], ev_full: dict[str, Any], msgs: list[dict[str, Any]], n: int) -> list[list[str]]:
    cfg = m.get("config", {})
    ev = ev_full.get("evaluation") or {}
    authors = {int(x["msg_id"]): int(x["author"]) for x in msgs}
    cites = [(int(x["author"]), authors.get(int(r))) for x in msgs for r in x.get("msg_refs") or []]
    cross = sum(1 for a, b in cites if b is not None and a != b)
    _, design = _design(m)
    facts = [
        ["Task", TASK_TITLES.get(task, task)],
        ["Design" if task != "silo" else "Case", design],
        ["Model", _model_name(str(m.get("model", "")))],
        ["Agents (N)", str(n)],
        ["Seed", str(cfg.get("seed", "?"))],
        ["Store", str(cfg.get("substrate_mode", ""))],
        ["α · γ", f"{cfg.get('alpha')} · {cfg.get('gamma')}"],
        ["Message cap", f"{cfg.get('max_message_tokens')} tokens"],
        ["Steps run", str(ev_full.get("steps", "?"))],
        ["Messages", f"{len(msgs):,}"],
        ["Citations", f"{len(cites):,}"],
        ["… to another agent", f"{cross:,}"],
        ["Agents who published", str(len(set(authors.values())))],
    ]
    if task == "audit":
        facts.append(["Pairs found (swarm)", f"{_fmt_share(ev.get('found_exact'))} of {ev.get('num_pairs', '?')}"])
    elif task == "phantomwiki":
        facts.append(["Questions, any agent exact", _fmt_share(ev.get("pass_at_n"))])
        facts.append(["Questions, mean agent exact", _fmt_share(ev.get("mean_exact"))])
    elif task == "silo":
        facts.append(["Agents right", _fmt_share(ev.get("success_rate"))])
    facts.append(["Experiment", str(cfg.get("experiment", ""))])
    return facts


def build_graph_payload(run_dir: Path | str) -> dict[str, Any]:
    """One run's citation graph for the browser: messages (author, step, cited messages, short text), facts, and
    colourings of agents and messages."""
    run_dir = Path(run_dir)
    m = _manifest(run_dir)
    task = _task(m)
    eval_path = run_dir / "eval.json"
    ev_full = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    msgs = sorted(read_messages(run_dir, partial=True), key=lambda x: int(x["msg_id"]))
    n = int(m.get("config", {}).get("num_agents") or 0)
    n = max(n, 1 + max((int(x["author"]) for x in msgs), default=-1))
    pos = {int(x["msg_id"]): i for i, x in enumerate(msgs)}
    from analysis.viewer import _build_task_info  # here, since viewer imports this module

    task_info = _build_task_info(m, legacy_eval(ev_full) if ev_full else None, run_dir)
    return {
        "run_id": str(m.get("run_id", run_dir.name)),
        "task": task,
        "n": n,
        "max_step": max((int(x["step"]) for x in msgs), default=0),
        "facts": _facts(task, m, ev_full, msgs, n),
        "messages": {
            "id": [int(x["msg_id"]) for x in msgs],
            "author": [int(x["author"]) for x in msgs],
            "step": [int(x["step"]) for x in msgs],
            "refs": [[pos[int(r)] for r in x.get("msg_refs") or [] if int(r) in pos] for x in msgs],
            "final": [bool(x.get("is_final_answer")) for x in msgs],
            "sub_task": [str(x.get("sub_task", ""))[:300] for x in msgs],
            "artifact": [str(x.get("artifact", ""))[:_TEXT_CAP] for x in msgs],
            "sources": [len(x.get("resource_refs") or []) for x in msgs],
        },
        "colourings": _colourings(task, m, ev_full.get("evaluation") or {}, msgs, n),
        "task_info": task_info,
    }
