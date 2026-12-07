"""Shared helpers for the analyses T1 to T33: find runs, load them, build networks.

Runs come from the downloaded dataset (hub/runs, see the README's Quick start). Audit runs are grouped into arms exactly as
scripts/data/pool_audit_runs.sh groups them, so every number here pools the same runs as the audit results.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from scalemas.record import load  # noqa: E402

HUB = ROOT / "hub" / "runs"
FIG = ROOT / "figures"
OUT = ROOT / "out" / "analysis"

# arm -> experiment folders, as in scripts/data/pool_audit_runs.sh
AUDIT_ARMS = {
    "qwen_sd": ["loop4sd_qwen27", "loop5sd_qwen27", "loop6sd_qwen27", "loop7sd_qwen27", "loop8sd_qwen27", "grid_sd_qwen27"],
    "qwen_d": ["loop4d_qwen27", "loop5d_qwen27", "loop6d_qwen27", "loop7d_qwen27", "grid_d_qwen27"],
    "qwen_off": ["loop6off_qwen27", "grid_off_qwen27"],
    "qwen_sd4": ["grid_sd4_qwen27"],
    "qwen_sd16": ["grid_sd16_qwen27"],
    "qwen_sd_512tok": ["grid_sd512_qwen27"],
    "qwen_sd32": ["grid_sd32_qwen27"],
    "qwen_topics": ["grid_topics_qwen27"],
    "qwen_sd_alpha0": ["grid_sd_alpha0_qwen27"],
    "qwen_sd_placebo": ["grid_sd_placebo_qwen27"],
    "qwen_sd_gamma09": ["grid_sd_gamma09_qwen27"],
    "qwen_sd_gamma10": ["grid_sd_gamma10_qwen27"],
    "opus_sd_alpha0": ["grid_sd_alpha0_opus"],
    "sonnet_sd": ["loop8sd_sonnet", "grid_sd_sonnet"],
    "hydrogen_sd": ["loop9sd_hydrogen", "grid_sd_hydrogen"],
    "opus_sd": ["grid_sd_opus"],
    "haiku_sd": ["grid_sd_haiku"],
}
MODEL_OF_ARM = lambda arm: arm.split("_")[0]  # noqa: E731
MODEL_NAME = {"qwen": "Qwen3.8-27B", "opus": "Opus 5.5", "hydrogen": "Hydrogen", "sonnet": "Sonnet 5", "haiku": "Haiku 5.5",
              "gptoss": "gpt-oss-120b", "qwen9b": "Qwen3.5-9B"}
MODEL_COLOR = {"qwen": "#1b6ca8", "opus": "#c8553d", "hydrogen": "#3a9d5d", "sonnet": "#8e6bbf", "haiku": "#d4a017",
               "gptoss": "#666666", "qwen9b": "#7fb3d5"}


@dataclass
class RunRef:
    arm: str
    model: str
    n: int
    seed: int
    path: Path

    @property
    def label(self) -> str:
        return f"{self.arm} N={self.n} s{self.seed}"


_NS = re.compile(r"_N(\d+)_.*_s(\d+)$")


def audit_runs(arms=None, n=None) -> list[RunRef]:
    """Every finished audit run of the given arms (all arms if None), optionally only those with N agents."""
    out = []
    for arm, exps in AUDIT_ARMS.items():
        if arms is not None and arm not in arms:
            continue
        for e in exps:
            for d in sorted((HUB / e).glob("audit_*")):
                if not (d / "eval.json").exists():
                    continue
                m = _NS.search(d.name)
                if not m:
                    continue
                N, s = int(m.group(1)), int(m.group(2))
                if n is not None and N != n:
                    continue
                out.append(RunRef(arm, MODEL_OF_ARM(arm), N, s, d))
    return out


def load_run(ref_or_path):
    path = ref_or_path.path if isinstance(ref_or_path, RunRef) else Path(ref_or_path)
    return load(path)


def msg_refs(m) -> list[int]:
    return [int(str(r).replace("Message", "")) for r in (m.get("msg_refs") or [])]


def citation_edges(msgs):
    """(citing msg, cited msg, citing author, cited author, step) for every citation between different authors."""
    author = {m["msg_id"]: m["author"] for m in msgs}
    rows = []
    for m in msgs:
        for r in msg_refs(m):
            b = author.get(r)
            if b is None or b == m["author"]:
                continue
            rows.append((m["msg_id"], r, m["author"], b, m["step"]))
    return np.array(rows, dtype=int).reshape(-1, 5)


def agent_matrix(msgs, n_agents: int) -> np.ndarray:
    """W[i, j] = citations from agent i's messages to agent j's messages, i != j (as scripts/analysis/agent_network.py)."""
    W = np.zeros((n_agents, n_agents))
    for _, _, a, b, _ in citation_edges(msgs):
        W[a, b] += 1
    return W


def gini(x) -> float:
    x = np.sort(np.asarray(x, float))
    if x.sum() == 0:
        return float("nan")
    k = len(x)
    return float((2 * np.arange(1, k + 1) - k - 1).dot(x) / (k * x.sum()))


def savefig(fig, name: str):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    print(f"wrote figures/{name}.png and .pdf")


def search_showings(rec, k: int = 8):
    """Search showings of another agent's message, with the click of each (see scripts/analysis/rank_on_page.py).

    Returns arrays agent, msg, step, pos, clicked: a citation of message j by agent a at step t is the click of a's
    most recent search showing of j before t.
    """
    from collections import defaultdict
    msgs = {m["msg_id"]: m for m in rec.messages}
    E = rec.exposures
    sel = E.op == "search"
    ag, ms, st, ps = E.agent[sel], E.msg[sel], E.step[sel], E.pos[sel]
    auth = np.array([msgs[int(j)]["author"] if int(j) in msgs else -1 for j in ms])
    keep = (auth != ag) & (ps < k)
    ag, ms, st, ps = ag[keep], ms[keep], st[keep], ps[keep]
    clicked = np.zeros(len(ms), bool)
    idx = defaultdict(list)
    for i in np.argsort(st, kind="stable"):
        idx[(int(ag[i]), int(ms[i]))].append(i)
    for m in rec.messages:
        for r in msg_refs(m):
            lst = idx.get((m["author"], r))
            if lst:
                prior = [i for i in lst if st[i] < m["step"]]
                if prior:
                    clicked[prior[-1]] = True
    return ag, ms, st, ps, clicked
