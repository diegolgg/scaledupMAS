"""The agents' citation network of a run: density, reciprocity, concentration, spectrum, and hubs.

W[i, j] counts citations from agent i's messages to agent j's (i != j). For each run it reports the share of agent
pairs linked (density), the share of links returned (reciprocity), the Gini of citations received and the share
received by the top tenth of agents, the share of all citations that go to the top 1% of messages, the Gini of
citations given, the second and third eigenvalues of W + W' over the first (a single dominant eigenvalue is one core,
several comparable ones are blocks), and the correlation of citations received with how early an agent first
published and with how many messages it published.

  PYTHONPATH=src .venv/bin/python scripts/analysis/agent_network.py NAME=RUN_DIR [NAME=RUN_DIR ...]
"""
import json
import sys
from pathlib import Path

import numpy as np


def gini(x):
    x = np.sort(np.asarray(x, float))
    if x.sum() == 0:
        return float("nan")
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def run(path: Path, name: str):
    msgs = [json.loads(l) for l in open(path / "messages.jsonl")]
    n = json.load(open(path / "manifest.json"))["config"]["num_agents"]
    author = {m["msg_id"]: m["author"] for m in msgs}
    first_step = {}
    nmsg = np.zeros(n)
    W = np.zeros((n, n))
    msg_in = {}
    for m in msgs:
        a = m["author"]
        nmsg[a] += 1
        first_step.setdefault(a, m["step"])
        for r in m.get("msg_refs") or []:
            rid = int(str(r).replace("Message", ""))
            b = author.get(rid)
            if b is None or b == a:
                continue
            W[a, b] += 1
            msg_in[rid] = msg_in.get(rid, 0) + 1
    indeg, outdeg = W.sum(0), W.sum(1)
    tot = W.sum()
    k = max(1, n // 10)
    top_share = np.sort(indeg)[::-1][:k].sum() / tot
    B = (W > 0).astype(float)
    recip = (B * B.T).sum() / max(1, B.sum())
    dens = B.sum() / (n * (n - 1))
    A = W + W.T
    ev = np.sort(np.abs(np.linalg.eigvalsh(A)))[::-1]
    mi = np.array(sorted(msg_in.values(), reverse=True))
    msg_top = mi[: max(1, len(msgs) // 100)].sum() / max(1, mi.sum())
    early = np.array([first_step.get(a, 999) for a in range(n)])
    rho_early = np.corrcoef(-early, indeg)[0, 1]
    rho_prolific = np.corrcoef(nmsg, indeg)[0, 1]
    print(f"{name:22s} cites {int(tot):5d}  density {dens:.2f}  recip {recip:.2f}  "
          f"in-Gini {gini(indeg):.2f}  top10%-agents {top_share:.2f}  top1%-msgs {msg_top:.2f}  "
          f"out-Gini {gini(outdeg):.2f}  l2/l1 {ev[1]/ev[0]:.2f}  l3/l1 {ev[2]/ev[0]:.2f}  "
          f"corr(in, early) {rho_early:+.2f}  corr(in, #msgs) {rho_prolific:+.2f}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, p = arg.split("=", 1)
        run(Path(p), name)
