"""PhantomWiki: are the families agents work on their own choice, the question they were told to start with, or search?

PhantomWiki's people fall into family trees (20 trees of about 50 people in our instance), which the task's labels
give each message as its domain. Every agent gets the same 100 questions and the line "Start with Q<k>", with k drawn
from the run's seed (`tasks/phantomwiki.py`, `start_question`), so an agent's first family is assigned, as a shard is
in the audit. For each run with a shared store this reports:

1. Start question. For the agents whose start question names a family, how often their most frequent family is that
   one, against the same with start questions shuffled over those agents; and the share of an agent's family-labelled
   messages in its start family against that family's share of all such messages.
2. Agents. SgnQ's one-community test on who cites whom (`residual_structure.test_sgnq`, the audit's C1), with the null
   widened to the start question's family as the design's groups (agents whose start question names no family form one
   group), to who was shown whom, and to both; with and without the messages that record final answers, which cite up
   to 32 messages each. Also the share of citations between agents with the same start family against their share of
   pairs.
3. Messages. Among what search and visit showed an author since its previous publish (`analysis.arrays.choice_sets`),
   the Mantel-Haenszel log odds, over publishes, of citing a candidate of the citing message's family; of its question;
   and of its family but another question against another family, which is reuse of a family's facts across questions.
4. Curation. The log odds of citing a right candidate over a wrong one in the same place, within answers and within
   facts (`findings.within`), and the Mantel-Haenszel log odds within the candidate's question.

    PYTHONPATH=src .venv/bin/python scripts/analysis/pw_structure.py RUNS/pw_on_qwen27 RUNS/pw_on_opus [--sim 500] --out out/pw
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosstask import inventory, load_run  # noqa: E402
from findings import within  # noqa: E402
from residual_structure import exposures, test_sgnq  # noqa: E402

from analysis.arrays import agent_matrix, choice_sets  # noqa: E402


def mantel_haenszel(strata: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The Mantel-Haenszel log odds ratio of y on binary x within strata, with the Robins-Breslow-Greenland s.e."""
    order = np.argsort(strata, kind="stable")
    strata, x, y = strata[order], x[order].astype(bool), y[order].astype(bool)
    bounds = np.flatnonzero(np.diff(strata)) + 1
    R = S = PR = PS = QR = QS = 0.0
    for xs, ys in zip(np.split(x, bounds), np.split(y, bounds)):
        n = len(xs)
        a, b, c, d = float((xs & ys).sum()), float((xs & ~ys).sum()), float((~xs & ys).sum()), float((~xs & ~ys).sum())
        if n < 2:
            continue
        r, s, p, q = a * d / n, b * c / n, (a + d) / n, (b + c) / n
        R, S, PR, PS, QR, QS = R + r, S + s, PR + p * r, PS + p * s, QR + q * r, QS + q * s
    if R == 0 or S == 0:
        return float("nan"), float("nan")
    return float(np.log(R / S)), float(np.sqrt(PR / (2 * R * R) + (PS + QR) / (2 * R * S) + QS / (2 * S * S)))


def one_run(entry: dict[str, Any], n_sim: int) -> dict[str, Any]:
    rec, run = load_run(entry)
    N, M = run.n_agents, run.n_messages
    meta = rec.manifest["task"]["metadata"]
    questions = meta["questions"]
    rng = random.Random(f"phantomwiki-start:{meta['instance']}:{entry['seed']}")  # as the task draws it
    start = [rng.randrange(len(questions)) for _ in range(N)]
    start_tree = np.array([questions[s]["trees"][0] if questions[s]["trees"] else -1 for s in start])
    labels = [m["labels"] for m in rec.messages]
    final = np.array([bool(m["is_final_answer"]) for m in rec.messages])
    tree = np.array([lab["domain"] if isinstance(lab["domain"], int) else -1 for lab in labels])
    q = run.question
    out: dict[str, Any] = {"arm": entry["arm"], "model": entry["model"], "n": N, "seed": entry["seed"], "n_messages": M, "final_answers": int(final.sum())}

    # 1. the start question
    per_agent = [Counter(tree[(run.author == a) & (tree >= 0) & ~final].tolist()) for a in range(N)]
    modal = np.array([c.most_common(1)[0][0] if c else -1 for c in per_agent])
    ok = (start_tree >= 0) & (modal >= 0)
    hit = float((modal[ok] == start_tree[ok]).mean())
    prng = np.random.default_rng(0)
    null = np.array([(prng.permutation(start_tree[ok]) == modal[ok]).mean() for _ in range(5000)])
    total = Counter(tree[(tree >= 0) & ~final].tolist())
    own = [per_agent[a][start_tree[a]] / sum(per_agent[a].values()) for a in np.flatnonzero(ok)]
    base = [total[start_tree[a]] / sum(total.values()) for a in np.flatnonzero(ok)]
    first_q = [next((labels[j]["question"] for j in np.flatnonzero(run.author == a) if labels[j]["question"]), None) for a in range(N)]
    out["start"] = {
        "agents_with_a_start_family": int(ok.sum()), "main_family_is_start_family": round(hit, 3),
        "under_shuffling": round(float(null.mean()), 3), "p": round(float((1 + (null >= hit).sum()) / 5001), 4),
        "share_of_messages_in_start_family": round(float(np.mean(own)), 3), "that_family_overall": round(float(np.mean(base)), 3),
        "first_question_is_start_question": f"{sum(f == questions[s]['id'] for f, s in zip(first_q, start))} of {sum(f is not None for f in first_q)}",
        "families_per_agent": round(float(np.mean([len(c) for c in per_agent if c])), 2),
    }

    # 2. agents
    codes = {t: i for i, t in enumerate(sorted(set(start_tree.tolist())))}
    groups = np.array([codes[t] for t in start_tree])
    E = exposures(entry["path"], N)
    one = np.zeros(N, dtype=int)
    same = (start_tree[:, None] == start_tree[None, :]) & (start_tree[:, None] >= 0) & ~np.eye(N, dtype=bool)
    out["agents"] = {}
    for name, keep in (("all messages", np.ones(M, dtype=bool)), ("without final answers", ~final)):
        W = agent_matrix(run.cites.multiply(keep[:, None]), run.author, N)
        np.fill_diagonal(W, 0)
        res: dict[str, Any] = {"citations": int(W.sum()), "between_same_start_family": round(float(W[same].sum() / W.sum()), 3),
                               "share_of_pairs": round(float(same.sum() / (N * (N - 1))), 3)}
        if (np.minimum(W, W.T) > 0).any():
            rng2 = np.random.default_rng(0)
            for key, g, off in (("one_community", one, None), ("given_start_family", groups, None), ("given_exposure", one, E), ("given_both", groups, E)):
                res[key] = test_sgnq(W, g, n_sim, rng2, offset=off)["p"]
        out["agents"][name] = res

    # 3. messages
    cs = choice_sets(run)
    other = run.author[cs.publish] != run.author[cs.msg]
    ok = other & (tree[cs.publish] >= 0) & (tree[cs.msg] >= 0)
    same_tree = tree[cs.publish] == tree[cs.msg]
    okq = ok & (q[cs.publish] >= 0) & (q[cs.msg] >= 0)
    same_q = q[cs.publish] == q[cs.msg]
    cross = okq & ~same_q
    fmt = lambda t: {"log_odds": round(t[0], 2), "se": round(t[1], 2)}  # noqa: E731
    out["messages"] = {
        "citations_covered_by_choice_sets": round(cs.covered, 2), "candidates": int(ok.sum()), "cited": int((ok & cs.cited).sum()),
        "same_family": {**fmt(mantel_haenszel(cs.publish[ok], same_tree[ok], cs.cited[ok])),
                        "share_of_candidates": round(float(same_tree[ok].mean()), 3), "share_of_cited": round(float(same_tree[ok & cs.cited].mean()), 3)},
        "same_question": fmt(mantel_haenszel(cs.publish[okq], same_q[okq], cs.cited[okq])),
        "same_family_other_question": {**fmt(mantel_haenszel(cs.publish[cross], same_tree[cross], cs.cited[cross])), "cited": int((cross & cs.cited).sum())},
    }

    # 4. curation
    w = within(run, "claim")
    judged = run.judged()[cs.msg] & (q[cs.msg] >= 0)
    strata = cs.publish.astype(np.int64) * (int(q.max()) + 2) + q[cs.msg]
    out["curation"] = {**{k: round(v, 2) for k, v in w.items()}, "right_over_wrong_within_question": fmt(mantel_haenszel(strata[judged], run.right[cs.msg][judged], cs.cited[judged]))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", type=Path, help="PhantomWiki experiment folders")
    ap.add_argument("--sim", type=int, default=500)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [one_run(e, args.sim) for e in inventory(None, [], args.runs)]
    (args.out / "pw_structure.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"\n{r['arm']} seed {r['seed']} ({r['model']}, N = {r['n']}, {r['n_messages']} messages, {r['final_answers']} of them final answers)")
        for part in ("start", "agents", "messages", "curation"):
            print(f"  {part}: {json.dumps(r[part])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
