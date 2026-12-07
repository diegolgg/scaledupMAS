"""Can a message's citations tell right from wrong, and does that improve with N?

The paper's claim is that peer citations are a proxy for quality that improves as the store grows. Two things have
to hold for a message's own citations to carry that signal, and both are read here from the tables of
`scripts/analysis/crosstask.py`, with runs (seeds) as the units:

1. The vote budget. With at most k = 8 results a search, the number of other agents a message is shown to is bounded
   by reading, not by N. Per run: messages per agent, the mean and median number of search slots a message gets from
   other agents, the mean and median number of distinct other agents it is shown to (`audience`), citations from other
   agents per message, and the share of messages no other agent ever cites.
2. Discrimination. Within a kind of message (reports or digests, local facts or combined claims, answers or facts),
   the probability that a right message has more citations from other agents than a wrong one, ties counted half
   (the area under the ROC curve, AUC; 0.5 = citations carry nothing). Messages are compared within the fifth of the
   run they arrived in, since older messages have had longer to be cited, and the fifths are pooled with weights
   n_right * n_wrong (the van Elteren form of the Mann-Whitney test). Final-answer messages are left out. The same is
   given for search slots and audience, which says whether search shows right messages more.

    PYTHONPATH=src .venv/bin/python scripts/analysis/vote_budget.py --tables out/crosstask --out out/votes

It writes OUT/budget.csv (by task, arm, case and N) and OUT/auc_runs.csv and OUT/auc.csv (by kind as well).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

BUDGET = ["messages_per_agent", "showings_per_message", "showings_median", "audience_per_message", "audience_median",
          "cross_citations_per_message", "share_never_shown", "share_never_cited"]
KEY = ["task", "arm", "case", "model", "n", "seed", "run"]


def auc(x1: np.ndarray, x0: np.ndarray) -> tuple[float, float]:
    """P(x1 > x0) + P(x1 = x0) / 2, and its weight n1 * n0."""
    if len(x1) == 0 or len(x0) == 0:
        return float("nan"), 0.0
    rk = rankdata(np.concatenate([x1, x0]))
    u = rk[: len(x1)].sum() - len(x1) * (len(x1) + 1) / 2
    return float(u / (len(x1) * len(x0))), float(len(x1) * len(x0))


def auc_rows(messages: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    m = messages[(messages.final == 0) & messages.right.notna() & messages.kind.notna()]
    rows = []
    for kv, g in m.groupby(KEY):
        q = np.minimum((g.step / g.steps * bins).astype(int), bins - 1)
        for kind, gk in g.groupby("kind"):
            qk = q.loc[gk.index]
            for var in ("d_cross", "e_search", "audience"):
                num = den = 0.0
                for b in range(bins):
                    gb = gk[qk == b]
                    a, w = auc(gb[gb.right == 1][var].to_numpy(), gb[gb.right == 0][var].to_numpy())
                    if w > 0:
                        num, den = num + a * w, den + w
                if den > 0:
                    rows.append({**dict(zip(KEY, kv)), "kind": kind, "var": var, "auc": num / den,
                                 "n_right": int((gk.right == 1).sum()), "n_wrong": int((gk.right == 0).sum())})
    return pd.DataFrame(rows)


def pooled(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    def se(x: pd.Series) -> float:
        return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")

    return d.groupby(by).agg(runs=("auc", "size"), auc=("auc", "mean"), se=("auc", se), wrong_per_run=("n_wrong", "mean")).round(3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    runs = pd.read_csv(args.tables / "runs.csv")
    messages = pd.read_csv(args.tables / "messages.csv", low_memory=False)
    messages["right"] = pd.to_numeric(messages["right"], errors="coerce")

    budget = runs.groupby(["task", "arm", "case", "n"])[BUDGET].mean().round(2)
    budget.insert(0, "runs", runs.groupby(["task", "arm", "case", "n"]).size())
    budget.to_csv(args.out / "budget.csv")
    print("The vote budget, mean over runs")
    print(budget[budget.index.get_level_values("task") != "silo"].to_string())
    silo = runs[(runs.task == "silo") & runs.case.isin(["I-01", "I-03", "II-11"]) & (runs.n >= 10)]
    s = silo.groupby(["arm", "n"])[BUDGET].mean().round(2)
    s.insert(0, "runs", silo.groupby(["arm", "n"]).size())
    print("\nSilo-Bench, cases I-01, I-03 and II-11, which every model has at every size")
    print(s.to_string())

    a = auc_rows(messages)
    a.to_csv(args.out / "auc_runs.csv", index=False)
    cite = a[a["var"] == "d_cross"]
    table = pooled(cite, ["task", "arm", "kind", "n"])
    pooled(a, ["task", "arm", "kind", "n", "var"]).to_csv(args.out / "auc.csv")
    print("\nAUC of citations from other agents, right over wrong within a kind, mean (s.e.) over runs")
    print(table[(table.index.get_level_values("task") == "audit")].to_string())
    five = cite[(cite.task == "silo") & cite.case.isin(["I-01", "I-03", "II-11", "III-21", "III-23"]) & (cite.n >= 10)]
    print("\nSilo-Bench, the five labelled cases without II-17")
    print(pooled(five, ["arm", "kind", "n"]).to_string())
    print("\nPhantomWiki, per run")
    print(cite[cite.task == "pw"][["arm", "seed", "kind", "auc", "n_right", "n_wrong"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
