"""Does citing help the citer? Agents' own reading and citing against their own final correctness (T28).

On Silo-Bench every agent may submit a final answer, judged right or wrong (eval.json, evaluation.per_agent). We compare
the agents of one run with each other, so the task, case, N, model and store are held fixed. For each agent that
submitted, measured up to its submission:

  shown          distinct messages by other agents that its searches and visits showed it (log 1 + k);
  searches       its searches (log 1 + k);
  cited          distinct messages by other agents it cited, over all its publishes and its answer (log 1 + k);
  authors        distinct other agents it cited (log 1 + k);
  chain          size of its answer's evidence chain: every message its answer reaches through citations (log 1 + k);
  cited by       citations its own messages had received from others (log 1 + k);
  step           the step at which it submitted;
  copies right / copies wrong   its answer states the same value as a combined claim by another agent that it cites,
                 and that claim is right / wrong. This channel is mechanical (copying a right answer makes you right),
                 so it is reported apart from the rest.

Two summaries: the within-run AUC of each measure (right vs wrong submitters of the same run, pooled over runs, interval
by bootstrap over runs), and a conditional logistic regression with the run as the stratum (all measures together,
standardised), without and with the copying terms. Runs in which every submitter was right, or every one wrong, carry no
information and drop out. All associations: agents choose how much to read and cite, and an agent that is stuck may read
more, so none of this says that reading more would make an agent right.

The audit counterpart: an agent "succeeds" if it authors at least one right report; same measures, same design.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/citing_helps.py
"""
from __future__ import annotations

import csv
import json
import re
import warnings
from collections import defaultdict

import numpy as np

from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig
from citation_choice import clogit, ops
from error_origin import norm

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(28)
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_hydrogen_medium": "hydrogen",
        "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}
AUDIT = [("qwen_sd", 64), ("opus_sd", 64), ("hydrogen_sd", 64)]
FEATS = ["shown", "searches", "cited", "authors", "chain", "cited_by", "step"]
COPY = ["copies_right", "copies_wrong"]
JOINT = ["shown", "cited", "chain", "cited_by", "step"]  # searches and authors are near-duplicates of shown and cited
MIN_WRONG = 20


def agent_rows(path, task):
    rec = load_run(path)
    msgs = sorted(rec.messages, key=lambda m: m["seq"])
    by = {m["msg_id"]: m for m in msgs}
    if task == "silo":
        ev = json.load(open(path / "eval.json", encoding="utf-8"))["evaluation"].get("per_agent", {})
        final = {}
        for m in msgs:
            if m.get("is_final_answer") and m["author"] not in final:
                final[m["author"]] = m
        agents = {a: (bool(ev.get(f"agent_{a}", {}).get("correct")), m["seq"], m) for a, m in final.items()
                  if ev.get(f"agent_{a}", {}).get("submitted")}
    else:
        right = defaultdict(bool)
        last = {}
        for m in msgs:
            last[m["author"]] = m["seq"]
            if m["labels"].get("claim") == "report":
                right[m["author"]] = True
        agents = {a: (right[a], s, None) for a, s in last.items()}
    shown, nsearch = defaultdict(lambda: defaultdict(int)), defaultdict(list)
    for d in ops(path):
        if d.get("op") in ("search", "visit") and d.get("shown"):
            for j in d["shown"]:
                shown[d["agent"]][j] = min(shown[d["agent"]].get(j, 1 << 60), d["seq"])
            if d["op"] == "search":
                nsearch[d["agent"]].append(d["seq"])
    rows = []
    for a, (ok, s, fin) in agents.items():
        mine = [m for m in msgs if m["author"] == a and m["seq"] <= s]
        cited = {r for m in mine for r in msg_refs(m) if r in by and by[r]["author"] != a}
        cited_by = sum(1 for m in msgs if m["seq"] < s and m["author"] != a
                       for r in msg_refs(m) if r in by and by[r]["author"] == a)
        seen = {j for j, t in shown[a].items() if t < s and j in by and by[j]["author"] != a}
        # evidence chain of the final message (silo) or of all its messages (audit)
        stack = [r for m in ([fin] if fin is not None else mine) for r in msg_refs(m) if r in by]
        chain = set()
        while stack:
            r = stack.pop()
            if r in chain:
                continue
            chain.add(r)
            stack += [x for x in msg_refs(by[r]) if x in by]
        f = dict(shown=np.log1p(len(seen)), searches=np.log1p(sum(t < s for t in nsearch[a])),
                 cited=np.log1p(len(cited)), authors=np.log1p(len({by[r]["author"] for r in cited})),
                 chain=np.log1p(len(chain)), cited_by=np.log1p(cited_by),
                 step=float((fin or mine[-1])["step"]) if (fin or mine) else 0.0)
        if fin is not None:
            v = norm(fin["labels"].get("claim"))
            src = [by[r] for r in msg_refs(fin) if r in by and by[r]["author"] != a
                   and by[r]["labels"].get("domain") == "combined" and norm(by[r]["labels"].get("claim")) == v]
            f["copies_right"] = float(any(x["labels"].get("right") is True for x in src))
            f["copies_wrong"] = float(any(x["labels"].get("right") is False for x in src))
        rows.append((str(path), a, int(ok), f))
    return rows


def within_auc(rows, feat, idx=None):
    """Pooled within-run AUC (ties count half) and number of informative runs."""
    by = defaultdict(list)
    for r in rows:
        by[r[0]].append(r)
    runs = [k for k, v in by.items() if 0 < sum(x[2] for x in v) < len(v)]
    if idx is not None:
        runs = [runs[i] for i in idx]
    num = den = 0.0
    for k in runs:
        pos = np.array([x[3][feat] for x in by[k] if x[2]])
        neg = np.array([x[3][feat] for x in by[k] if not x[2]])
        d = pos[:, None] - neg[None, :]
        num += (d > 0).sum() + 0.5 * (d == 0).sum()
        den += d.size
    return (num / den if den else np.nan), len(runs)


def auc_ci(rows, feat):
    a, n = within_auc(rows, feat)
    if n < 2:
        return a, n, np.nan, np.nan
    bs = [within_auc(rows, feat, RNG.integers(0, n, n))[0] for _ in range(1000)]
    return a, n, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)


def clogit_fit(rows, feats):
    by = defaultdict(list)
    for r in rows:
        by[r[0]].append(r)
    keep = [r for v in by.values() if 0 < sum(x[2] for x in v) < len(v) for r in v]
    ids = {}
    g = np.array([ids.setdefault(r[0], len(ids)) for r in keep])
    y = np.array([r[2] for r in keep], float)
    X = np.array([[r[3].get(f, 0.0) for f in feats] for r in keep], float)
    ok = X.std(0) > 0
    feats = [f for f, k in zip(feats, ok) if k]
    X = X[:, ok]
    cont = [i for i in range(X.shape[1]) if len(np.unique(X[:, i])) > 2]
    X[:, cont] = (X[:, cont] - X[:, cont].mean(0)) / X[:, cont].std(0)
    b, se, _ = clogit(X, y, g)
    return dict(zip(feats, zip(b, se)))


def main():
    import matplotlib.pyplot as plt
    out, plot = [], []
    print("Does citing help the citer? Agents' own reading and citing vs their own final correctness, within runs")
    groups = []
    for exp, mdl in SILO.items():
        rows = []
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if mt and int(mt.group(2)) in (20, 50, 100) and (d / "eval.json").exists():
                rows += agent_rows(d, "silo")
        groups.append((f"Silo-Bench {MODEL_NAME[mdl]}", mdl, "silo", rows))
    for arm, N in AUDIT:
        rows = []
        for ref in audit_runs([arm], n=N):
            rows += agent_rows(ref.path, "audit")
        groups.append((f"audit {MODEL_NAME[arm.split('_')[0]]} N={N}", arm.split("_")[0], "audit", rows))
    for name, mdl, task, rows in groups:
        if not rows:
            continue
        n_ok = sum(r[2] for r in rows)
        print(f"\n  {name}: {len(rows)} agents, {n_ok} right ({n_ok / len(rows):.0%})")
        if len(rows) - n_ok < MIN_WRONG or within_auc(rows, "step")[1] == 0:
            print("    too few wrong agents, or no run with both right and wrong agents: not analysed")
            continue
        feats = FEATS + (COPY if task == "silo" else [])
        res = dict(group=name, task=task, agents=len(rows), right=n_ok)
        aucs = {}
        for f in feats:
            a, n, lo, hi = auc_ci(rows, f)
            aucs[f] = (a, lo, hi)
            res[f"auc_{f}"], res[f"auc_{f}_lo"], res[f"auc_{f}_hi"] = a, lo, hi
            res["informative_runs"] = n
        print(f"    within-run AUC, right vs wrong agents ({res['informative_runs']} runs with both): "
              + ", ".join(f"{f} {a:.2f} [{lo:.2f}, {hi:.2f}]" for f, (a, lo, hi) in aucs.items()))
        try:
            fz = clogit_fit(rows, JOINT)
            print("    conditional logit, run as stratum, standardised (log odds, s.e.): "
                  + ", ".join(f"{f} {b:+.2f} ({s:.2f})" for f, (b, s) in fz.items()))
            for f, (b, s) in fz.items():
                res[f"clogit_{f}"], res[f"clogit_{f}_se"] = b, s
            if task == "silo":
                fz2 = clogit_fit(rows, JOINT + COPY)
                print("    ... adding the copying terms: "
                      + ", ".join(f"{f} {b:+.2f} ({s:.2f})" for f, (b, s) in fz2.items()))
                for f, (b, s) in fz2.items():
                    res[f"clogit_copy_{f}"], res[f"clogit_copy_{f}_se"] = b, s
                cr = [r for r in rows if r[3]["copies_right"]]
                cw = [r for r in rows if r[3]["copies_wrong"] and not r[3]["copies_right"]]
                nc = [r for r in rows if not r[3]["copies_right"] and not r[3]["copies_wrong"]]
                print(f"    answers that repeat a cited right combined claim: {len(cr) / len(rows):.0%} of agents, "
                      f"{np.mean([r[2] for r in cr]) if cr else np.nan:.0%} right; repeat a wrong one: "
                      f"{len(cw) / len(rows):.0%}, {np.mean([r[2] for r in cw]) if cw else np.nan:.0%} right; neither: "
                      f"{len(nc) / len(rows):.0%}, {np.mean([r[2] for r in nc]) if nc else np.nan:.0%} right")
                res.update(share_copies_right=len(cr) / len(rows), share_copies_wrong=len(cw) / len(rows))
                parts = []
                for f in ("shown", "cited", "chain", "cited_by", "step"):
                    a, n, lo, hi = auc_ci(nc, f)
                    res[f"auc_own_{f}"], res[f"auc_own_{f}_lo"], res[f"auc_own_{f}_hi"] = a, lo, hi
                    parts.append(f"{f} {a:.2f} [{lo:.2f}, {hi:.2f}]")
                print(f"    agents whose answer repeats no cited combined claim ({n} runs with both): within-run AUC "
                      + ", ".join(parts))
        except Exception as e:
            print(f"    conditional logit failed: {e}")
        out.append(res)
        plot.append((name, mdl, task, aucs))
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(OUT / "citing_helps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)
    fig, ax = plt.subplots(figsize=(13, 4.4))
    feats = FEATS + COPY
    width = 0.8 / len(plot)
    for i, (name, mdl, task, aucs) in enumerate(plot):
        xs, ys, lo, hi = [], [], [], []
        for k, f in enumerate(feats):
            if f in aucs:
                a, l, h = aucs[f]
                xs.append(k + (i - len(plot) / 2 + 0.5) * width)
                ys.append(a)
                lo.append(a - l if np.isfinite(l) else 0)
                hi.append(h - a if np.isfinite(h) else 0)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o" if task == "silo" else "s", ms=4, lw=0.8,
                    color=MODEL_COLOR[mdl], mfc="white" if task == "audit" else MODEL_COLOR[mdl], label=name)
    ax.axhline(0.5, color="grey", lw=0.6)
    ax.set_xticks(range(len(feats)), [f.replace("_", " ") for f in feats], fontsize=8)
    ax.set_ylabel("within-run AUC: right vs wrong agents")
    ax.set_title("Is an agent's own reading and citing associated with its own correctness? (filled: Silo-Bench "
                 "final answers; open: audit, authored a right report)", fontsize=9)
    ax.legend(fontsize=6, ncol=4)
    fig.tight_layout()
    savefig(fig, "a28_citing_helps")


if __name__ == "__main__":
    main()
