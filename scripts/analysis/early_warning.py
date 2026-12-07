"""Early warning: can the first part of a run's network predict how the run ends? (T29).

Unit: a run. Outcome: Silo-Bench, the share of agents whose final answer is right (evaluation.success_rate); audit, the
share of planted pairs found (evaluation.found_exact; placebo runs left out). Most of the variation in outcomes is the
setting (model, case, N, store design), which is known before a run starts. So every prediction is judged against a
baseline that already knows it: the mean outcome of the other runs of the same setting (falling back to the same
experiment or arm, then to everything). The question is whether the early network adds to that.

Early features, from messages and operations in the first f of the run's steps (f = 10, 20, 30, 50%):

  label-free   messages per agent; share of agents that published; references per message; share of messages that
               cite another message; Gini of in-degree; share of agents cited by someone; searches per agent; and, on
               Silo-Bench, the share of combined claims and the agreement among combined claims (share stating the
               most common value); on the audit, reports per agent;
  oracle       needs the truth labels, so it is not available to a live store: Silo-Bench, the share of judged messages
               that are wrong and the share of combined claims that are right; audit, the share of pairs already found
               by a right report and the share of reports that are false.

Model: ridge regression on the standardised features, fitted to the outcome minus the setting baseline (penalty chosen
by inner cross-validation), scored by 10-fold cross-validation repeated 20 times. Reported: R^2 of the baseline alone,
and the share of the baseline's remaining error removed by the early features ("within-setting R^2"; 0 means no help,
negative means worse than the baseline). Single features: rank correlation with the within-setting outcome
(outcome minus the setting mean), runs in settings with at least two runs.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/early_warning.py
"""
from __future__ import annotations

import csv
import json
import re
import warnings
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

from run_data import HUB, OUT, audit_runs, gini, load_run, msg_refs, savefig
from citation_choice import ops
from error_origin import norm

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(29)
FRACS = [0.1, 0.2, 0.3, 0.5]
SILO_EXPS = ["silo_qwen27b_medium", "silo_qwen27b", "silo_qwen27b_medium_alpha0", "silo_opus_medium",
             "silo_hydrogen_medium", "silo_gptoss", "silo_qwen"]
FREE = ["msgs_per_agent", "publish_share", "refs_per_msg", "frac_citing", "indeg_gini", "cited_share",
        "searches_per_agent"]
FREE_SILO = FREE + ["frac_combined", "agreement"]
FREE_AUDIT = FREE + ["reports_per_agent"]
ORACLE_SILO = ["wrong_share", "combined_right_share"]
ORACLE_AUDIT = ["found_so_far", "false_report_share"]


def features(path, task, n_agents, steps, frac, pairs=None):
    rec = load_run(path)
    cut = frac * steps
    msgs = [m for m in rec.messages if m["step"] <= cut]
    ids = {m["msg_id"] for m in msgs}
    author = {m["msg_id"]: m["author"] for m in msgs}
    indeg = Counter()
    nref, citing = [], 0
    for m in msgs:
        rs = [r for r in msg_refs(m) if r in ids]
        nref.append(len(rs))
        citing += bool(rs)
        for r in rs:
            indeg[r] += 1
    nm = max(1, len(msgs))
    searches = sum(1 for d in ops(path) if d.get("op") == "search" and d.get("step", 1 << 30) <= cut)
    f = dict(msgs_per_agent=len(msgs) / n_agents, publish_share=len({m["author"] for m in msgs}) / n_agents,
             refs_per_msg=float(np.mean(nref)) if nref else 0.0, frac_citing=citing / nm,
             indeg_gini=float(np.nan_to_num(gini(np.array([indeg[m["msg_id"]] for m in msgs], float))))
             if len(msgs) > 1 and indeg else 0.0,
             cited_share=len({author[r] for r in indeg}) / n_agents, searches_per_agent=searches / n_agents)
    labs = [m["labels"] for m in msgs]
    if task == "silo":
        comb = [l for l in labs if l.get("domain") == "combined"]
        f["frac_combined"] = len(comb) / nm
        vals = Counter(norm(l.get("claim")) for l in comb)
        f["agreement"] = vals.most_common(1)[0][1] / len(comb) if comb else 0.0
        judged = [l["right"] for l in labs if l.get("right") is not None]
        f["wrong_share"] = float(np.mean([not r for r in judged])) if judged else 0.0
        cj = [l["right"] for l in comb if l.get("right") is not None]
        f["combined_right_share"] = float(np.mean(cj)) if cj else 0.0
    else:
        reps = [l for l in labs if l.get("claim") in ("report", "report_edited", "false_report")]
        f["reports_per_agent"] = len(reps) / n_agents
        found = {l.get("domain") for l in reps if l.get("claim") == "report"}
        f["found_so_far"] = len(found) / max(1, pairs)
        f["false_report_share"] = (sum(l.get("claim") == "false_report" for l in reps) / len(reps)) if reps else 0.0
    return f


def collect():
    data = {"silo": [], "audit": []}
    for exp in SILO_EXPS:
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if not mt or not (d / "eval.json").exists():
                continue
            e = json.load(open(d / "eval.json", encoding="utf-8"))
            ev = e["evaluation"]
            if ev.get("success_rate") is None:
                continue
            N = int(mt.group(2))
            fs = {fr: features(d, "silo", N, e.get("steps") or 30, fr) for fr in FRACS}
            data["silo"].append(dict(y=float(ev["success_rate"]), cell=f"{exp}|{mt.group(1)}|{N}", group=exp, fs=fs,
                                     run=d.name))
    for ref in audit_runs():
        if "placebo" in ref.arm:
            continue
        e = json.load(open(ref.path / "eval.json", encoding="utf-8"))
        ev = e["evaluation"]
        if ev.get("placebo") or not ev.get("num_pairs"):
            continue
        rec = load_run(ref.path)
        steps = e.get("steps") or max(m["step"] for m in rec.messages)
        fs = {fr: features(ref.path, "audit", ref.n, steps, fr, ev["num_pairs"]) for fr in FRACS}
        data["audit"].append(dict(y=float(ev["found_exact"]), cell=f"{ref.arm}|{ref.n}", group=ref.arm, fs=fs,
                                  run=ref.label))
    return data


def baseline(train, test_rows):
    by_cell, by_group = defaultdict(list), defaultdict(list)
    for r in train:
        by_cell[r["cell"]].append(r["y"])
        by_group[r["group"]].append(r["y"])
    g = np.mean([r["y"] for r in train])
    return np.array([np.mean(by_cell[r["cell"]]) if by_cell[r["cell"]] else
                     (np.mean(by_group[r["group"]]) if by_group[r["group"]] else g) for r in test_rows])


def cv(rows, feats, frac, reps=20):
    y = np.array([r["y"] for r in rows])
    X = np.nan_to_num(np.array([[r["fs"][frac][f] for f in feats] for r in rows], float))
    sse_b = sse_f = sst = 0.0
    for rep in range(reps):
        for tr, te in KFold(10, shuffle=True, random_state=rep).split(X):
            trr = [rows[i] for i in tr]
            # baseline for training rows: leave-one-out within the training fold
            btr = np.array([baseline([trr[j] for j in range(len(trr)) if j != k], [trr[k]])[0] for k in range(len(trr))])
            bte = baseline(trr, [rows[i] for i in te])
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X[tr] - mu) / sd, y[tr] - btr)
            pred = bte + m.predict((X[te] - mu) / sd)
            sse_b += ((y[te] - bte) ** 2).sum()
            sse_f += ((y[te] - pred) ** 2).sum()
            sst += ((y[te] - y[tr].mean()) ** 2).sum()
    return 1 - sse_b / sst, 1 - sse_f / sse_b


def single(rows, feats, frac):
    by = defaultdict(list)
    for r in rows:
        by[r["cell"]].append(r)
    keep = [r for v in by.values() if len(v) >= 2 for r in v]
    res = {}
    for f in feats:
        ys, xs = [], []
        for v in by.values():
            if len(v) < 2:
                continue
            ym = np.mean([r["y"] for r in v])
            xm = np.mean([r["fs"][frac][f] for r in v])
            ys += [r["y"] - ym for r in v]
            xs += [r["fs"][frac][f] - xm for r in v]
        rho = spearmanr(xs, ys)[0] if np.std(xs) > 0 else np.nan
        bs = []
        cells = [v for v in by.values() if len(v) >= 2]
        for _ in range(500):
            pick = [cells[i] for i in RNG.integers(0, len(cells), len(cells))]
            yy, xx = [], []
            for v in pick:
                ym = np.mean([r["y"] for r in v])
                xm = np.mean([r["fs"][frac][f] for r in v])
                yy += [r["y"] - ym for r in v]
                xx += [r["fs"][frac][f] - xm for r in v]
            bs.append(spearmanr(xx, yy)[0] if np.std(xx) > 0 else np.nan)
        res[f] = (rho, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5))
    return res, len(keep), len([v for v in by.values() if len(v) >= 2])


def main():
    import matplotlib.pyplot as plt
    import pickle
    cache = OUT / "early_warning_features.pkl"
    if cache.exists():
        data = pickle.load(open(cache, "rb"))
    else:
        data = collect()
        pickle.dump(data, open(cache, "wb"))
    out, curves = [], {}
    print("Early warning: does the early network predict how a run ends, beyond its setting?")
    for task, free, oracle in (("silo", FREE_SILO, ORACLE_SILO), ("audit", FREE_AUDIT, ORACLE_AUDIT)):
        rows = data[task]
        cells = Counter(r["cell"] for r in rows)
        print(f"\n{'Silo-Bench' if task == 'silo' else 'Audit'}: {len(rows)} runs in {len(cells)} settings "
              f"({sum(1 for c in cells.values() if c >= 2)} with at least two runs); outcome mean "
              f"{np.mean([r['y'] for r in rows]):.2f}, s.d. {np.std([r['y'] for r in rows]):.2f}")
        for frac in FRACS:
            r2b, wf = cv(rows, free, frac)
            _, wo = cv(rows, free + oracle, frac)
            print(f"  first {frac:.0%} of steps: baseline (setting mean) R^2 {r2b:.2f}; within-setting R^2 with "
                  f"label-free features {wf:+.2f}, adding oracle features {wo:+.2f}")
            out.append(dict(task=task, frac=frac, baseline_r2=r2b, within_free=wf, within_oracle=wo, runs=len(rows)))
            curves.setdefault(task, []).append((frac, wf, wo))
        res, n, nc = single(rows, free + oracle, 0.2)
        print(f"  single features at 20%, rank correlation with the within-setting outcome ({n} runs in {nc} settings):")
        for f, (rho, lo, hi) in sorted(res.items(), key=lambda kv: -abs(np.nan_to_num(kv[1][0]))):
            tag = " (oracle)" if f in oracle else ""
            print(f"    {f}{tag}: {rho:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            out.append(dict(task=task, frac=0.2, feature=f, rho=rho, lo=lo, hi=hi))
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(OUT / "early_warning.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(out)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, task in zip(axes, ("silo", "audit")):
        c = curves[task]
        ax.plot([100 * x[0] for x in c], [x[1] for x in c], "o-", label="label-free early features")
        ax.plot([100 * x[0] for x in c], [x[2] for x in c], "s--", label="+ oracle (truth labels)")
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_xlabel("share of the run observed (% of steps)")
        ax.set_ylabel("within-setting R² (cross-validated)")
        ax.set_title(f"{'Silo-Bench: share of agents right' if task == 'silo' else 'Audit: share of pairs found'}",
                     fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "a29_early_warning")


if __name__ == "__main__":
    main()
