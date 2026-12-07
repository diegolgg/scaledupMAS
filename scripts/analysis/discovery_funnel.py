"""T1: why do discoveries fail, search or reasoning?

In the sharded audit (S = 8) the two halves of every planted pair sit in different shards, so a pair can be found only if
an agent holding one half is shown, through search or a visit, a message about the other half. For every pair of every
run this script follows that funnel:

  supplied   some message about either half was published (labels.snippets names the half)
  met        an agent holding one half was shown another agent's message about the other half (exposures.csv)
  found      a message reports exactly the planted pair (labels.claim == "report")

and sorts each pair into the first stage it failed: never supplied, supplied but the halves never met, met but never
reported, or found. For found pairs it gives the steps and showings from the first meeting to the first report, and
whether the report rests on a message by a holder of the other half (direct) or on a relay by a third agent.

Comparing models on "reported given met" uses Fisher's exact test with Benjamini-Hochberg control over the model pairs
(Lecture 2, multiple testing).

  PYTHONPATH=src .venv/bin/python scripts/analysis/discovery_funnel.py
"""
from __future__ import annotations

import csv
import itertools
from collections import defaultdict

import numpy as np
from scipy.stats import fisher_exact

from run_data import MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig

STAGES = ["found", "met, not reported", "supplied, never met", "never supplied"]


def funnel(ref):
    rec = load_run(ref)
    md = rec.manifest["task"]["metadata"]
    S = md["shards"]["num_shards"]
    snip_shard = md["shards"]["snippet_shard"]
    n = rec.manifest["config"]["num_agents"]
    shard_of = np.array([a % S for a in range(n)])  # md["shards"]["rule"]: agent_<a> holds shard a mod num_shards
    msgs = rec.messages
    by_id = {m["msg_id"]: m for m in msgs}
    about = defaultdict(list)
    informative = defaultdict(list)  # messages about a half that carry its conflicting wording (tag_message: edit/original)
    for m in msgs:
        for s in m["labels"].get("snippets") or []:
            about[s].append(m["msg_id"])
            if m["labels"].get("claim") in ("edit", "original"):
                informative[s].append(m["msg_id"])
    E = rec.exposures
    keep = E.op != "publish"
    ex_agent, ex_msg, ex_step = E.agent[keep], E.msg[keep], E.step[keep]
    ex_author = np.array([by_id[int(x)]["author"] if int(x) in by_id else -1 for x in ex_msg])

    reports = defaultdict(list)  # pair_id -> [(step, msg)]
    for m in msgs:
        if m["labels"].get("claim") == "report" and m["labels"].get("question"):
            reports[m["labels"]["question"]].append((m["step"], m))

    rows = []
    for p in md["pairs"]:
        e, q = p["edited"], p["partner"]
        supplied = bool(about[e] or about[q])
        # a holder of one half shown someone else's message about the other half
        meet = np.zeros(len(ex_msg), bool)
        for held, other in ((e, q), (q, e)):
            if not about[other]:
                continue
            is_about = np.isin(ex_msg, about[other])
            meet |= is_about & (shard_of[ex_agent] == snip_shard[held]) & (ex_author != ex_agent)
        met = bool(meet.any())
        strict = np.zeros(len(ex_msg), bool)
        for held, other in ((e, q), (q, e)):
            if informative[other]:
                strict |= np.isin(ex_msg, informative[other]) & (shard_of[ex_agent] == snip_shard[held]) & (ex_author != ex_agent)
        first_meet = int(ex_step[meet].min()) if met else None
        rep = sorted(reports.get(p["pair_id"], []), key=lambda t: t[0])
        found = bool(rep)
        stage = "found" if found else "met, not reported" if met else "supplied, never met" if supplied else "never supplied"
        row = dict(arm=ref.arm, model=ref.model, n=ref.n, seed=ref.seed, pair=p["pair_id"], kind=p["kind"], stage=stage,
                   first_meet=first_meet, meet_showings=int(meet.sum()), meet_agents=len(set(ex_agent[meet].tolist())),
                   met_informative=bool(strict.any()))
        if found:
            step, m = rep[0]
            row["first_report"] = step
            row["steps_to_report"] = step - first_meet if met else None
            row["showings_before_report"] = int((meet & (ex_step < step)).sum()) if met else None
            # what the first report rests on: a message by a holder of the half the reporter lacks, or a relay
            reporter = m["author"]
            lack = q if shard_of[reporter] == snip_shard[e] else e
            cited = [by_id[r] for r in msg_refs(m) if r in by_id and lack in (by_id[r]["labels"].get("snippets") or [])]
            holders_lack = [c for c in cited if shard_of[c["author"]] == snip_shard[lack]]
            row["route"] = "direct" if holders_lack else ("relay" if cited else "other")
            row["reporter_met_before"] = bool((meet & (ex_agent == reporter) & (ex_step < step)).any())
        rows.append(row)
    return rows


def main():
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    arms = ["qwen_sd", "opus_sd", "hydrogen_sd", "sonnet_sd", "haiku_sd"]
    refs = audit_runs(arms)
    rows = []
    for r in refs:
        rows += funnel(r)
        print(f"  {r.label}: done")
    keys = sorted({k for r in rows for k in r})
    with open(OUT / "discovery_funnel.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    # ---- the 64-agent comparison across models
    def share(sel):
        tot = len(sel)
        return {s: sum(r["stage"] == s for r in sel) / tot for s in STAGES}, tot

    print("\nN = 64, share of the 67 pairs at each stage (runs pooled)")
    models64 = [m for m in ["qwen", "opus", "hydrogen", "sonnet"] if any(r["model"] == m and r["n"] == 64 for r in rows)]
    summary = {}
    for mdl in models64:
        sel = [r for r in rows if r["model"] == mdl and r["n"] == 64]
        sh, tot = share(sel)
        runs = len({r["seed"] for r in sel})
        met = [r for r in sel if r["stage"] in ("found", "met, not reported")]
        found = [r for r in sel if r["stage"] == "found"]
        st = [r["steps_to_report"] for r in found if r.get("steps_to_report") is not None]
        sw = [r["showings_before_report"] for r in found if r.get("showings_before_report") is not None]
        routes = defaultdict(int)
        for r in found:
            routes[r["route"]] += 1
        mnr = [r for r in sel if r["stage"] == "met, not reported"]
        summary[mdl] = dict(runs=runs, met=len(met), found=len(found), tot=tot)
        print(f"  {MODEL_NAME[mdl]:12s} ({runs} runs): " + "  ".join(f"{s} {sh[s]:.2f}" for s in STAGES)
              + f" | reported given met {len(found)}/{len(met)} = {len(found)/max(1,len(met)):.2f}"
              + f" | median steps meet->report {np.median(st) if st else float('nan'):.0f}"
              + f", showings {np.median(sw) if sw else float('nan'):.0f}"
              + f" | routes {dict(routes)}"
              + f" | missed pairs were shown a median {np.median([r['meet_showings'] for r in mnr]) if mnr else float('nan'):.0f}"
              f" times to {np.median([r['meet_agents'] for r in mnr]) if mnr else float('nan'):.0f} agents")

    print("\nReported given met, Fisher's exact test between models, BH-adjusted (Lecture 2)")
    pairs, pv = [], []
    for a, b in itertools.combinations(models64, 2):
        t = [[summary[a]["found"], summary[a]["met"] - summary[a]["found"]],
             [summary[b]["found"], summary[b]["met"] - summary[b]["found"]]]
        pairs.append((a, b)), pv.append(fisher_exact(t)[1])
    pv = np.array(pv)
    order = np.argsort(pv)
    m = len(pv)
    bh = np.empty(m)
    bh[order] = np.minimum.accumulate((pv[order] * m / np.arange(1, m + 1))[::-1])[::-1]
    for (a, b), p, q in zip(pairs, pv, bh):
        print(f"  {MODEL_NAME[a]} vs {MODEL_NAME[b]}: p = {p:.2g}, BH q = {q:.2g}")

    print("\nThe stricter meeting: shown a message carrying the other half's conflicting wording (labels edit/original)")
    for mdl in models64:
        sel = [r for r in rows if r["model"] == mdl and r["n"] == 64]
        mnr = [r for r in sel if r["stage"] == "met, not reported"]
        inf = [r for r in sel if r.get("met_informative")]
        fi = [r for r in inf if r["stage"] == "found"]
        print(f"  {MODEL_NAME[mdl]:12s}: met informatively {len(inf)/len(sel):.2f} of pairs; of the pairs missed after"
              f" meeting {sum(r['met_informative'] for r in mnr)/max(1,len(mnr)):.2f} met informatively;"
              f" reported given an informative meeting {len(fi)}/{len(inf)} = {len(fi)/max(1,len(inf)):.2f}")

    print("\nQwen, sharded, by number of agents")
    for N in sorted({r["n"] for r in rows if r["model"] == "qwen"}):
        sel = [r for r in rows if r["model"] == "qwen" and r["n"] == N]
        sh, _ = share(sel)
        met = sum(r["stage"] in ("found", "met, not reported") for r in sel)
        fnd = sum(r["stage"] == "found" for r in sel)
        print(f"  N = {N:3d} ({len({r['seed'] for r in sel})} runs): " + "  ".join(f"{s} {sh[s]:.2f}" for s in STAGES)
              + f" | reported given met {fnd/max(1,met):.2f}")

    # ---- figure
    colors = {"found": "#2e7d32", "met, not reported": "#f9a825", "supplied, never met": "#90a4ae", "never supplied": "#37474f"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw=dict(width_ratios=[1.1, 1, 1.1]))
    ax = axes[0]
    for i, mdl in enumerate(models64):
        sel = [r for r in rows if r["model"] == mdl and r["n"] == 64]
        sh, _ = share(sel)
        left = 0
        for s in STAGES:
            ax.barh(i, sh[s], left=left, color=colors[s], label=s if i == 0 else None)
            if sh[s] > 0.06:
                ax.text(left + sh[s] / 2, i, f"{sh[s]:.2f}", ha="center", va="center", fontsize=8, color="white")
            left += sh[s]
    ax.set_yticks(range(len(models64)),
                  [f"{MODEL_NAME[m]} ({summary[m]['runs']})" for m in models64])
    ax.invert_yaxis()
    ax.set_xlabel("share of planted pairs (67 per run)")
    ax.set_title("Where each pair's discovery stops (N = 64, sharded)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)

    ax = axes[1]
    for mdl in models64:
        st = [r["steps_to_report"] for r in rows if r["model"] == mdl and r["n"] == 64 and r.get("steps_to_report") is not None]
        neg = sum(s < 0 for s in st)
        if neg:
            print(f"  {MODEL_NAME[mdl]}: {neg} found pair(s) reported before the first labelled meeting (left out of the curve)")
        st = [s for s in st if s >= 0]
        if st:
            xs = np.sort(st)
            ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=MODEL_COLOR[mdl], label=MODEL_NAME[mdl])
    ax.set_xlabel("steps from the halves' first meeting to the first report")
    ax.set_ylabel("share of found pairs")
    ax.set_title("How fast a meeting becomes a report")
    ax.legend(fontsize=8)

    ax = axes[2]
    Ns = sorted({r["n"] for r in rows if r["model"] == "qwen"})
    for j, N in enumerate(Ns):
        sel = [r for r in rows if r["model"] == "qwen" and r["n"] == N]
        sh, _ = share(sel)
        bottom = 0
        for s in STAGES:
            ax.bar(j, sh[s], bottom=bottom, color=colors[s])
            bottom += sh[s]
    ax.set_xticks(range(len(Ns)), [f"{N}\n({len({r['seed'] for r in rows if r['model']=='qwen' and r['n']==N})})" for N in Ns])
    ax.set_xlabel("number of agents (runs)")
    ax.set_title("Qwen3.8-27B: the funnel as the swarm grows")
    fig.tight_layout()
    savefig(fig, "a1_discovery_funnel")


if __name__ == "__main__":
    main()
