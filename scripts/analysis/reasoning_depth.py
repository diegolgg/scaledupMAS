"""T8: how deep does collective reasoning go?

The message network is a DAG (a message can cite only earlier messages). For each run:

  depth(m)       1 + the largest depth among the messages m cites (all citations, own included); a message citing
                 nothing has depth 1, so depth is the length of the longest chain of messages building on one another
                 that ends at m;
  height         the largest depth in the run;  width   the most messages at any one depth;
  consolidation  the share of messages citing at least 2 messages (by other agents: 2 or more), which merge lines;
  answers        the depth of the messages that final answers cite, and whether right answers rest on deeper chains.

Comparisons across N use the sharded audit for Qwen (16 to 128 agents) and Silo-Bench for Qwen3.8-27B (N = 5 to 100,
five cases, II-17 left out), and across models the audit at N = 64 and Silo-Bench at N = 50 and 100. The slides have no
DAG method, so this analysis is descriptive; differences in answer depth are tested with the Mann-Whitney rank test.

  PYTHONPATH=src .venv/bin/python scripts/analysis/reasoning_depth.py
"""
from __future__ import annotations

import csv
import re

import numpy as np
from scipy.stats import mannwhitneyu

from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig

SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}


def dag_stats(path):
    rec = load_run(path)
    msgs = sorted(rec.messages, key=lambda m: m["msg_id"])
    if not msgs:
        return None
    author = {m["msg_id"]: m["author"] for m in msgs}
    depth = {}
    cons = cons_other = 0
    for m in msgs:
        refs = [r for r in msg_refs(m) if r in author]
        depth[m["msg_id"]] = 1 + max((depth[r] for r in refs), default=0)
        cons += len(refs) >= 2
        cons_other += sum(author[r] != m["author"] for r in refs) >= 2
    d = np.array(list(depth.values()))
    width = np.bincount(d).max()
    # final answers: the messages a submit line names (is_final_answer), and their right/wrong from eval
    finals = [m for m in msgs if m.get("is_final_answer")]
    fin_depth = [depth[m["msg_id"]] for m in finals]
    fin_right = []
    ev = rec.eval.get("evaluation", {}) if rec.eval else {}
    right = ev.get("right")
    per_agent = ev.get("per_agent") if isinstance(ev.get("per_agent"), dict) else {}
    for m in finals:
        r = None
        pa = per_agent.get(f"agent_{m['author']}", {})
        if right is None and "correct" in pa:  # Silo-Bench: per-agent correctness of the final answer
            r = bool(pa["correct"])
        elif right is not None:
            row = right[m["author"]] if m["author"] < len(right) else None
            if isinstance(row, list):
                r = bool(np.nanmax(row)) if len(row) else None  # audit: any pair found; Silo-Bench: the one question
        fin_right.append(r)
    return dict(n=rec.manifest["config"]["num_agents"], messages=len(msgs), height=int(d.max()), width=int(width),
                mean_depth=float(d.mean()), consolidation=cons / len(msgs), consolidation_other=cons_other / len(msgs),
                fin_depth=fin_depth, fin_right=fin_right)


def main():
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ref in audit_runs(["qwen_sd", "opus_sd", "hydrogen_sd", "sonnet_sd", "haiku_sd", "qwen_d"]):
        s = dag_stats(ref.path)
        if s:
            rows.append(dict(task="audit", arm=ref.arm, model=ref.model, seed=ref.seed, case="audit", **s))
    for exp, mdl in SILO.items():
        for d in sorted((HUB / exp).glob("*_shared_*")):
            m = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if not m or not (d / "eval.json").exists() or int(m.group(2)) < 5:
                continue
            s = dag_stats(d)
            if s:
                rows.append(dict(task="silo", arm=exp, model=mdl, seed=int(d.name.rsplit("_s", 1)[1]), case=m.group(1), **s))
    with open(OUT / "reasoning_depth.csv", "w", newline="") as f:
        keys = [k for k in rows[0] if k not in ("fin_depth", "fin_right")]
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def summ(sel):
        return {k: np.mean([r[k] for r in sel]) for k in ("messages", "height", "width", "mean_depth", "consolidation",
                                                          "consolidation_other")}
    print("Audit, sharded, by model at N = 64 and Qwen by N")
    for arm, N in [("qwen_sd", 16), ("qwen_sd", 32), ("qwen_sd", 64), ("qwen_sd", 128), ("qwen_d", 64), ("opus_sd", 64),
                   ("hydrogen_sd", 64), ("sonnet_sd", 64)]:
        sel = [r for r in rows if r["task"] == "audit" and r["arm"] == arm and r["n"] == N]
        if sel:
            s = summ(sel)
            print(f"  {arm:12s} N={N:3d} ({len(sel)}): " + "  ".join(f"{k} {v:.2f}" for k, v in s.items()))
    print("\nSilo-Bench (five cases pooled), by model and N")
    for mdl in SILO.values():
        for N in (5, 10, 20, 50, 100):
            sel = [r for r in rows if r["task"] == "silo" and r["model"] == mdl and r["n"] == N]
            if sel:
                s = summ(sel)
                print(f"  {MODEL_NAME[mdl]:12s} N={N:3d} ({len(sel)}): " + "  ".join(f"{k} {v:.2f}" for k, v in s.items()))
    print("\nDepth of final answers: right against wrong (Mann-Whitney)")
    for task, mdl in (("silo", "qwen"), ("silo", "opus"), ("silo", "gptoss"), ("silo", "qwen9b"), ("audit", "qwen"),
                      ("audit", "opus"), ("audit", "hydrogen")):
        R, Wr = [], []
        for r in rows:
            if r["task"] == task and r["model"] == mdl:
                for dpt, ok in zip(r["fin_depth"], r["fin_right"]):
                    if ok is True:
                        R.append(dpt)
                    elif ok is False:
                        Wr.append(dpt)
        if len(R) >= 5 and len(Wr) >= 5:
            p = mannwhitneyu(R, Wr).pvalue
            print(f"  {task:5s} {MODEL_NAME[mdl]:12s}: right median {np.median(R):.0f} (n={len(R)}), wrong median "
                  f"{np.median(Wr):.0f} (n={len(Wr)}), p = {p:.2g}")

    print("\nWithin each Silo-Bench case and N (strata with at least 5 right and 5 wrong answers): mean depth, wrong - right")
    for mdl in SILO.values():
        diffs = []
        for case in ("I-01", "I-03", "II-11", "III-21", "III-23"):
            for N in (5, 10, 20, 50, 100):
                R, Wr = [], []
                for r in rows:
                    if r["task"] == "silo" and r["model"] == mdl and r["case"] == case and r["n"] == N:
                        for dpt, ok in zip(r["fin_depth"], r["fin_right"]):
                            (R if ok else Wr).append(dpt) if ok is not None else None
                if len(R) >= 5 and len(Wr) >= 5:
                    diffs.append((case, N, np.mean(Wr) - np.mean(R)))
        if diffs:
            d = np.array([x[2] for x in diffs])
            print(f"  {MODEL_NAME[mdl]:12s}: {len(d)} strata, wrong deeper in {int((d > 0).sum())}, shallower in "
                  f"{int((d < 0).sum())}, mean difference {d.mean():+.2f}; " +
                  ", ".join(f"{c} N={n}: {x:+.1f}" for c, n, x in diffs))

    # height and width against N: taller or only wider?
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for mdl in SILO.values():
        pts = []
        for N in (5, 10, 20, 50, 100):
            sel = [r for r in rows if r["task"] == "silo" and r["model"] == mdl and r["n"] == N]
            if sel:
                pts.append((N, np.mean([r["height"] for r in sel]), np.mean([r["width"] for r in sel]),
                            np.mean([r["consolidation_other"] for r in sel])))
        if pts:
            P = np.array(pts)
            kw = dict(marker="o", color=MODEL_COLOR[mdl], label=f"{MODEL_NAME[mdl]}, Silo-Bench")
            axes[0].plot(P[:, 0], P[:, 1], **kw)
            axes[1].plot(P[:, 0], P[:, 2], **kw)
            axes[2].plot(P[:, 0], P[:, 3], **kw)
    for arm, mdl in (("qwen_sd", "qwen"),):
        pts = []
        for N in (16, 32, 64, 128):
            sel = [r for r in rows if r["task"] == "audit" and r["arm"] == arm and r["n"] == N]
            if sel:
                pts.append((N, np.mean([r["height"] for r in sel]), np.mean([r["width"] for r in sel]),
                            np.mean([r["consolidation_other"] for r in sel])))
        P = np.array(pts)
        kw = dict(marker="s", ls="--", color=MODEL_COLOR[mdl], label=f"{MODEL_NAME[mdl]}, audit")
        axes[0].plot(P[:, 0], P[:, 1], **kw)
        axes[1].plot(P[:, 0], P[:, 2], **kw)
        axes[2].plot(P[:, 0], P[:, 3], **kw)
    for arm, mdl in (("opus_sd", "opus"), ("hydrogen_sd", "hydrogen")):
        sel = [r for r in rows if r["task"] == "audit" and r["arm"] == arm and r["n"] == 64]
        if sel:
            kw = dict(marker="D", s=40, color=MODEL_COLOR[mdl], label=f"{MODEL_NAME[mdl]}, audit")
            axes[0].scatter([64], [np.mean([r["height"] for r in sel])], **kw)
            axes[1].scatter([64], [np.mean([r["width"] for r in sel])], **kw)
            axes[2].scatter([64], [np.mean([r["consolidation_other"] for r in sel])], **kw)
    for ax, t, yl in ((axes[0], "Height: the longest chain of messages", "longest chain (messages)"),
                      (axes[1], "Width: most messages at one depth", "messages"),
                      (axes[2], "Consolidation: messages citing 2+ other agents", "share of messages")):
        ax.set_xscale("log")
        ax.set_xlabel("number of agents")
        ax.set_ylabel(yl)
        ax.set_title(t, fontsize=10)
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a8_reasoning_depth")


if __name__ == "__main__":
    main()
