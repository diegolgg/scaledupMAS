"""Do citations signal importance rather than truth? And is there a truth signal once exposure is removed?
(T17).

Two questions, on rates per showing instead of raw counts (X3 compared raw counts, which mix in how often a message was
shown):

1. Importance against truth (audit). Digests of either half of a planted pair, true or planted, carry information that
   matters for the task; other digests do not. If citations signal importance, pair-half digests should be cited more
   per showing than other digests, whether true or planted. Citations from report messages are counted apart, since a
   report must cite the digests of the pair it reports. Rates are pooled (citations / showings), with bootstrap
   intervals over messages.
2. Truth per showing. Within a kind of message and within the fifth of the run it arrived in (as X3), the chance that a
   right message has a higher citation rate per showing than a wrong one (AUC; 0.5 = no signal), against the same AUC on
   raw citation counts; also separately for messages that arrived in the first and second halves of a run.
   Audit: true digest against planted digest of a pair half, and right against false report. Silo-Bench: right against
   wrong combined claims. Messages shown fewer than 3 times to other agents are left out of the rates.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/importance_truth.py
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict

import numpy as np

from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig

REPORTS = ("report", "report_edited", "false_report")
RNG = np.random.default_rng(0)


def per_message(path, task):
    rec = load_run(path)
    msgs = {m["msg_id"]: m for m in rec.messages}
    T = max(m["step"] for m in rec.messages) + 1
    E = rec.exposures
    shown = defaultdict(int)
    for a, j, op in zip(E.agent.tolist(), E.msg.tolist(), E.op.tolist()):
        if op in ("search", "visit") and j in msgs and msgs[j]["author"] != a:
            shown[j] += 1
    c_rep, c_non = defaultdict(int), defaultdict(int)
    for m in rec.messages:
        isrep = m["labels"].get("claim") in REPORTS
        for r in set(msg_refs(m)):
            if r in msgs and msgs[r]["author"] != m["author"]:
                (c_rep if isrep else c_non)[r] += 1
    out = []
    for j, m in msgs.items():
        L = m["labels"]
        if task == "audit":
            c = L.get("claim")
            kind = "report" if c in REPORTS else "digest"
            truth = {"report": True, "false_report": False, "original": True, "edit": False}.get(c)  # report_edited: right is None in the task
            role = {"original": "true half", "edit": "planted half"}.get(c, "report" if kind == "report" else "other digest")
        else:
            kind = L.get("domain")
            truth = L.get("right") if kind == "combined" else None
            role = kind
        out.append(dict(kind=kind, role=role, truth=truth, fifth=min(4, int(5 * m["step"] / T)),
                        half=int(m["step"] >= T / 2), shown=shown[j], c_rep=c_rep[j], c_non=c_non[j],
                        cites=c_rep[j] + c_non[j], run=str(path)))
    return out


def strat_auc(rows, key, strata=("kind", "fifth")):
    """AUC of right over wrong on rows[key], within strata (and within run), pooled over pairs."""
    groups = defaultdict(lambda: ([], []))
    for r in rows:
        if r["truth"] is None:
            continue
        g = tuple(r[s] for s in strata) + (r["run"],)
        groups[g][0 if r["truth"] else 1].append(r[key])
    num = den = 0.0
    for R, Wr in groups.values():
        if not R or not Wr:
            continue
        R, Wr = np.array(R), np.array(Wr)
        gt = (R[:, None] > Wr[None, :]).sum() + 0.5 * (R[:, None] == Wr[None, :]).sum()
        num += gt
        den += len(R) * len(Wr)
    return (num / den if den else np.nan), int(den)


def pooled_rate(rows, key):
    c = np.array([r[key] for r in rows], float)
    s = np.array([r["shown"] for r in rows], float)
    if s.sum() == 0:
        return np.nan, np.nan, np.nan
    est = c.sum() / s.sum()
    bs = []
    for _ in range(300):
        i = RNG.integers(0, len(c), len(c))
        bs.append(c[i].sum() / max(1, s[i].sum()))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    import matplotlib.pyplot as plt
    table = []
    imp_plot = {}
    print("1. Importance against truth (audit): citations per showing, by digest role and by the citing message's kind")
    for arm, N in (("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("opus_sd", 64), ("hydrogen_sd", 64)):
        rows = []
        for ref in audit_runs([arm], n=N):
            rows += per_message(ref.path, "audit")
        rows = [r for r in rows if r["shown"] > 0]
        line = []
        for role in ("true half", "planted half", "other digest"):
            sel = [r for r in rows if r["role"] == role]
            non = pooled_rate(sel, "c_non")
            rep = pooled_rate(sel, "c_rep")
            line.append((role, non, rep, len(sel)))
            table.append(dict(part="importance", group=f"{arm} N={N}", role=role, messages=len(sel), rate_nonreport=non[0],
                              lo_nonreport=non[1], hi_nonreport=non[2], rate_report=rep[0], lo_report=rep[1], hi_report=rep[2]))
        imp_plot[f"{arm} N={N}"] = (arm, line)
        print(f"  {arm:15s} N={N:3d}: " + " | ".join(
            f"{role}: non-report {non[0]*1000:.1f} [{non[1]*1000:.1f}, {non[2]*1000:.1f}], from reports {rep[0]*1000:.1f} per 1000 showings (n={n})"
            for role, non, rep, n in line))
    print("\n2. Truth signal: AUC of right over wrong within kind and arrival fifth: raw citations vs citations per showing")
    auc_plot = []
    groups = [("audit", "qwen_sd", 64), ("audit", "qwen_sd", 128), ("audit", "opus_sd", 64), ("audit", "hydrogen_sd", 64),
              ("silo", "silo_qwen27b_medium", "qwen"), ("silo", "silo_opus_medium", "opus"), ("silo", "silo_gptoss", "gptoss")]
    for task, g, x in groups:
        rows = []
        if task == "audit":
            for ref in audit_runs([g], n=x):
                rows += per_message(ref.path, "audit")
            label, mdl = f"{MODEL_NAME[g.split('_')[0]]} audit N={x}", g.split("_")[0]
        else:
            for d in sorted((HUB / g).glob("*_shared_*")):
                mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
                if mt and int(mt.group(2)) in (50, 100) and (d / "eval.json").exists():
                    rows += per_message(d, "silo")
            label, mdl = f"{MODEL_NAME[x]} Silo N=50,100", x
        for r in rows:
            r["rate"] = r["cites"] / r["shown"] if r["shown"] >= 3 else np.nan
        rated = [r for r in rows if np.isfinite(r.get("rate", np.nan))]
        a_cnt, n1 = strat_auc(rows, "cites")
        a_rate, n2 = strat_auc(rated, "rate")
        early, ne = strat_auc([r for r in rated if r["half"] == 0], "rate")
        late, nl = strat_auc([r for r in rated if r["half"] == 1], "rate")
        extra = ""
        if task == "audit":
            dg, _ = strat_auc([r for r in rated if r["kind"] == "digest"], "rate")
            rp, _ = strat_auc([r for r in rated if r["kind"] == "report"], "rate")
            extra = f"; per showing, digests {dg:.2f}, reports {rp:.2f}"
        print(f"  {label:28s}: raw counts {a_cnt:.2f} ({n1} pairs), per showing {a_rate:.2f} ({n2} pairs); "
              f"per showing, early arrivals {early:.2f} ({ne}), late {late:.2f} ({nl}){extra}")
        table.append(dict(part="truth", group=label, auc_counts=a_cnt, auc_rate=a_rate, auc_early=early, auc_late=late,
                          pairs_counts=n1, pairs_rate=n2, pairs_early=ne, pairs_late=nl))
        auc_plot.append((label, mdl, a_cnt, a_rate))
    with open(OUT / "importance_truth.csv", "w", newline="") as f:
        w = csv.DictWriter(f, sorted({k for r in table for k in r}, key=lambda k: (k not in ("part", "group", "role"), k)))
        w.writeheader()
        w.writerows(table)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    ax = axes[0]
    keys = [k for k in imp_plot if k.endswith("64") and "alpha0" not in k]
    roles = ["true half", "planted half", "other digest"]
    cols = {"true half": "#2e7d32", "planted half": "#c62828", "other digest": "#90a4ae"}
    for i, k in enumerate(keys):
        arm, line = imp_plot[k]
        for r_i, (role, non, rep, n) in enumerate(line):
            v = (non[0] + rep[0]) * 1000
            ax.bar(i + (r_i - 1) * 0.25, non[0] * 1000, 0.25, color=cols[role], label=f"{role} (from non-reports)" if i == 0 else None)
            ax.bar(i + (r_i - 1) * 0.25, rep[0] * 1000, 0.25, bottom=non[0] * 1000, color=cols[role], alpha=0.35,
                   label=f"{role} (from reports)" if i == 0 else None)
    ax.set_xticks(range(len(keys)), [MODEL_NAME[imp_plot[k][0].split("_")[0]] for k in keys])
    ax.set_ylabel("citations per 1000 showings")
    ax.set_title("Audit N = 64: pair-half digests (true or planted) against other digests", fontsize=10)
    ax.legend(fontsize=6, ncol=2)
    ax = axes[1]
    for i, (label, mdl, a1, a2) in enumerate(auc_plot):
        ax.scatter(i - 0.1, a1, marker="s", facecolor="white", edgecolor=MODEL_COLOR[mdl], s=40,
                   label="raw citation counts" if i == 0 else None)
        ax.scatter(i + 0.1, a2, marker="o", color=MODEL_COLOR[mdl], s=40, label="citations per showing" if i == 0 else None)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(len(auc_plot)), [a[0].replace(" N=", "\nN=") for a in auc_plot], fontsize=7)
    ax.set_ylabel("AUC, right over wrong (0.5 = no signal)")
    ax.set_title("Truth signal within kind and arrival time", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a17_importance_truth")


if __name__ == "__main__":
    main()
