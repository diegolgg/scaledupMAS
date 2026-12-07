"""Offline replay of other ranking rules (T18).

The store's weight is unsigned: a citation that corrects a message raises its weight as much as one that endorses it
(F2). Would a rule that treats corrections differently keep wrong messages out of view? New runs are not available, so
this replays the logged searches.

Every search op logs the 16 best candidates under the real rule (8 shown, 8 runners-up) with their weight w and relevance
rel; the real ranking is w + rel, and replaying the citation log reproduces the logged weights exactly (T15). Here the
citation log is kept as it was and the weights are recomputed under each rule:

  actual           the real rule: s <- s + alpha (1 - s) per citation, s <- gamma s each step (validation: must reproduce
                   the logged order);
  discount         citations that correct the cited message add nothing;
  signed           correcting citations feed a separate negative weight n (same update and decay); the score is
                   w - n + rel;
  ceiling          wrong messages never gain weight (a perfect moderator; the most any reweighting could do);
  no boost         rel only.

Corrections are signed two ways: by T9's text rule (a correction cue next to the mention; what a platform could do), and
by the labels, as a right message citing a wrong one (an oracle; an upper bound on what signing could do).

Each search is re-ranked within its 16 logged candidates. All rules only lower scores relative to the real one (w >= 0),
so a message outside the logged 16 can enter the new top 8 only if the new 8th score falls below the old 16th; such
searches are counted ("not exact") and left in.

Outcome: showings to agents other than the author (search results only), split into wrong (labels.right False), right
(True) and unjudged messages, and showings of oracle-corrected messages after their first correction.

What this holds fixed: every citation. Under a new rule agents would see different pages and cite differently, and wrong
messages that lose exposure would also lose the citations that exposure brings (T12, T15), so the replay understates the
direct effect on later pages while ignoring any change in what agents write. It is a bound on the first-round change in
exposure, not an estimate of the outcome of running the rule.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/ranking_replay.py
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict

import numpy as np

from run_data import MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig
from citation_choice import ops
from signed_citations import sign_citations
from silo_position_attachment import silo_refs

RULES = ["actual", "discount, text-signed", "signed, text-signed", "discount, oracle", "signed, oracle", "ceiling",
         "no boost"]
AUDIT = [("qwen_sd", 64), ("qwen_sd", 128), ("opus_sd", 64), ("hydrogen_sd", 64)]
SILO = [("silo_qwen27b_medium", "qwen"), ("silo_opus_medium", "opus"), ("silo_hydrogen_medium", "hydrogen"),
        ("silo_gptoss", "gptoss"), ("silo_qwen", "qwen9b")]


def replay(path):
    rec = load_run(path)
    cfg = rec.manifest["config"]
    alpha, gamma = cfg.get("alpha", 0.3), cfg.get("gamma", 0.98)
    if not alpha:
        return None
    msgs = {m["msg_id"]: m for m in rec.messages}
    right = {j: m["labels"].get("right") for j, m in msgs.items()}
    pos = {r: defaultdict(float) for r in RULES}
    neg = {r: defaultdict(float) for r in RULES}
    first_corr = {}
    st = {r: Counter() for r in RULES}
    signs = Counter()
    for d in ops(path):
        op = d.get("op")
        if op == "publish" and "msg" in d:
            m = msgs.get(d["msg"])
            if m is None:
                continue
            refs = [r for r in set(msg_refs(m)) if r in msgs]
            others = {r for r in refs if msgs[r]["author"] != m["author"]}
            tsign = sign_citations(m, others)[0] if others else {}
            for r in refs:
                t_corr = tsign.get(r) == "correct"
                o_corr = r in others and right[m["msg_id"]] is True and right[r] is False
                if r in others:
                    signs["citations"] += 1
                    signs["text corrections"] += t_corr
                    signs["oracle corrections"] += o_corr
                    signs["text corrections of wrong"] += t_corr and right[r] is False
                if o_corr:
                    first_corr.setdefault(r, d["seq"])
                for rule in RULES:
                    corr = t_corr if "text" in rule else o_corr
                    if rule.startswith("discount") and corr:
                        continue
                    if rule == "ceiling" and right[r] is False:
                        continue
                    tgt = neg if (rule.startswith("signed") and corr) else pos
                    tgt[rule][r] += alpha * (1 - tgt[rule][r])
        elif op == "end":
            for rule in RULES:
                for dd in (pos[rule], neg[rule]):
                    for k in dd:
                        dd[k] *= gamma
        elif op == "search" and d.get("shown"):
            ids = list(d["shown"]) + list(d.get("runners_up") or [])
            rel = np.array(d["rel"], float)
            old = np.array(d["w"], float) + rel
            floor = old[-1] if len(ids) >= 16 else -np.inf
            agent = d["agent"]
            for rule in RULES:
                if rule == "no boost":
                    sc = rel.copy()
                else:
                    sc = np.array([pos[rule][j] - neg[rule][j] for j in ids]) + rel
                order = sorted(range(len(ids)), key=lambda i: (-sc[i], ids[i]))[:8]
                top = [ids[i] for i in order]
                if rule == "actual":
                    st[rule]["validated"] += top == list(d["shown"])
                st[rule]["searches"] += 1
                st[rule]["exact"] += bool(sc[order[-1]] >= floor - 1e-12) if len(order) == 8 else 1
                for j in top:
                    if msgs.get(j, {}).get("author") == agent or j not in msgs:
                        continue
                    st[rule]["shown"] += 1
                    lab = right[j]
                    st[rule]["wrong" if lab is False else "right" if lab is True else "unjudged"] += 1
                    if j in first_corr and first_corr[j] < d["seq"]:
                        st[rule]["corrected after"] += 1
    return st, signs


def main():
    import matplotlib.pyplot as plt
    groups = [(f"{MODEL_NAME[a.split('_')[0]]} audit N={n}", a.split("_")[0], [r.path for r in audit_runs([a], n=n)])
              for a, n in AUDIT]
    groups += [(f"{MODEL_NAME[m]} Silo", m, [r.path for r in silo_refs(e, m)]) for e, m in SILO]
    table, plot = [], []
    for label, mdl, paths in groups:
        tot = {r: Counter() for r in RULES}
        sg = Counter()
        per_run = defaultdict(list)
        for p in paths:
            res = replay(p)
            if res is None:
                continue
            st, signs = res
            sg += signs
            for r in RULES:
                tot[r] += st[r]
                if st["actual"]["wrong"]:
                    per_run[r].append(st[r]["wrong"] / st["actual"]["wrong"] - 1)
        a = tot["actual"]
        if not a["searches"]:
            continue
        print(f"\n{label} ({len(paths)} runs, {a['searches']} searches; replay reproduces the logged page in "
              f"{a['validated'] / a['searches']:.1%}): {a['shown']} showings to others, wrong {a['wrong']} "
              f"({a['wrong'] / max(1, a['shown']):.1%}), right {a['right']}, after an oracle correction {a['corrected after']}")
        print(f"  citations between agents {sg['citations']}: text-signed corrections {sg['text corrections']} "
              f"({sg['text corrections of wrong']} of them at wrong messages), oracle corrections {sg['oracle corrections']}")
        row_plot = []
        for r in RULES[1:]:
            t = tot[r]
            dw = t["wrong"] / max(1, a["wrong"]) - 1
            dr = t["right"] / max(1, a["right"]) - 1
            dc = t["corrected after"] / a["corrected after"] - 1 if a["corrected after"] else np.nan
            rng = per_run[r]
            print(f"  {r:22s}: wrong showings {dw:+.1%} (runs {min(rng):+.0%} to {max(rng):+.0%}), right {dr:+.1%}, "
                  f"corrected messages after correction {dc:+.1%}; wrong share {t['wrong'] / max(1, t['shown']):.1%}; "
                  f"exact {t['exact'] / t['searches']:.1%}")
            table.append(dict(group=label, rule=r, runs=len(paths), searches=a["searches"], wrong_actual=a["wrong"],
                              right_actual=a["right"], corrected_actual=a["corrected after"], wrong_change=dw,
                              right_change=dr, corrected_change=dc, wrong_share=t["wrong"] / max(1, t["shown"]),
                              exact=t["exact"] / t["searches"], text_corrections=sg["text corrections"],
                              oracle_corrections=sg["oracle corrections"]))
            row_plot.append((r, dw, dr))
        plot.append((label, mdl, row_plot))
    with open(OUT / "ranking_replay.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
    cols = dict(zip(RULES[1:], ["#ffb74d", "#e65100", "#64b5f6", "#0d47a1", "#2e7d32", "#9e9e9e"]))
    for ax, k, title in ((axes[0], 1, "wrong messages"), (axes[1], 2, "right messages")):
        for i, (label, mdl, rp) in enumerate(plot):
            for r_i, row in enumerate(rp):
                ax.bar(i + (r_i - 2.5) * 0.13, 100 * row[k], 0.13, color=cols[row[0]], label=row[0] if i == 0 else None)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(plot)), [p[0].replace(" audit", "\naudit").replace(" Silo", "\nSilo") for p in plot],
                      fontsize=7)
        ax.set_title(f"Change in showings of {title} under each rule (replay, citations held fixed)", fontsize=9)
    axes[0].set_ylabel("% change against the real rule")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a18_ranking_replay")


if __name__ == "__main__":
    main()
