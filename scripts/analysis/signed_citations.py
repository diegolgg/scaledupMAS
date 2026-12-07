"""T9: signed citations.

A citation can support, extend, correct or consolidate, and the citing message's text says which. Simple rules on the
text around each mention of "Message<id>" (artifact and rationale) give each citation between agents a sign:

  correct      a correction cue attached to that mention: an object cue (contradicts, overrides, supersedes, replaces,
               corrects, conflicts with, disagrees with, instead of, rather than) followed by the mention within 60
               characters, or a predicate cue (wrong, incorrect, error, erroneous, mistaken, miscalculated, typo, invalid,
               outdated, stale, discrepancy, mismatch) within 80 characters after it;
  support      a support cue within 60 characters (confirms, agrees, matches, consistent with, verified, same as,
               corroborates, cross-checked);
  consolidate  otherwise, if the message cites two or more other agents' messages and uses an aggregation cue
               (combine, aggregate, collect, compile, merge, consolidate, all N, total, list of);
  extend       otherwise.

The rules are checked against the labels: Silo-Bench labels every message right or wrong against the shards, and the
audit labels the planted false digests and false reports, so a correcting citation should point at wrong messages far
more often than citations do on average. As a data-driven check (Lecture 12 bag of words; Lecture 17 L1 penalty), an
L1-penalized logistic regression predicts from the words around a mention whether the cited message is wrong.

Then: do strong models correct more; do corrections cluster on a few messages and come from a few agents; and do refuted
messages keep getting cited?

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/signed_citations.py
"""
from __future__ import annotations

import csv
import re
from collections import Counter

import numpy as np

from run_data import HUB, MODEL_NAME, OUT, audit_runs, gini, load_run, msg_refs, savefig

SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_hydrogen_medium": "hydrogen",
        "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}
OBJ = re.compile(r"\b(contradict\w*|overrid\w*|supersed\w*|replac\w*|correct(?:s|ed|ing|ion)?\b(?! answer)|conflicts? with|"
                 r"disagree\w* with|instead of|rather than|not\s+\d+\s+as)", re.I)
PRED = re.compile(r"\b(wrong|incorrect\w*|errors?\b|erroneous|mistake\w*|mistaken|miscalculat\w*|typo|invalid|outdated|"
                  r"stale|discrepan\w*|mismatch\w*|inconsistent)", re.I)
SUP = re.compile(r"\b(confirm\w*|agree\w*|match\w*|consistent with|verif\w*|same as|corroborat\w*|cross-check\w*)", re.I)
AGG = re.compile(r"\b(combin\w*|aggregat\w*|collect\w*|compil\w*|merg\w*|consolidat\w*|all \d+|total|list of)", re.I)
MENTION = re.compile(r"Message(\d+)")
SIGNS = ["support", "extend", "consolidate", "correct"]


def sign_citations(m, other_refs):
    text = " ".join(str(m.get(k) or "") for k in ("artifact", "rationale"))
    mentions = [(mm.start(), mm.end(), int(mm.group(1))) for mm in MENTION.finditer(text)]
    sign = {}
    for mm in OBJ.finditer(text):
        nxt = [x for x in mentions if 0 <= x[0] - mm.end() <= 60 and x[2] in other_refs]
        if nxt:
            sign[nxt[0][2]] = "correct"
    for mm in PRED.finditer(text):
        prv = [x for x in mentions if 0 <= mm.start() - x[1] <= 80 and x[2] in other_refs]
        if prv:
            sign.setdefault(prv[-1][2], "correct")
    for mm in SUP.finditer(text):
        near = [x for x in mentions if x[2] in other_refs and (0 <= x[0] - mm.end() <= 60 or 0 <= mm.start() - x[1] <= 60)]
        for x in near:
            sign.setdefault(x[2], "support")
    agg = len(other_refs) >= 2 and AGG.search(text) is not None
    windows = {}
    for r in other_refs:
        sign.setdefault(r, "consolidate" if agg else "extend")
        pos = [x for x in mentions if x[2] == r]
        windows[r] = " ".join(text[max(0, p0 - 80):p1 + 80] for p0, p1, _ in pos) if pos else ""
    return sign, windows


def wrong_label(m, task):
    L = m["labels"]
    if task == "silo":
        return None if L.get("right") is None else (not L["right"])
    claim = L.get("claim")
    return True if claim in ("edit", "false_report", "report_edited") else False if claim in ("report", "original") else None


def run_rows(path, task, model, label):
    rec = load_run(path)
    msgs = {m["msg_id"]: m for m in rec.messages}
    rows = []
    for m in sorted(rec.messages, key=lambda m: m["msg_id"]):
        others = {r for r in msg_refs(m) if r in msgs and msgs[r]["author"] != m["author"]}
        if not others:
            continue
        sign, win = sign_citations(m, others)
        for r in others:
            rows.append(dict(task=task, model=model, run=label, citing=m["msg_id"], cited=r, citer=m["author"],
                             cited_author=msgs[r]["author"], step=m["step"], cited_step=msgs[r]["step"], sign=sign[r],
                             cited_wrong=wrong_label(msgs[r], task), window=win[r]))
    return rows


def main():
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import cross_val_score

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for exp, mdl in SILO.items():
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if mt and (d / "eval.json").exists() and int(mt.group(2)) >= 5:
                rows += run_rows(d, "silo", mdl, f"{exp}/{d.name}")
    for ref in audit_runs(["qwen_sd", "opus_sd", "hydrogen_sd", "sonnet_sd"], n=64):
        rows += run_rows(ref.path, "audit", ref.model, ref.label)
    with open(OUT / "signed_citations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, [k for k in rows[0] if k != "window"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    groups = [("silo", m) for m in SILO.values()] + [("audit", m) for m in ("qwen", "opus", "hydrogen", "sonnet")]
    print("Sign shares, and P(cited message wrong | sign) against the base rate")
    summary = {}
    for task, mdl in groups:
        sel = [r for r in rows if r["task"] == task and r["model"] == mdl]
        if not sel:
            continue
        cnt = Counter(r["sign"] for r in sel)
        judged = [r for r in sel if r["cited_wrong"] is not None]
        base = np.mean([r["cited_wrong"] for r in judged]) if judged else np.nan
        prec = {s: (np.mean([r["cited_wrong"] for r in judged if r["sign"] == s]) if any(r["sign"] == s for r in judged)
                    else np.nan) for s in SIGNS}
        n_corr_j = sum(1 for r in judged if r["sign"] == "correct")
        wrong_msgs = {(r["run"], r["cited"]) for r in judged if r["cited_wrong"]}
        corrected = {(r["run"], r["cited"]) for r in judged if r["cited_wrong"] and r["sign"] == "correct"}
        summary[(task, mdl)] = dict(n=len(sel), shares={s: cnt[s] / len(sel) for s in SIGNS}, base=base, prec=prec,
                                    cover=len(corrected) / max(1, len(wrong_msgs)))
        print(f"  {task:5s} {MODEL_NAME[mdl]:12s} ({len(sel)} citations): "
              + "  ".join(f"{s} {cnt[s]/len(sel):.3f}" for s in SIGNS)
              + f" | P(wrong) base {base:.3f}, given correct {prec['correct']:.3f} (n={n_corr_j}),"
              f" support {prec['support']:.3f}, extend {prec['extend']:.3f}"
              + f" | wrong messages ever corrected {len(corrected)}/{len(wrong_msgs)}")

    print("\nData-driven check: L1-logistic regression (Lec. 12 bag of words, Lec. 17 penalty) of 'cited message wrong'"
          " on the words around the mention, Silo-Bench")
    judged = [r for r in rows if r["task"] == "silo" and r["cited_wrong"] is not None and r["window"]]
    vec = CountVectorizer(min_df=20, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b", binary=True)
    X = vec.fit_transform([r["window"] for r in judged])
    y = np.array([r["cited_wrong"] for r in judged], int)
    clf = LogisticRegressionCV(Cs=8, penalty="l1", solver="liblinear", cv=5, scoring="roc_auc", class_weight="balanced",
                               max_iter=500).fit(X, y)
    auc = cross_val_score(clf, X, y, cv=5, scoring="roc_auc").mean()
    coef = clf.coef_[0]
    vocab = np.array(vec.get_feature_names_out())
    top = np.argsort(-coef)[:15]
    print(f"  {X.shape[0]} citations, {X.shape[1]} words, {int((coef != 0).sum())} kept; cross-validated AUC {auc:.2f}")
    print("  words that predict a wrong cited message: " + ", ".join(f"{vocab[j]} {coef[j]:+.2f}" for j in top if coef[j] > 0))
    rule = np.array([r["sign"] == "correct" for r in judged])
    print(f"  the correction rule alone: precision {y[rule].mean():.2f} (base {y.mean():.3f}), recall {rule[y == 1].mean():.2f}")

    print("\nDo corrections cluster, and do refuted messages keep getting cited?")
    for task, mdl in groups:
        sel = [r for r in rows if r["task"] == task and r["model"] == mdl]
        corr = [r for r in sel if r["sign"] == "correct"]
        if len(corr) < 10:
            continue
        per_msg = Counter((r["run"], r["cited"]) for r in corr)
        per_agent = Counter((r["run"], r["citer"]) for r in corr)
        agents_total = len({(r["run"], r["citer"]) for r in sel})
        first_corr = {}
        for r in sorted(corr, key=lambda r: r["step"]):
            if r["cited_wrong"]:  # only messages that are wrong by the labels, so a refutation is a real one
                first_corr.setdefault((r["run"], r["cited"]), r["step"])
        before, after, after_signs = 0, 0, Counter()
        for r in sel:
            key = (r["run"], r["cited"])
            if key in first_corr:
                if r["step"] < first_corr[key]:
                    before += 1
                elif r["step"] > first_corr[key]:
                    after += 1
                    after_signs[r["sign"]] += 1
        tot_after = max(1, sum(after_signs.values()))
        print(f"  {task:5s} {MODEL_NAME[mdl]:12s}: {len(corr)} corrections of {len(per_msg)} messages "
              f"(mean {len(corr)/len(per_msg):.2f} each, Gini {gini(list(per_msg.values())):.2f}); {len(per_agent)/agents_total:.3f} of "
              f"citing agents ever correct, {len(corr)/len(per_agent):.1f} corrections each | citations of {len(first_corr)} "
              f"truly wrong corrected messages: {before} before the "
              f"first correction, {after} after, of which support {after_signs['support']/tot_after:.2f}, extend "
              f"{after_signs['extend']/tot_after:.2f}, consolidate {after_signs['consolidate']/tot_after:.2f}, correct "
              f"{after_signs['correct']/tot_after:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    keys = [k for k in groups if k in summary]
    ax = axes[0]
    left = np.zeros(len(keys))
    cols = {"support": "#2e7d32", "extend": "#90a4ae", "consolidate": "#1565c0", "correct": "#c62828"}
    for s in SIGNS:
        v = np.array([summary[k]["shares"][s] for k in keys])
        ax.barh(range(len(keys)), v, left=left, color=cols[s], label=s)
        left += v
    ax.set_yticks(range(len(keys)), [f"{MODEL_NAME[m]} ({t})" for t, m in keys], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("share of citations between agents")
    ax.set_title("What a citation does, by its text")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [summary[k]["base"] for k in keys], 0.4, color="#bbbbbb", label="all citations")
    ax.bar(x + 0.2, [summary[k]["prec"]["correct"] for k in keys], 0.4, color="#c62828", label="correcting citations")
    ax.set_xticks(x, [f"{MODEL_NAME[m]}\n{t}" for t, m in keys], fontsize=7)
    ax.set_ylabel("share pointing at a wrong message")
    ax.set_title("Checking the signs against the labels")
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "a9_signed_citations")


if __name__ == "__main__":
    main()
