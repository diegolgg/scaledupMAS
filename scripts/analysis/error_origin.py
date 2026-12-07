"""Where do Silo-Bench errors start? Created, copied, carried, or caught (T26).

T10.4 found that wrong messages cluster along citations: a message citing a wrong message is far more often wrong. That
fits errors being passed on, but also agents sharing a hard sub-problem. Every Silo-Bench message is judged right or
wrong and carries its claimed value (labels.claim), so the citation DAG lets us classify each wrong message:

  fresh            it cites nothing: the agent got its own fact wrong;
  made in combining it cites only right inputs, so the error was made at this step;
  copied           it cites a wrong input and states exactly that input's wrong value;
  carried          it cites a wrong input and states a different wrong value (the error passed through a computation,
                   or a new error was made on top);
  unclear          its inputs are all unjudged.

and each right message that cites a wrong input as *caught* (it got the right answer despite a wrong input). "Root"
errors are the fresh and made-in-combining ones; for each, the wrong messages downstream of it in the citation DAG are
its cascade. Final answers (messages flagged as final) are traced back the same way: is a wrong final answer downstream
of an earlier root error, or was the error made at the end?

Copying an exact wrong value is direct evidence of inheritance; the other categories are associations. Intervals are
over runs (bootstrap, 1,000 draws). Silo-Bench shared-store runs, five cases (II-17 left out), N = 20, 50 and 100.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/error_origin.py
"""
from __future__ import annotations

import csv
import re
import warnings
from collections import Counter, defaultdict

import numpy as np

from run_data import HUB, MODEL_NAME, OUT, load_run, msg_refs, savefig

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(3)
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_hydrogen_medium": "hydrogen",
        "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}
CATS = ["fresh", "made in combining", "copied", "carried", "unclear"]


def norm(v):
    s = str(v).strip().lower().replace(",", "")
    try:
        return f"{float(s):.6g}"
    except ValueError:
        return re.sub(r"\s+", " ", s)


def one_run(path):
    rec = load_run(path)
    msgs = sorted(rec.messages, key=lambda m: m["seq"])
    by = {m["msg_id"]: m for m in msgs}
    right = {m["msg_id"]: m["labels"].get("right") for m in msgs}
    cnt = Counter()
    roots_of = {}
    root_ids = set()
    finals = []
    for m in msgs:
        j = m["msg_id"]
        inp = [r for r in dict.fromkeys(msg_refs(m)) if r in by and r != j]
        rset = set()
        for r in inp:
            rset |= roots_of.get(r, set())
        lab = right[j]
        wrong_in = [r for r in inp if right[r] is False]
        if lab is False:
            if not inp:
                cat = "fresh"
            elif wrong_in:
                vals = {norm(by[r]["labels"].get("claim")) for r in wrong_in}
                cat = "copied" if norm(m["labels"].get("claim")) in vals else "carried"
            elif any(right[r] is True for r in inp):
                cat = "made in combining"
            else:
                cat = "unclear"
            cnt[cat] += 1
            cnt["wrong"] += 1
            if cat in ("fresh", "made in combining"):
                root_ids.add(j)
                cnt["downstream_of_root" if rset else "not_downstream"] += 0
            if rset:
                cnt["wrong_downstream_of_root"] += 1
        if lab is not None and inp:
            if wrong_in:
                cnt["n_wrong_input"] += 1
                cnt["wrong_given_wrong_input"] += lab is False
                cnt["caught"] += lab is True
            elif all(right[r] is True for r in inp):
                cnt["n_right_inputs"] += 1
                cnt["wrong_given_right_inputs"] += lab is False
        roots_of[j] = rset | ({j} if j in root_ids else set())
        if m.get("is_final_answer") and lab is not None:
            finals.append((lab, bool(rset - {j}), j in root_ids))
    # cascade size: wrong messages downstream of each root
    casc = Counter()
    for m in msgs:
        if right[m["msg_id"]] is False:
            for r in roots_of[m["msg_id"]] - {m["msg_id"]}:
                casc[r] += 1
    cnt["roots"] = len(root_ids)
    cnt["cascade_total"] = sum(casc.values())
    cnt["roots_with_cascade"] = sum(1 for r in root_ids if casc[r] > 0)
    for lab, down, root in finals:
        if lab is False:
            cnt["final_wrong"] += 1
            cnt["final_wrong_downstream"] += down
            cnt["final_wrong_made_at_end"] += (not down)
        else:
            cnt["final_right"] += 1
            cnt["final_right_downstream"] += down
    return cnt


def main():
    import matplotlib.pyplot as plt
    rows, plot = [], []
    print("Silo-Bench, N = 20 to 100: origin of wrong messages (share of wrong messages, 95% interval over runs); "
          "inheritance; root-error cascades; wrong final answers")
    for exp, mdl in SILO.items():
        per = defaultdict(list)
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if not mt or int(mt.group(2)) not in (20, 50, 100) or not (d / "eval.json").exists():
                continue
            per[mt.group(1)].append(one_run(d))
        runs = [c for cs in per.values() for c in cs]
        if not runs:
            continue

        def share(key, den, idx=None):
            idx = range(len(runs)) if idx is None else idx
            a = sum(runs[i][key] for i in idx)
            b = sum(runs[i][den] for i in idx)
            return a / b if b else np.nan

        def interval(key, den):
            bs = [share(key, den, RNG.integers(0, len(runs), len(runs))) for _ in range(1000)]
            return np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)

        tot = sum(runs, Counter())
        out = dict(model=mdl, runs=len(runs), wrong=tot["wrong"])
        parts = []
        for c in CATS:
            s = share(c, "wrong")
            lo, hi = interval(c, "wrong")
            out[c], out[f"{c} lo"], out[f"{c} hi"] = s, lo, hi
            parts.append(f"{c} {s:.0%} [{lo:.0%}, {hi:.0%}]")
        pw, pr, cg = share("wrong_given_wrong_input", "n_wrong_input"), share("wrong_given_right_inputs", "n_right_inputs"), \
            share("caught", "n_wrong_input")
        pwi, pri = interval("wrong_given_wrong_input", "n_wrong_input"), interval("wrong_given_right_inputs", "n_right_inputs")
        out.update(p_wrong_given_wrong_input=pw, p_wrong_given_right_inputs=pr, caught=cg, n_wrong_input=tot["n_wrong_input"],
                   roots=tot["roots"], cascade_per_root=tot["cascade_total"] / max(1, tot["roots"]),
                   roots_with_cascade=tot["roots_with_cascade"] / max(1, tot["roots"]),
                   final_wrong=tot["final_wrong"], final_wrong_downstream=share("final_wrong_downstream", "final_wrong"),
                   final_right_downstream=share("final_right_downstream", "final_right"))
        print(f"\n  {MODEL_NAME[mdl]} ({len(runs)} runs, {tot['wrong']} wrong messages): " + ", ".join(parts))
        print(f"    P(wrong | cites a wrong input) {pw:.2f} [{pwi[0]:.2f}, {pwi[1]:.2f}] (n={tot['n_wrong_input']}) vs "
              f"P(wrong | all inputs right) {pr:.2f} [{pri[0]:.2f}, {pri[1]:.2f}] (n={tot['n_right_inputs']}); caught "
              f"{cg:.0%} | {tot['roots']} root errors, {out['roots_with_cascade']:.0%} with a wrong descendant, "
              f"{out['cascade_per_root']:.2f} wrong descendants per root | wrong final answers {tot['final_wrong']}: "
              f"downstream of an earlier root error {out['final_wrong_downstream']:.0%} (right final answers: "
              f"{out['final_right_downstream']:.0%})")
        for case, cs in sorted(per.items()):
            t = sum(cs, Counter())
            if t["wrong"] < 10:
                continue
            print(f"      {case}: {t['wrong']} wrong; " + ", ".join(f"{c} {t[c] / t['wrong']:.0%}" for c in CATS)
                  + f"; P(wrong | wrong input) {t['wrong_given_wrong_input'] / max(1, t['n_wrong_input']):.2f} vs "
                  f"| right inputs {t['wrong_given_right_inputs'] / max(1, t['n_right_inputs']):.2f}")
            rows.append(dict(model=mdl, case=case, wrong=t["wrong"], **{c: t[c] / t["wrong"] for c in CATS},
                             p_wrong_given_wrong_input=t["wrong_given_wrong_input"] / max(1, t["n_wrong_input"]),
                             p_wrong_given_right_inputs=t["wrong_given_right_inputs"] / max(1, t["n_right_inputs"])))
        rows.append(dict(case="all", **out))
        plot.append(out)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / "error_origin.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    ax = axes[0]
    cols = dict(zip(CATS, ["#90a4ae", "#ff8f00", "#c62828", "#ef9a9a", "#e0e0e0"]))
    for i, o in enumerate(plot):
        b = 0
        for c in CATS:
            ax.bar(i, 100 * o[c], bottom=b, color=cols[c], label=c if i == 0 else None)
            b += 100 * o[c]
    ax.set_xticks(range(len(plot)), [MODEL_NAME[o["model"]] for o in plot], fontsize=8)
    ax.set_ylabel("% of wrong messages")
    ax.set_title("Silo-Bench: where wrong messages come from", fontsize=10)
    ax.legend(fontsize=7)
    ax = axes[1]
    x = np.arange(len(plot))
    ax.bar(x - 0.2, [o["p_wrong_given_wrong_input"] for o in plot], 0.4, color="#c62828", label="cites a wrong input")
    ax.bar(x + 0.2, [o["p_wrong_given_right_inputs"] for o in plot], 0.4, color="#2e7d32", label="all inputs right")
    ax.set_xticks(x, [MODEL_NAME[o["model"]] for o in plot], fontsize=8)
    ax.set_ylabel("P(message is wrong)")
    ax.set_title("Wrong inputs and wrong outputs", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a26_error_origin")


if __name__ == "__main__":
    main()
