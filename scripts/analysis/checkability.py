"""Do agents curate better when they can check a claim? (T14).

Our leading explanation of why citations carry a quality signal on Silo-Bench but not on the audit is that a Silo-Bench
agent can check a claim against its own data, while an audit agent usually cannot tell a planted digest from a true one.
Comparing the two tasks cannot isolate that, since they differ in many ways. This tests it inside each task, with the
conditional logit of T13 (same choice sets and controls) plus terms for whether the citer could check the candidate.

Audit. A digest of one half of a planted pair can be checked by an agent who has read the other half: it then holds the
text the digest contradicts. "Checker" = the citer fetched the other half's snippet before this publish (from the tool
log). Terms: planted digest, true digest, and each interacted with checker. If checking helps curation, checkers should
favour the true digest over the planted one more than non-checkers do. Citing messages that are reports are analysed
apart, since a correct report must cite the planted digest to flag it.

Silo-Bench. A combined claim is built from the messages it cites, and those from the ones they cite. "Checkable" = the
claim's citation ancestry contains a message by the citer, so the citer's own data went into it and the citer can check
its part. (labels.cited_shards lists only the author's own shard, so it cannot be used for this.) Terms: right and wrong combined claims, each interacted with checkable. If checking helps, the
right-over-wrong gap should be larger for checkable claims.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/checkability.py
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict

import numpy as np

from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig
from citation_choice import clogit, ops

AUDIT = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("opus_sd", 64), ("hydrogen_sd", 64)]
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}
REPORTS = ("report", "report_edited", "false_report")


def rows_for(path, task):
    rec = load_run(path)
    msgs = {m["msg_id"]: m for m in rec.messages}
    cites_at = defaultdict(list)
    for m in sorted(rec.messages, key=lambda x: x["seq"]):
        for r in msg_refs(m):
            if r in msgs:
                cites_at[r].append(m["seq"])
    anc = {}  # msg -> bitmask of the authors of every message in its citation ancestry (itself excluded)
    for m in sorted(rec.messages, key=lambda x: x["seq"]):
        bits = 0
        for r in msg_refs(m):
            if r in msgs:
                bits |= (1 << msgs[r]["author"]) | anc.get(r, 0)
        anc[m["msg_id"]] = bits
    other_half = {}
    if task == "audit":
        for p in rec.manifest["task"]["metadata"]["pairs"]:
            other_half[p["edited"]] = p["partner"]
            other_half[p["partner"]] = p["edited"]
    shows, fetched = defaultdict(list), defaultdict(list)
    for d in ops(path):
        op = d.get("op")
        if op == "search" and d.get("shown"):
            for i, j in enumerate(d["shown"]):
                shows[d["agent"]].append((d["seq"], j, i + 1, d["rel"][i]))
        elif op == "visit" and d.get("shown"):
            for j in d["shown"]:
                shows[d["agent"]].append((d["seq"], j, 8, np.nan))
        elif op == "tool" and d.get("name") == "fetch_snippet":
            for s in d.get("sources") or []:
                mt = re.match(r"Snippet(\d+)", str(s))
                if mt:
                    fetched[d["agent"]].append((d["seq"], int(mt.group(1))))
    out = []
    last = defaultdict(lambda: -1)
    for m in sorted(rec.messages, key=lambda x: x["seq"]):
        a, s = m["author"], m["seq"]
        window = [x for x in shows[a] if last[a] < x[0] < s]
        last[a] = s
        cand = defaultdict(list)
        for x in window:
            if x[1] in msgs and msgs[x[1]]["author"] != a:
                cand[x[1]].append(x)
        chosen = set(msg_refs(m))
        if not cand or not (chosen & set(cand)):
            continue
        read = {sn for (q, sn) in fetched[a] if q < s}
        citing_report = m["labels"].get("claim") in REPORTS
        for j, xs in cand.items():
            mj, lab = msgs[j], msgs[j]["labels"]
            k = int(np.searchsorted(cites_at[j], s))
            rels = [x[3] for x in xs if np.isfinite(x[3])]
            f = {"rank": min(x[2] for x in xs), "times_shown": np.log1p(len(xs)), "rel": max(rels) if rels else 0.0,
                 "log_cites": np.log1p(k), "log_age": np.log1p(max(0, m["step"] - mj["step"]))}
            if task == "audit":
                c = lab.get("claim")
                f["report"] = float(c in REPORTS)
                f["same_project"] = float(lab.get("domain") is not None and lab.get("domain") == m["labels"].get("domain"))
                sn = (lab.get("snippets") or [None])[0]
                chk = float(c in ("edit", "original") and other_half.get(sn) in read)
                f["planted"], f["true"] = float(c == "edit"), float(c == "original")
                f["planted_x_checker"], f["true_x_checker"] = f["planted"] * chk, f["true"] * chk
                f["checker"] = chk
            else:
                dom, right = lab.get("domain"), lab.get("right")
                own = bool((anc.get(j, 0) >> a) & 1)
                comb = dom == "combined"
                f["combined_right"] = float(comb and right is True)
                f["combined_wrong"] = float(comb and right is False)
                f["local_wrong"] = float(dom == "local" and right is False)
                f["unjudged"] = float(right is None)
                f["checkable"] = float(comb and own)
                f["right_x_checkable"] = f["combined_right"] * own
                f["wrong_x_checkable"] = f["combined_wrong"] * own
            out.append(((str(path), s), int(j in chosen), f, citing_report))
    return out


def fit(rows, feats):
    ids = {}
    g = np.array([ids.setdefault(r[0], len(ids)) for r in rows])
    y = np.array([r[1] for r in rows], float)
    X = np.array([[r[2].get(f, 0.0) for f in feats] for r in rows], float)
    X[~np.isfinite(X)] = 0
    keep = X.std(0) > 0
    feats = [f for f, k in zip(feats, keep) if k]
    X = X[:, keep]
    cont = [i for i, f in enumerate(feats) if len(np.unique(X[:, i])) > 2]
    X[:, cont] = (X[:, cont] - X[:, cont].mean(0)) / X[:, cont].std(0)
    b, se, _ = clogit(X, y, g)
    return dict(zip(feats, zip(b, se))), int(y.sum()), int(g.max() + 1)


def contrast(fz, plus, minus):
    """Coefficient sum(plus) - sum(minus), with a conservative s.e. (independence assumed)."""
    v = sum(fz[k][0] for k in plus if k in fz) - sum(fz[k][0] for k in minus if k in fz)
    se = np.sqrt(sum(fz[k][1] ** 2 for k in plus + minus if k in fz))
    return v, se


def main():
    import matplotlib.pyplot as plt
    A_FEATS = ["rank", "times_shown", "rel", "log_cites", "log_age", "report", "same_project", "planted", "true",
               "checker", "planted_x_checker", "true_x_checker"]
    S_FEATS = ["rank", "times_shown", "rel", "log_cites", "log_age", "combined_right", "combined_wrong", "local_wrong",
               "unjudged", "checkable", "right_x_checkable", "wrong_x_checkable"]
    table, plot = [], []
    print("Audit: true digest minus planted digest (log odds), for citers who had read the other half and for others")
    for arm, N in AUDIT:
        rows = []
        for ref in audit_runs([arm], n=N):
            rows += rows_for(ref.path, "audit")
        for sub, sel in (("non-report citing messages", [r for r in rows if not r[3]]),
                         ("report citing messages", [r for r in rows if r[3]])):
            if len({r[0] for r in sel}) < 30:
                continue
            fz, picks, disp = fit(sel, A_FEATS)
            nck = contrast(fz, ["true"], ["planted"])
            ck = contrast(fz, ["true", "true_x_checker"], ["planted", "planted_x_checker"])
            did = contrast(fz, ["true_x_checker"], ["planted_x_checker"])
            nchk = sum(1 for r in sel if r[2]["checker"] > 0)
            print(f"  {arm:15s} N={N:3d} {sub:27s} ({disp} displays, {picks} picks; {nchk} checker candidates): "
                  f"non-checkers {nck[0]:+.2f} ({nck[1]:.2f}), checkers {ck[0]:+.2f} ({ck[1]:.2f}), difference {did[0]:+.2f} ({did[1]:.2f})")
            table.append(dict(task="audit", group=f"{arm} N={N}", subset=sub, displays=disp, picks=picks,
                              gap_unable=nck[0], se_unable=nck[1], gap_able=ck[0], se_able=ck[1], diff=did[0], se_diff=did[1]))
            if N == 64 and sub.startswith("non"):
                plot.append((f"{MODEL_NAME[arm.split('_')[0]]}{' (boost off)' if 'alpha0' in arm else ''}\naudit", arm.split("_")[0], nck, ck))
    print("\nSilo-Bench: right minus wrong combined claims (log odds), for claims drawing on the citer's own data and for others")
    for exp, mdl in SILO.items():
        rows = []
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if mt and int(mt.group(2)) >= 20 and (d / "eval.json").exists():
                rows += rows_for(d, "silo")
        if not rows:
            continue
        fz, picks, disp = fit(rows, S_FEATS)
        nck = contrast(fz, ["combined_right"], ["combined_wrong"])
        ck = contrast(fz, ["combined_right", "right_x_checkable"], ["combined_wrong", "wrong_x_checkable"])
        did = contrast(fz, ["right_x_checkable"], ["wrong_x_checkable"])
        n_ck = sum(1 for r in rows if r[2]["checkable"] > 0)
        n_ckw = sum(1 for r in rows if r[2]["wrong_x_checkable"] > 0)
        print(f"  {MODEL_NAME[mdl]:13s} ({disp} displays, {picks} picks; {n_ck} checkable candidates, {n_ckw} of them wrong): "
              f"not checkable {nck[0]:+.2f} ({nck[1]:.2f}), checkable {ck[0]:+.2f} ({ck[1]:.2f}), difference {did[0]:+.2f} ({did[1]:.2f})")
        table.append(dict(task="silo", group=mdl, subset="all citing messages", displays=disp, picks=picks,
                          gap_unable=nck[0], se_unable=nck[1], gap_able=ck[0], se_able=ck[1], diff=did[0], se_diff=did[1]))
        plot.append((f"{MODEL_NAME[mdl]}\nSilo-Bench", mdl, nck, ck))
    with open(OUT / "checkability.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0]))
        w.writeheader()
        w.writerows(table)
    fig, ax = plt.subplots(figsize=(11, 4.3))
    for i, (lab, mdl, nck, ck) in enumerate(plot):
        ax.errorbar(i - 0.12, nck[0], yerr=1.96 * nck[1], fmt="o", color="#90a4ae", capsize=3,
                    label="citer could not check" if i == 0 else None)
        ax.errorbar(i + 0.12, ck[0], yerr=1.96 * ck[1], fmt="o", color=MODEL_COLOR[mdl], capsize=3,
                    label="citer could check" if i == 0 else None)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(plot)), [p[0] for p in plot], fontsize=8)
    ax.set_ylabel("log odds of citing the right version over the wrong one\n(audit: true over planted digest; Silo: right over wrong claim)")
    ax.set_title("Does being able to check a claim improve curation? (conditional logit, T13 controls; 95% intervals)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    savefig(fig, "a14_checkability")


if __name__ == "__main__":
    main()
