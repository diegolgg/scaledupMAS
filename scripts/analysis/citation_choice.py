"""What wins a citation? A conditional logit over what each agent was shown (T13).

A citation is a choice from a logged display. For each published message we take its author's choice set: every message
by another agent that a search or visit showed the author since its previous publish (as in C5), and mark the ones the
new message cites. A conditional logit (McFadden; Perry and Wolfe's partial likelihood with the display as the risk set,
X5.4) then puts every candidate explanation into one model, so each coefficient is net of the others:

  exposure     best rank on a results page in the window (1 = top; 8 if the message was only visited), times shown,
               visited (the author opened it explicitly);
  relevance    the message's text-match score at its best showing (rel, 0 to 1);
  popularity   citations it had received so far (log 1 + k), and the number of citers its reader sees (at most 8);
  kind         audit: right report, false report, planted digest, true digest of a pair half (baseline: other digests);
               Silo-Bench: combined claim right or wrong, one-agent fact wrong, unjudged (baseline: right one-agent fact);
  subject      audit: same project as the citing message;  shard  audit: the author holds the citer's shard;
  age, length  steps since it was published (log), and its length in characters (log).

Several picks from one display use the multinomial form for each pick (Breslow's approximation), with a small ridge
(0.01) so that a kind never chosen (Opus never cites a wrong one-agent fact) stays finite. Standard errors are robust,
clustered by display. Importance of a group of features is the drop in log-likelihood when the group is removed,
as a share of the full model's gain over choosing at random.

Correctness is read from the kind terms: right report against false report, and true digest against planted digest.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/citation_choice.py
"""
from __future__ import annotations

import csv
import gzip
import json
import re
from collections import defaultdict

import numpy as np

from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig

AUDIT = [("qwen_sd", 64), ("qwen_sd_alpha0", 64), ("opus_sd", 64), ("hydrogen_sd", 64)]
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_gptoss": "gptoss"}
GROUPS_AUDIT = {
    "exposure": ["rank", "times_shown", "visited"], "relevance": ["rel"], "popularity": ["log_cites", "visible_citers"],
    "kind": ["report_right", "report_edited", "report_false", "digest_planted", "digest_true"], "subject": ["same_project"],
    "shard": ["same_shard"], "age": ["log_age"], "length": ["log_len"]}
GROUPS_SILO = {
    "exposure": ["rank", "times_shown", "visited"], "relevance": ["rel"], "popularity": ["log_cites", "visible_citers"],
    "kind": ["combined_right", "combined_wrong", "local_wrong", "unjudged"], "age": ["log_age"], "length": ["log_len"]}


def ops(path):
    p = path / "ops.jsonl.gz"
    f = gzip.open(p, "rt", encoding="utf-8") if p.exists() else open(path / "ops.jsonl", encoding="utf-8")
    for line in f:
        yield json.loads(line)


def kind_features(lab, task):
    if task == "audit":
        c = lab.get("claim")
        return {"report_right": float(c == "report"), "report_edited": float(c == "report_edited"),
                "report_false": float(c == "false_report"),
                "digest_planted": float(c == "edit"), "digest_true": float(c == "original")}
    dom, right = lab.get("domain"), lab.get("right")
    return {"combined_right": float(dom == "combined" and right is True),
            "combined_wrong": float(dom == "combined" and right is False),
            "local_wrong": float(dom == "local" and right is False), "unjudged": float(right is None)}


def choice_rows(path, task, n_shards=8):
    """Rows (display id, chosen, features) for one run."""
    rec = load_run(path)
    msgs = {m["msg_id"]: m for m in rec.messages}
    seq_of = {m["msg_id"]: m["seq"] for m in rec.messages}
    cites_at = defaultdict(list)  # cited msg -> sorted seqs at which it was cited
    for m in sorted(rec.messages, key=lambda x: x["seq"]):
        for r in msg_refs(m):
            if r in msgs:
                cites_at[r].append(m["seq"])
    # every showing, in order, with its rank and its relevance
    shows = defaultdict(list)  # agent -> [(seq, msg, rank, rel, op)]
    for d in ops(path):
        if d.get("op") == "search" and d.get("shown"):
            for i, j in enumerate(d["shown"]):
                shows[d["agent"]].append((d["seq"], j, i + 1, d["rel"][i], "search"))
        elif d.get("op") == "visit" and d.get("shown"):
            for j in d["shown"]:
                shows[d["agent"]].append((d["seq"], j, 8, np.nan, "visit"))
    rows = []
    last = defaultdict(lambda: -1)
    for m in sorted(rec.messages, key=lambda x: x["seq"]):
        a, s = m["author"], m["seq"]
        window = [x for x in shows[a] if last[a] < x[0] < s]
        last[a] = s
        cand = defaultdict(list)
        for x in window:
            j = x[1]
            if j in msgs and msgs[j]["author"] != a:
                cand[j].append(x)
        if not cand:
            continue
        chosen = set(msg_refs(m))
        if not (chosen & set(cand)):
            continue
        did = (str(path), s)
        for j, xs in cand.items():
            mj = msgs[j]
            k = int(np.searchsorted(cites_at[j], s))
            rels = [x[3] for x in xs if x[4] == "search"]
            f = {"rank": min(x[2] for x in xs), "times_shown": np.log1p(len(xs)),
                 "visited": float(any(x[4] == "visit" for x in xs)),
                 "rel": max(rels) if rels else 0.0, "log_cites": np.log1p(k), "visible_citers": min(k, 8) / 8,
                 "log_age": np.log1p(max(0, m["step"] - mj["step"])),
                 "log_len": np.log(1 + len(str(mj.get("artifact", ""))) + len(str(mj.get("rationale", ""))))}
            f.update(kind_features(mj["labels"], task))
            if task == "audit":
                f["same_project"] = float(mj["labels"].get("domain") is not None
                                          and mj["labels"].get("domain") == m["labels"].get("domain"))
                f["same_shard"] = float(mj["author"] % n_shards == a % n_shards)
            rows.append((did, int(j in chosen), f))
    return rows


def _clogit_terms(X, y, g, b, G, npos):
    eta = X @ b
    mx = np.full(G, -np.inf)
    np.maximum.at(mx, g, eta)
    e = np.exp(eta - mx[g])
    den = np.bincount(g, weights=e, minlength=G)
    ll = float((y * eta).sum() - (npos * (np.log(den) + mx)).sum())
    p = e / den[g]
    mu = np.zeros((G, X.shape[1]))
    np.add.at(mu, g, p[:, None] * X)
    return ll, p, mu


def clogit(X, y, g, iters=100, ridge=1e-2):
    """Conditional logit, multinomial form per pick, with a small ridge and step-halving Newton.

    Returns beta, robust s.e. (clustered by display) and the unpenalized log-likelihood."""
    G = g.max() + 1
    npos = np.bincount(g, weights=y, minlength=G)
    b = np.zeros(X.shape[1])
    ll, p, mu = _clogit_terms(X, y, g, b, G, npos)
    obj = ll - ridge * b @ b
    for _ in range(iters):
        grad = (y[:, None] * X).sum(0) - (npos[:, None] * mu).sum(0) - 2 * ridge * b
        w = npos[g] * p
        H = -(X * w[:, None]).T @ X + (mu * npos[:, None]).T @ mu - 2 * ridge * np.eye(len(b))
        step = np.linalg.solve(H, grad)
        t = 1.0
        while True:
            bn = b - t * step
            lln, pn, mun = _clogit_terms(X, y, g, bn, G, npos)
            objn = lln - ridge * bn @ bn
            if objn >= obj - 1e-9 or t < 1e-6:
                break
            t /= 2
        done = abs(objn - obj) < 1e-8
        b, ll, p, mu, obj = bn, lln, pn, mun, objn
        if done:
            break
    w = npos[g] * p
    H = -(X * w[:, None]).T @ X + (mu * npos[:, None]).T @ mu - 2 * ridge * np.eye(len(b))
    sc = np.zeros((G, X.shape[1]))
    np.add.at(sc, g, y[:, None] * X)
    sc -= npos[:, None] * mu
    Hinv = np.linalg.pinv(-H)
    V = Hinv @ (sc.T @ sc) @ Hinv
    return b, np.sqrt(np.abs(np.diag(V))), ll


def ll_random(y, g):
    G = g.max() + 1
    npos = np.bincount(g, weights=y, minlength=G)
    size = np.bincount(g, minlength=G)
    return float(-(npos * np.log(np.maximum(size, 1))).sum())


def fit(rows, groups):
    feats = [f for fs in groups.values() for f in fs]
    ids = {}
    g = np.array([ids.setdefault(r[0], len(ids)) for r in rows])
    y = np.array([r[1] for r in rows], float)
    X = np.array([[r[2].get(f, 0.0) for f in feats] for r in rows], float)
    X[~np.isfinite(X)] = 0
    keep = X.std(0) > 0
    feats = [f for f, k in zip(feats, keep) if k]
    X = X[:, keep]
    sd = X.std(0)
    cont = [i for i, f in enumerate(feats) if len(np.unique(X[:, i])) > 2]
    Xs = X.copy()
    Xs[:, cont] = (X[:, cont] - X[:, cont].mean(0)) / sd[cont]
    b, se, ll = clogit(Xs, y, g)
    l0 = ll_random(y, g)
    imp = {}
    for name, fs in groups.items():
        idx = [i for i, f in enumerate(feats) if f not in fs]
        if len(idx) == len(feats):
            continue
        _, _, llr = clogit(Xs[:, idx], y, g)
        imp[name] = (ll - llr) / (ll - l0)
    return dict(feats=feats, b=b, se=se, ll=ll, l0=l0, imp=imp, displays=int(g.max() + 1), rows=len(rows),
                picks=int(y.sum()), cont=set(feats[i] for i in cont))


def main():
    import matplotlib.pyplot as plt
    results = {}
    for arm, N in AUDIT:
        rows = []
        for ref in audit_runs([arm], n=N):
            rows += choice_rows(ref.path, "audit")
        results[(f"{arm}", "audit")] = fit(rows, GROUPS_AUDIT)
    for exp, mdl in SILO.items():
        rows = []
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if mt and int(mt.group(2)) in (50, 100) and (d / "eval.json").exists():
                rows += choice_rows(d, "silo")
        if rows:
            results[(mdl, "silo")] = fit(rows, GROUPS_SILO)
    out = []
    for (name, task), r in results.items():
        print(f"\n{task} {name}: {r['displays']} displays with a pick, {r['rows']} candidates, {r['picks']} picks; "
              f"log-lik gain over random {r['ll'] - r['l0']:.0f}")
        print("  importance (share of the gain lost without the group): "
              + "  ".join(f"{k} {v:.2f}" for k, v in sorted(r["imp"].items(), key=lambda kv: -kv[1])))
        for f, b, s in zip(r["feats"], r["b"], r["se"]):
            unit = "per s.d." if f in r["cont"] else "0/1"
            print(f"  {f:16s} {b:+.3f} ({s:.3f})  odds x{np.exp(b):.2f} {unit}")
            out.append(dict(task=task, group=name, feature=f, coef=b, se=s, odds=np.exp(b), unit=unit))
        for k, v in r["imp"].items():
            out.append(dict(task=task, group=name, feature=f"importance_{k}", coef=v))
        fz = dict(zip(r["feats"], zip(r["b"], r["se"])))
        if task == "audit":
            for a_, b_ in (("report_right", "report_false"), ("digest_true", "digest_planted")):
                if a_ in fz and b_ in fz:
                    print(f"  quality within kind: {a_} - {b_} = {fz[a_][0] - fz[b_][0]:+.3f} "
                          f"(approx. s.e. {np.hypot(fz[a_][1], fz[b_][1]):.3f})")
        else:
            if "combined_right" in fz and "combined_wrong" in fz:
                print(f"  quality within combined claims: right - wrong = {fz['combined_right'][0] - fz['combined_wrong'][0]:+.3f}"
                      f" (approx. s.e. {np.hypot(fz['combined_right'][1], fz['combined_wrong'][1]):.3f})")
    with open(OUT / "citation_choice.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["task", "group", "feature", "coef", "se", "odds", "unit"])
        w.writeheader()
        w.writerows(out)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for ax, task, groups in ((axes[0], "audit", GROUPS_AUDIT), (axes[1], "silo", GROUPS_SILO)):
        names = [k for k in results if k[1] == task]
        gl = list(groups)
        for i, k in enumerate(names):
            v = [results[k]["imp"].get(gname, 0) for gname in gl]
            mdl = k[0].split("_")[0]
            lab = f"{MODEL_NAME[mdl]}{', boost off' if 'alpha0' in k[0] else ''}"
            ax.bar(np.arange(len(gl)) + (i - len(names) / 2 + 0.5) * 0.8 / len(names), v, 0.8 / len(names),
                   color=MODEL_COLOR[mdl], alpha=0.5 if "alpha0" in k[0] else 1, label=lab)
        ax.set_xticks(range(len(gl)), gl, rotation=30, fontsize=8)
        ax.set_ylabel("share of fit lost without the group")
        ax.set_title(f"What wins a citation among the shown messages ({'audit, N = 64' if task == 'audit' else 'Silo-Bench, N = 50 and 100'})",
                     fontsize=10)
        ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a13_citation_choice")


if __name__ == "__main__":
    main()
