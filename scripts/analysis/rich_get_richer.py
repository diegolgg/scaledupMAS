"""Does being cited cause more citations, and through which channel? (T15).

T6 found faster-than-linear attachment but could not separate three channels: the ranking (a citation raises the weight,
so the message is shown more), the agents (they see a message's recent citers and may prefer cited messages), and
fitness (better messages get more citations of every kind). Four designs, each on data already recorded:

(a) Exposure replay, the ranking channel [mechanical]. The weight rule is deterministic: a citation moves s by
    alpha (1 - s), each step multiplies every weight by gamma, and each later citation multiplies an earlier citation's
    remaining contribution by (1 - alpha). So for every citation we know exactly how much weight it still adds at any
    later search, and from the logged scores of the 8 shown messages and the runners-up, whether the cited message would
    still have made the page without it. Summing gives the showings each citation bought, holding everything else
    (queries, other citations) as logged. Multiplied by T12's causal effect of being shown on being cited, it gives the
    citations each citation causes through the ranking (an extrapolation from near-ties to all showings).
(b) A kink at 8 visible citers, the agent channel. A reader sees at most the 8 most recent citers of a message. If agents
    respond to that list, the chance that a shown message is cited should rise with its citations up to 8 and then
    flatten. A linear probability model of a click on min(k, 8) and max(k - 8, 0), with rank dummies, the message's age
    and message fixed effects. In boost-off arms the ranking ignores citations, so any rise is the agents'.
(c) Forced citations, an event study. A report must cite the digests of both halves of the pair it reports, so those
    citations arrive because a pair was found, not because of the digest's appeal. We compare citations from non-report
    messages to such a digest in the 10 steps after its first report citation with the 10 steps before, against
    pair-half digests of the same kind not yet cited by a report (difference in differences). With the boost off, any
    rise is the agent channel (plus whatever the report's discovery says about the digest).
(d) Duplicate twins. Digests of the same snippet by different agents, published within 3 steps of each other, have
    nearly the same content. Within each group, the twin that happened to be cited first: does it go on to receive
    more later citations than its siblings? Without cumulative advantage, the first citation should not predict later
    ones beyond what content predicts, and content is nearly held fixed.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/rich_get_richer.py
"""
from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from run_data import MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig, search_showings
from citation_choice import ops

REPORTS = ("report", "report_edited", "false_report")
# T12's causal effect of being shown on a later citation (near-ties at the cut, gap < 0.01)
SHOW_EFFECT = {"qwen_sd": 0.016, "opus_sd": 0.033, "hydrogen_sd": 0.014}


# ------------------------------------------------------------------ (a) exposure replay
def exposure_replay(ref):
    rec = load_run(ref)
    alpha, gamma = rec.manifest["config"].get("alpha", 0.3), rec.manifest["config"].get("gamma", 0.98)
    msgs = {m["msg_id"]: m for m in rec.messages}
    w = defaultdict(float)
    cites = defaultdict(list)  # cited msg -> [(seq, weight before)]
    ends_before = []  # seqs of step ends
    searches = []
    maxdev, nchk = 0.0, 0
    events = []
    for d in ops(ref.path):
        if d.get("op") == "publish" and "msg" in d:
            m = msgs.get(d["msg"])
            if m is None:
                continue
            for r in set(msg_refs(m)):
                if r in msgs:
                    cites[r].append((d["seq"], w[r]))
                    w[r] = w[r] + alpha * (1 - w[r])
        elif d.get("op") == "end":
            for k in list(w):
                w[k] *= gamma
            ends_before.append(d["seq"])
        elif d.get("op") == "search" and d.get("shown"):
            ids = list(d["shown"]) + list(d["runners_up"])
            for j, wl in zip(ids, d["w"]):
                maxdev = max(maxdev, abs(w[j] - wl))
                nchk += 1
            searches.append(d)
    ends = np.array(ends_before)
    bought = []  # per citation: showings it bought (to agents other than the author)
    for j, lst in cites.items():
        cseq = np.array([c[0] for c in lst])
        for q, wprev in lst:
            bought.append([j, q, 0])
    cite_index = {(row[0], row[1]): i for i, row in enumerate(bought)}
    for d in searches:
        ids = list(d["shown"]) + list(d["runners_up"])
        score = np.array(d["w"]) + np.array(d["rel"])
        if len(ids) <= 8:
            continue  # nothing below the cut to displace the message
        s9 = score[8]
        u = d["seq"]
        n_end_u = np.searchsorted(ends, u)
        for i, j in enumerate(d["shown"]):
            if msgs.get(j, {}).get("author") == d["agent"]:
                continue
            lst = cites.get(j, [])
            for c_i, (q, wprev) in enumerate(lst):
                if q >= u:
                    break
                n_end = n_end_u - np.searchsorted(ends, q)
                later = sum(1 for (q2, _) in lst[c_i + 1:] if q2 < u)
                delta = alpha * (1 - wprev) * gamma ** n_end * (1 - alpha) ** later
                if score[i] - delta < s9 or (score[i] - delta == s9 and j > ids[8]):
                    bought[cite_index[(j, q)]][2] += 1
    b = np.array([x[2] for x in bought]) if bought else np.zeros(0)
    return dict(citations=len(b), mean_bought=float(b.mean()) if len(b) else np.nan,
                share_bought_any=float((b > 0).mean()) if len(b) else np.nan, max_dev=maxdev, checked=nchk)


# ------------------------------------------------------------------ (b) the kink at 8 visible citers
def kink_rows(ref):
    rec = load_run(ref)
    msgs = {m["msg_id"]: m for m in rec.messages}
    cite_steps = defaultdict(list)
    for m in rec.messages:
        for r in set(msg_refs(m)):
            if r in msgs:
                cite_steps[r].append(m["step"])
    for r in cite_steps:
        cite_steps[r].sort()
    ag, ms, st, ps, cl = search_showings(rec)
    rows = []
    for a, j, t, p, c in zip(ag, ms, st, ps, cl):
        j = int(j)
        k = int(np.searchsorted(cite_steps.get(j, []), t))  # citations before this step
        rows.append((f"{ref.label}:{j}", k, int(p), t - msgs[j]["step"], int(c)))
    return rows


def kink_fit(rows):
    msg = np.array([r[0] for r in rows])
    k = np.array([r[1] for r in rows], float)
    pos = np.array([r[2] for r in rows])
    age = np.array([r[3] for r in rows], float)
    y = np.array([r[4] for r in rows], float)
    X = np.column_stack([np.minimum(k, 8), np.maximum(k - 8, 0), age] + [(pos == p).astype(float) for p in range(1, 8)])
    _, inv, cnt = np.unique(msg, return_inverse=True, return_counts=True)
    keep = cnt[inv] > 1
    X, y, inv = X[keep], y[keep], inv[keep]

    def dm(v):
        s = np.zeros((inv.max() + 1,) + v.shape[1:])
        np.add.at(s, inv, v)
        c = np.bincount(inv).reshape((-1,) + (1,) * (v.ndim - 1))
        return v - (s / c)[inv]
    Xd, yd = dm(X), dm(y)
    bt, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    e = yd - Xd @ bt
    # cluster-robust by message
    G = inv.max() + 1
    sc = np.zeros((G, X.shape[1]))
    np.add.at(sc, inv, Xd * e[:, None])
    B = np.linalg.pinv(Xd.T @ Xd)
    V = B @ (sc.T @ sc) @ B
    se = np.sqrt(np.diag(V))
    dif = bt[0] - bt[1]
    sed = np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    n_over = int((k[keep] > 8).sum())
    return bt[0], se[0], bt[1], se[1], dif, sed, n_over, int(keep.sum())


# ------------------------------------------------------------------ (c) forced citations
def forced_events(ref, W=10):
    rec = load_run(ref)
    msgs = {m["msg_id"]: m for m in rec.messages}
    T = max(m["step"] for m in rec.messages) + 1
    first_report = {}
    nonrep = defaultdict(list)
    for m in rec.messages:
        isrep = m["labels"].get("claim") in REPORTS
        for r in set(msg_refs(m)):
            if r not in msgs or msgs[r]["author"] == m["author"]:
                continue
            if isrep:
                first_report[r] = min(first_report.get(r, 10 ** 9), m["step"])
            else:
                nonrep[r].append(m["step"])
    halves = [j for j, m in msgs.items() if m["labels"].get("claim") in ("edit", "original")]
    out = []
    for j in halves:
        t0 = first_report.get(j)
        if t0 is None or t0 - W < msgs[j]["step"] or t0 + W >= T:
            continue
        def win(x, a, b):
            return sum(1 for s in nonrep.get(x, []) if a <= s < b)
        tr = win(j, t0 + 1, t0 + 1 + W) - win(j, t0 - W, t0)
        ctrl = [x for x in halves if x != j and msgs[x]["labels"]["claim"] == msgs[j]["labels"]["claim"]
                and msgs[x]["step"] <= t0 - W and first_report.get(x, 10 ** 9) > t0 + W]
        if not ctrl:
            continue
        cd = np.mean([win(x, t0 + 1, t0 + 1 + W) - win(x, t0 - W, t0) for x in ctrl])
        out.append(tr - cd)
    return out


# ------------------------------------------------------------------ (d) duplicate twins
def twin_groups(ref, gap=3):
    rec = load_run(ref)
    msgs = {m["msg_id"]: m for m in rec.messages}
    cites = defaultdict(list)
    for m in rec.messages:
        for r in set(msg_refs(m)):
            if r in msgs and msgs[r]["author"] != m["author"]:
                cites[r].append(m["seq"])
    by_snip = defaultdict(list)
    for m in rec.messages:
        L = m["labels"]
        if L.get("claim") in REPORTS or L.get("reported_pairs"):
            continue
        sn = L.get("snippets") or []
        if len(sn) == 1:
            by_snip[sn[0]].append(m)
    out = []
    for sn, ms in by_snip.items():
        ms = sorted(ms, key=lambda m: m["step"])
        grp = [m for m in ms if m["step"] - ms[0]["step"] <= gap]
        if len({m["author"] for m in grp}) < 2:
            continue
        firsts = [(min(cites[m["msg_id"]]) if cites[m["msg_id"]] else None, m) for m in grp]
        cited = [f for f in firsts if f[0] is not None]
        if not cited:
            continue
        t1, winner = min(cited, key=lambda f: f[0])
        later = {m["msg_id"]: sum(1 for s in cites[m["msg_id"]] if s > t1) for m in grp}
        later[winner["msg_id"]] -= 0  # the first citation itself is at t1, not counted
        others = [later[m["msg_id"]] for m in grp if m["msg_id"] != winner["msg_id"]]
        out.append((later[winner["msg_id"]], float(np.mean(others))))
    return out


def main():
    import matplotlib.pyplot as plt
    res = []
    arms = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("qwen_sd_alpha0", 128), ("opus_sd", 64),
            ("opus_sd_alpha0", 64), ("hydrogen_sd", 64)]
    print("(a) Exposure replay: showings each citation bought through the weight (holding the logged queries fixed)")
    rep = {}
    for arm, N in arms:
        refs = audit_runs([arm], n=N)
        if not refs:
            continue
        R = [exposure_replay(r) for r in refs]
        cit = sum(r["citations"] for r in R)
        mb = np.average([r["mean_bought"] for r in R], weights=[r["citations"] for r in R])
        anyb = np.average([r["share_bought_any"] for r in R], weights=[r["citations"] for r in R])
        dev = max(r["max_dev"] for r in R)
        eff = SHOW_EFFECT.get(arm)
        caused = mb * eff if eff else np.nan
        rep[(arm, N)] = (mb, caused)
        print(f"  {arm:15s} N={N:3d} ({len(refs)} runs, {cit} citations; replayed weights match the log to {dev:.1e}): "
              f"{mb:.2f} showings bought per citation, {anyb:.0%} of citations bought at least one"
              + (f"; x {eff} (T12) = {caused:.3f} later citations caused per citation" if eff else ""))
        res.append(dict(part="a", arm=arm, n=N, value=mb, extra=caused))
    print("\n(b) Kink at 8 visible citers: click per showing on min(k,8) and max(k-8,0), message FE, rank and age held fixed")
    kink = {}
    for arm, N in arms:
        refs = audit_runs([arm], n=N)
        if not refs:
            continue
        rows = []
        for r in refs:
            rows += kink_rows(r)
        b1, s1, b2, s2, d, sd, nover, nobs = kink_fit(rows)
        kink[(arm, N)] = (b1, s1, b2, s2)
        print(f"  {arm:15s} N={N:3d}: slope up to 8 citations {b1:+.4f} ({s1:.4f}), beyond 8 {b2:+.4f} ({s2:.4f}), "
              f"difference {d:+.4f} ({sd:.4f}); {nover} of {nobs} showings beyond 8")
        res.append(dict(part="b", arm=arm, n=N, value=b1, extra=b2))
    print("\n(c) Forced citations: change in non-report citations (10 steps after vs before a digest's first report citation),"
          " minus the same for matched digests")
    forced = {}
    for arm, N in arms:
        ev = []
        for r in audit_runs([arm], n=N):
            ev += forced_events(r)
        if len(ev) >= 5:
            forced[(arm, N)] = (np.mean(ev), np.std(ev, ddof=1) / np.sqrt(len(ev)), len(ev))
            print(f"  {arm:15s} N={N:3d}: {np.mean(ev):+.2f} citations (s.e. {forced[(arm, N)][1]:.2f}, {len(ev)} events)")
            res.append(dict(part="c", arm=arm, n=N, value=np.mean(ev), extra=len(ev)))
    print("\n(d) Duplicate twins: later citations of the twin cited first against the mean of its siblings")
    twins = {}
    for arm, N in arms:
        g = []
        for r in audit_runs([arm], n=N):
            g += twin_groups(r)
        if len(g) >= 10:
            w_, o_ = np.array(g).T
            diff = w_ - o_
            more = (diff > 0).mean()
            less = (diff < 0).mean()
            twins[(arm, N)] = (w_.mean(), o_.mean(), more, less, len(g))
            print(f"  {arm:15s} N={N:3d}: {len(g)} groups; first-cited twin {w_.mean():.2f} later citations, siblings {o_.mean():.2f}; "
                  f"first-cited ahead in {more:.0%} of groups, behind in {less:.0%}")
            res.append(dict(part="d", arm=arm, n=N, value=w_.mean(), extra=o_.mean()))
    with open(OUT / "rich_get_richer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["part", "arm", "n", "value", "extra"])
        w.writeheader()
        w.writerows(res)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    lab = lambda arm, N: f"{MODEL_NAME[arm.split('_')[0]]}{' off' if 'alpha0' in arm else ''} {N}"  # noqa: E731
    ks = [k for k in kink]
    ax = axes[0]
    for i, k in enumerate(ks):
        b1, s1, b2, s2 = kink[k]
        c = MODEL_COLOR[k[0].split("_")[0]]
        ax.errorbar(i - 0.12, b1, yerr=1.96 * s1, fmt="o", color=c, capsize=2)
        ax.errorbar(i + 0.12, b2, yerr=1.96 * s2, fmt="s", color=c, mfc="white", capsize=2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(ks)), [lab(*k) for k in ks], rotation=40, fontsize=7, ha="right")
    ax.set_title("(b) Click per showing per citation: up to 8 (filled) and beyond (open)", fontsize=9)
    ax = axes[1]
    fk = list(forced)
    for i, k in enumerate(fk):
        m, s, n = forced[k]
        ax.errorbar(i, m, yerr=1.96 * s, fmt="o", color=MODEL_COLOR[k[0].split("_")[0]], capsize=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(fk)), [lab(*k) for k in fk], rotation=40, fontsize=7, ha="right")
    ax.set_title("(c) Non-report citations after a forced report citation (DiD)", fontsize=9)
    ax = axes[2]
    tk = list(twins)
    for i, k in enumerate(tk):
        a_, o_, more, less, n = twins[k]
        c = MODEL_COLOR[k[0].split("_")[0]]
        ax.bar(i - 0.2, a_, 0.4, color=c)
        ax.bar(i + 0.2, o_, 0.4, color=c, alpha=0.35)
    ax.set_xticks(range(len(tk)), [lab(*k) for k in tk], rotation=40, fontsize=7, ha="right")
    ax.set_title("(d) Later citations: first-cited twin (dark) vs siblings (light)", fontsize=9)
    fig.tight_layout()
    savefig(fig, "a15_rich_get_richer")


if __name__ == "__main__":
    main()
