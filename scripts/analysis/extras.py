"""T10: five short analyses, T10.1 to T10.5.

10.1 Scaling with N. Density and a message's audience (distinct agents shown it) across the grid, from
     out/analysis/run_stats.csv (scripts/analysis/run_pca.py). Lecture 8's sparse regime: density ~ N^-1 means bounded degree.
10.2 Duplicated work. On the audit, a digest of a passage that already has another agent's digest is a duplicate; we
     follow the duplicate share over a run and ask whether the author had been shown the earlier digest before writing
     (the board's promise that agents search before they work).
10.3 Influence on final answers. Do agents who cite each other end with the same answers beyond chance? Answer similarity
     (audit: Jaccard of the pairs each agent found; Silo-Bench: the same final value) of linked against unlinked agent
     pairs, with a permutation null that shuffles agents within their shard (audit) or within the run (Silo-Bench).
10.4 Content along citation chains. On Silo-Bench, a wrong message either cites a wrong message (an inherited error) or
     not (an error that enters there); P(wrong | cites a wrong message) against P(wrong | cites only right ones).
10.5 Silo-Bench against its prescribed pattern (task.metadata.optimal_topology): a star for I-01 and I-03 (fit: share
     of other agents citing the most cited agent), a chain for II-11 (fit: share of citations to the previous agent),
     all-to-all for III-21 and III-23 (fit: density). Does fit predict success within case, N and model?

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/extras.py
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict

import numpy as np

from run_data import (HUB, MODEL_COLOR, MODEL_NAME, OUT, agent_matrix, audit_runs, load_run, msg_refs, savefig)

SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_hydrogen_medium": "hydrogen",
        "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}
CASES = ("I-01", "I-03", "II-11", "III-21", "III-23")


def silo_runs():
    for exp, mdl in SILO.items():
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if mt and (d / "eval.json").exists() and int(mt.group(2)) >= 5:
                yield d, mdl, mt.group(1), int(mt.group(2))


# ---------------------------------------------------------------- 10.1
def scaling(ax):
    rows = list(csv.DictReader(open(OUT / "run_stats.csv")))
    print("10.1 Scaling with N: slope of log density and log audience on log N")
    groups = [("audit", "qwen_sd"), ("audit", "qwen_d")] + [("silo", m) for m in ("qwen", "gptoss", "qwen9b", "opus")]
    for task, key in groups:
        sel = [r for r in rows if r["task"] == task and (r["case"] == key if task == "audit" else r["model"] == key)
               and float(r["alpha"]) > 0]
        N = np.array([float(r["n"]) for r in sel])
        if len(set(N)) < 3:
            continue
        dens = np.array([float(r["density"]) for r in sel])
        aud = np.array([float(r["audience"]) for r in sel])
        ok = (dens > 0) & (aud > 0)
        b_d = np.polyfit(np.log(N[ok]), np.log(dens[ok]), 1)[0]
        b_a = np.polyfit(np.log(N[ok]), np.log(aud[ok]), 1)[0]
        means = {n: aud[N == n].mean() for n in sorted(set(N))}
        print(f"  {task:5s} {key:8s}: density ~ N^{b_d:+.2f}, audience ~ N^{b_a:+.2f}; audience by N "
              + " ".join(f"{int(n)}:{v:.1f}" for n, v in means.items()))
        mdl = key.split("_")[0]
        ax.plot(list(means), list(means.values()), marker="o" if task == "silo" else "s",
                ls="-" if task == "silo" else "--", color=MODEL_COLOR[mdl],
                label=f"{MODEL_NAME[mdl]}, {'Silo-Bench' if task == 'silo' else key.replace('qwen_', 'audit ')}")
    ax.set_xscale("log")
    ax.set_xlabel("number of agents")
    ax.set_ylabel("distinct agents shown each message")
    ax.set_title("10.1 A message's audience grows more slowly than N", fontsize=10)
    ax.legend(fontsize=6)


# ---------------------------------------------------------------- 10.2
def duplicates(ax):
    print("\n10.2 Duplicated work on the audit (digests of a passage that already had another agent's digest)")
    for arm, N in (("qwen_sd", 16), ("qwen_sd", 64), ("qwen_sd", 128), ("qwen_d", 64), ("opus_sd", 64), ("hydrogen_sd", 64)):
        refs = audit_runs([arm], n=N)
        if not refs:
            continue
        dup_by_dec = np.zeros(10)
        tot_by_dec = np.zeros(10)
        dups = shown_before = 0
        for ref in refs:
            rec = load_run(ref)
            msgs = sorted(rec.messages, key=lambda m: (m["step"], m["msg_id"]))
            T = max(m["step"] for m in msgs) + 1
            E = rec.exposures
            seen = defaultdict(set)  # agent -> set of (msg) shown, with step
            first_seen = {}
            for a, j, st, op in zip(E.agent.tolist(), E.msg.tolist(), E.step.tolist(), E.op.tolist()):
                if op != "publish":
                    first_seen.setdefault((a, j), st)
            digests = defaultdict(list)  # snippet -> [(step, author, msg)]
            for m in msgs:
                L = m["labels"]
                if L.get("reported_pairs") or L.get("claim") in ("report", "report_edited", "false_report"):
                    continue
                for s in L.get("snippets") or []:
                    earlier = [x for x in digests[s] if x[1] != m["author"]]
                    dec = min(9, int(10 * m["step"] / T))
                    tot_by_dec[dec] += 1
                    if earlier:
                        dup_by_dec[dec] += 1
                        dups += 1
                        if any(first_seen.get((m["author"], x[2]), 10 ** 9) < m["step"] for x in earlier):
                            shown_before += 1
                    digests[s].append((m["step"], m["author"], m["msg_id"]))
        share = np.where(tot_by_dec >= 30, dup_by_dec / np.maximum(tot_by_dec, 1), np.nan)  # hide tenths with < 30 digests
        print(f"  {arm:12s} N={N:3d} ({len(refs)}): duplicate share by tenth of the run "
              + " ".join(f"{x:.2f}" for x in share) + f" | duplicates whose author had been shown the earlier digest: "
              f"{shown_before}/{dups} = {shown_before/max(1,dups):.2f}")
        if N == 64:
            mdl = arm.split("_")[0]
            ax.plot(np.arange(5, 100, 10), share, marker="o", ls="-" if arm.endswith("sd") else "--", color=MODEL_COLOR[mdl],
                    label=f"{MODEL_NAME[mdl]}{'' if arm.endswith('sd') else ', unsharded'}")
    ax.set_xlabel("% of the run's steps")
    ax.set_ylabel("share of digests that duplicate another agent's")
    ax.set_title("10.2 Duplicated digests rise as the board fills", fontsize=10)
    ax.legend(fontsize=7)


# ---------------------------------------------------------------- 10.3
def answer_influence(ax):
    rng = np.random.default_rng(0)
    print("\n10.3 Do agents who cite each other end with the same answers? (linked minus unlinked similarity, permutation p)")
    out = []
    for arm in ("qwen_sd", "opus_sd", "hydrogen_sd"):
        for ref in audit_runs([arm], n=64):
            rec = load_run(ref)
            n = rec.manifest["config"]["num_agents"]
            ans = rec.eval["evaluation"]["answers"]
            sets = [frozenset(q for q, v in enumerate(ans[a]) if v == "exact") if a < len(ans) else frozenset() for a in range(n)]
            W = agent_matrix(rec.messages, n)
            L = (W + W.T) > 0
            S = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    u = sets[i] | sets[j]
                    S[i, j] = S[j, i] = len(sets[i] & sets[j]) / len(u) if u else np.nan
            shard = np.arange(n) % 8
            out.append(("audit", arm.split("_")[0], ref.label) + perm_test(S, L, shard, rng))
    for d, mdl, case, N in silo_runs():
        if N < 20 or mdl not in ("qwen", "gptoss", "opus"):
            continue
        rec = load_run(d)
        n = rec.manifest["config"]["num_agents"]
        pa = rec.eval["evaluation"].get("per_agent", {})
        vals = [str(pa.get(f"agent_{a}", {}).get("actual")) for a in range(n)]
        if case in ("II-11", "III-21"):  # distributed answers: each agent submits its own portion, so 'same' is not defined
            continue
        W = agent_matrix(rec.messages, n)
        L = (W + W.T) > 0
        S = np.array([[float(vals[i] == vals[j]) if vals[i] != "None" and vals[j] != "None" else np.nan
                       for j in range(n)] for i in range(n)])
        out.append(("silo", mdl, d.name) + perm_test(S, L, np.zeros(n, int), rng, n_perm=200))
    for task, mdl in (("audit", "qwen"), ("audit", "opus"), ("audit", "hydrogen"), ("silo", "qwen"), ("silo", "gptoss"),
                      ("silo", "opus")):
        sel = [o for o in out if o[0] == task and o[1] == mdl and np.isfinite(o[3])]
        if not sel:
            continue
        diffs = np.array([o[3] for o in sel])
        ps = np.array([o[4] for o in sel])
        print(f"  {task:5s} {MODEL_NAME[mdl]:12s} ({len(sel)} runs): linked {np.mean([o[5] for o in sel]):.3f} against "
              f"unlinked {np.mean([o[6] for o in sel]):.3f}, mean difference {diffs.mean():+.3f}; "
              f"{int((ps < 0.05).sum())} of {len(sel)} runs significant at 0.05")
        ax.scatter([f"{MODEL_NAME[mdl]}\n{task}"] * len(sel), diffs, color=MODEL_COLOR[mdl], s=12, alpha=0.6)
    ax.axhline(0, color="k", lw=0.6)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_ylabel("answer similarity, linked minus unlinked")
    ax.set_title("10.3 Linked agents end with barely more similar answers", fontsize=10)


def perm_test(S, L, groups, rng, n_perm=500):
    n = len(S)
    iu = np.triu_indices(n, 1)
    s, l = S[iu], L[iu]
    ok = np.isfinite(s)
    if l[ok].sum() < 3 or (~l[ok]).sum() < 3:
        return (np.nan, np.nan, np.nan, np.nan)
    obs = s[ok & l].mean() - s[ok & ~l].mean()
    null = []
    for _ in range(n_perm):
        p = np.arange(n)
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            p[idx] = rng.permutation(idx)
        Sp = S[np.ix_(p, p)][iu]
        okp = np.isfinite(Sp)
        null.append(Sp[okp & l].mean() - Sp[okp & ~l].mean())
    pv = (1 + np.sum(np.array(null) >= obs)) / (1 + n_perm)
    return (obs, pv, s[ok & l].mean(), s[ok & ~l].mean())


# ---------------------------------------------------------------- 10.4
def error_chains(ax):
    print("\n10.4 Where errors enter on Silo-Bench: P(wrong | cites a wrong message) against P(wrong | cites only right)")
    res = {}
    for d, mdl, case, N in silo_runs():
        rec = load_run(d)
        msgs = {m["msg_id"]: m for m in rec.messages}
        r = res.setdefault(mdl, defaultdict(int))
        for m in rec.messages:
            w = m["labels"].get("right")
            if w is None:
                continue
            cited = [msgs[x]["labels"].get("right") for x in msg_refs(m) if x in msgs and msgs[x]["author"] != m["author"]]
            cited = [c for c in cited if c is not None]
            if not cited:
                key = "none"
            elif all(cited):
                key = "right"
            else:
                key = "wrong"
            r[(key, "n")] += 1
            r[(key, "wrong")] += (not w)
    labels = []
    for mdl in ("qwen", "opus", "hydrogen", "gptoss", "qwen9b"):
        if mdl not in res:
            continue
        r = res[mdl]
        p = {k: r[(k, "wrong")] / max(1, r[(k, "n")]) for k in ("none", "right", "wrong")}
        tot_wrong = sum(r[(k, "wrong")] for k in ("none", "right", "wrong"))
        inherited = r[("wrong", "wrong")] / max(1, tot_wrong)
        print(f"  {MODEL_NAME[mdl]:12s}: P(wrong) citing nothing {p['none']:.3f} (n={r[('none','n')]}), citing only right "
              f"{p['right']:.3f} (n={r[('right','n')]}), citing a wrong one {p['wrong']:.3f} (n={r[('wrong','n')]}) | "
              f"share of wrong messages that cite a wrong one {inherited:.2f}")
        labels.append(MODEL_NAME[mdl])
        x = len(labels) - 1
        ax.bar(x - 0.2, p["right"], 0.4, color="#90a4ae", label="cites only right messages" if x == 0 else None)
        ax.bar(x + 0.2, p["wrong"] if r[("wrong", "n")] >= 30 else 0, 0.4, color="#c62828", label="cites a wrong message" if x == 0 else None)
    ax.set_xticks(range(len(labels)), labels, fontsize=7)
    ax.set_ylabel("P(the citing message is wrong)")
    ax.set_title("10.4 Errors are inherited along citations (Silo-Bench)", fontsize=10)
    ax.legend(fontsize=7)


# ---------------------------------------------------------------- 10.5
def prescribed(ax):
    print("\n10.5 Silo-Bench against its prescribed pattern: fit, and its link with success within case, N and model")
    rows = []
    for d, mdl, case, N in silo_runs():
        rec = load_run(d)
        n = rec.manifest["config"]["num_agents"]
        W = agent_matrix(rec.messages, n)
        if W.sum() == 0:
            continue
        B = W > 0
        if case in ("I-01", "I-03"):
            hub = int(np.argmax(W.sum(0)))
            fit = B[:, hub].sum() / (n - 1)
        elif case == "II-11":
            prev = sum(W[i, i - 1] for i in range(1, n))
            fit = prev / W.sum()
        else:
            fit = B.sum() / (n * (n - 1))
        succ = rec.eval["evaluation"].get("success_rate")
        if succ is None:
            continue
        rows.append(dict(model=mdl, case=case, n=N, fit=fit, success=float(succ)))
    with open(OUT / "silo_prescribed_pattern.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for case in CASES:
        for mdl in ("qwen", "opus", "gptoss", "qwen9b"):
            sel = [r for r in rows if r["case"] == case and r["model"] == mdl]
            if sel:
                print(f"  {case:6s} {MODEL_NAME[mdl]:12s}: mean fit {np.mean([r['fit'] for r in sel]):.2f} over {len(sel)} runs")
    # fit and success both move with model and N, so compare runs only within a model x N cell: subtract each cell's
    # means, then pool the deviations within a case (Spearman, and a permutation test that shuffles fit within cells)
    from scipy.stats import spearmanr
    rng = np.random.default_rng(0)
    cells = defaultdict(list)
    for i, r in enumerate(rows):
        cells[(r["model"], r["case"], r["n"])].append(i)
    fit = np.array([r["fit"] for r in rows])
    suc = np.array([r["success"] for r in rows])
    df, ds = fit.copy(), suc.copy()
    for idx in cells.values():
        df[idx] -= fit[idx].mean()
        ds[idx] -= suc[idx].mean()
    print("  within model x N cells, pooled by case: Spearman of fit with success (permutation p, fit shuffled within cells)")
    for k, case in enumerate(CASES):
        keys = [c for c in cells if c[1] == case and len(cells[c]) >= 2]
        idx = np.concatenate([cells[c] for c in keys]) if keys else np.array([], int)
        ok = idx[(np.abs(df[idx]) > 0) | (np.abs(ds[idx]) > 0)]
        if len(ok) < 6 or ds[ok].std() == 0:
            print(f"  {case:6s}: success does not vary within cells ({len(idx)} runs)")
            continue
        rho = spearmanr(df[idx], ds[idx])[0]
        null = []
        for _ in range(1000):
            dp = df.copy()
            for c in keys:
                dp[cells[c]] = rng.permutation(df[cells[c]])
            null.append(spearmanr(dp[idx], ds[idx])[0])
        p = (1 + np.sum(np.abs(null) >= abs(rho))) / 1001
        print(f"  {case:6s}: {len(idx)} runs in {len(keys)} cells, Spearman {rho:+.2f}, p = {p:.3f}")
        ax.scatter(df[idx] + 0 * k, ds[idx], s=10, alpha=0.6, label=f"{case}: ρ = {rho:+.2f}, p = {p:.2f}")
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("fit to the prescribed pattern (minus model × N mean)")
    ax.set_ylabel("success rate (minus model × N mean)")
    ax.set_title("10.5 Following the prescribed pattern barely predicts success", fontsize=10)
    ax.legend(fontsize=6)


def main():
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 5, figsize=(26, 4.6))
    scaling(axes[0])
    duplicates(axes[1])
    answer_influence(axes[2])
    error_chains(axes[3])
    prescribed(axes[4])
    fig.tight_layout()
    savefig(fig, "a10_extras")


if __name__ == "__main__":
    main()
