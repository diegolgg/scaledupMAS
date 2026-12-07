"""Is curation an agent-level trait? Do some agents consistently cite right over wrong (T27). Existing data.

T13 and T14 estimate one right-over-wrong preference per model. Here we ask whether the agents of one run differ in it,
consistently. The citation choice model of T13 (conditional logit over each display, with exposure, relevance,
popularity, kind, age and length; `citation_choice.fit`) is fitted once per group. Then each agent gets the efficient
score for an agent-specific quality term q (+1 for a right candidate, -1 for a wrong one, 0 otherwise):

  U_a = sum over the agent's picks of ( q of the pick - sum_j p_j q_j ),   I_a = sum ( sum_j p_j q_j^2 - (sum_j p_j q_j)^2 ),
  z_a = U_a / sqrt(I_a),

so z_a > 0 means the agent picked right candidates more often than the pooled model predicts for its displays. Only
displays that show both a right and a wrong candidate count. "Right" and "wrong" are, on the audit, right report vs false
report and true digest vs planted digest; on Silo-Bench, a judged-right vs judged-wrong message (combined or one-agent).

Three tests, each against a permutation null that reassigns the informative displays to agents at random within a run
(keeping each agent's number of displays), 500 draws:

  split-half   each agent's informative displays alternate into two halves; correlation of the halves' z across agents;
  spread       mean of z_a^2 across agents (1 if agents are alike, larger if they differ);
  role         audit: whether agents with the same index (the same shard) score alike across runs, i.e. whether any
               consistency belongs to the data an agent holds rather than to the instance.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/curation_trait.py
"""
from __future__ import annotations

import csv
import re
import warnings
from collections import defaultdict

import numpy as np

from run_data import HUB, OUT, audit_runs, load_run, savefig
from citation_choice import GROUPS_AUDIT, GROUPS_SILO, choice_rows, clogit

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(27)
NPERM = 500
AUDIT = [("qwen_sd", 64), ("qwen_sd", 128), ("opus_sd", 64), ("hydrogen_sd", 64)]
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_gptoss": "gptoss"}


def quality(f, task):
    if task == "audit":
        return f.get("report_right", 0) + f.get("digest_true", 0) - f.get("report_false", 0) - f.get("digest_planted", 0)
    return None  # set from labels below


def collect(paths, task):
    """Rows with (display, chosen, features, q, run, agent, seq)."""
    rows = []
    for ri, p in enumerate(paths):
        rec = load_run(p)
        author = {m["seq"]: m["author"] for m in rec.messages}
        lab = {m["msg_id"]: m["labels"] for m in rec.messages}
        cr = choice_rows(p, task)
        if task == "silo":
            # need the candidate id: rebuild q from the kind features plus local-right (baseline)
            pass
        for did, ch, f in cr:
            if task == "audit":
                q = quality(f, task)
            else:
                if f["combined_right"]:
                    q = 1
                elif f["combined_wrong"] or f["local_wrong"]:
                    q = -1
                elif f["unjudged"]:
                    q = 0
                else:
                    q = 1  # right one-agent fact (baseline kind)
            if task == "audit":
                f["q_x_shard"] = q * f.get("same_shard", 0.0)
                f["q_x_project"] = q * f.get("same_project", 0.0)
            rows.append((did, ch, f, q, ri, author[did[1]], did[1]))
    return rows


def fit_probs(rows, groups):
    feats = [f for fs in groups.values() for f in fs]
    ids = {}
    g = np.array([ids.setdefault(r[0], len(ids)) for r in rows])
    y = np.array([r[1] for r in rows], float)
    X = np.array([[r[2].get(f, 0.0) for f in feats] for r in rows], float)
    X[~np.isfinite(X)] = 0
    X = X[:, X.std(0) > 0]
    cont = [i for i in range(X.shape[1]) if len(np.unique(X[:, i])) > 2]
    X[:, cont] = (X[:, cont] - X[:, cont].mean(0)) / X[:, cont].std(0)
    b, _, _ = clogit(X, y, g)
    eta = X @ b
    p = np.zeros_like(eta)
    for i in segments(g):
        e = np.exp(eta[i] - eta[i].max())
        p[i] = e / e.sum()
    return g, y, p


def segments(g):
    cut = np.flatnonzero(np.diff(g)) + 1
    assert len(np.unique(g)) == len(cut) + 1, "displays must be contiguous"
    return [np.arange(a, b) for a, b in zip(np.r_[0, cut], np.r_[cut, len(g)])]


def display_scores(rows, g, y, p):
    """Per informative display: (run, agent, seq, U, I)."""
    q = np.array([r[3] for r in rows], float)
    out = []
    for i in segments(g):
        qi = q[i]
        if not ((qi > 0).any() and (qi < 0).any()):
            continue
        pi = p[i]
        m1 = (pi * qi).sum()
        m2 = (pi * qi ** 2).sum()
        picks = y[i].sum()
        U = (y[i] * qi).sum() - picks * m1
        I = picks * (m2 - m1 ** 2)
        r = rows[i[0]]
        out.append((r[4], r[5], r[6], U, I))
    return out


def agent_z(ds, assign=None):
    """z per (run, agent) and per half. assign: optional permuted agent for each display."""
    acc = defaultdict(lambda: np.zeros(6))  # U, I, U_h0, I_h0, U_h1, I_h1
    order = defaultdict(int)
    for n, (run, ag, seq, U, I) in enumerate(ds):
        a = (run, ag if assign is None else assign[n])
        h = order[a] % 2
        order[a] += 1
        v = acc[a]
        v[0] += U
        v[1] += I
        v[2 + 2 * h] += U
        v[3 + 2 * h] += I
    z, z0, z1 = {}, [], []
    for a, v in acc.items():
        if v[1] > 0:
            z[a] = v[0] / np.sqrt(v[1])
        if v[3] > 0.25 and v[5] > 0.25:
            z0.append(v[2] / np.sqrt(v[3]))
            z1.append(v[4] / np.sqrt(v[5]))
    return z, np.array(z0), np.array(z1)


def stats(ds, assign=None):
    z, z0, z1 = agent_z(ds, assign)
    zs = np.array(list(z.values()))
    sh = np.corrcoef(z0, z1)[0, 1] if len(z0) > 3 else np.nan
    return sh, float(np.mean(zs ** 2)), z


def permute(ds):
    # reassign displays to agents within run, keeping each agent's count
    by_run = defaultdict(list)
    for n, d in enumerate(ds):
        by_run[d[0]].append(n)
    assign = [None] * len(ds)
    for run, idx in by_run.items():
        ags = [ds[n][1] for n in idx]
        perm = RNG.permutation(ags)
        for n, a in zip(idx, perm):
            assign[n] = a
    return assign


def role_stat(z, n_shards=8):
    """Between-shard variance of z (pooled across runs), relative to total."""
    by = defaultdict(list)
    for (run, ag), v in z.items():
        by[ag % n_shards].append(v)
    allv = np.concatenate([np.array(v) for v in by.values()])
    if len(by) < 2:
        return np.nan
    between = sum(len(v) * (np.mean(v) - allv.mean()) ** 2 for v in by.values()) / (len(by) - 1)
    within = sum(((np.array(v) - np.mean(v)) ** 2).sum() for v in by.values()) / max(1, len(allv) - len(by))
    return between / within


def role_perm(z, n_shards=8):
    # shuffle agent indices within run
    by_run = defaultdict(list)
    for (run, ag), v in z.items():
        by_run[run].append((ag, v))
    zz = {}
    for run, lst in by_run.items():
        ags = RNG.permutation([a for a, _ in lst])
        for (a, v), b in zip(lst, ags):
            zz[(run, b)] = v
    return role_stat(zz, n_shards)


def analyse(name, rows, groups, task, out, plot, role=False):
    g, y, p = fit_probs(rows, groups)
    ds = display_scores(rows, g, y, p)
    sh, spread, z = stats(ds)
    null_sh, null_sp = [], []
    for _ in range(NPERM):
        a = permute(ds)
        s1, s2, _ = stats(ds, a)
        null_sh.append(s1)
        null_sp.append(s2)
    null_sh, null_sp = np.array(null_sh), np.array(null_sp)
    p_sh = (1 + np.sum(null_sh >= sh)) / (1 + NPERM)
    p_sp = (1 + np.sum(null_sp >= spread)) / (1 + NPERM)
    n_runs = len({d[0] for d in ds})
    res = dict(group=name, task=task, runs=n_runs, agents=len(z), displays=len(ds), split_half=sh,
               split_half_null=float(np.nanmean(null_sh)), split_half_null_hi=float(np.nanpercentile(null_sh, 95)),
               p_split_half=p_sh, spread=spread, spread_null=float(null_sp.mean()),
               spread_null_hi=float(np.percentile(null_sp, 95)), p_spread=p_sp)
    # implied share of agent-level variance in z beyond chance
    res["excess_var"] = max(0.0, spread - null_sp.mean())
    msg = (f"  {name}: {n_runs} runs, {len(z)} agents, {len(ds)} displays with both a right and a wrong candidate\n"
           f"    split-half correlation of agent z {sh:+.2f} (permutation null mean {np.nanmean(null_sh):+.2f}, 95th pct "
           f"{np.nanpercentile(null_sh, 95):+.2f}; p = {p_sh:.3f})\n"
           f"    spread, mean z^2 {spread:.2f} (null {null_sp.mean():.2f}, 95th pct {np.percentile(null_sp, 95):.2f}; "
           f"p = {p_sp:.3f})")
    if role:
        rs = role_stat(z)
        nr = np.array([role_perm(z) for _ in range(NPERM)])
        res.update(role_F=rs, role_null=float(np.nanmean(nr)), p_role=(1 + np.sum(nr >= rs)) / (1 + NPERM))
        msg += (f"\n    same shard across runs: between/within variance {rs:.2f} (null {np.nanmean(nr):.2f}; "
                f"p = {res['p_role']:.3f})")
    print(msg)
    out.append(res)
    plot.append((name, task, sh, null_sh, z))


def agent_counts(rows, groups):
    g = np.array([0] + [int(rows[k][0] != rows[k - 1][0]) for k in range(1, len(rows))]).cumsum()
    c = defaultdict(int)
    q = np.array([r[3] for r in rows])
    for i in segments(g):
        if (q[i] > 0).any() and (q[i] < 0).any():
            c[(rows[i[0]][4], rows[i[0]][5])] += 1
    return c


def main():
    import matplotlib.pyplot as plt
    out, plot = [], []
    checkable = dict(GROUPS_AUDIT, checkable=["q_x_shard", "q_x_project"])
    print("Is curation an agent-level trait? Agent-specific right-over-wrong score from the T13 choice model")
    print("\nAudit (shared store, boost on)")
    for arm, N in AUDIT:
        refs = audit_runs([arm], n=N)
        rows = collect([r.path for r in refs], "audit")
        if rows:
            analyse(f"{arm} N={N}", rows, GROUPS_AUDIT, "audit", out, plot, role=True)
            print(f"      ... with quality x same shard and quality x same project in the pooled model:")
            analyse(f"{arm} N={N} +checkable", rows, checkable, "audit", out, [], role=True)
            print(f"      informative displays per agent: median "
                  f"{np.median(list(agent_counts(rows, GROUPS_AUDIT).values())):.0f}")
    print("\nSilo-Bench (shared store, N = 50 and 100)")
    for exp, mdl in SILO.items():
        paths = []
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if mt and int(mt.group(2)) in (50, 100) and (d / "eval.json").exists():
                paths.append(d)
        rows = collect(paths, "silo")
        if rows:
            analyse(f"silo {mdl}", rows, GROUPS_SILO, "silo", out, plot)
            print(f"      informative displays per agent: median "
                  f"{np.median(list(agent_counts(rows, GROUPS_SILO).values())):.0f}")
    keys = list(dict.fromkeys(k for r in out for k in r))
    with open(OUT / "curation_trait.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    ax = axes[0]
    for i, (name, task, sh, nl, z) in enumerate(plot):
        ax.violinplot([nl[np.isfinite(nl)]], [i], showextrema=False, widths=0.7)
        ax.plot(i, sh, "o", color="k")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xticks(range(len(plot)), [p[0].replace("_sd", "").replace(" N=", "\nN=") for p in plot], fontsize=7)
    ax.set_ylabel("split-half correlation of agent z")
    ax.set_title("Agents' right-over-wrong score, one half vs the other (dots) against the null (violins)", fontsize=9)
    ax = axes[1]
    for i, (name, task, sh, nl, z) in enumerate(plot):
        zs = np.array(list(z.values()))
        ax.scatter(np.full(len(zs), i) + RNG.uniform(-0.25, 0.25, len(zs)), zs, s=5, alpha=0.4)
    ax.axhline(0, color="grey", lw=0.6)
    ax.axhline(1.96, color="grey", lw=0.4, ls=":")
    ax.axhline(-1.96, color="grey", lw=0.4, ls=":")
    ax.set_xticks(range(len(plot)), [p[0].replace("_sd", "").replace(" N=", "\nN=") for p in plot], fontsize=7)
    ax.set_ylabel("agent z (right-over-wrong, net of the pooled model)")
    ax.set_title("Agent scores", fontsize=9)
    fig.tight_layout()
    savefig(fig, "a27_curation_trait")


if __name__ == "__main__":
    main()
