"""Is the frontier "core" a few outliers or smooth heterogeneity? Higher Criticism (Lec 2-5) on the agent networks.
(T23).

T11 found that a core-periphery term adds little held-out skill over a degree-only model. That could mean there is no
distinct core, or that the core is small: a few agents, or a few pairs of agents, far outside what degrees allow. Higher
Criticism is built for that second case (rare and weak signals), and a dense statistic for the first. Two levels:

A. Agents, given exposure. d_j = citations from other agents to agent j's messages, e_j = times j's messages were shown
   to other agents. Null: one citation rate per showing (analysis.hc.citation_hc_test: exact binomial upper tails,
   randomised; HC+ calibrated by simulating the null with the observed exposures, 500 draws). The dense counterpart is
   the sum of squared z-scores (a dispersion test), calibrated by the same simulation. Agents flagged by HC thresholding
   are the "outliers".
B. Pairs of agents, given degrees. W_ij = number of agent i's messages that cite agent j. The degree-only model is the
   Poisson independence model E W_ij = exp(a_i + b_j), i != j, fitted by iterative proportional fitting; it reproduces
   every agent's in- and out-degree, so any core must show up as pairs with excess counts. Exact Poisson upper tails
   (randomised), HC+ over all ordered pairs, and Pearson's chi-square as the dense counterpart, both calibrated by a
   parametric bootstrap from the fitted model, refitted in each draw (300 draws). For flagged pairs: how many, and
   whether they concentrate on a few agents (the share of flagged pairs that touch the 10% of agents with the most
   flagged pairs) and, on the sharded audit, in one shard.

Reading, in the rare/weak terms of the lectures: HC significant with few flagged units = sparse outliers; the dense
statistic significant with HC weak or with many flagged units = smooth (dense) heterogeneity.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/hc_core.py
"""
from __future__ import annotations

import csv
import re
import warnings
from collections import defaultdict

import numpy as np
from scipy import stats

from analysis.hc import citation_hc_test, higher_criticism, hc_threshold_selection
from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(0)
AUDIT = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("opus_sd", 64), ("hydrogen_sd", 64), ("sonnet_sd", 64)]
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}


def counts(rec):
    n = rec.manifest["config"]["num_agents"]
    msgs = {m["msg_id"]: m for m in rec.messages}
    d, e = np.zeros(n), np.zeros(n)
    W = np.zeros((n, n))
    halves = np.zeros((2, n))  # pair-half digests (true or planted), and reports, each agent wrote
    for m in rec.messages:
        halves[0, m["author"]] += m["labels"].get("claim") in ("edit", "original")
        halves[1, m["author"]] += m["labels"].get("claim") in ("report", "report_edited", "false_report")
        targets = set()
        for r in set(msg_refs(m)):
            if r in msgs and msgs[r]["author"] != m["author"]:
                d[msgs[r]["author"]] += 1
                targets.add(msgs[r]["author"])
        for j in targets:
            W[m["author"], j] += 1
    E = rec.exposures
    for a, j, op in zip(E.agent.tolist(), E.msg.tolist(), E.op.tolist()):
        if op in ("search", "visit") and j in msgs and msgs[j]["author"] != a:
            e[msgs[j]["author"]] += 1
    return d, e, W, halves


def ipf(W, iters=200):
    n = len(W)
    off = ~np.eye(n, dtype=bool)
    r, c = W.sum(1), W.sum(0)
    mu = np.where(off, 1.0, 0.0) * (W.sum() / (n * (n - 1)))
    for _ in range(iters):
        rs = mu.sum(1)
        mu *= np.where(rs > 0, r / np.maximum(rs, 1e-300), 0)[:, None]
        cs = mu.sum(0)
        mu *= np.where(cs > 0, c / np.maximum(cs, 1e-300), 0)[None, :]
    return mu


def pois_p(w, mu):
    u = RNG.random(w.shape)
    return np.clip(stats.poisson.sf(w, mu) + u * stats.poisson.pmf(w, mu), 1e-300, 1)


def pair_test(W, shard=None, sims=300):
    n = len(W)
    off = ~np.eye(n, dtype=bool)
    if W.sum() < 20:
        return None
    mu = ipf(W)
    keep = off & (mu > 1e-9)
    w, m = W[keep], mu[keep]
    pv = pois_p(w, m)
    hc = higher_criticism(pv).hc
    chi = float(((w - m) ** 2 / m).sum())
    null_hc, null_chi = [], []
    for _ in range(sims):
        S = np.zeros((n, n))
        S[off] = RNG.poisson(mu[off])
        ms = ipf(S)
        k2 = off & (ms > 1e-9)
        null_hc.append(higher_criticism(pois_p(S[k2], ms[k2])).hc)
        null_chi.append(float(((S[k2] - ms[k2]) ** 2 / ms[k2]).sum()))
    null_hc, null_chi = np.array(null_hc), np.array(null_chi)
    flag = hc_threshold_selection(pv)
    I, J = np.nonzero(keep)
    fi, fj = I[flag], J[flag]
    out = dict(pair_hc=hc, pair_hc_p=(1 + (null_hc >= hc).sum()) / (sims + 1),
               pair_chi_ratio=chi / null_chi.mean(), pair_chi_p=(1 + (null_chi >= chi).sum()) / (sims + 1),
               pair_flagged=int(flag.sum()), pair_flag_share=float(flag.mean()))
    if flag.sum():
        touch = np.bincount(np.concatenate([fi, fj]), minlength=n)
        top = np.argsort(-touch)[:max(1, int(round(0.1 * n)))]
        out["flag_top10_share"] = float(np.mean(np.isin(fi, top) | np.isin(fj, top)))
        if shard is not None:
            out["flag_same_shard"] = float(np.mean(shard[fi] == shard[fj]))
            out["all_same_shard"] = float(np.mean(shard[I] == shard[J]))
    return out


def agent_test(d, e, sims=500):
    d = np.minimum(d, e)
    try:
        r = citation_hc_test(d, e, alternative="greater", n_null=sims, seed=0)
    except ValueError:
        return None
    # dense counterpart: sum of squared z, calibrated by simulating the same null
    used = r.used
    rate = r.rbar
    chi = float((r.z ** 2).sum())
    ee = e[used].astype(int)
    null = []
    for _ in range(sims):
        ds = RNG.binomial(ee, rate)
        rs = ds.sum() / ee.sum()
        null.append(float((((ds - ee * rs) ** 2) / np.maximum(ee * rs * (1 - rs), 1e-12)).sum()))
    null = np.array(null)
    return dict(agent_hc=r.hc, agent_hc_p=r.p_value, agent_flagged=len(r.flagged), agents_used=len(used),
                agent_chi_ratio=chi / null.mean(), agent_chi_p=(1 + (null >= chi).sum()) / (sims + 1),
                flagged_cite_share=float(d[r.flagged].sum() / max(1, d[used].sum())), flagged=r.flagged, used=used)


def main():
    import matplotlib.pyplot as plt
    groups = defaultdict(list)
    meta = {}
    for arm, N in AUDIT:
        for ref in audit_runs([arm], n=N):
            rec = load_run(ref)
            n = rec.manifest["config"]["num_agents"]
            d, e, W, halves = counts(rec)
            res = {}
            a = agent_test(d, e)
            p = pair_test(W, np.arange(n) % rec.manifest["task"]["metadata"]["shards"]["num_shards"])
            if a:
                fl = np.zeros(n, bool)
                fl[a.pop("flagged")] = True
                us = np.zeros(n, bool)
                us[a.pop("used")] = True
                for t, h in (("halves", halves[0]), ("reports", halves[1])):
                    a[f"{t}_flagged"] = float(h[fl].mean()) if fl.any() else np.nan
                    a[f"{t}_other"] = float(h[us & ~fl].mean()) if (us & ~fl).any() else np.nan
                res.update(a)
            if p:
                res.update(p)
            label = f"{MODEL_NAME[arm.split('_')[0]]}{' boost off' if 'alpha0' in arm else ''} audit N={N}"
            groups[label].append(res)
            meta[label] = arm.split("_")[0]
    for exp, mdl in SILO.items():
        for dd in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", dd.name)
            if not mt or int(mt.group(2)) not in (50, 100) or not (dd / "eval.json").exists():
                continue
            rec = load_run(dd)
            d, e, W, _ = counts(rec)
            res = {}
            a = agent_test(d, e, sims=300)
            p = pair_test(W, None, sims=150)
            if a:
                a.pop("flagged"), a.pop("used")
                res.update(a)
            if p:
                res.update(p)
            label = f"{MODEL_NAME[mdl]} Silo N=50,100"
            groups[label].append(res)
            meta[label] = mdl
    rows = []
    print("A = agents given exposure; B = pairs given degrees. Share of runs significant at 5% (HC+ / dense), median "
          "flagged, means over runs")
    for label, R in groups.items():
        def col(k):
            return np.array([r.get(k, np.nan) for r in R], float)
        sig = lambda k: float(np.nanmean(col(k) < 0.05))  # noqa: E731
        med = lambda k: float(np.nanmedian(col(k)))  # noqa: E731
        mean = lambda k: float(np.nanmean(col(k)))  # noqa: E731
        row = dict(group=label, runs=len(R), agent_hc_sig=sig("agent_hc_p"), agent_chi_sig=sig("agent_chi_p"),
                   agent_hc=med("agent_hc"), agent_chi_ratio=med("agent_chi_ratio"), agent_flagged=med("agent_flagged"),
                   agents_used=med("agents_used"), flagged_cite_share=med("flagged_cite_share"),
                   pair_hc_sig=sig("pair_hc_p"), pair_chi_sig=sig("pair_chi_p"), pair_hc=med("pair_hc"),
                   pair_chi_ratio=med("pair_chi_ratio"), pair_flagged=med("pair_flagged"),
                   pair_flag_share=med("pair_flag_share"), flag_top10_share=mean("flag_top10_share"),
                   flag_same_shard=mean("flag_same_shard"), all_same_shard=mean("all_same_shard"),
                   halves_flagged=mean("halves_flagged"), halves_other=mean("halves_other"),
                   reports_flagged=mean("reports_flagged"), reports_other=mean("reports_other"))
        rows.append(row)
        print(f"  {label:30s} ({len(R):2d} runs) A: HC sig {row['agent_hc_sig']:.0%}, dense sig {row['agent_chi_sig']:.0%}, "
              f"HC {row['agent_hc']:.1f}, dispersion x{row['agent_chi_ratio']:.1f}, flagged {row['agent_flagged']:.0f} of "
              f"{row['agents_used']:.0f} agents holding {row['flagged_cite_share']:.0%} of citations"
              + (f" (pair-half digests written: flagged {row['halves_flagged']:.1f}, others {row['halves_other']:.1f}; reports "
                 f"{row['reports_flagged']:.1f} vs {row['reports_other']:.1f})"
                 if np.isfinite(row["halves_flagged"]) else "") + f" | B: HC sig "
              f"{row['pair_hc_sig']:.0%}, dense sig {row['pair_chi_sig']:.0%}, HC {row['pair_hc']:.1f}, chi-square "
              f"x{row['pair_chi_ratio']:.1f}, flagged pairs {row['pair_flagged']:.0f} ({row['pair_flag_share']:.1%}), "
              f"touching the top 10% of agents {row['flag_top10_share']:.0%}"
              + (f", same shard {row['flag_same_shard']:.0%} (all pairs {row['all_same_shard']:.0%})"
                 if np.isfinite(row["flag_same_shard"]) else ""))
    with open(OUT / "hc_core.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    for ax, (hk, ck, fk, tot, title) in zip(axes, (("agent_hc", "agent_chi_ratio", "agent_flagged", "agents_used",
                                                     "Agents, given how often they were shown"),
                                                    ("pair_hc", "pair_chi_ratio", "pair_flag_share", None,
                                                     "Pairs of agents, given the degree-only model"))):
        for r in rows:
            c = MODEL_COLOR[meta[r["group"]]]
            x = r[ck]
            ax.scatter(x, r[hk], color=c, s=40, marker="o" if "audit" in r["group"] else "^")
            ax.annotate(r["group"].replace(" audit", "").replace(" Silo N=50,100", " Silo"), (x, r[hk]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("dense statistic / its null mean (log)")
        ax.set_ylabel("HC+ (median over runs)")
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    savefig(fig, "a23_hc_core")


if __name__ == "__main__":
    main()
