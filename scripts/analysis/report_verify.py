"""Verification of the analyses behind the paper (report/main.pdf), with the fixes listed below.

Runs entirely on existing real runs in hub/runs/ (zero API calls) and writes
out/report/report_verify.log and out/report/report_verify.json.

Fixes relative to the T1-T33 scripts:
  1. T1  (discovery_funnel): exclude negative steps_to_report from median; report run-level ranges (no pooled-pair Fisher).
  2. T12 (position_causal): Design 1 near-tie cut with fast O(R*B) run-level bootstrap CIs; fix Design 2 cross-run msg_id collision.
  3. T15a (rich_get_richer): exclude self-citations in exposure replay; multiply N=128 by N=128's own cut effect.
  4. T13/T14 (citation_choice, checkability): exclude Silo-Bench III-21 (prompt/grader mismatch); fix audit same_project=="mixed" bug;
     separate visited from exposure; remove collinear checkable main effect in T14; use exact covariance-aware sandwich SEs for contrasts.
  5. T20/T21 (shard_recovery, score_attributes): use ddof=1 sample SD; read true agent_shard from manifest; use eigen="largest" in T21.
  6. T11/T19/T25 (model_fit, directed_roles, model_check): separate pure latent-1D (|i-j|/N) from latent-chain (+1{|i-j|==1});
     remove collinearity in DCBM-core (single core*core interaction); keep T19 exact p1_shard and T25 AUC/Katz without Poisson SgnQ.
  7. T26 (error_origin): exclude Silo-Bench III-21 (and print III-21 separately); require all(right) for "made in combining";
     stop cascades at caught (right) messages; exclude same-author self-citations.
  8. T18 (ranking_replay): exclude III-21 on Silo-Bench; keep Audit exact replay clearly labelled as ground-truth edit-key oracle.

Run from the repository root:
  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/report_verify.py
"""
from __future__ import annotations

import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from analysis.network import adjusted_rand_index
from analysis.score import kmeans, score, score_with_attributes
from run_data import (
    HUB,
    MODEL_NAME,
    ROOT,
    RunRef,
    agent_matrix,
    audit_runs,
    load_run,
    msg_refs,
)
import citation_choice as cc
import discovery_funnel as dfun
import position_causal as pc
import ranking_replay as rrep
import rich_get_richer as rgr
import shard_recovery as srec
import silo_position_attachment as spa
import directed_roles as droles

warnings.filterwarnings("ignore")

OUT_DIR = ROOT / "out" / "report"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SILO_4 = r"silo_(I-01|I-03|II-11|III-23)_N(\d+)_"
SILO_5 = r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_"


def silo_paths(exp: str, ns=(20, 50, 100), include_iii21: bool = False) -> list[tuple[str, int, Path]]:
    pat = re.compile(SILO_5 if include_iii21 else SILO_4)
    out = []
    for d in sorted((HUB / exp).glob("*_shared_*")):
        mt = pat.match(d.name)
        if mt and int(mt.group(2)) in ns and (d / "eval.json").exists():
            out.append((mt.group(1), int(mt.group(2)), d))
    return out


def boot_ci(vals, B=1000, seed=0):
    arr = np.asarray(vals, float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def run_draws(n: int, B: int = 1000, seed: int = 24):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def exact_clogit(rows, feats, ridge=1e-2, iters=100):
    """Breslow conditional logit with FULL display-clustered sandwich covariance matrix V."""
    ids = {}
    g = np.array([ids.setdefault(r[0], len(ids)) for r in rows], int)
    y = np.array([r[1] for r in rows], float)
    X = np.array([[r[2].get(f, 0.0) for f in feats] for r in rows], float)
    X[~np.isfinite(X)] = 0.0
    keep = X.std(0) > 0
    kept = [f for f, k in zip(feats, keep) if k]
    X = X[:, keep]
    sd = X.std(0)
    for i in range(X.shape[1]):
        if len(np.unique(X[:, i])) > 2:
            X[:, i] /= sd[i]
    G = int(g.max()) + 1
    npos = np.bincount(g, weights=y, minlength=G)
    b = np.zeros(X.shape[1])
    ll, p, mu = cc._clogit_terms(X, y, g, b, G, npos)
    obj = ll - ridge * float(b @ b)
    for _ in range(iters):
        grad = (y[:, None] * X).sum(0) - (npos[:, None] * mu).sum(0) - 2 * ridge * b
        w = npos[g] * p
        H = -(X * w[:, None]).T @ X + (mu * npos[:, None]).T @ mu - 2 * ridge * np.eye(len(b))
        step = np.linalg.solve(H, grad)
        t = 1.0
        while True:
            bn = b - t * step
            lln, pn, mun = cc._clogit_terms(X, y, g, bn, G, npos)
            objn = lln - ridge * float(bn @ bn)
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
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    return b, se, V, ll, kept


def contrast_exact(b, V, kept, pos_name, neg_name):
    i, j = kept.index(pos_name), kept.index(neg_name)
    diff = float(b[i] - b[j])
    var = float(V[i, i] + V[j, j] - 2.0 * V[i, j])
    return diff, float(np.sqrt(max(var, 0.0)))


# ---------------------------------------------------------------------------
# 1. T1 Discovery Funnel (cleaned)
# ---------------------------------------------------------------------------
def verify_t1():
    print("\n=== 1. T1 DISCOVERY FUNNEL (CLEANED) ===")
    res = {}
    for arm, Ns in [("qwen_sd", [16, 32, 64, 128]), ("opus_sd", [64]), ("hydrogen_sd", [64]), ("sonnet_sd", [64])]:
        for N in Ns:
            refs = audit_runs([arm], n=N)
            per_run = []
            all_rows = []
            for r in refs:
                rows = dfun.funnel(r)
                all_rows.extend(rows)
                st = Counter(x["stage"] for x in rows)
                n_p = len(rows)
                met = st["found"] + st["met, not reported"]
                per_run.append({
                    "found": st["found"] / n_p,
                    "met": met / n_p,
                    "rep_given_met": st["found"] / max(1, met),
                })
            st = Counter(x["stage"] for x in all_rows)
            tot = len(all_rows)
            met = st["found"] + st["met, not reported"]
            steps = [x["steps_to_report"] for x in all_rows if x["stage"] == "found" and x["steps_to_report"] is not None and x["steps_to_report"] >= 0]
            neg_steps = sum(1 for x in all_rows if x["stage"] == "found" and x["steps_to_report"] is not None and x["steps_to_report"] < 0)
            inf_met = [x for x in all_rows if x["met_informative"]]
            inf_rep = sum(1 for x in inf_met if x["stage"] == "found")
            key = f"{arm}_N{N}"
            res[key] = {
                "runs": len(refs),
                "found": st["found"] / tot,
                "found_range": [min(x["found"] for x in per_run), max(x["found"] for x in per_run)],
                "met_not_rep": st["met, not reported"] / tot,
                "never_met": st["supplied, never met"] / tot,
                "never_supplied": st["never supplied"] / tot,
                "rep_given_met": st["found"] / max(1, met),
                "rep_given_met_range": [min(x["rep_given_met"] for x in per_run), max(x["rep_given_met"] for x in per_run)],
                "rep_given_inf_met": inf_rep / max(1, len(inf_met)),
                "median_steps_ge0": float(np.median(steps)) if steps else float("nan"),
                "neg_step_pairs": neg_steps,
            }
            d = res[key]
            print(f"  {key:18s} ({d['runs']} runs): found={d['found']:.3f} [{d['found_range'][0]:.2f}-{d['found_range'][1]:.2f}], "
                  f"met={1 - d['never_met'] - d['never_supplied']:.3f}, rep|met={d['rep_given_met']:.3f} "
                  f"[{d['rep_given_met_range'][0]:.2f}-{d['rep_given_met_range'][1]:.2f}], rep|inf_met={d['rep_given_inf_met']:.3f}, "
                  f"med_steps={d['median_steps_ge0']:.1f} (neg={neg_steps})")
    return res


# ---------------------------------------------------------------------------
# 2. T12 (Design 1 + fixed Design 2) & T15a (fixed exposure replay)
# ---------------------------------------------------------------------------
def fixed_fe_rank(show_lists):
    """T12 Design 2 with unique (run_idx, msg_id) fixed effects so seeds never collide."""
    rows = []
    for r_i, s in enumerate(show_lists):
        for mid, pos, sc, y in s:
            rows.append((r_i * 10_000_000 + int(mid), pos, sc, y))
    return pc.fe_rank(rows)


def clean_exposure_replay(ref):
    """Exact single-citation exposure replay excluding self-citations from the denominator."""
    rec = load_run(ref)
    alpha = rec.manifest["config"]["alpha"]
    gamma = rec.manifest["config"]["gamma"]
    msgs = {m["msg_id"]: m for m in rec.messages}
    author = {m["msg_id"]: m["author"] for m in rec.messages}

    w = defaultdict(float)
    cites = defaultdict(list)  # j -> [(seq, wprev, non_self)]
    ends_before = []
    searches = []
    max_err = 0.0
    for d in cc.ops(ref.path):
        op = d.get("op")
        if op == "publish" and "msg" in d:
            m = msgs.get(d["msg"])
            if m is None:
                continue
            for r in set(msg_refs(m)):
                if r in msgs:
                    wprev = w[r]
                    w[r] = wprev + alpha * (1.0 - wprev)
                    cites[r].append((d["seq"], wprev, author[r] != m["author"]))
        elif op == "end":
            for j in list(w):
                w[j] *= gamma
            ends_before.append(d["seq"])
        elif op == "search" and d.get("shown"):
            ids = list(d["shown"]) + list(d["runners_up"])
            for j, wl in zip(ids, d["w"]):
                max_err = max(max_err, abs(w[j] - wl))
            searches.append(d)

    ends = np.array(ends_before)
    bought = defaultdict(int)
    for d in searches:
        ids = list(d["shown"]) + list(d["runners_up"])
        if len(ids) <= 8:
            continue
        score_arr = np.array(d["w"]) + np.array(d["rel"])
        s9, id9 = score_arr[8], ids[8]
        u = d["seq"]
        n_end_u = int(np.searchsorted(ends, u))
        for i, j in enumerate(d["shown"]):
            if author.get(j) == d["agent"]:
                continue
            lst = cites.get(j, [])
            for idx, (q, wprev, non_self) in enumerate(lst):
                if q >= u:
                    break
                if not non_self:
                    continue
                n_end = n_end_u - int(np.searchsorted(ends, q))
                later = sum(1 for (q2, _, _) in lst[idx + 1:] if q2 < u)
                delta = alpha * (1.0 - wprev) * (gamma ** n_end) * ((1.0 - alpha) ** later)
                new_s = score_arr[i] - delta
                if new_s < s9 - 1e-12 or (abs(new_s - s9) <= 1e-12 and j > id9):
                    bought[(j, idx)] += 1
    non_self_cites = sum(1 for lst in cites.values() for _, _, ns in lst if ns)
    all_bought = sum(bought.values())
    any_bought = sum(1 for v in bought.values() if v > 0)
    return {"citations_nonself": non_self_cites, "bought_total": all_bought,
            "mean_bought": all_bought / max(1, non_self_cites),
            "frac_bought_any": any_bought / max(1, non_self_cites), "max_err": max_err}


def verify_t12_t15():
    print("\n=== 2. T12 (DESIGN 1 + FIXED DESIGN 2) & T15a (EXPOSURE REPLAY) ===")
    res = {}
    audit_groups = [
        ("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("qwen_sd_alpha0", 128),
        ("opus_sd", 64), ("opus_sd_alpha0", 64), ("hydrogen_sd", 64), ("sonnet_sd", 64),
    ]
    for arm, N in audit_groups:
        refs = audit_runs([arm], n=N)
        P_list, S_list = [], []
        for r in refs:
            p, s = pc.run_pairs(r)
            P_list.append(p)
            S_list.append(s)
        n = len(refs)
        out = {"runs": n}
        for part in ("cut", "page"):
            per = [(sum(x[3] - x[4] for x in p if x[0] == part and x[2] < 0.01),
                    sum(1 for x in p if x[0] == part and x[2] < 0.01)) for p in P_list]
            s_tot, n_tot = sum(x[0] for x in per), sum(x[1] for x in per)
            est = s_tot / max(1, n_tot)
            if n >= 2:
                ds = run_draws(n)
                lo, hi = boot_ci([sum(per[i][0] for i in idx) / max(1, sum(per[i][1] for i in idx)) for idx in ds])
            else:
                lo, hi = float("nan"), float("nan")
            out[f"{part}_est"] = est
            out[f"{part}_ci"] = [lo, hi]
            out[f"{part}_n"] = n_tot
        fe_slope, fe_se = fixed_fe_rank(S_list)
        out["fixed_fe_slope"] = fe_slope
        out["fixed_fe_se"] = fe_se
        if "alpha0" not in arm and arm != "sonnet_sd":
            rep = [clean_exposure_replay(r) for r in refs]
            bt = np.array([x["bought_total"] for x in rep], float)
            ct = np.array([x["citations_nonself"] for x in rep], float)
            per_cut = [(sum(x[3] - x[4] for x in p if x[0] == "cut" and x[2] < 0.01),
                        sum(1 for x in p if x[0] == "cut" and x[2] < 0.01)) for p in P_list]
            mb = float(bt.sum() / ct.sum())
            chan = mb * out["cut_est"]
            ds = run_draws(n)
            mb_lo, mb_hi = boot_ci([bt[idx].sum() / ct[idx].sum() for idx in ds])
            ch_lo, ch_hi = boot_ci([(bt[idx].sum() / ct[idx].sum()) *
                                    (sum(per_cut[i][0] for i in idx) / max(1, sum(per_cut[i][1] for i in idx)))
                                    for idx in ds])
            out["bought_per_cite"] = mb
            out["bought_ci"] = [mb_lo, mb_hi]
            out["channel_est"] = chan
            out["channel_ci"] = [ch_lo, ch_hi]
            out["replay_max_err"] = max(x["max_err"] for x in rep)
        key = f"{arm}_N{N}"
        res[key] = out
        ch_str = f" | bought={out['bought_per_cite']:.1f}, chan={out['channel_est']:.2f} [{out['channel_ci'][0]:.2f},{out['channel_ci'][1]:.2f}]" if "bought_per_cite" in out else ""
        print(f"  {key:20s} ({n} runs): cut={out['cut_est']:+.4f} [{out['cut_ci'][0]:+.4f},{out['cut_ci'][1]:+.4f}] (n={out['cut_n']}), "
              f"page={out['page_est']:+.4f} [{out['page_ci'][0]:+.4f},{out['page_ci'][1]:+.4f}], "
              f"fixed_FE={fe_slope:+.4f} ({fe_se:.4f}){ch_str}")

    # Silo-Bench cut effect without III-21 (4 clean cases)
    for exp, mdl in [("silo_qwen27b_medium", "qwen"), ("silo_qwen27b_medium_alpha0", "qwen_alpha0"),
                     ("silo_opus_medium", "opus")]:
        paths = [p for _, _, p in silo_paths(exp, ns=(20, 50, 100), include_iii21=False)]
        P_list = [pc.run_pairs(RunRef(arm=mdl, model=mdl, n=0, seed=0, path=p))[0] for p in paths]
        n = len(paths)
        per = [(sum(x[3] - x[4] for x in p if x[0] == "cut" and x[2] < 0.01),
                sum(1 for x in p if x[0] == "cut" and x[2] < 0.01)) for p in P_list]
        est = sum(x[0] for x in per) / max(1, sum(x[1] for x in per))
        ds = run_draws(n)
        lo, hi = boot_ci([sum(per[i][0] for i in idx) / max(1, sum(per[i][1] for i in idx)) for idx in ds])
        per_p = [(sum(x[3] - x[4] for x in p if x[0] == "page" and x[2] < 0.01),
                  sum(1 for x in p if x[0] == "page" and x[2] < 0.01)) for p in P_list]
        est_p = sum(x[0] for x in per_p) / max(1, sum(x[1] for x in per_p))
        lo_p, hi_p = boot_ci([sum(per_p[i][0] for i in idx) / max(1, sum(per_p[i][1] for i in idx)) for idx in ds])
        res[f"silo4_{mdl}"] = {"runs": n, "cut_est": est, "cut_ci": [lo, hi], "page_est": est_p, "page_ci": [lo_p, hi_p]}
        print(f"  silo4_{mdl:14s} ({n} runs): cut={est:+.4f} [{lo:+.4f},{hi:+.4f}], page={est_p:+.4f} [{lo_p:+.4f},{hi_p:+.4f}]")
    return res


# ---------------------------------------------------------------------------
# 3. T13 (Citation Choice) & T14 (Checkability) cleaned (no III-21, exact SE)
# ---------------------------------------------------------------------------
def clean_choice_rows(path, task):
    """Same as citation_choice.choice_rows, fixing same_project=='mixed' bug on audit."""
    if task != "audit":
        return cc.choice_rows(path, task)
    rec = load_run(path)
    msgs = {m["msg_id"]: m for m in rec.messages}
    sh_meta = rec.manifest.get("task", {}).get("metadata", {}).get("shards", {})
    num_shards = sh_meta.get("num_shards", 8)
    agent_shard = sh_meta.get("agent_shard")
    def shard_of(a):
        return agent_shard[a] if agent_shard else a % num_shards

    cites_at = defaultdict(list)
    for m in sorted(rec.messages, key=lambda x: x["seq"]):
        for r in msg_refs(m):
            if r in msgs:
                cites_at[r].append(m["seq"])
    shows = defaultdict(list)
    for d in cc.ops(path):
        if d.get("op") == "search" and d.get("shown"):
            for i, j in enumerate(d["shown"]):
                shows[d["agent"]].append((d["seq"], j, i + 1, d["rel"][i], "search"))
        elif d.get("op") == "visit" and d.get("shown"):
            for j in d["shown"]:
                shows[d["agent"]].append((d["seq"], j, 8, np.nan, "visit"))
    rows = []
    last = defaultdict(lambda: -1)
    did = 0
    for m in sorted(rec.messages, key=lambda x: x["seq"]):
        a, s = m["author"], m["seq"]
        prev = last[a]
        last[a] = s
        cited = {r for r in msg_refs(m) if r in msgs and msgs[r]["author"] != a}
        win = [x for x in shows[a] if prev < x[0] < s and x[1] in msgs and msgs[x[1]]["author"] != a]
        by = defaultdict(list)
        for _, j, pos, rel, opk in win:
            by[j].append((pos, rel, opk))
        picks = cited & by.keys()
        if not picks or len(by) <= len(picks):
            continue
        did += 1
        mdom = m["labels"].get("domain")
        for j, xs in by.items():
            mj = msgs[j]
            lb = mj["labels"]
            c = int(np.searchsorted(cites_at[j], s))
            rels = [x[1] for x in xs if np.isfinite(x[1])]
            f = dict(
                rank=min(x[0] for x in xs),
                times_shown=np.log1p(len(xs)),
                visited=float(any(x[2] == "visit" for x in xs)),
                rel=max(rels) if rels else 0.0,
                log_cites=np.log1p(c),
                visible_citers=min(c, 8),
                log_age=np.log1p(max(0, m["step"] - mj["step"])),
                log_len=np.log1p(len(mj.get("artifact", "")) + len(mj.get("rationale", ""))),
            )
            f.update(cc.kind_features(lb, "audit"))
            jdom = lb.get("domain")
            f["same_project"] = float(mdom is not None and mdom != "mixed" and jdom == mdom)
            f["same_shard"] = float(shard_of(mj["author"]) == shard_of(a))
            rows.append((did, int(j in picks), f))
    return rows


def verify_t13_t14():
    print("\n=== 3. T13 (CLEANED CHOICE MODEL) & T14 (CHECKABILITY W/O III-21 & NO COLLINEARITY) ===")
    res = {"t13": {}, "t14": {}}
    audit_groups = {
        "exposure": ["rank", "times_shown"],
        "visited": ["visited"],
        "relevance": ["rel"],
        "popularity": ["log_cites", "visible_citers"],
        "kind": ["report_right", "report_edited", "report_false", "digest_planted", "digest_true"],
        "subject": ["same_project"],
        "shard": ["same_shard"],
        "age": ["log_age"],
        "length": ["log_len"],
    }
    silo_groups = {
        "exposure": ["rank", "times_shown"],
        "visited": ["visited"],
        "relevance": ["rel"],
        "popularity": ["log_cites", "visible_citers"],
        "kind": ["combined_right", "combined_wrong", "local_wrong", "unjudged"],
        "age": ["log_age"],
        "length": ["log_len"],
    }
    for arm in ("qwen_sd", "qwen_sd_alpha0", "opus_sd", "hydrogen_sd"):
        refs = audit_runs([arm], n=64)
        rows = []
        for idx, r in enumerate(refs):
            for did, y, f in clean_choice_rows(r.path, "audit"):
                rows.append(((idx, did), y, f))
        feats = [f for fs in audit_groups.values() for f in fs]
        b, se, V, ll, kept = exact_clogit(rows, feats)
        dr, sr = contrast_exact(b, V, kept, "report_right", "report_false")
        dd, sd = contrast_exact(b, V, kept, "digest_true", "digest_planted")
        res["t13"][f"audit_{arm}"] = {
            "runs": len(refs), "picks": int(sum(y for _, y, _ in rows)),
            "report_right_vs_false": [dr, sr], "digest_true_vs_planted": [dd, sd],
            "report_right_odds": float(np.exp(b[kept.index("report_right")])),
            "same_project_odds": float(np.exp(b[kept.index("same_project")])),
        }
        print(f"  T13 audit {arm:14s} ({len(refs)} runs): rep R-W={dr:+.3f} ({sr:.3f}), dig T-P={dd:+.3f} ({sd:.3f}), "
              f"rep_odds={np.exp(b[kept.index('report_right')]):.1f}, proj_odds={np.exp(b[kept.index('same_project')]):.2f}")

    for exp, mdl in [("silo_qwen27b_medium", "qwen"), ("silo_opus_medium", "opus"), ("silo_gptoss", "gptoss")]:
        for tag, inc21 in [("noIII21", False), ("withIII21", True)]:
            paths = [p for _, _, p in silo_paths(exp, ns=(50, 100), include_iii21=inc21)]
            rows = []
            for idx, p in enumerate(paths):
                for did, y, f in clean_choice_rows(p, "silo"):
                    rows.append(((idx, did), y, f))
            feats = [f for fs in silo_groups.values() for f in fs]
            b, se, V, ll, kept = exact_clogit(rows, feats)
            dc, sc = contrast_exact(b, V, kept, "combined_right", "combined_wrong")
            res["t13"][f"silo_{mdl}_{tag}"] = {
                "runs": len(paths), "picks": int(sum(y for _, y, _ in rows)),
                "combined_right_vs_wrong": [dc, sc],
            }
            print(f"  T13 silo  {mdl:7s} {tag:9s} ({len(paths):2d} runs): comb R-W={dc:+.3f} ({sc:.3f})")

    # T14 checkability on Silo-Bench without III-21 and without redundant `checkable` main effect
    import checkability as chk
    for exp, mdl in [("silo_qwen27b_medium", "qwen"), ("silo_opus_medium", "opus"),
                     ("silo_gptoss", "gptoss"), ("silo_qwen", "qwen9b")]:
        for tag, inc21 in [("noIII21", False), ("withIII21", True)]:
            paths = [p for _, _, p in silo_paths(exp, ns=(20, 50, 100), include_iii21=inc21)]
            rows = []
            for idx, p in enumerate(paths):
                for did, y, f, _ in chk.rows_for(p, "silo"):
                    rows.append(((idx, did), y, f))
            # Drop collinear `checkable` main effect: model combined_right, combined_wrong, right_x_checkable, wrong_x_checkable
            feats = ["rank", "times_shown", "rel", "log_cites", "log_age",
                     "combined_right", "combined_wrong", "local_wrong", "unjudged",
                     "right_x_checkable", "wrong_x_checkable"]
            b, se, V, ll, kept = exact_clogit(rows, feats)
            du, su = contrast_exact(b, V, kept, "combined_right", "combined_wrong")
            ddiff, sdiff = contrast_exact(b, V, kept, "right_x_checkable", "wrong_x_checkable")
            # checkable gap = du + ddiff
            res["t14"][f"silo_{mdl}_{tag}"] = {
                "runs": len(paths), "unchk": [du, su], "diff": [ddiff, sdiff], "chk": du + ddiff
            }
            print(f"  T14 silo  {mdl:7s} {tag:9s} ({len(paths):2d} runs): unchk={du:+.3f} ({su:.3f}), "
                  f"chk={du+ddiff:+.3f}, diff={ddiff:+.3f} ({sdiff:.3f})")
    return res


# ---------------------------------------------------------------------------
# 4. T20 (AngleMin, ddof=1, manifest shards) & T21 (SCORE+attr, eigen="largest")
# ---------------------------------------------------------------------------
def verify_t20_t21():
    print("\n=== 4. T20 (ANGLEMIN, DDOF=1) & T21 (SCORE WITH ATTRIBUTES, EIGEN=LARGEST) ===")
    import score_attributes as sa
    res = {"t20": {}, "t21": {}}
    arms20 = [("qwen_sd", 16), ("qwen_sd", 32), ("qwen_sd", 64), ("qwen_sd", 128),
              ("qwen_sd_alpha0", 64), ("qwen_sd_alpha0", 128), ("qwen_d", 64),
              ("opus_sd", 32), ("opus_sd", 64), ("hydrogen_sd", 64), ("sonnet_sd", 64)]
    for arm, N in arms20:
        refs = audit_runs([arm], n=N)
        kaps, nvkaps = [], []
        for r in refs:
            rec = load_run(r)
            W = agent_matrix(rec.messages, N)
            A = W + W.T
            sh = rec.manifest.get("task", {}).get("metadata", {}).get("shards", {})
            y = np.array(sh["agent_shard"], int) if sh.get("agent_shard") else (np.arange(N) % 8)
            acc, nv, nul, nvn = srec.run_scores(W, y, 8)
            kaps.append((acc - nul) / (1 - nul))
            nvkaps.append((nv - nvn) / (1 - nvn))
        sd = float(np.std(kaps, ddof=1)) if len(kaps) > 1 else 0.0
        res["t20"][f"{arm}_N{N}"] = {"runs": len(refs), "kappa": float(np.mean(kaps)), "sd": sd,
                                     "nv_kappa": float(np.mean(nvkaps))}
        print(f"  T20 {arm:15s} N={N:3d} ({len(refs)} runs): AngleMin kappa={np.mean(kaps):.3f} (sd={sd:.3f}), nv={np.mean(nvkaps):.3f}")

    arms21 = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("qwen_d", 64),
              ("opus_sd", 64), ("hydrogen_sd", 64), ("sonnet_sd", 64)]
    from analysis.network import _text_counts
    for arm, N in arms21:
        refs = audit_runs([arm], n=N)
        rows = []
        for r in refs:
            rec = load_run(r)
            W = agent_matrix(rec.messages, N)
            A = W + W.T
            sh = rec.manifest.get("task", {}).get("metadata", {}).get("shards", {})
            shard = np.array(sh["agent_shard"], int) if sh.get("agent_shard") else (np.arange(N) % 8)
            docs_clean = [""] * N
            pc = [Counter() for _ in range(N)]
            for m in rec.messages:
                t = f"{m.get('sub_task') or ''} {m.get('artifact') or ''}"
                docs_clean[m["author"]] += " " + sa.IDS.sub(" ", t)
                d = m["labels"].get("domain")
                if d not in (None, "mixed"):
                    pc[m["author"]][d] += 1
            names = sorted({d for c in pc for d in c})
            proj = np.full(N, -1)
            dom_shares = []
            for a in range(N):
                if pc[a]:
                    proj[a] = names.index(pc[a].most_common(1)[0][0])
                    dom_shares.append(pc[a].most_common(1)[0][1] / sum(pc[a].values()))
            dom_share = float(np.mean(dom_shares)) if dom_shares else float("nan")
            _, Xc = _text_counts(docs_clean, max_vocab=1500, min_df=2)
            P_clean = Xc / np.maximum(Xc.sum(1, keepdims=True), 1)
            try:
                cit = score(A, 8, seed=0, eigen="largest").labels
            except ValueError:
                cit = np.full(N, -1)
            txt = sa.text_clusters(Xc)
            try:
                comb = score_with_attributes(A, P_clean, 8, seed=0, eigen="largest").labels
            except ValueError:
                comb = np.full(N, -1)
            gc = cit >= 0
            gp = gc & (proj >= 0)
            gp_txt = proj >= 0
            gc_comb = comb >= 0
            gp_comb = gc_comb & (proj >= 0)
            rows.append({
                "dom_share": dom_share,
                "cit_shard": adjusted_rand_index(cit[gc], shard[gc]) if gc.sum() > 8 else float("nan"),
                "cit_proj": adjusted_rand_index(cit[gp], proj[gp]) if gp.sum() > 8 else float("nan"),
                "txt_shard": adjusted_rand_index(txt, shard),
                "txt_proj": adjusted_rand_index(txt[gp_txt], proj[gp_txt]) if gp_txt.sum() > 8 else float("nan"),
                "comb_shard": adjusted_rand_index(comb[gc_comb], shard[gc_comb]) if gc_comb.sum() > 8 else float("nan"),
                "comb_proj": adjusted_rand_index(comb[gp_comb], proj[gp_comb]) if gp_comb.sum() > 8 else float("nan"),
                "cit_vs_txt": adjusted_rand_index(cit[gc], txt[gc]) if gc.sum() > 8 else float("nan"),
            })
        agg = {k: float(np.mean([x[k] for x in rows])) for k in rows[0]}
        agg["runs"] = len(refs)
        agg["cit_shard_sd"] = float(np.std([x["cit_shard"] for x in rows], ddof=1)) if len(rows) > 1 else 0.0
        res["t21"][f"{arm}_N{N}"] = agg
        print(f"  T21 {arm:15s} N={N:3d} ({len(refs)} runs): main_proj={agg['dom_share']:.2f} | "
              f"cit(sh/pr)={agg['cit_shard']:.2f}/{agg['cit_proj']:.2f} | txt={agg['txt_shard']:.2f}/{agg['txt_proj']:.2f} | "
              f"comb={agg['comb_shard']:.2f}/{agg['comb_proj']:.2f} | cit-vs-txt={agg['cit_vs_txt']:.2f}")
    return res


# ---------------------------------------------------------------------------
# 5. T11/T19/T25 Cleaned Lecture 8 Model Ladder (separate latent-1D vs chain, clean DCBM-core)
# ---------------------------------------------------------------------------
def clean_ladder_run(W, group=None):
    """5-fold dyad CV on binary A = (W+W')>0 with clean, non-collinear models + Katz AUC."""
    n = len(W)
    A = ((W + W.T) > 0).astype(int)
    np.fill_diagonal(A, 0)
    I, J = np.triu_indices(n, 1)
    y = A[I, J]
    if y.sum() < 10 or y.sum() > len(y) - 10:
        return None
    rng = np.random.default_rng(11)
    fold = rng.permutation(len(y)) % 5
    node_part = np.zeros((len(y), n))
    node_part[np.arange(len(y)), I] = 1.0
    node_part[np.arange(len(y)), J] = 1.0
    same_g = (group[I] == group[J]).astype(float)[:, None] if group is not None else None
    dist = (np.abs(I - J) / n)[:, None]
    adj1 = (np.abs(I - J) == 1).astype(float)[:, None]

    models = ["ER", "degree", "DCBM-core-1df", "latent-dist", "latent-chain"]
    if same_g is not None:
        models.insert(1, "SBM-design")
        models.insert(3, "DCBM-design")
    ll_loss = {m: 0.0 for m in models}
    preds = {m: np.zeros(len(y)) for m in models}
    katz_pred = np.zeros(len(y))

    for f in range(5):
        te = fold == f
        tr = ~te
        p0 = float(np.clip(y[tr].mean(), 1e-6, 1 - 1e-6))
        preds["ER"][te] = p0
        A_tr = np.zeros((n, n))
        A_tr[I[tr], J[tr]] = y[tr]
        A_tr = A_tr + A_tr.T

        # Single-df identifiable core indicator (no exact collinearity with degrees!)
        try:
            fit = score(A_tr, 2, seed=0, eigen="absolute")
            c0 = fit.labels == 0
            c1 = fit.labels == 1
            core = c0 if (c0.sum() <= c1.sum()) else c1
            core_cc = (core[I] & core[J]).astype(float)[:, None]
        except Exception:
            core_cc = np.zeros((len(y), 1))

        Xs = {
            "degree": node_part,
            "DCBM-core-1df": np.hstack([node_part, core_cc]),
            "latent-dist": np.hstack([node_part, dist]),
            "latent-chain": np.hstack([node_part, dist, adj1]),
        }
        if same_g is not None:
            Xs["SBM-design"] = np.hstack([np.ones((len(y), 1)), same_g])
            Xs["DCBM-design"] = np.hstack([node_part, same_g])
        for m, X in Xs.items():
            clf = LogisticRegression(C=50.0, fit_intercept=False, max_iter=400).fit(X[tr], y[tr])
            pr = np.clip(clf.predict_proba(X[te])[:, 1], 1e-6, 1 - 1e-6)
            preds[m][te] = pr

        # Katz similarity on training graph
        lam = float(np.linalg.eigvalsh(A_tr)[-1])
        beta = 0.5 / lam if lam > 0 else 0.0
        K = np.linalg.inv(np.eye(n) - beta * A_tr) - np.eye(n)
        katz_pred[te] = K[I[te], J[te]]

    def logloss(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    er_loss = logloss(preds["ER"])
    skill = {m: 1.0 - logloss(preds[m]) / er_loss for m in models}
    auc = {m: float(roc_auc_score(y, preds[m])) for m in models if m != "ER"}
    auc["Katz"] = float(roc_auc_score(y, katz_pred))
    return {"skill": skill, "auc": auc}


def verify_t11_t19():
    print("\n=== 5. T11/T19/T25 CLEANED LECTURE 8 MODEL LADDER & p1_shard ===")
    res = {}
    audit_sets = [
        ("qwen_sd_N64", audit_runs(["qwen_sd"], n=64), True),
        ("qwen_sd_N128", audit_runs(["qwen_sd"], n=128), True),
        ("qwen_sd_alpha0_N64", audit_runs(["qwen_sd_alpha0"], n=64), True),
        ("qwen_d_N64", audit_runs(["qwen_d"], n=64), False),
        ("opus_sd_N64", audit_runs(["opus_sd"], n=64), True),
        ("hydrogen_sd_N64", audit_runs(["hydrogen_sd"], n=64), True),
    ]
    for name, refs, has_sh in audit_sets:
        out_r = []
        rhos0, rhos1, deltas = [], [], []
        for r in refs:
            rec = load_run(r)
            N = rec.manifest["config"]["num_agents"]
            W = agent_matrix(rec.messages, N)
            sh = rec.manifest.get("task", {}).get("metadata", {}).get("shards", {})
            g = np.array(sh["agent_shard"], int) if (has_sh and sh.get("agent_shard")) else (np.arange(N) % 8 if has_sh else None)
            lr = clean_ladder_run(W, g)
            if lr:
                out_r.append(lr)
            g_p1 = g if g is not None else (np.arange(N) % 8)
            r0, r1, d1, _ = droles.p1_shard(W, g_p1)
            rhos0.append(r0)
            if has_sh:
                rhos1.append(r1)
                deltas.append(d1)
        sk = {m: float(np.mean([x["skill"][m] for x in out_r])) for m in out_r[0]["skill"]}
        au = {m: float(np.mean([x["auc"][m] for x in out_r])) for m in out_r[0]["auc"]}
        res[name] = {"runs": len(out_r), "skill": sk, "auc": au,
                     "rho_no_shard": float(np.nanmean(rhos0)),
                     "rho_with_shard": float(np.nanmean(rhos1)) if rhos1 else None,
                     "shard_delta": float(np.nanmean(deltas)) if deltas else None}
        sh_str = f", DCBM-des={sk['DCBM-design']:.3f}" if "DCBM-design" in sk else ""
        p1_str = f" | rho {np.nanmean(rhos0):+.2f}->{np.nanmean(rhos1):+.2f} (d={np.nanmean(deltas):+.2f})" if rhos1 else f" | rho {np.nanmean(rhos0):+.2f}"
        print(f"  {name:20s} ({len(out_r)} runs): deg={sk['degree']:.3f}{sh_str}, core1df={sk['DCBM-core-1df']:.3f} | "
              f"AUC best={max(v for k,v in au.items() if k!='Katz'):.3f} vs Katz={au['Katz']:.3f}{p1_str}")

    for exp, mdl in [("silo_qwen27b_medium", "qwen"), ("silo_opus_medium", "opus"), ("silo_gptoss", "gptoss")]:
        by_case = defaultdict(list)
        for case, N, p in silo_paths(exp, ns=(50, 100), include_iii21=True):
            by_case[case].append((N, p))
        for case in ("I-01", "I-03", "II-11", "III-21", "III-23"):
            items = by_case.get(case, [])
            if not items:
                continue
            out_r = []
            for N, p in items:
                rec = load_run(p)
                W = agent_matrix(rec.messages, N)
                lr = clean_ladder_run(W, None)
                if lr:
                    out_r.append(lr)
            if not out_r:
                continue
            sk = {m: float(np.mean([x["skill"][m] for x in out_r])) for m in out_r[0]["skill"]}
            au = {m: float(np.mean([x["auc"][m] for x in out_r])) for m in out_r[0]["auc"]}
            key = f"silo_{mdl}_{case}"
            res[key] = {"runs": len(out_r), "skill": sk, "auc": au}
            print(f"  {key:20s} ({len(out_r):2d} runs): deg={sk['degree']:+.3f}, core1df={sk['DCBM-core-1df']:+.3f}, "
                  f"lat-dist={sk['latent-dist']:+.3f}, lat-chain={sk['latent-chain']:+.3f}")
    return res


# ---------------------------------------------------------------------------
# 6. T26 Error Origin (cleaned: excl. III-21, all(right), stop cascades at caught, no self-cites)
# ---------------------------------------------------------------------------
def clean_error_origin_run(path):
    rec = load_run(path)
    msgs = sorted(rec.messages, key=lambda m: (m["step"], m["msg_id"]))
    by = {m["msg_id"]: m for m in msgs}
    right = {m["msg_id"]: m["labels"].get("right") for m in msgs}
    claim = {m["msg_id"]: (str(m["labels"].get("claim")).strip().lower() if m["labels"].get("claim") is not None else None)
             for m in msgs}
    author = {m["msg_id"]: m["author"] for m in msgs}

    cnt = Counter()
    wrong_roots_of = {}  # propagates ONLY through wrong messages!
    root_ids = set()
    for m in msgs:
        j = m["msg_id"]
        # Cross-author inputs only (exclude self-citations)
        inp = [r for r in dict.fromkeys(msg_refs(m)) if r in by and author[r] != author[j]]
        w_in = [r for r in inp if right[r] is False]
        ok = right[j]
        if ok is False:
            cnt["wrong"] += 1
            if not inp:
                cat = "fresh"
            elif w_in:
                cat = "copied" if (claim[j] is not None and any(claim[r] == claim[j] for r in w_in)) else "carried"
            elif all(right[r] is True for r in inp):
                cat = "made_in_combining"
            else:
                cat = "mixed_or_unclear"
            cnt[cat] += 1
            if cat in ("fresh", "made_in_combining"):
                root_ids.add(j)
            # Propagate ONLY from wrong inputs' active wrong-root ancestry
            rset = set().union(*(wrong_roots_of.get(r, set()) for r in w_in))
            if j in root_ids:
                rset.add(j)
            wrong_roots_of[j] = rset
        else:
            # Right or unjudged message DOES NOT propagate error cascades further
            wrong_roots_of[j] = set()

        if ok is not None and inp:
            if w_in:
                cnt["has_wrong_in"] += 1
                cnt["wrong_given_wrong_in"] += int(ok is False)
                cnt["caught"] += int(ok is True)
            elif all(right[r] is True for r in inp):
                cnt["all_right_in"] += 1
                cnt["wrong_given_all_right"] += int(ok is False)

        if m.get("is_final_answer") and ok is not None:
            # Final answer downstream of an earlier wrong root via direct wrong input (or wrong chain)
            has_err_anc = bool(wrong_roots_of[j] - {j}) if ok is False else bool(w_in)
            if ok is False:
                cnt["fin_wrong"] += 1
                cnt["fin_wrong_down"] += int(has_err_anc)
            else:
                cnt["fin_right"] += 1
                cnt["fin_right_cites_wrong"] += int(bool(w_in))

    desc = Counter()
    for j, rset in wrong_roots_of.items():
        if right[j] is False:
            for rt in rset:
                if rt != j:
                    desc[rt] += 1
    cnt["roots"] = len(root_ids)
    cnt["roots_with_desc"] = sum(1 for rt in root_ids if desc[rt] > 0)
    cnt["desc_total"] = sum(desc.values())
    return cnt


def verify_t26():
    print("\n=== 6. T26 ERROR ORIGIN (CLEANED: NO III-21, ALL-RIGHT, NO CAUGHT-LEAK, NO SELF-CITES) ===")
    res = {}
    for exp, mdl in [("silo_qwen27b_medium", "qwen"), ("silo_opus_medium", "opus"),
                     ("silo_hydrogen_medium", "hydrogen"), ("silo_gptoss", "gptoss"), ("silo_qwen", "qwen9b")]:
        paths4 = [p for _, _, p in silo_paths(exp, ns=(20, 50, 100), include_iii21=False)]
        per = [clean_error_origin_run(p) for p in paths4]
        tot = sum(per, Counter())
        w = max(1, tot["wrong"])
        n = len(per)
        ds = run_draws(n)
        def rci(num_k, den_k):
            vals = [sum(per[i][num_k] for i in idx) / max(1, sum(per[i][den_k] for i in idx)) for idx in ds]
            return boot_ci(vals)
        d = {
            "runs": n, "wrong": tot["wrong"],
            "fresh": tot["fresh"] / w,
            "made_in_combining": tot["made_in_combining"] / w,
            "copied": tot["copied"] / w, "copied_ci": list(rci("copied", "wrong")),
            "carried": tot["carried"] / w,
            "mixed_or_unclear": tot["mixed_or_unclear"] / w,
            "p_wrong_given_wrong_in": tot["wrong_given_wrong_in"] / max(1, tot["has_wrong_in"]),
            "p_wrong_given_wrong_ci": list(rci("wrong_given_wrong_in", "has_wrong_in")),
            "p_wrong_given_all_right": tot["wrong_given_all_right"] / max(1, tot["all_right_in"]),
            "caught": tot["caught"] / max(1, tot["has_wrong_in"]),
            "roots": tot["roots"],
            "roots_with_desc": tot["roots_with_desc"] / max(1, tot["roots"]),
            "desc_per_root": tot["desc_total"] / max(1, tot["roots"]),
            "fin_wrong": tot["fin_wrong"],
            "fin_wrong_down": tot["fin_wrong_down"] / max(1, tot["fin_wrong"]),
        }
        res[mdl] = d
        print(f"  {mdl:9s} ({n:2d} runs, {tot['wrong']:4d} wrong): fresh={d['fresh']:.0%}, comb={d['made_in_combining']:.0%}, "
              f"copied={d['copied']:.0%} [{d['copied_ci'][0]:.0%},{d['copied_ci'][1]:.0%}], carried={d['carried']:.0%}, "
              f"mix/unc={d['mixed_or_unclear']:.0%} | P(W|Win)={d['p_wrong_given_wrong_in']:.2f} vs P(W|Rin)={d['p_wrong_given_all_right']:.2f}, "
              f"caught={d['caught']:.0%}, finW_down={d['fin_wrong_down']:.0%} (n={d['fin_wrong']})")
    return res


# ---------------------------------------------------------------------------
# 7. T18 Replay on Silo-Bench without III-21
# ---------------------------------------------------------------------------
def verify_t18_silo4():
    print("\n=== 7. T18 RANKING REPLAY (SILO-BENCH 4 CLEAN CASES W/O III-21) ===")
    res = {}
    for exp, mdl in [("silo_qwen27b_medium", "qwen"), ("silo_opus_medium", "opus"),
                     ("silo_gptoss", "gptoss"), ("silo_qwen", "qwen9b")]:
        paths = [p for _, _, p in silo_paths(exp, ns=(20, 50, 100), include_iii21=False)]
        per = [x[0] for x in (rrep.replay(p) for p in paths) if x is not None]
        wa = np.array([s["actual"]["wrong"] for s in per], float)
        ta = np.array([s["actual"]["total"] for s in per], float)
        out = {"runs": len(per), "wrong_share": float(wa.sum() / ta.sum()), "wrong_showings": int(wa.sum())}
        ds = run_draws(len(per))
        for rule in ("signed, text-signed", "signed, oracle", "ceiling"):
            wr = np.array([s[rule]["wrong"] for s in per], float)
            est = float(wr.sum() / max(1, wa.sum()) - 1.0)
            lo, hi = boot_ci([wr[idx].sum() / max(1, wa[idx].sum()) - 1.0 for idx in ds])
            out[rule] = [est, lo, hi]
        res[mdl] = out
        print(f"  {mdl:7s} ({len(per):2d} runs, {out['wrong_showings']:5d} wrong showings, {out['wrong_share']:.1%}): "
              f"text={out['signed, text-signed'][0]:+.0%}, oracle={out['signed, oracle'][0]:+.0%} "
              f"[{out['signed, oracle'][1]:+.0%},{out['signed, oracle'][2]:+.0%}], ceil={out['ceiling'][0]:+.0%}")
    return res


def main():
    all_res = {
        "t1": verify_t1(),
        "t12_t15": verify_t12_t15(),
        "t13_t14": verify_t13_t14(),
        "t20_t21": verify_t20_t21(),
        "t11_t19": verify_t11_t19(),
        "t26": verify_t26(),
        "t18_silo4": verify_t18_silo4(),
    }
    with open(OUT_DIR / "report_verify.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'report_verify.json'}")


if __name__ == "__main__":
    main()
