"""Directed roles: do agents split into senders and receivers, and is Qwen's reciprocity more than the shards?
(T19).

T11 fitted undirected models to the agent networks. Every one underpredicted lambda_2 / lambda_1, the size of the second
eigenvalue, which suggested the remaining structure is directional: one group cites and another is cited. This fits
directed models (Lec 8) to B_ij = 1{agent i cites agent j at least once}, i != j:

  ER              one probability for every ordered pair;
  degree          logit P(B_ij) = a_i + b_j: sender and receiver effects (p1 without reciprocity);
  shared roles    + a 2 x 2 block term on one grouping used for both sending and receiving (SCORE, K = 2, on the
                  symmetrised training graph, as T11's DCBM-core);
  separate roles  + a 2 x 2 block term on a sending grouping and a receiving grouping found separately (D-SCORE, Ji and
                  Jin 2016: SCORE ratios of the leading left singular vectors for sending and of the right ones for
                  receiving, each clustered into two groups; Lec 9 and 11);
  shard           + a same-shard term (directed DCBM with the design's groups; sharded audit runs only).

Fit is judged on ordered pairs held out of the fit (five folds; groupings estimated on the training pairs only), as skill
over ER: 1 - held-out log-loss / ER's. Then, on the full network, the fitted separate-role model is simulated 200 times
and lambda_2 / lambda_1 of the symmetrised simulated graphs is compared with the observed one (z-score), against the
same check for the degree model.

Reciprocity: the p1 model (Holland and Leinhardt) as in T11, and again with a same-shard term delta in both directions'
log odds. If Qwen's positive rho comes from pairs of agents in the same shard citing each other because both hold related
documents, rho should shrink once delta is in. Unsharded runs use a mod 8 as placebo groups.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/directed_roles.py
"""
from __future__ import annotations

import csv
import re
import warnings
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize

from analysis.score import kmeans
from run_data import HUB, MODEL_COLOR, MODEL_NAME, OUT, agent_matrix, audit_runs, load_run, savefig
from model_fit import core_labels, logit_fit, loglik

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(0)
MODELS = ["ER", "degree", "shared roles", "separate roles", "shard"]
AUDIT = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("qwen_d", 64), ("opus_sd", 64),
         ("hydrogen_sd", 64), ("sonnet_sd", 64)]
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}


def dscore_roles(B):
    """Sending and receiving groups (0 = low, 1 = high activity) from the SCORE ratios of the singular vectors."""
    n = len(B)
    U, s, Vt = np.linalg.svd(B.astype(float))
    out = []
    for vec, deg in ((U[:, :2], B.sum(1)), (Vt[:2].T, B.sum(0))):
        v = vec * np.sign(vec[:, 0].sum() or 1)
        active = v[:, 0] > 1e-9
        lab = np.zeros(n, int)
        if active.sum() >= 4:
            r = np.clip(v[active, 1] / v[active, 0], -np.log(n), np.log(n))[:, None]
            sub, _ = kmeans(r, 2, seed=0, n_init=10)
            lab[active] = sub
            m = [deg[lab == c].mean() if (lab == c).any() else -1 for c in (0, 1)]
            hi = int(np.argmax(m))
            lab = (lab == hi).astype(int)
            lab[~active] = 0
        out.append(lab)
    return out


def blocks(gi, gj):
    return np.column_stack([gi * gj, gi * (1 - gj), (1 - gi) * gj]).astype(float)


def design(name, n, I, J, shard, roles):
    if name == "ER":
        return np.ones((len(I), 1))
    X = np.zeros((len(I), 2 * n))
    X[np.arange(len(I)), I] = 1
    X[np.arange(len(I)), n + J] = 1
    if name == "degree":
        return X
    if name == "shared roles":
        c = roles["core"]
        return np.column_stack([X, blocks(c[I], c[J])])
    if name == "separate roles":
        return np.column_stack([X, blocks(roles["out"][I], roles["in"][J])])
    if name == "shard":
        return np.column_stack([X, (shard[I] == shard[J]).astype(float)])
    raise ValueError(name)


def eig_ratio(B):
    A = ((B + B.T) > 0).astype(float)
    lam = np.linalg.eigvalsh(A)
    lam = lam[np.argsort(-np.abs(lam))]
    return abs(lam[1]) / abs(lam[0]) if lam[0] else 0.0


def fit_directed(W, shard, folds=5, sims=200):
    n = len(W)
    B = (W > 0).astype(int)
    np.fill_diagonal(B, 0)
    I, J = np.nonzero(~np.eye(n, dtype=bool))
    y = B[I, J]
    if y.sum() < 15:
        return None
    fold = RNG.permutation(len(y)) % folds
    ll = defaultdict(float)
    names = [m for m in MODELS if m != "shard" or shard is not None]
    for f in range(folds):
        tr, te = fold != f, fold == f
        Btr = np.zeros((n, n))
        Btr[I[tr], J[tr]] = y[tr]
        o, i_ = dscore_roles(Btr)
        roles = {"core": core_labels(((Btr + Btr.T) > 0).astype(float), None), "out": o, "in": i_}
        for name in names:
            X = design(name, n, I, J, shard, roles)
            m = logit_fit(X[tr], y[tr])
            p = np.full(te.sum(), y[tr].mean()) if m is None else m.predict_proba(X[te])[:, 1]
            ll[name] += loglik(p, y[te])
    res = {f"skill_{k}": 1 - ll[k] / ll["ER"] for k in names}
    # full data: the roles, their overlap, the block coefficients, and the lambda_2 / lambda_1 check
    o, i_ = dscore_roles(B)
    roles = {"core": core_labels(((B + B.T) > 0).astype(float), None), "out": o, "in": i_}
    res.update(n_out_high=int(o.sum()), n_in_high=int(i_.sum()), both_high=int((o & i_).sum()),
               agree=float((o == i_).mean()))
    obs = eig_ratio(B)
    res["obs_eig_ratio"] = obs
    for name in ("degree", "separate roles"):
        X = design(name, n, I, J, shard, roles)
        m = logit_fit(X, y)
        if m is None:
            continue
        if name == "separate roles":
            res["coef_hi_hi"], res["coef_hi_lo"], res["coef_lo_hi"] = m.coef_[0][-3:]
        p = m.predict_proba(X)[:, 1]
        sim = []
        for _ in range(sims):
            S = np.zeros((n, n))
            S[I, J] = RNG.random(len(p)) < p
            sim.append(eig_ratio(S))
        res[f"z_eig_{name}"] = (obs - np.mean(sim)) / (np.std(sim) + 1e-9)
    return res


def p1_shard(W, shard, ridge=0.05):
    """p1 with an optional same-group term delta (both directions). Returns (rho, delta) with and without it."""
    B = (W > 0).astype(float)
    np.fill_diagonal(B, 0)
    n = len(B)
    I, J = np.triu_indices(n, 1)
    yij, yji = B[I, J], B[J, I]
    mut = yij * yji
    s = (shard[I] == shard[J]).astype(float)

    def nll(par, use_delta):
        th, a, b, rho = par[0], par[1:n + 1], par[n + 1:2 * n + 1], par[2 * n + 1]
        dl = par[2 * n + 2] if use_delta else 0.0
        mij, mji = th + a[I] + b[J] + dl * s, th + a[J] + b[I] + dl * s
        lk = np.logaddexp.reduce(np.stack([np.zeros_like(mij), mij, mji, mij + mji + rho]), axis=0)
        ll = yij * mij + yji * mji + mut * rho - lk
        pm = np.exp(mij + mji + rho - lk)
        e_ij, e_ji = np.exp(mij - lk) + pm, np.exp(mji - lk) + pm
        r_ij, r_ji = yij - e_ij, yji - e_ji
        ga = np.bincount(I, r_ij, n) + np.bincount(J, r_ji, n)
        gb = np.bincount(J, r_ij, n) + np.bincount(I, r_ji, n)
        g = [[r_ij.sum() + r_ji.sum()], ga, gb, [(mut - pm).sum()]]
        if use_delta:
            g.append([((r_ij + r_ji) * s).sum()])
        grad = np.concatenate(g)
        pen = ridge * (np.sum(a ** 2) + np.sum(b ** 2))
        gpen = np.concatenate([[0], 2 * ridge * a, 2 * ridge * b, [0]] + ([[0]] if use_delta else []))
        return -ll.sum() + pen, -grad + gpen

    if mut.sum() == 0:
        return np.nan, np.nan, np.nan, 0
    r0 = minimize(nll, np.zeros(2 * n + 2), args=(False,), jac=True, method="L-BFGS-B")
    r1 = minimize(nll, np.zeros(2 * n + 3), args=(True,), jac=True, method="L-BFGS-B")
    return r0.x[2 * n + 1], r1.x[2 * n + 1], r1.x[2 * n + 2], int(mut.sum())


def networks():
    for arm, N in AUDIT:
        for ref in audit_runs([arm], n=N):
            rec = load_run(ref)
            n = rec.manifest["config"]["num_agents"]
            sh = rec.manifest["task"]["metadata"].get("shards")
            g = np.arange(n) % (sh["num_shards"] if sh else 8)
            label = f"{MODEL_NAME[arm.split('_')[0]]}{' boost off' if 'alpha0' in arm else ''}" \
                    f"{' unsharded' if arm == 'qwen_d' else ''} audit N={N}"
            yield label, arm.split("_")[0], agent_matrix(rec.messages, n), g, bool(sh)
    for exp, mdl in SILO.items():
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if not mt or int(mt.group(2)) not in (50, 100) or not (d / "eval.json").exists():
                continue
            rec = load_run(d)
            n = rec.manifest["config"]["num_agents"]
            yield f"{MODEL_NAME[mdl]} Silo {mt.group(1)}", mdl, agent_matrix(rec.messages, n), None, False


def main():
    import matplotlib.pyplot as plt
    per = defaultdict(list)
    meta = {}
    for label, mdl, W, g, sharded in networks():
        r = fit_directed(W, g if sharded else None)
        if r is None:
            continue
        if g is not None:
            r["rho"], r["rho_shard"], r["delta"], r["mutual"] = p1_shard(W, g)
        per[label].append(r)
        meta[label] = mdl
    rows = []
    print("Held-out skill over directed ER (mean over runs); separate-role groups; lambda_2/lambda_1 check (z, observed "
          "minus simulated); p1 reciprocity without and with the same-shard term")
    for label, rs in per.items():
        mean = lambda k: float(np.nanmean([r.get(k, np.nan) for r in rs]))  # noqa: E731
        sk = {m: mean(f"skill_{m}") for m in MODELS}
        line = f"  {label:34s} ({len(rs):2d} runs): " + ", ".join(f"{m} {sk[m]:.3f}" for m in MODELS if np.isfinite(sk[m]))
        line += (f" | high senders {mean('n_out_high'):.1f}, high receivers {mean('n_in_high'):.1f}, both {mean('both_high'):.1f}, "
                 f"agree {mean('agree'):.2f}; coef hi->hi {mean('coef_hi_hi'):+.2f}, hi->lo {mean('coef_hi_lo'):+.2f}, "
                 f"lo->hi {mean('coef_lo_hi'):+.2f} | eig ratio {mean('obs_eig_ratio'):.2f}, z degree "
                 f"{mean('z_eig_degree'):+.1f}, z separate roles {mean('z_eig_separate roles'):+.1f}")
        if "rho" in rs[0]:
            nrho = sum(np.isfinite(r["rho"]) for r in rs)
            line += (f" | rho {mean('rho'):+.2f} -> {mean('rho_shard'):+.2f} with shard term (delta {mean('delta'):+.2f}; "
                     f"{nrho} runs with mutual pairs)")
        print(line)
        row = dict(group=label, runs=len(rs), **{f"skill_{m}": sk[m] for m in MODELS})
        for k in ("n_out_high", "n_in_high", "both_high", "agree", "coef_hi_hi", "coef_hi_lo", "coef_lo_hi",
                  "obs_eig_ratio", "z_eig_degree", "z_eig_separate roles", "rho", "rho_shard", "delta"):
            row[k] = mean(k)
        rows.append(row)
    with open(OUT / "directed_roles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    cols = {"degree": "#90a4ae", "shared roles": "#64b5f6", "separate roles": "#0d47a1", "shard": "#2e7d32"}
    for i, r in enumerate(rows):
        for k, m in enumerate(cols):
            v = r[f"skill_{m}"]
            if np.isfinite(v):
                ax.bar(i + (k - 1.5) * 0.2, v, 0.2, color=cols[m], label=m if i == 0 else None)
    ax.set_xticks(range(len(rows)), [r["group"].replace(" audit", "\naudit").replace(" Silo", "\nSilo") for r in rows],
                  fontsize=6, rotation=90)
    ax.set_ylabel("held-out skill over directed ER")
    ax.set_title("Directed models of who cites whom (Lec 8; D-SCORE roles)", fontsize=10)
    ax.legend(fontsize=7)
    ax = axes[1]
    aud = [r for r in rows if np.isfinite(r.get("rho", np.nan))]
    for i, r in enumerate(aud):
        c = MODEL_COLOR[meta[r["group"]]]
        ax.plot([i, i], [r["rho"], r["rho_shard"]], color=c, lw=1)
        ax.scatter(i, r["rho"], color=c, marker="o", label="p1 rho" if i == 0 else None)
        ax.scatter(i, r["rho_shard"], facecolor="white", edgecolor=c, marker="s", label="with shard term" if i == 0 else None)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(aud)), [r["group"].replace(" audit", "\n") for r in aud], fontsize=6, rotation=90)
    ax.set_ylabel("reciprocity rho (log odds)")
    ax.set_title("Audit: reciprocity with and without a same-shard term", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a19_directed_roles")


if __name__ == "__main__":
    main()
