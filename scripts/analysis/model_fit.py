"""Which Lecture 8 network model fits each agent network, and what the best one still misses (T11).

Every agent network (who cites whom, collapsed by author, as for SCORE) is fitted with the course's model ladder on the
binary undirected graph A_ij = 1{agents i and j cite each other at least once, in either direction}:

  ER          Erdos-Renyi: one edge probability (Lec 8).
  SBM-design  stochastic block model with the design's groups (the audit's 8 shards): one probability per pair of blocks.
  degree      the beta-model, logit P(A_ij) = theta_i + theta_j: a degree-corrected model with one community (DCBM, K = 1).
  DCBM-design DCBM with the design's groups: degree terms plus one within-group term (a planted-partition DCBM).
  DCBM-core   DCBM with SCORE's K = 2 split (Lec 9): degree terms plus core-core and core-periphery terms.
  latent-1D   a latent space model (Hoff et al., Lec 8) whose positions are the agents' indices: degree terms plus
              -gamma |i - j| / N, the structure a chain from agent 0 to agent N-1 would leave.
  RDPG-2      random dot product graph (Lec 8): P = X X' from the rank-2 adjacency spectral embedding.

Fit is judged on dyads (pairs of agents) held out of the fit: five folds, each model fitted on four fifths of the dyads
and scored by the log-likelihood of the fifth. "Skill" is 1 - (held-out log-loss of the model) / (that of ER), the share
of ER's held-out loss the model removes (0: no better than one edge probability). BIC on the full data is reported too.
The degree and block models are logistic regressions on dyads with a weak ridge (C = 50), so agents who never link keep
finite parameters.

Two more parts:
  p1          the directed p1 model of Holland and Leinhardt (Lec 8) on B_ij = 1{i cites j}: density, sender and
              receiver effects, and a reciprocity parameter rho (log odds that a tie is returned, beyond what the
              senders' and receivers' activity gives). rho > 0: pairs cite each other back; rho < 0: they avoid it.
  GOF         ERGM-style goodness of fit (Hunter, Goodreau and Handcock 2008): 200 networks simulated from the fitted
              degree model and from the best model, compared with the observed network on statistics no model was fitted
              to: transitivity (triangles), the within-group share of edges, lambda_2/lambda_1 and the largest degree.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/model_fit.py
"""
from __future__ import annotations

import csv
import re
import warnings
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from run_data import HUB, MODEL_NAME, OUT, agent_matrix, audit_runs, load_run, savefig

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(0)
EPS = 1e-6
MODELS = ["ER", "SBM-design", "degree", "DCBM-design", "DCBM-core", "latent-1D", "RDPG-2"]
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_gptoss": "gptoss",
        "silo_hydrogen_medium": "hydrogen"}


# ------------------------------------------------------------------ design matrices on dyads
def node_part(n, I, J):
    X = np.zeros((len(I), n))
    X[np.arange(len(I)), I] = 1
    X[np.arange(len(I)), J] += 1
    return X


def block_part(g, I, J):
    K = int(g.max()) + 1
    a, b = np.minimum(g[I], g[J]), np.maximum(g[I], g[J])
    code = a * K + b
    cols = np.unique(code)
    return (code[:, None] == cols[None, :]).astype(float)


def core_labels(A, idx_train):
    """SCORE K = 2 on the training graph; the group with the higher mean degree is the core."""
    from analysis.score import score
    try:
        f = score(A, 2)
        lab = np.full(len(A), -1)
        lab[f.nodes] = f.labels
        deg = A.sum(1)
        m = [deg[lab == c].mean() if (lab == c).any() else -1 for c in (0, 1)]
        core = lab == int(np.argmax(m))
    except Exception:
        deg = A.sum(1)
        core = deg >= np.quantile(deg, 2 / 3)
    return core.astype(int)


def design(name, n, I, J, g, core):
    if name == "ER":
        return np.ones((len(I), 1))
    if name == "SBM-design":
        return block_part(g, I, J)
    if name == "degree":
        return node_part(n, I, J)
    if name == "DCBM-design":
        return np.column_stack([node_part(n, I, J), (g[I] == g[J]).astype(float)])
    if name == "DCBM-core":
        return np.column_stack([node_part(n, I, J), core[I] * core[J], core[I] + core[J] == 1])
    if name == "latent-1D":
        return np.column_stack([node_part(n, I, J), np.abs(I - J) / n, (np.abs(I - J) == 1).astype(float)])
    raise ValueError(name)


def logit_fit(X, y):
    if y.min() == y.max():
        return None
    m = LogisticRegression(C=50.0, fit_intercept=False, max_iter=3000)
    m.fit(X, y)
    return m


def loglik(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def rdpg_probs(A_train, d=2):
    lam, V = np.linalg.eigh(A_train)
    o = np.argsort(-np.abs(lam))[:d]
    P = (V[:, o] * lam[o]) @ V[:, o].T
    return np.clip(P, EPS, 1 - EPS)


# ------------------------------------------------------------------ fitting one network
def fit_network(W, g, folds=5):
    n = len(W)
    A = ((W + W.T) > 0).astype(int)
    np.fill_diagonal(A, 0)
    I, J = np.triu_indices(n, 1)
    y = A[I, J]
    if y.sum() < 10 or y.sum() > len(y) - 10:
        return None
    fold = RNG.permutation(len(y)) % folds
    test_ll = defaultdict(float)
    for f in range(folds):
        tr, te = fold != f, fold == f
        A_tr = np.zeros_like(A, dtype=float)
        A_tr[I[tr], J[tr]] = y[tr]
        A_tr += A_tr.T
        core = core_labels(A_tr, tr)
        for name in MODELS:
            if name == "RDPG-2":
                P = rdpg_probs(A_tr / tr.mean())
                test_ll[name] += loglik(P[I[te], J[te]], y[te])
                continue
            if name in ("SBM-design", "DCBM-design") and g is None:
                continue
            X = design(name, n, I, J, g if g is not None else np.zeros(n, int), core)
            m = logit_fit(X[tr], y[tr])
            p = np.full(te.sum(), y[tr].mean()) if m is None else m.predict_proba(X[te])[:, 1]
            test_ll[name] += loglik(p, y[te])
    out = {"density": y.mean(), "n": n, "edges": int(y.sum())}
    for name in test_ll:
        out[f"skill_{name}"] = 1 - test_ll[name] / test_ll["ER"]
    # full-data fits: BIC, and the fitted probabilities for the goodness-of-fit simulation
    core = core_labels(A.astype(float), None)
    probs, bic = {}, {}
    for name in MODELS:
        if name in ("SBM-design", "DCBM-design") and g is None:
            continue
        if name == "RDPG-2":
            P = rdpg_probs(A.astype(float))
            p, k = P[I, J], 2 * n
        else:
            X = design(name, n, I, J, g if g is not None else np.zeros(n, int), core)
            m = logit_fit(X, y)
            p, k = (np.full(len(y), y.mean()), 1) if m is None else (m.predict_proba(X)[:, 1], X.shape[1])
        probs[name] = p
        bic[name] = -2 * loglik(p, y) + k * np.log(len(y))
    for name in bic:
        out[f"bic_{name}"] = bic[name]
    best = max((k for k in test_ll if k != "ER"), key=lambda k: out[f"skill_{k}"])
    out["best"] = best
    out["best_bic"] = min(bic, key=bic.get)
    out.update(gof(A, g, I, J, probs["degree"], probs[best], best))
    return out


# ------------------------------------------------------------------ goodness of fit by simulation
def stats(A, g):
    deg = A.sum(1)
    tri = np.trace(A @ A @ A) / 6
    trip = (deg * (deg - 1)).sum() / 2
    lam = np.linalg.eigvalsh(A.astype(float))
    lam = lam[np.argsort(-np.abs(lam))]
    s = {"transitivity": 3 * tri / trip if trip else 0.0, "eig_ratio": abs(lam[1]) / abs(lam[0]) if lam[0] else 0.0,
         "max_degree": deg.max() / max(1, deg.mean())}
    if g is not None:
        I, J = np.nonzero(np.triu(A, 1))
        s["within_group"] = float((g[I] == g[J]).mean()) if len(I) else 0.0
    return s


def gof(A, g, I, J, p_deg, p_best, best, sims=200):
    n = len(A)
    obs = stats(A, g)
    out = {}
    for tag, p in (("degree", p_deg), ("best", p_best)):
        sim = defaultdict(list)
        for _ in range(sims):
            y = (RNG.random(len(p)) < p).astype(int)
            S = np.zeros((n, n), int)
            S[I, J] = y
            S += S.T
            for k, v in stats(S, g).items():
                sim[k].append(v)
        for k, v in obs.items():
            v_sim = np.array(sim[k])
            out[f"gof_{tag}_{k}_z"] = (v - v_sim.mean()) / (v_sim.std() + 1e-9)
            out[f"obs_{k}"] = v
    return out


# ------------------------------------------------------------------ the directed p1 model
def p1_fit(W, ridge=0.05):
    """Holland-Leinhardt p1 on the binary directed graph, by penalized maximum likelihood. Returns rho and the LRT."""
    B = (W > 0).astype(float)
    np.fill_diagonal(B, 0)
    n = len(B)
    I, J = np.triu_indices(n, 1)
    yij, yji = B[I, J], B[J, I]
    mut = yij * yji

    def nll(par, with_rho=True):
        th, a, b = par[0], par[1:n + 1], par[n + 1:2 * n + 1]
        rho = par[-1] if with_rho else 0.0
        mij, mji = th + a[I] + b[J], th + a[J] + b[I]
        lk = np.logaddexp.reduce(np.stack([np.zeros_like(mij), mij, mji, mij + mji + rho]), axis=0)
        ll = yij * mij + yji * mji + mut * rho - lk
        e_ij = (np.exp(mij - lk) + np.exp(mij + mji + rho - lk))
        e_ji = (np.exp(mji - lk) + np.exp(mij + mji + rho - lk))
        e_m = np.exp(mij + mji + rho - lk)
        r_ij, r_ji = yij - e_ij, yji - e_ji
        ga = np.bincount(I, r_ij, n) + np.bincount(J, r_ji, n)
        gb = np.bincount(J, r_ij, n) + np.bincount(I, r_ji, n)
        grad = np.concatenate([[r_ij.sum() + r_ji.sum()], ga, gb, [(mut - e_m).sum()] if with_rho else []])
        pen = ridge * (np.sum(a ** 2) + np.sum(b ** 2))
        gpen = np.concatenate([[0], 2 * ridge * a, 2 * ridge * b, [0] if with_rho else []])
        return -(ll.sum()) + pen, -grad + gpen

    x0 = np.zeros(2 * n + 2)
    r1 = minimize(nll, x0, jac=True, method="L-BFGS-B")
    r0 = minimize(lambda p: nll(np.append(p, 0.0), True)[0:1][0] if False else nll(np.append(p, 0.0), False),
                  x0[:-1], jac=True, method="L-BFGS-B")
    lrt = 2 * (r0.fun - r1.fun)
    # with no mutual pair the MLE of rho is minus infinity: report it as missing, and count such runs apart
    rho = r1.x[-1] if mut.sum() > 0 else np.nan
    return rho, lrt, mut.sum(), yij.sum() + yji.sum()


# ------------------------------------------------------------------ the networks
def networks():
    for arm, Ns in (("qwen_sd", (16, 32, 64, 128)), ("qwen_sd_alpha0", (64, 128)), ("qwen_d", (64,)),
                    ("opus_sd", (32, 64)), ("hydrogen_sd", (64,)), ("sonnet_sd", (64,))):
        for N in Ns:
            for ref in audit_runs([arm], n=N):
                rec = load_run(ref)
                n = rec.manifest["config"]["num_agents"]
                sh = rec.manifest["task"]["metadata"].get("shards")
                S = sh["num_shards"] if sh else 8  # unsharded: a mod 8 as placebo groups
                yield dict(task="audit", group=arm, model=ref.model, n=N, case="audit", run=ref.label,
                           W=agent_matrix(rec.messages, n), g=np.arange(n) % S)
    for exp, mdl in SILO.items():
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if not mt or int(mt.group(2)) not in (20, 50, 100) or not (d / "eval.json").exists():
                continue
            rec = load_run(d)
            n = rec.manifest["config"]["num_agents"]
            yield dict(task="silo", group=exp, model=mdl, n=int(mt.group(2)), case=mt.group(1), run=d.name,
                       W=agent_matrix(rec.messages, n), g=None)


def main():
    import matplotlib.pyplot as plt

    rows = []
    for net in networks():
        r = fit_network(net["W"], net["g"])
        if r is None:
            continue
        rho, lrt, mut, ties = p1_fit(net["W"])
        r.update(rho=rho, rho_lrt=lrt, mutual_pairs=mut, directed_ties=ties)
        rows.append({k: v for k, v in net.items() if k not in ("W", "g")} | r)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("task", "group", "model", "n", "case", "run"), k))
    with open(OUT / "model_fit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    def report(sel, label):
        if not sel:
            return
        sk = {m: np.nanmean([r.get(f"skill_{m}", np.nan) for r in sel]) for m in MODELS}
        best = defaultdict(int)
        for r in sel:
            best[r["best"]] += 1
        bb = defaultdict(int)
        for r in sel:
            bb[r["best_bic"]] += 1
        print(f"  {label:34s} ({len(sel):2d}) dens {np.mean([r['density'] for r in sel]):.2f} | skill "
              + " ".join(f"{m} {sk[m]:+.2f}" for m in MODELS if np.isfinite(sk[m]) and m != "ER")
              + f" | best (held-out) {dict(best)} | best (BIC) {dict(bb)} | rho median {np.nanmedian([r['rho'] for r in sel]):+.2f}"
              f" (LRT median {np.median([r['rho_lrt'] for r in sel]):.1f}; no mutual pair in {sum(r['mutual_pairs'] == 0 for r in sel)})")

    print("Held-out skill (share of ER's held-out log-loss removed), by network type")
    print("Audit (design groups: the 8 shards; unsharded qwen_d uses agent mod 8 as placebo groups)")
    for grp, N in (("qwen_sd", 16), ("qwen_sd", 32), ("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64),
                   ("qwen_sd_alpha0", 128), ("qwen_d", 64), ("opus_sd", 32), ("opus_sd", 64), ("hydrogen_sd", 64),
                   ("sonnet_sd", 64)):
        report([r for r in rows if r["group"] == grp and r["n"] == N], f"{grp} N={N}")
    print("Silo-Bench (no design groups)")
    for case in ("I-01", "I-03", "II-11", "III-21", "III-23"):
        for mdl in ("qwen", "opus", "gptoss", "hydrogen"):
            report([r for r in rows if r["task"] == "silo" and r["case"] == case and r["model"] == mdl and r["n"] >= 50],
                   f"{case} {MODEL_NAME[mdl]} N>=50")
    print("\nGoodness of fit (z of the observed statistic against 200 networks simulated from the fitted model)")
    for label, sel in (("Qwen audit N=64", [r for r in rows if r["group"] == "qwen_sd" and r["n"] == 64]),
                       ("Opus audit N=64", [r for r in rows if r["group"] == "opus_sd" and r["n"] == 64]),
                       ("Hydrogen audit N=64", [r for r in rows if r["group"] == "hydrogen_sd" and r["n"] == 64]),
                       ("Qwen Silo I-01/I-03 N>=50", [r for r in rows if r["task"] == "silo" and r["model"] == "qwen"
                                                      and r["case"] in ("I-01", "I-03") and r["n"] >= 50]),
                       ("Qwen Silo II-11 N>=50", [r for r in rows if r["task"] == "silo" and r["model"] == "qwen"
                                                  and r["case"] == "II-11" and r["n"] >= 50]),
                       ("Qwen Silo III-21/23", [r for r in rows if r["task"] == "silo" and r["model"] == "qwen"
                                                and r["case"] in ("III-21", "III-23")])):
        if not sel:
            continue
        for tag in ("degree", "best"):
            zs = {k.split("_", 2)[2][:-2]: np.mean([r[k] for r in sel if k in r])
                  for k in sel[0] if k.startswith(f"gof_{tag}_")}
            print(f"  {label:28s} {tag:6s} model: " + "  ".join(f"{k} z={v:+.1f}" for k, v in zs.items()))

    # figure: held-out skill of each model, by network type
    groups = [("Qwen audit\nN=64", lambda r: r["group"] == "qwen_sd" and r["n"] == 64),
              ("Qwen audit\nboost off", lambda r: r["group"] == "qwen_sd_alpha0" and r["n"] == 64),
              ("Qwen audit\nunsharded", lambda r: r["group"] == "qwen_d"),
              ("Opus audit\nN=64", lambda r: r["group"] == "opus_sd" and r["n"] == 64),
              ("Hydrogen\naudit N=64", lambda r: r["group"] == "hydrogen_sd"),
              ("Silo I-01,\nI-03", lambda r: r["task"] == "silo" and r["case"] in ("I-01", "I-03") and r["n"] >= 50),
              ("Silo II-11", lambda r: r["task"] == "silo" and r["case"] == "II-11" and r["n"] >= 50),
              ("Silo III-21,\nIII-23", lambda r: r["task"] == "silo" and r["case"] in ("III-21", "III-23"))]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.6), gridspec_kw={"width_ratios": [3, 1.2]})
    ax = axes[0]
    cols = plt.colormaps["tab10"]
    show = [m for m in MODELS if m != "ER"]
    for gi, (lab, f) in enumerate(groups):
        sel = [r for r in rows if f(r)]
        for mi, m in enumerate(show):
            v = [r.get(f"skill_{m}", np.nan) for r in sel]
            v = [x for x in v if np.isfinite(x)]
            if v:
                ax.bar(gi + (mi - len(show) / 2 + 0.5) * 0.13, np.mean(v), 0.13, color=cols(mi),
                       label=m if gi == 0 or (gi == 5 and m == "latent-1D") else None)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=8)
    ax.set_ylabel("held-out skill over Erdős–Rényi")
    ax.set_title("Which Lecture 8 model fits each agent network (held-out dyads, 5 folds)", fontsize=10)
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), fontsize=7, ncol=3)
    ax = axes[1]
    for gi, (lab, f) in enumerate(groups):
        sel = [r for r in rows if f(r)]
        ok = [r for r in sel if np.isfinite(r["rho"])]
        ax.scatter([gi] * len(ok), [r["rho"] for r in ok], s=10, alpha=0.6, color="#455a64")
        nz = sum(1 for r in sel if not np.isfinite(r["rho"]))
        if nz:
            ax.scatter([gi], [-3.6], marker="v", s=30, color="#c62828", label="no mutual pair (ρ → −∞)" if gi == 6 else None)
            ax.annotate(str(nz), (gi + 0.15, -3.75), fontsize=7, color="#c62828")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(groups)), [g[0].replace("\n", " ") for g in groups], rotation=60, fontsize=7, ha="right")
    ax.set_ylabel("p1 reciprocity ρ (log odds)")
    ax.set_ylim(-4, 4)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Directed p1 model: reciprocity beyond degrees", fontsize=10)
    fig.tight_layout()
    savefig(fig, "a11_model_fit")


if __name__ == "__main__":
    main()
