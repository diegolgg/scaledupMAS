"""The course tools' assumptions against the agent citation network W of each run, and SgnQ under nulls that relax them.

W[a, b] is the number of citations from a's messages to b's (a != b). The DCMM tools assume, in turn:

1. Poisson-like counts (SgnQ's variance is its mean; our simulated null draws W_ab ~ Poisson(u_a v_b)).
   `disp_poisson` is Pearson's chi-square over its degrees of freedom after fitting u_a v_b (1 if Poisson, below 1 if
   edges are nearly 0/1, above 1 if bursty or structured), `disp_bernoulli` the same for the 0/1 matrix under the
   Bernoulli model p_ab = x_a y_b / (1 + x_a y_b), and `count_per_link` the mean count over linked pairs.
2. Citing proportional to being cited (W + W' is then a DCMM): `rho_in_out`, Spearman's correlation of an agent's
   citations given and received, and the shares of agents who never cite and are never cited.
3. Independent directions: `reciprocity`, mutual pairs over the number expected from the Bernoulli model with
   independent directions (1 = none in excess, below 1 = citations flow one way), and `to_lower_index` and `to_previous`, the shares of
   citations that go to an agent with a lower index and to the one just before (about 0.5 unless the task orders the agents, as Silo-Bench's
   II-11 does, where agent k holds the k-th slice).
4. Every pair at risk: `seen_before`, the share of citations of a message that search or visit had shown the citer
   (1 by the store's rule), and `covered`, the share that fall among what was shown since the citer's last publish,
   the choice sets the curation measures use.

It then runs SgnQ's one-community test, psi of sqrt(W o W'), under three nulls (`--sim` draws each):
   `p_poisson`    W_ab ~ Poisson(u_a v_b), the production null (`analysis.sgnq.sgnq_directed_test`);
   `p_margins`    counts with every agent's citations given and received held fixed (targets of the citation events
                  shuffled, self-citations undone by swaps; approximate, since swaps alone do not reach every table
                  with a structural zero diagonal, Aoki and Takemura);
   `p_bernoulli`  the 0/1 matrix under the fitted Bernoulli model, for networks whose counts are 0/1 in practice;
and `p_mutual`, the course's undirected SgnQ on the graph of mutual citation with its own theta theta' null.

With --exposure it asks whether what the Bernoulli null rejects is what search showed. A citation needs a prior
showing, so the null is refitted with only the ordered pairs (a, b) at risk in which a was shown a message of b
(`p_shown_pairs`), and with the number of showings as a covariate, logit p_ab = a_a + b_b + c log E_ab
(`p_shown_counts`); `p_exposure_net` is the same test on the 0/1 network of who was shown whom. Since search matches
words, it also compares the wording of agents (cosine of tf-idf vectors over each agent's messages) between pairs that
cite each other and pairs shown to each other that do not (`cos_mutual`, `cos_shown`, with a permutation p over
agents), and correlates wording with showings (`rho_wording_exposure`).

With --design, for runs whose evaluation records the slices each agent was given (the audit's sharded designs), it
repeats the audit's C1 with the 0/1 baseline: the Bernoulli test with the slices in the baseline as slice-by-slice
block terms (`p_given_slices`), with the slices and the showings on the pairs shown (`p_given_both`), and with each
pair's overlap in subject added, the chance that a message of each is on the same project (`p_given_both_subject`).

With --calibrate it also checks level and power on networks drawn from the Bernoulli model fitted to each run
(--match keeps the runs to use), with two random groups planted at within-over-between log odds 0, 1 and 2.

    PYTHONPATH=src .venv/bin/python scripts/analysis/assumption_checks.py --pool POOL --silo DIRS --pw DIRS --out out/assumptions
    PYTHONPATH=src .venv/bin/python scripts/analysis/assumption_checks.py --silo DIR --match 'silo_I-0[13]_N(50|100)_shared.*_s[01]$' --calibrate --out out/calibration
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosstask import inventory, load_run  # noqa: E402

from analysis.arrays import agent_matrix, choice_sets, symmetrize  # noqa: E402
from analysis.sgnq import _quasi_independence, sgnq_statistic, sgnq_test  # noqa: E402


def beta_model(B: np.ndarray, n_iter: int = 2000) -> np.ndarray:
    """p_ab = x_a y_b / (1 + x_a y_b) off the diagonal, with expected out- and in-degrees equal to the observed."""
    N = B.shape[0]
    off = ~np.eye(N, dtype=bool)
    ko, ki = B.sum(1), B.sum(0)
    x = np.maximum(ko, 1e-9) / np.sqrt(max(B.sum(), 1.0))
    y = np.maximum(ki, 1e-9) / np.sqrt(max(B.sum(), 1.0))
    for _ in range(n_iter):
        x_new = ko / np.maximum(((y[None, :] / (1 + np.outer(x, y))) * off).sum(1), 1e-300)
        y_new = ki / np.maximum(((x_new[:, None] / (1 + np.outer(x_new, y))) * off).sum(0), 1e-300)
        done = np.allclose(x_new, x, rtol=1e-9, atol=1e-12) and np.allclose(y_new, y, rtol=1e-9, atol=1e-12)
        x, y = x_new, y_new
        if done:
            break
    xy = np.outer(x, y)
    return xy / (1 + xy) * off


def psi_geo(W: np.ndarray) -> float:
    try:
        return sgnq_statistic(symmetrize(W, how="geometric"))[0]
    except ValueError:
        return float("nan")


def p_of(obs: float, null: np.ndarray) -> float:
    null = null[np.isfinite(null)]
    return float((1 + (null >= obs).sum()) / (len(null) + 1)) if len(null) else float("nan")


def null_poisson(W: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    mu = _quasi_independence(W)
    return np.array([psi_geo(rng.poisson(mu).astype(float)) for _ in range(n)])


def null_margins(W: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    N = W.shape[0]
    src, dst = np.nonzero(W)
    c = W[src, dst].astype(int)
    s, d0 = np.repeat(src, c), np.repeat(dst, c)
    E, out = len(s), []
    for _ in range(n):
        d = d0[rng.permutation(E)]
        for _ in range(200):
            bad = np.flatnonzero(s == d)
            if not len(bad):
                break
            for i in bad:
                j = rng.integers(E)
                if s[i] != d[j] and s[j] != d[i]:
                    d[i], d[j] = d[j], d[i]
        if (s == d).any():
            out.append(np.nan)
            continue
        X = np.zeros((N, N))
        np.add.at(X, (s, d), 1.0)
        out.append(psi_geo(X))
    return np.array(out)


def null_bernoulli(B: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    p = beta_model(B)
    return np.array([psi_geo((rng.random(p.shape) < p).astype(float)) for _ in range(n)])


def beta_model_at_risk(B: np.ndarray, R: np.ndarray, n_iter: int = 3000) -> np.ndarray:
    """The Bernoulli model on the pairs at risk only (R = 1), zero elsewhere, with expected degrees equal to the observed."""
    ko, ki = B.sum(1), B.sum(0)
    x = np.maximum(ko, 1e-9) / np.sqrt(max(B.sum(), 1.0))
    y = np.maximum(ki, 1e-9) / np.sqrt(max(B.sum(), 1.0))
    for _ in range(n_iter):
        x_new = ko / np.maximum(((y[None, :] / (1 + np.outer(x, y))) * R).sum(1), 1e-300)
        y_new = ki / np.maximum(((x_new[:, None] / (1 + np.outer(x_new, y))) * R).sum(0), 1e-300)
        done = np.allclose(x_new, x, rtol=1e-8, atol=1e-12) and np.allclose(y_new, y, rtol=1e-8, atol=1e-12)
        x, y = x_new, y_new
        if done:
            break
    xy = np.outer(x, y)
    return xy / (1 + xy) * R


def fit_logit(B: np.ndarray, risk: np.ndarray, covariates: list[np.ndarray], n_iter: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """logit p_ab = a_a + b_b + sum_k c_k x_k(a, b) on the pairs at risk, by Newton's method with a small ridge.

    Returns the fitted p (zero off the pairs at risk) and the coefficients c."""
    from scipy import sparse

    N = B.shape[0]
    ia, ib = np.nonzero(risk)
    y, n = B[ia, ib], len(ia)
    cols = [sparse.csr_matrix((np.ones(2 * n), (np.r_[np.arange(n), np.arange(n)], np.r_[ia, N + ib])), shape=(n, 2 * N))]
    cols += [sparse.csr_matrix(x[ia, ib][:, None]) for x in covariates]
    X = sparse.hstack(cols).tocsr()
    k = X.shape[1]
    beta, ridge = np.zeros(k), 1e-3 * np.eye(k)
    for _ in range(n_iter):
        mu = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        H = (X.T @ sparse.diags(np.maximum(mu * (1 - mu), 1e-9)) @ X).toarray() + ridge
        step = np.linalg.solve(H, X.T @ (y - mu) - ridge @ beta)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = np.zeros((N, N))
    p[ia, ib] = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
    return p, beta[2 * N :]


def logit_with_showings(B: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, float]:
    """logit p_ab = a_a + b_b + c log E_ab on the pairs with E_ab > 0."""
    p, c = fit_logit(B, E > 0, [np.where(E > 0, np.log(np.maximum(E, 1.0)), 0.0)])
    return p, float(c[0])


def showings(run: Any) -> np.ndarray:
    """E[a, b], the times search or visit showed agent a a message of agent b (a != b)."""
    from analysis.arrays import OP_PUBLISH

    N = run.n_agents
    shown = run.shown_op != OP_PUBLISH
    E = np.zeros((N, N))
    np.add.at(E, (run.shown_agent[shown], run.author[run.shown_msg[shown]]), 1.0)
    np.fill_diagonal(E, 0)
    return E


def design_checks(run: Any, slices: np.ndarray, B: np.ndarray, n_sim: int) -> dict[str, Any]:
    """The Bernoulli test with the design's slices, the showings, and subject overlap in the baseline."""
    obs = psi_geo(B)
    if not np.isfinite(obs):
        return {}
    N, K = run.n_agents, int(slices.max()) + 1
    off = ~np.eye(N, dtype=bool)
    E = showings(run)
    log_e = np.where(E > 0, np.log(np.maximum(E, 1.0)), 0.0)
    blocks = [((slices[:, None] == s) & (slices[None, :] == t)).astype(float) for s in range(K) for t in range(K) if (s, t) != (0, 0)]
    out: dict[str, Any] = {}
    rng = np.random.default_rng(2)
    draw = lambda p: np.array([psi_geo((rng.random(p.shape) < p).astype(float)) for _ in range(n_sim)])  # noqa: E731
    out["p_given_slices"] = p_of(obs, draw(fit_logit(B, off, blocks)[0]))
    out["p_given_both"] = p_of(obs, draw(fit_logit(B, E > 0, [log_e, *blocks])[0]))
    if run.domain is not None:
        known = run.domain >= 0
        counts = np.zeros((N, int(run.domain.max()) + 1))
        np.add.at(counts, (run.author[known], run.domain[known]), 1.0)
        share = counts / np.maximum(counts.sum(1, keepdims=True), 1.0)
        out["p_given_both_subject"] = p_of(obs, draw(fit_logit(B, E > 0, [log_e, share @ share.T, *blocks])[0]))
    return out


def exposure_checks(run: Any, B: np.ndarray, n_sim: int) -> dict[str, Any]:
    """Whether the structure in mutual citation is what search showed, and whether that follows wording."""
    from scipy import sparse

    N = run.n_agents
    E = showings(run)
    R = (E > 0).astype(float)
    out: dict[str, Any] = {"pairs_at_risk": float(R.sum() / (N * (N - 1))), "links_never_shown": int((B * (1 - R)).sum())}
    obs = psi_geo(B)
    if not np.isfinite(obs):
        return out
    rng = np.random.default_rng(1)
    draw = lambda p: np.array([psi_geo((rng.random(p.shape) < p).astype(float)) for _ in range(n_sim)])  # noqa: E731
    out["p_shown_pairs"] = p_of(obs, draw(beta_model_at_risk(B, R)))
    p_counts, out["coef_log_showings"] = logit_with_showings(B, E)
    out["p_shown_counts"] = p_of(obs, draw(p_counts))
    obs_e = psi_geo(R)
    if np.isfinite(obs_e):
        out["p_exposure_net"] = p_of(obs_e, draw(beta_model(R)))
    P = sparse.csr_matrix((np.ones(run.n_messages), (run.author, np.arange(run.n_messages))), shape=(N, run.n_messages))
    D = np.asarray((P @ run.words).todense())
    df = (D > 0).sum(0)
    keep = (df >= 2) & (df < N)
    T = D[:, keep] * np.log(N / df[keep])[None, :]
    norm = np.linalg.norm(T, axis=1, keepdims=True)
    T = T / np.where(norm > 0, norm, 1.0)
    C = T @ T.T
    iu = np.triu_indices(N, 1)
    mutual, either = (B * B.T)[iu] > 0, (R + R.T)[iu] > 0
    if mutual.any() and (either & ~mutual).any():
        gap = lambda perm: C[np.ix_(perm, perm)][iu][mutual].mean() - C[np.ix_(perm, perm)][iu][either & ~mutual].mean()  # noqa: E731
        o = gap(np.arange(N))
        null = np.array([gap(rng.permutation(N)) for _ in range(500)])
        out.update({"cos_mutual": float(C[iu][mutual].mean()), "cos_shown": float(C[iu][either & ~mutual].mean()),
                    "p_wording_mutual": float((1 + (null >= o).sum()) / 501)})
    both = (E + E.T)[iu]
    rho = lambda perm: stats.spearmanr(C[np.ix_(perm, perm)][iu], both)[0]  # noqa: E731
    o = rho(np.arange(N))
    null = np.array([rho(rng.permutation(N)) for _ in range(200)])
    out.update({"rho_wording_exposure": float(o), "p_wording_exposure": float((1 + (null >= o).sum()) / 201)})
    return out


def check(entry: dict[str, Any], n_sim: int, exposure: bool = False, design: bool = False) -> dict[str, Any]:
    rec, run = load_run(entry)
    N, M = run.n_agents, run.n_messages
    row: dict[str, Any] = {k: entry[k] for k in ("task", "arm", "case", "model", "n", "seed")}
    W = agent_matrix(run.cites, run.author, N)
    np.fill_diagonal(W, 0)
    row.update({"messages": M, "citations": int(W.sum())})
    if W.sum() < 10 or N < 4:
        return row
    off = ~np.eye(N, dtype=bool)
    B = (W > 0).astype(float)
    mu, p = _quasi_independence(W), beta_model(B)
    live = off & (mu > 0)
    lp = off & (p > 1e-12) & (p < 1 - 1e-12)
    ind, outd = W.sum(0), W.sum(1)
    mutual = float((B * B.T).sum() / 2)
    A = run.cites.tocoo()
    cross = run.author[A.row] != run.author[A.col]
    seen = np.asarray(run.exposure(store_only=True)[A.row, A.col]).ravel() > 0
    row.update({
        "density": float(B.sum() / (N * (N - 1))), "count_per_link": float(W[W > 0].mean()),
        "disp_poisson": float((((W - mu) ** 2)[live] / mu[live]).sum() / max(live.sum() - (2 * N - 1), 1)),
        "disp_bernoulli": float((((B - p) ** 2)[lp] / (p[lp] * (1 - p[lp]))).sum() / max(lp.sum() - (2 * N - 1), 1)),
        "rho_in_out": float(stats.spearmanr(ind, outd)[0]), "never_cites": float((outd == 0).mean()), "never_cited": float((ind == 0).mean()),
        "mutual": mutual, "reciprocity": mutual / max(float((p * p.T).sum() / 2), 1e-9),
        "to_lower_index": float(np.tril(W, -1).sum() / W.sum()), "to_previous": float(np.diag(W, -1).sum() / W.sum()),
        "seen_before": float(seen[cross].mean()) if cross.any() else float("nan"), "covered": choice_sets(run).covered,
    })
    rng = np.random.default_rng(0)
    obs, obs_b = psi_geo(W), psi_geo(B)
    if np.isfinite(obs):
        row["p_poisson"] = p_of(obs, null_poisson(W, n_sim, rng))
        row["p_margins"] = p_of(obs, null_margins(W, n_sim, rng))
    if np.isfinite(obs_b):
        row["p_bernoulli"] = p_of(obs_b, null_bernoulli(B, n_sim, rng))
    try:
        row["p_mutual"] = sgnq_test(B * B.T, n_sim=n_sim, family="bernoulli", seed=0).p_value
    except ValueError:
        pass
    if exposure:
        row.update(exposure_checks(run, B, n_sim))
    agent_slice = (((rec.eval or {}).get("evaluation") or {}).get("shards") or {}).get("agent_shard")
    if design and agent_slice:
        row.update(design_checks(run, np.array([agent_slice[f"agent_{a}"] for a in range(N)]), B, n_sim))
    return row


def calibrate(entry: dict[str, Any], n_rep: int, n_sim: int) -> list[dict[str, Any]]:
    _, run = load_run(entry)
    N = run.n_agents
    W = agent_matrix(run.cites, run.author, N)
    np.fill_diagonal(W, 0)
    p = beta_model((W > 0).astype(float))
    off = ~np.eye(N, dtype=bool)
    rng = np.random.default_rng(1)
    g = rng.permutation(N) < N // 2
    same = g[:, None] == g[None, :]
    pc = np.clip(p, 1e-9, 1 - 1e-9)
    out = []
    for delta in (0.0, 0.5, 1.0):
        q = np.where(off & (p > 0), 1 / (1 + np.exp(-(np.log(pc / (1 - pc)) + delta * np.where(same, 1.0, -1.0)))), 0.0)
        rp = rb = n = 0
        for _ in range(n_rep):
            X = (rng.random((N, N)) < q).astype(float)
            obs = psi_geo(X)
            if not np.isfinite(obs):
                continue
            rp += p_of(obs, null_poisson(X, n_sim, rng)) < 0.05
            rb += p_of(obs, null_bernoulli(X, n_sim, rng)) < 0.05
            n += 1
        out.append({"case": entry["case"], "n": N, "seed": entry["seed"], "log_odds_within_over_between": 2 * delta, "draws": n,
                    "reject_poisson": rp / max(n, 1), "reject_bernoulli": rb / max(n, 1)})
        print(out[-1], flush=True)
    return out


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path)
    ap.add_argument("--silo", type=Path, nargs="*", default=[])
    ap.add_argument("--pw", type=Path, nargs="*", default=[])
    ap.add_argument("--match", default=None, help="keep only runs whose directory name matches this regular expression")
    ap.add_argument("--sim", type=int, default=300)
    ap.add_argument("--exposure", action="store_true", help="also test the Bernoulli null given who was shown whom, and wording")
    ap.add_argument("--design", action="store_true", help="also test the Bernoulli null given the design's slices, showings and subject overlap")
    ap.add_argument("--arms", nargs="*", default=None, help="keep only these arms (the folders of POOL, or the experiment folders)")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    entries = [e for e in inventory(args.pool, args.silo, args.pw) if not args.match or re.search(args.match, e["path"].name)]
    if args.arms:
        entries = [e for e in entries if e["arm"] in args.arms]
    args.out.mkdir(parents=True, exist_ok=True)
    if args.calibrate:
        rows = [r for e in entries for r in calibrate(e, args.reps, 100)]
        _write(args.out / "calibration.csv", rows)
        return 0
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(partial(check, n_sim=args.sim, exposure=args.exposure, design=args.design), entries, chunksize=2))
    _write(args.out / "runs.csv", rows)
    import pandas as pd

    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    d = pd.DataFrame(rows)
    d = d[d.citations >= 10]
    cols = ["density", "count_per_link", "disp_poisson", "disp_bernoulli", "rho_in_out", "never_cites", "reciprocity", "covered"]
    by = ["task", "arm", "n"]
    t = d.groupby(by)[cols].median().round(2)
    t.insert(0, "runs", d.groupby(by).size())
    print("Assumptions, median over runs\n" + t.to_string())
    rej = lambda x: float((x.dropna() < 0.05).mean()) if x.notna().any() else float("nan")  # noqa: E731
    r = d.groupby(by)[["p_poisson", "p_margins", "p_bernoulli", "p_mutual"]].agg(rej).round(2)
    r.insert(0, "tested", d.groupby(by)["p_poisson"].count())
    print("\nShare of runs in which SgnQ rejects one community at 5%, by null\n" + r.to_string())
    if args.design and "p_given_both" in d:
        t = d[d.p_given_both.notna()]
        cols = [c for c in ("p_bernoulli", "p_given_slices", "p_given_both", "p_given_both_subject") if c in t]
        count = lambda x: f"{int((x.dropna() < 0.05).sum())}/{int(x.notna().sum())}"  # noqa: E731
        print("\nRuns rejecting at 5% over runs tested, 0/1 baseline, given the design\n" + t.groupby(["arm", "n"])[cols].agg(count).to_string())
    if args.exposure:
        t = d[d.p_bernoulli.notna()]
        cols = ["p_bernoulli", "p_shown_pairs", "p_shown_counts", "p_exposure_net", "p_wording_mutual", "p_wording_exposure"]
        count = lambda x: f"{int((x.dropna() < 0.05).sum())}/{int(x.notna().sum())}"  # noqa: E731
        e = t.groupby(["arm", "case", "n"])[cols].agg(count)
        e.insert(0, "pairs_at_risk", t.groupby(["arm", "case", "n"]).pairs_at_risk.median().round(2))
        for c in ("cos_mutual", "cos_shown", "rho_wording_exposure"):
            e[c] = t.groupby(["arm", "case", "n"])[c].mean().round(3)
        print("\nRuns rejecting at 5% over runs tested, given who was shown whom, and wording\n" + e.to_string())
        print("all runs: " + ", ".join(f"{c} {count(t[c])}" for c in cols) + f"; links on a pair never shown: {int(t.links_never_shown.sum())}")
        both = t[t.p_bernoulli < 0.05]
        print(f"of the {len(both)} runs that reject with every pair at risk: " + ", ".join(f"{c} {count(both[c])}" for c in cols[1:]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
