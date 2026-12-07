"""Is the citation weight a quality signal, or a record of arrival and exposure?

The proposal asks whether an agent's degree parameter theta_i, and a message's citation count, reflect the quality of
what it published or only how early it arrived and how often the store showed it. This answers at two levels.

1. Agents (the course tool). Per run, Mixed-SCORE (`analysis.score.mixed_score`, K = 2, vertex_method auto,
   eigen largest) on A = W + W', W the citations between agents (`residual_structure.citations`), over the giant
   component; theta_i is its degree parameter. Within each run theta and four covariates are standardized: the share
   of the agent's judged messages that are right, its first publish step (arrival), its number of messages, and how
   often its messages were shown to other agents (search and visit, exposures.csv). OLS of z(theta) on the four with
   a fixed effect per run and HC1 standard errors, pooled over the seeds of one arm and N. Agents with no judged
   message have no share right and are left out.
2. Messages. Citations a judged message received from other agents, by a negative binomial GLM (NB2, dispersion by
   profile likelihood, model-based s.e.) with a fixed effect per run, beside a Poisson fit with sandwich s.e. as a
   check. Three specifications, each with kind when pooled: `total` (right, publish step / run length), `total_ua`
   (right, log of the citations the message would get under uniform attachment, the sum over later citations of one
   over the messages then in the store; its coefficient is 1 when citing ignores age beyond time at risk, above 1
   when early messages gain more than their time at risk), and `given_shown` (`total_ua` plus log(1 + times shown to
   others), the mean rank shown in search, filled with 8 when never shown in search, and an indicator for that).
   Exposure is downstream of citations whenever alpha > 0, so `given_shown` asks about curation among messages shown
   alike, and the other two ask what a citation count tells a reader. Fits in which right separates (|coefficient| > 10 or no
   finite s.e.) are dropped. Fitted pooled and
   within each kind (reports, digests, as `findings.py --within claim_kind` groups them), since kind is both cited
   more and more often right.
   With --outcome cites_nonreport the GLMs count only citations by messages that are not reports, because in the
   sharded audit a report must cite a digest of the snippet it does not hold, so the planted (wrong) digests are
   cited as evidence by right reports.
3. Trend in N. Within an arm, one model over all its N, every covariate also interacted with log2(N / 64), with run
   fixed effects; the coefficient on right x log2(N / 64) is the change in the log citation ratio per doubling of N.

Each arm is the experiment folder holding the run, so point it at the arm folders of `scripts/data/pool_audit_runs.sh`:

    scripts/data/pool_audit_runs.sh runs POOL
    PYTHONPATH=src .venv/bin/python scripts/analysis/citation_weight.py POOL/* --out OUT_DIR [--outcome cites_nonreport]

It writes OUT_DIR/agents.csv (one row per run and agent), OUT_DIR/agent_fits.csv, OUT_DIR/messages.csv (one row
per message), OUT_DIR/message_fits.csv, and OUT_DIR/message_trend.csv, and prints the fits. `lock_in.py` imports
the loader below.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import optimize, special

sys.path.insert(0, str(Path(__file__).resolve().parent))
from findings import CLAIM_KINDS, _runs  # noqa: E402
from residual_structure import citations  # noqa: E402

from analysis import score as score_tools  # noqa: E402

OPS = {"search": 0, "visit": 1, "publish": 2}
OUTCOME = "cites_other"  # set by --outcome


@dataclass
class Run:
    """One finished run, as arrays. Messages are indexed by msg_id; exposures are one row per message shown."""

    path: Path
    arm: str
    model: str
    task: str
    n: int
    seed: int
    alpha: float
    gamma: float
    s0: float
    self_weight: bool
    last_step: int
    author: np.ndarray
    step: np.ndarray
    seq: np.ndarray
    refs: list[list[int]]
    right: np.ndarray  # 1.0 right, 0.0 wrong, nan unjudged
    claim: list[str | None]
    kind: list[str | None]
    question: list[str | None]
    ex_seq: np.ndarray
    ex_step: np.ndarray
    ex_agent: np.ndarray
    ex_op: np.ndarray
    ex_pos: np.ndarray
    ex_msg: np.ndarray

    @property
    def name(self) -> str:
        return f"{self.arm}/{self.path.name}"

    @property
    def M(self) -> int:
        return len(self.author)


def load(run: Path) -> Run:
    man = json.loads((run / "manifest.json").read_text())
    cfg = man["config"]
    with open(run / "messages.jsonl") as fh:
        msgs = sorted((json.loads(x) for x in fh if x.strip()), key=lambda m: m["msg_id"])
    assert [m["msg_id"] for m in msgs] == list(range(len(msgs))), f"{run}: msg_ids are not 0..M-1"
    # Labels written after the run (Silo-Bench's labels.jsonl) take precedence, as in scalemas.record.load.
    from scalemas.record import _merge_labels

    msgs = _merge_labels(msgs, run)
    lab = [m.get("labels") or {} for m in msgs]
    right = np.array([np.nan if x.get("right") is None else float(bool(x["right"])) for x in lab])
    last = max([m["step"] for m in msgs] or [0])
    ops = run / "ops.jsonl"
    if ops.exists():  # the last step the run reached, from its step-end lines
        with open(ops) as fh:
            for line in fh:
                if '"end"' in line:
                    o = json.loads(line)
                    if o.get("op") == "end":
                        last = max(last, int(o["step"]))
    ex = np.loadtxt(run / "exposures.csv", delimiter=",", skiprows=1, dtype=str, ndmin=2)
    if ex.size == 0:
        ex = np.zeros((0, 6), dtype=str)
    ranker = man.get("ranker") or {}
    return Run(
        path=run,
        arm=run.parent.name,
        model=(man.get("agents") or {}).get("model", ""),
        task=(man.get("task") or {}).get("task_id", ""),
        n=int(cfg["num_agents"]),
        seed=int(cfg["seed"]),
        alpha=float(ranker.get("alpha", cfg.get("alpha", 0.3))),
        gamma=float(ranker.get("gamma", cfg.get("gamma", 0.98))),
        s0=float(ranker.get("s0", cfg.get("s0", 0.0))),
        self_weight=bool(ranker.get("allow_self_citation_weight", cfg.get("allow_self_citation_weight", True))),
        last_step=int(last),
        author=np.array([int(m["author"]) for m in msgs], dtype=int),
        step=np.array([int(m["step"]) for m in msgs], dtype=int),
        seq=np.array([int(m["seq"]) for m in msgs], dtype=int),
        refs=[sorted({int(str(r).replace("Message", "")) for r in m.get("msg_refs") or []}) for m in msgs],
        right=right,
        claim=[x.get("claim") for x in lab],
        kind=[CLAIM_KINDS.get(x.get("claim")) for x in lab],
        question=[x.get("question") for x in lab],
        ex_seq=ex[:, 0].astype(int),
        ex_step=ex[:, 1].astype(int),
        ex_agent=ex[:, 2].astype(int),
        ex_op=np.array([OPS[o] for o in ex[:, 3]], dtype=int),
        ex_pos=ex[:, 4].astype(int),
        ex_msg=ex[:, 5].astype(int),
    )


def runs(paths: list[str]) -> list[Run]:
    """Finished runs (with eval.json) under the paths, skipping runs with no messages (the store-off arm)."""
    out = []
    for d in _runs(paths):
        r = load(Path(d))
        if r.M:
            out.append(r)
    return out


def message_table(r: Run) -> dict[str, np.ndarray]:
    """Per message: citations from others and in all, exposures to others, and rank shown in search."""
    M = r.M
    cites_other = np.zeros(M)
    cites_nonreport = np.zeros(M)  # from other agents, by messages that are not contradiction reports
    cites_all = np.zeros(M)
    for c, rs in enumerate(r.refs):
        for j in rs:
            cites_all[j] += 1
            if r.author[j] != r.author[c]:
                cites_other[j] += 1
                if r.kind[c] != "report":
                    cites_nonreport[j] += 1
    other = (r.ex_op < 2) & (r.ex_agent != r.author[r.ex_msg]) if len(r.ex_msg) else np.zeros(0, bool)
    shown = np.bincount(r.ex_msg[other], minlength=M).astype(float)
    srch = other & (r.ex_op == 0)
    n_srch = np.bincount(r.ex_msg[srch], minlength=M).astype(float)
    pos_sum = np.bincount(r.ex_msg[srch], weights=r.ex_pos[srch], minlength=M)
    mean_pos = np.where(n_srch > 0, pos_sum / np.maximum(n_srch, 1), 8.0)
    # Citations a message would get if every citation picked uniformly among the messages already published:
    # the sum over later citations of 1 / (messages in the store then). Its log is the time-at-risk control.
    order = np.argsort(r.seq)
    rank = np.empty(M, dtype=int)
    rank[order] = np.arange(M)  # messages published before message c: rank[c]
    inc = np.zeros(M + 1)
    for c, rs in enumerate(r.refs):
        if rs and rank[c] > 0:
            inc[rank[c]] += len(rs) / rank[c]  # spread over the rank[c] messages published before c
    ua_by_rank = np.cumsum(inc[::-1])[::-1]  # ua for the message at rank q: sum of inc over ranks > q
    ua = ua_by_rank[np.minimum(rank + 1, M)]
    return {
        "uniform_attachment": ua,
        "cites_other": cites_other,
        "cites_nonreport": cites_nonreport,
        "cites_all": cites_all,
        "shown_other": shown,
        "shown_search": n_srch,
        "mean_pos": mean_pos,
        "never_search": (n_srch == 0).astype(float),
        "step_norm": r.step / max(r.last_step, 1),
    }


# ---------------------------------------------------------------------------------------------------------------
# Regression helpers (no statsmodels in the venv)
# ---------------------------------------------------------------------------------------------------------------


def _dummies(groups: np.ndarray) -> np.ndarray:
    _, g = np.unique(groups, return_inverse=True)
    D = np.zeros((len(g), g.max() + 1))
    D[np.arange(len(g)), g] = 1.0
    return D


def ols_fe(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS of y on X with a fixed effect per group; coefficients on X and their HC1 standard errors."""
    Z = np.column_stack([X, _dummies(groups)])
    ZtZi = np.linalg.pinv(Z.T @ Z)
    b = ZtZi @ Z.T @ y
    e = y - Z @ b
    n = Z.shape[0]
    rank = np.linalg.matrix_rank(Z)
    V = ZtZi @ (Z.T * e**2) @ Z @ ZtZi * n / max(n - rank, 1)
    k = X.shape[1]
    return b[:k], np.sqrt(np.diag(V)[:k])


def _irls(y: np.ndarray, Z: np.ndarray, disp: float, b0: np.ndarray | None = None, iters: int = 100) -> tuple[np.ndarray, np.ndarray, bool]:
    """IRLS for a log-link count GLM with variance mu + disp mu^2 (disp = 0 is Poisson)."""
    b = None if b0 is None else b0.copy()
    for _ in range(iters):
        if b is None:  # the usual start, mu = (y + mean y) / 2
            mu = (y + y.mean()) / 2.0
            eta = np.log(mu)
        else:
            eta = np.clip(Z @ b, -30, 30)
            mu = np.exp(eta)
        w = mu / (1.0 + disp * mu)
        zw = eta + (y - mu) / mu
        A = (Z.T * w) @ Z + 1e-10 * np.eye(Z.shape[1])
        b_new = np.linalg.solve(A, (Z.T * w) @ zw)
        if b is not None and np.max(np.abs(b_new - b)) < 1e-9:
            b = b_new
            break
        b = b_new
    mu = np.exp(np.clip(Z @ b, -30, 30))
    return b, mu, bool(np.all(np.abs(b) < 25))


def _nb_ll(y: np.ndarray, mu: np.ndarray, disp: float) -> float:
    r = 1.0 / disp
    return float(np.sum(special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu))))


def count_fe(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> dict[str, np.ndarray | float | bool]:
    """NB2 and Poisson GLMs of y on X with a fixed effect per group. Groups with no positive y are dropped
    (their fixed effect is minus infinity and they carry no information on X)."""
    keep = np.isin(groups, np.unique(groups[y > 0]))
    y, X, groups = y[keep], X[keep], groups[keep]
    Z = np.column_stack([X, _dummies(groups)])
    k = X.shape[1]
    bp, mup, ok_p = _irls(y, Z, 0.0)
    bread = np.linalg.pinv((Z.T * mup) @ Z)
    meat = (Z.T * (y - mup) ** 2) @ Z
    se_p = np.sqrt(np.diag(bread @ meat @ bread))

    def neg(logd: float) -> float:
        _, mu, _ = _irls(y, Z, math.exp(logd), bp)
        return -_nb_ll(y, mu, math.exp(logd))

    opt = optimize.minimize_scalar(neg, bounds=(-8.0, 4.0), method="bounded")
    disp = math.exp(opt.x)
    bn, mun, ok_n = _irls(y, Z, disp, bp)
    se_n = np.sqrt(np.diag(np.linalg.pinv((Z.T * (mun / (1 + disp * mun))) @ Z)))
    return {"nb": bn[:k], "nb_se": se_n[:k], "pois": bp[:k], "pois_se": se_p[:k], "disp": disp, "n": len(y),
            "groups": len(np.unique(groups)), "ok": ok_p and ok_n}


# ---------------------------------------------------------------------------------------------------------------
# 1. Agents: Mixed-SCORE theta against quality, arrival, volume and exposure
# ---------------------------------------------------------------------------------------------------------------

AGENT_COVS = ["share_right", "first_step", "n_messages", "shown_to_others"]


def agent_rows(r: Run) -> list[dict]:
    W, _ = citations(r.path)
    A = W + W.T
    out_theta = np.full(r.n, np.nan)
    method = "mixed_score_K2"
    try:
        fit = score_tools.mixed_score(A, 2, vertex_method="auto", seed=0, eigen="largest")
        out_theta = fit.theta
    except ValueError as exc:  # fall back to |xi_1|, the degree parameter up to a factor set by membership
        method = f"abs_xi1 ({str(exc)[:40]})"
        nodes = score_tools.giant_component(A)
        if len(nodes) > 2:
            _, xi = score_tools.leading_eigenpairs(A[np.ix_(nodes, nodes)], 1, eigen="largest")
            out_theta[nodes] = np.abs(xi[:, 0])
    t = message_table(r)
    rows = []
    for a in range(r.n):
        mine = r.author == a
        judged = mine & ~np.isnan(r.right)
        rows.append({
            "run": r.name, "arm": r.arm, "model": r.model, "n": r.n, "seed": r.seed, "alpha": r.alpha, "agent": a,
            "theta": out_theta[a], "theta_method": method, "degree": float(A[a].sum()),
            "share_right": float(np.nanmean(r.right[judged])) if judged.any() else np.nan,
            "n_judged": int(judged.sum()),
            "first_step": int(r.step[mine].min()) if mine.any() else np.nan,
            "n_messages": int(mine.sum()),
            "shown_to_others": float(t["shown_other"][mine].sum()),
        })
    return rows


def agent_fits(rows: list[dict]) -> list[dict]:
    cells: dict[tuple, list[dict]] = {}
    for x in rows:
        cells.setdefault((x["arm"], x["model"], x["n"]), []).append(x)
    out = []
    for (arm, model, n), xs in sorted(cells.items()):
        Y, X, G = [], [], []
        runs_used = 0
        for run in sorted({x["run"] for x in xs}):
            rr = [x for x in xs if x["run"] == run and np.isfinite(x["theta"]) and np.isfinite(x["share_right"])]
            if len(rr) < 6:
                continue
            th = np.array([x["theta"] for x in rr])
            C = np.array([[x[c] for c in AGENT_COVS] for x in rr], dtype=float)
            sd = C.std(0)
            if th.std() == 0:
                continue
            C = np.where(sd > 0, (C - C.mean(0)) / np.where(sd > 0, sd, 1), 0.0)
            Y.append((th - th.mean()) / th.std())
            X.append(C)
            G += [run] * len(rr)
            runs_used += 1
        if not Y:
            continue
        y, Xm, g = np.concatenate(Y), np.vstack(X), np.array(G)
        b, se = ols_fe(y, Xm, g)
        row = {"arm": arm, "model": model, "n": n, "runs": runs_used, "agents": len(y)}
        for c, bi, si in zip(AGENT_COVS, b, se):
            row[c], row[f"{c}_se"] = round(float(bi), 3), round(float(si), 3)
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------------------------
# 2-3. Messages: citations received against right, kind, arrival and exposure
# ---------------------------------------------------------------------------------------------------------------

SPECS = {
    "total": ["right", "step_norm"],
    "total_ua": ["right", "log_ua"],
    "given_shown": ["right", "log_ua", "log_shown", "mean_pos", "never_search"],
}


def message_rows(r: Run) -> list[dict]:
    t = message_table(r)
    rows = []
    for m in range(r.M):
        rows.append({
            "run": r.name, "arm": r.arm, "model": r.model, "n": r.n, "seed": r.seed, "alpha": r.alpha, "msg": m,
            "author": int(r.author[m]), "step": int(r.step[m]), "step_norm": round(float(t["step_norm"][m]), 4),
            "claim": r.claim[m] or "", "kind": r.kind[m] or "", "right": "" if np.isnan(r.right[m]) else int(r.right[m]),
            "cites_other": int(t["cites_other"][m]), "cites_nonreport": int(t["cites_nonreport"][m]),
            "cites_all": int(t["cites_all"][m]),
            "shown_other": int(t["shown_other"][m]), "shown_search": int(t["shown_search"][m]),
            "mean_pos": round(float(t["mean_pos"][m]), 3), "never_search": int(t["never_search"][m]),
            "uniform_attachment": round(float(t["uniform_attachment"][m]), 5),
        })
    return rows


def _design(xs: list[dict], covs: list[str], pooled: bool, trend: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    def val(x: dict, c: str) -> float:
        if c == "log_shown":
            return math.log1p(x["shown_other"])
        if c == "log_ua":
            return math.log(x["uniform_attachment"] + 1e-3)
        if c == "is_report":
            return float(x["kind"] == "report")
        return float(x[c])

    cols = covs + (["is_report"] if pooled else [])
    X = np.array([[val(x, c) for c in cols] for x in xs], dtype=float)
    names = list(cols)
    if trend:
        L = np.array([math.log2(x["n"] / 64) for x in xs])
        X = np.column_stack([X, X * L[:, None]])
        names += [f"{c}_x_log2N" for c in cols]
    y = np.array([x[OUTCOME] for x in xs], dtype=float)
    g = np.array([x["run"] for x in xs])
    return y, X, g, names


def _fit_row(xs: list[dict], spec: str, stratum: str, trend: bool) -> dict | None:
    pooled = stratum == "pooled"
    if not pooled:
        xs = [x for x in xs if x["kind"] == stratum]
    r = np.array([x["right"] for x in xs], dtype=float)
    if len(xs) < 30 or r.min() == r.max():
        return None
    y, X, g, names = _design(xs, SPECS[spec], pooled, trend)
    if X.std(0).min() == 0 and not trend:
        keepc = X.std(0) > 0
        X, names = X[:, keepc], [nm for nm, k in zip(names, keepc) if k]
    if (y > 0).sum() < 5:
        return None
    try:
        f = count_fe(y, X, g)
    except np.linalg.LinAlgError:
        return None
    ri = [i for i, nm in enumerate(names) if nm.startswith("right")]
    if not np.all(np.isfinite(f["nb_se"][ri])) or np.max(np.abs(f["nb"][ri])) > 10 or np.max(f["nb_se"][ri]) > 50:
        return None  # separation, e.g. no wrong message of the kind was ever cited
    row = {"stratum": stratum, "spec": spec, "messages": f["n"], "runs": f["groups"], "wrong": int((r == 0).sum()),
           "right_n": int((r == 1).sum()), "cites": int(y.sum()), "nb_disp": round(f["disp"], 3), "converged": f["ok"]}
    for i, nm in enumerate(names):
        row[f"{nm}"] = round(float(f["nb"][i]), 3)
        row[f"{nm}_se"] = round(float(f["nb_se"][i]), 3)
        if nm.startswith("right"):
            row[f"{nm}_pois"] = round(float(f["pois"][i]), 3)
            row[f"{nm}_pois_se"] = round(float(f["pois_se"][i]), 3)
    return row


def message_fits(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    judged = [x for x in rows if x["right"] != "" and x["kind"]]
    cells: dict[tuple, list[dict]] = {}
    arms: dict[tuple, list[dict]] = {}
    for x in judged:
        cells.setdefault((x["arm"], x["model"], x["n"]), []).append(x)
        arms.setdefault((x["arm"], x["model"]), []).append(x)
    fits, trends = [], []
    for (arm, model, n), xs in sorted(cells.items()):
        for spec in SPECS:
            for stratum in ("pooled", "report", "digest"):
                f = _fit_row(xs, spec, stratum, trend=False)
                if f:
                    fits.append({"arm": arm, "model": model, "n": n, **f})
    for (arm, model), xs in sorted(arms.items()):
        if len({x["n"] for x in xs}) < 3:
            continue
        for spec in SPECS:
            for stratum in ("pooled", "report", "digest"):
                f = _fit_row(xs, spec, stratum, trend=True)
                if f:
                    trends.append({"arm": arm, "model": model, "ns": "/".join(str(v) for v in sorted({x["n"] for x in xs})), **f})
    return fits, trends


def _write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="run directories, or folders of them (pool arms)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--outcome", choices=["cites_other", "cites_nonreport"], default="cites_other",
                    help="what the message GLMs count: citations from other agents (default), or only those by messages "
                    "that are not contradiction reports, since a report must cite the digest that carries the other "
                    "snippet, the planted (wrong) one included")
    args = ap.parse_args()
    global OUTCOME
    OUTCOME = args.outcome
    args.out.mkdir(parents=True, exist_ok=True)
    rs = runs(args.runs)
    arows, mrows = [], []
    for r in rs:
        arows += agent_rows(r)
        mrows += message_rows(r)
    _write(args.out / "agents.csv", arows)
    _write(args.out / "messages.csv", mrows)
    af = agent_fits(arows)
    _write(args.out / "agent_fits.csv", af)
    mf, mt = message_fits(mrows)
    _write(args.out / "message_fits.csv", mf)
    _write(args.out / "message_trend.csv", mt)
    print(f"{len(rs)} runs")
    print("\nAgents: z(theta) on standardized covariates, run fixed effects, HC1 s.e.")
    for f in af:
        print(f"  {f['arm']:<16} N={f['n']:<4} runs={f['runs']} agents={f['agents']:<4} " + "  ".join(f"{c} {f[c]:+.2f} ({f[c + '_se']:.2f})" for c in AGENT_COVS))
    print("\nMessages: NB2 coefficient on right (s.e.) [Poisson-robust], citations from other agents, run fixed effects")
    for f in mf:
        print(f"  {f['arm']:<16} N={f['n']:<4} {f['spec']:<11} {f['stratum']:<7} runs={f['runs']} n={f['messages']:<5} wrong={f['wrong']:<4} "
              f"right {f['right']:+.2f} ({f['right_se']:.2f}) [{f['right_pois']:+.2f} ({f['right_pois_se']:.2f})]")
    print("\nTrend: coefficient on right x log2(N/64)")
    for f in mt:
        print(f"  {f['arm']:<16} {f['ns']:<14} {f['spec']:<11} {f['stratum']:<7} runs={f['runs']} right@64 {f['right']:+.2f} ({f['right_se']:.2f})  "
              f"x log2N {f['right_x_log2N']:+.2f} ({f['right_x_log2N_se']:.2f})")


if __name__ == "__main__":
    main()
