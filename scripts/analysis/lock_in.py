"""Early-mover lock-in, saturation of the citation weight, and whether correcting a wrong message raises it.

1. Replay. The citation weight s_m(t) of every message is rebuilt from messages.jsonl alone, by the rule of
   `scalemas.ranker.ScaleMASRanker`: a message enters at s0 when published; each later message citing it moves it
   once by s <- s + alpha (1 - s), self-citations included when the manifest's allow_self_citation_weight is set;
   at the end of every step all weights decay, s <- gamma s. Publishes are applied in the order of their `seq`, and
   decay once per step boundary. The replay is checked against the weights the store logged with every search in
   ops.jsonl (`w`, for the shown messages and the runners-up), which it must reproduce to rounding.
2. Lock-in, per run: the share of all citations that go to messages published in the first 10% of steps, beside
   the share of messages published then and the share uniform attachment would give them (each citation picking
   uniformly among the messages already published, so time at risk alone); the Gini of final citation counts; the
   largest weight reached and the share of messages whose weight ever exceeds 0.9 and 0.5; and for the five most
   cited messages, how long they hold a place among the k = 8 search results (first to last step shown, as a share
   of the steps left after publication) and their share of all search slots (exposures.csv, op search). The
   arrival curve gives, for each tenth of the run in which messages were published, their share of citations over
   the share uniform attachment gives them (1 = no advantage beyond time at risk), pooled over the seeds of a cell;
   for arms run at three or more N, each metric is regressed on log2(N / 64) over runs (HC1 s.e.).
3. Unsigned edges. A wrong message (right False) is corrected at step tau when a message judged right on the same
   question (the audit's planted pair) cites it, as `analysis.properties.time_to_correction` defines it. For each
   first correction, the exposures (search and visit, to agents other than the author) and citations (from other
   agents) of the wrong message per step in steps tau+1..tau+10 against tau-10..tau-1 are compared with those of a
   matched wrong message (same run and kind, nearest on age, prior exposure rate, and prior citations) that was
   neither cited nor corrected at a comparable step (`uncited`), and with one cited at a comparable step only by
   messages not judged right (`plain`). The difference in differences says whether a correction raises a wrong
   message's visibility, and whether it does so more or less than any other citation.

    scripts/data/pool_audit_runs.sh runs POOL
    PYTHONPATH=src .venv/bin/python scripts/analysis/lock_in.py POOL/* --out OUT_DIR

It writes OUT_DIR/replay_check.csv, OUT_DIR/lock_in_runs.csv, OUT_DIR/lock_in_pooled.csv (mean and s.d. over the
seeds of each arm and N), OUT_DIR/lock_in_trend.csv, OUT_DIR/arrival_curve.csv, OUT_DIR/correction_pairs.csv,
OUT_DIR/correction_counts.csv, and OUT_DIR/correction_pooled.csv, and prints the pooled tables.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from citation_weight import Run, _write, message_table, runs  # noqa: E402

WINDOW = 10


def replay(r: Run) -> tuple[np.ndarray, np.ndarray, dict]:
    """s_end[t, m], the weight after the decay that ends step t; peak[m], the largest weight m ever held; and the
    check against the weights logged with each search."""
    T = r.last_step + 1
    M = r.M
    w = np.zeros(M)
    peak = np.zeros(M)
    s_end = np.zeros((T, M))
    events = [(int(r.seq[m]), int(r.step[m]), 0, m) for m in range(M)]
    searches = []
    ops = r.path / "ops.jsonl"
    if ops.exists():
        with open(ops) as fh:
            for line in fh:
                if '"search"' not in line:
                    continue
                o = json.loads(line)
                if o.get("op") == "search" and o.get("w"):
                    searches.append(o)
                    events.append((int(o["seq"]), int(o["step"]), 1, len(searches) - 1))
    events.sort()
    cur = 0
    n_cmp, n_bad, max_err = 0, 0, 0.0

    def advance(to: int) -> None:
        nonlocal cur, w
        while cur < to:
            w = w * r.gamma
            s_end[cur] = w
            cur += 1

    for _seq, step, kind, idx in events:
        advance(step)
        if kind == 0:
            m = idx
            w[m] = r.s0
            peak[m] = max(peak[m], r.s0)
            for j in r.refs[m]:
                if not r.self_weight and r.author[j] == r.author[m]:
                    continue
                w[j] += r.alpha * (1.0 - w[j])
                peak[j] = max(peak[j], w[j])
        else:
            o = searches[idx]
            ids = list(o.get("shown") or []) + list(o.get("runners_up") or [])
            logged = np.asarray(o["w"][: len(ids)], dtype=float)
            err = np.abs(w[np.asarray(ids, dtype=int)] - logged)
            n_cmp += len(ids)
            n_bad += int((err > 1e-9).sum())
            max_err = max(max_err, float(err.max()) if len(err) else 0.0)
    advance(T)
    check = {"run": r.name, "searches_checked": len(searches), "weights_checked": n_cmp, "mismatched": n_bad,
             "max_abs_error": max_err, "exact": n_bad == 0}
    return s_end, peak, check


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return float("nan")
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def lock_in_row(r: Run, s_end: np.ndarray, peak: np.ndarray) -> dict:
    t = message_table(r)
    T = r.last_step + 1
    cites = t["cites_all"]
    early = r.step < 0.1 * T
    tot = cites.sum()
    ua = t["uniform_attachment"]
    row = {
        "run": r.name, "arm": r.arm, "model": r.model, "n": r.n, "seed": r.seed, "alpha": r.alpha, "steps": T,
        "messages": r.M, "citations": int(tot), "citations_per_step": round(float(tot / T), 2),
        "early_msg_share": float(early.mean()),
        "early_cite_share": float(cites[early].sum() / tot) if tot else np.nan,
        "early_cite_share_ua": float(ua[early].sum() / ua.sum()) if ua.sum() else np.nan,
        "gini_cites": gini(cites),
        "top1pct_cite_share": float(np.sort(cites)[::-1][: max(1, r.M // 100)].sum() / tot) if tot else np.nan,
        "max_s": float(peak.max()),
        "share_s_gt_0.9": float((peak > 0.9).mean()),
        "n_s_gt_0.9": int((peak > 0.9).sum()),
        "share_s_gt_0.5": float((peak > 0.5).mean()),
        "mean_n_s_gt_0.5_per_step": float((s_end > 0.5).sum(1).mean()),
    }
    row["early_ratio_obs_ua"] = row["early_cite_share"] / row["early_cite_share_ua"] if row["early_cite_share_ua"] else np.nan
    # the five most cited messages, ties to the earlier one
    top = sorted(range(r.M), key=lambda m: (-cites[m], m))[:5]
    srch = r.ex_op == 0
    n_slots = int(srch.sum())
    tenures, fracs, steps_in = [], [], []
    for m in top:
        st = np.unique(r.ex_step[srch & (r.ex_msg == m)])
        left = max(T - int(r.step[m]), 1)
        ten = int(st.max() - st.min() + 1) if len(st) else 0
        tenures.append(ten)
        fracs.append(ten / left)
        steps_in.append(len(st) / left)
    row.update({
        "top5_cites": int(cites[top].sum()),
        "top5_cite_share": float(cites[top].sum() / tot) if tot else np.nan,
        "top5_mean_step_norm": float(np.mean(r.step[top] / max(r.last_step, 1))),
        "top5_n_early": int(early[top].sum()),
        "top5_n_wrong": int(np.sum(r.right[top] == 0)),
        "top5_n_right": int(np.sum(r.right[top] == 1)),
        "top5_median_tenure_steps": float(np.median(tenures)),
        "top5_median_tenure_frac": float(np.median(fracs)),
        "top5_median_steps_shown_frac": float(np.median(steps_in)),
        "top5_search_slot_share": float(np.isin(r.ex_msg[srch], top).sum() / n_slots) if n_slots else np.nan,
    })
    dec = np.minimum((r.step / max(r.last_step, 1) * 10).astype(int), 9)  # tenth of the run the message arrived in
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
    out["_dec_cites"] = np.bincount(dec, weights=cites, minlength=10)
    out["_dec_ua"] = np.bincount(dec, weights=ua, minlength=10)
    out["_dec_msgs"] = np.bincount(dec, minlength=10).astype(float)
    return out


def ols_slope(x: np.ndarray, y: np.ndarray) -> tuple[list[float], float]:
    """Intercept and slope of y on x, and the slope's HC1 standard error."""
    X = np.column_stack([np.ones_like(x), x])
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    V = XtXi @ (X.T * e**2) @ X @ XtXi * len(y) / max(len(y) - 2, 1)
    return [float(b[0]), float(b[1])], float(np.sqrt(V[1, 1]))


# ---------------------------------------------------------------------------------------------------------------
# 3. Does correcting a wrong message raise it?
# ---------------------------------------------------------------------------------------------------------------


def per_step(r: Run) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, int]]]]:
    """Exposures to agents other than the author and citations from other agents, per message and step, and each
    message's citers as (citing message, step)."""
    T = r.last_step + 1
    expo = np.zeros((r.M, T))
    other = (r.ex_op < 2) & (r.ex_agent != r.author[r.ex_msg])
    np.add.at(expo, (r.ex_msg[other], r.ex_step[other]), 1.0)
    cite = np.zeros((r.M, T))
    citers: list[list[tuple[int, int]]] = [[] for _ in range(r.M)]
    for c, rs in enumerate(r.refs):
        for j in rs:
            citers[j].append((c, int(r.step[c])))
            if r.author[c] != r.author[j]:
                cite[j, r.step[c]] += 1.0
    return expo, cite, citers


def _window(a: np.ndarray, lo: int, hi: int) -> tuple[float, int]:
    lo, hi = max(lo, 0), min(hi, a.shape[0] - 1)
    if hi < lo:
        return 0.0, 0
    return float(a[lo : hi + 1].sum()), hi - lo + 1


def correction_pairs(r: Run, s_end: np.ndarray) -> list[dict]:
    expo, cite, citers = per_step(r)
    T = r.last_step + 1
    wrong = np.flatnonzero(r.right == 0)
    if not len(wrong):
        return []

    def corrector(c: int, j: int) -> bool:
        return r.right[c] == 1 and r.question[j] is not None and r.question[c] == r.question[j]

    first_corr = {}
    for j in wrong:
        steps = [s for c, s in citers[j] if corrector(c, j)]
        if steps:
            first_corr[j] = min(steps)

    def state(j: int, tau: int) -> dict | None:
        pub = int(r.step[j])
        if tau <= pub or tau + 3 > r.last_step:  # need a pre step and at least three post steps
            return None
        pre_e, pre_n = _window(expo[j], max(pub, tau - WINDOW), tau - 1)
        post_e, post_n = _window(expo[j], tau + 1, tau + WINDOW)
        pre_c, _ = _window(cite[j], max(pub, tau - WINDOW), tau - 1)
        post_c, _ = _window(cite[j], tau + 1, tau + WINDOW)
        return {
            "age": tau - pub, "prior_cites": float(cite[j, :tau].sum()),
            "pre_expo": pre_e / pre_n, "post_expo": post_e / post_n,
            "pre_cites": pre_c / pre_n, "post_cites": post_c / post_n,
            "s_before": float(s_end[tau - 1, j]), "s_after": float(s_end[tau, j]),
        }

    # candidate controls: (message, step) where the wrong message is not yet corrected and
    #   uncited: no one cites it at that step; plain: others cite it at that step, none of them right
    cands = {"uncited": [], "plain": []}
    for j in wrong:
        cited_at = {}
        for c, s in citers[j]:
            if r.author[c] != r.author[j]:
                cited_at.setdefault(s, []).append(c)
        fc = first_corr.get(j, T + WINDOW + 1)
        for tau in range(int(r.step[j]) + 1, min(fc, r.last_step - 2)):
            st = None
            if tau not in cited_at:
                st = state(j, tau)
                if st:
                    cands["uncited"].append((j, tau, st))
            elif all(r.right[c] != 1 for c in cited_at[tau]):
                st = state(j, tau)
                if st:
                    cands["plain"].append((j, tau, st))
    out = []
    keys = ("age", "pre_expo", "prior_cites")
    for j, tau in first_corr.items():
        st = state(j, tau)
        if st is None:
            continue
        for ctl, pool in cands.items():
            pool_k = [(k, tk, s) for k, tk, s in pool if k != j and r.kind[k] == r.kind[j]]
            if not pool_k:
                continue
            X = np.array([[s[k] for k in keys] for _, _, s in pool_k])
            sd = X.std(0)
            sd[sd == 0] = 1.0
            x0 = np.array([st[k] for k in keys])
            d = (np.abs(X - x0) / sd).sum(1)
            k, tk, sc = pool_k[int(np.argmin(d))]
            out.append({
                "run": r.name, "arm": r.arm, "model": r.model, "n": r.n, "alpha": r.alpha, "control": ctl,
                "msg": int(j), "kind": r.kind[j], "tau": tau, **{f"t_{a}": round(b, 4) for a, b in st.items()},
                "c_msg": int(k), "c_tau": tk, **{f"c_{a}": round(b, 4) for a, b in sc.items()},
                "did_expo": round((st["post_expo"] - st["pre_expo"]) - (sc["post_expo"] - sc["pre_expo"]), 4),
                "did_cites": round((st["post_cites"] - st["pre_cites"]) - (sc["post_cites"] - sc["pre_cites"]), 4),
                "match_distance": round(float(d.min()), 3),
            })
    return out


def _ms(v: list[float]) -> tuple[float, float]:
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if not len(a):
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", help="run directories, or folders of them (pool arms)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checks, rows, pairs, corr_counts = [], [], [], []
    for r in runs(args.runs):
        s_end, peak, chk = replay(r)
        checks.append(chk)
        rows.append(lock_in_row(r, s_end, peak))
        pairs += correction_pairs(r, s_end)
        wrong = np.flatnonzero(r.right == 0)
        n_from_right_same_q = sum(1 for c, rs in enumerate(r.refs) for j in rs
                                  if r.right[j] == 0 and r.right[c] == 1 and r.question[j] is not None and r.question[c] == r.question[j])
        n_to_wrong = sum(1 for c, rs in enumerate(r.refs) for j in rs if r.right[j] == 0)
        corr_counts.append({"run": r.name, "arm": r.arm, "n": r.n, "wrong": len(wrong), "cites_to_wrong": n_to_wrong,
                            "from_right_same_question": n_from_right_same_q})
    _write(args.out / "replay_check.csv", checks)
    _write(args.out / "lock_in_runs.csv", [{k: v for k, v in x.items() if not k.startswith("_")} for x in rows])
    _write(args.out / "correction_pairs.csv", pairs)
    _write(args.out / "correction_counts.csv", corr_counts)
    bad = [c for c in checks if not c["exact"]]
    print(f"Replay: {len(checks)} runs, {sum(c['weights_checked'] for c in checks)} logged weights compared, "
          f"{len(bad)} runs with a mismatch, largest error {max(c['max_abs_error'] for c in checks):.2e}")

    metrics = ["steps", "citations_per_step", "early_msg_share", "early_cite_share", "early_cite_share_ua",
               "early_ratio_obs_ua", "gini_cites", "top1pct_cite_share", "max_s", "share_s_gt_0.9", "n_s_gt_0.9",
               "share_s_gt_0.5", "mean_n_s_gt_0.5_per_step", "top5_cite_share", "top5_mean_step_norm", "top5_n_early",
               "top5_n_wrong", "top5_median_tenure_frac", "top5_median_steps_shown_frac", "top5_search_slot_share"]
    cells: dict[tuple, list[dict]] = {}
    for x in rows:
        cells.setdefault((x["arm"], x["model"], x["n"]), []).append(x)
    pooled = []
    for (arm, model, n), xs in sorted(cells.items()):
        p = {"arm": arm, "model": model, "n": n, "runs": len(xs)}
        for k in metrics:
            v = np.array([x[k] for x in xs], dtype=float)
            p[k] = round(float(np.nanmean(v)), 4)
            p[f"{k}_sd"] = round(float(np.nanstd(v, ddof=1)), 4) if len(v) > 1 else ""
        pooled.append(p)
    _write(args.out / "lock_in_pooled.csv", pooled)
    trend = []
    by_arm: dict[tuple, list[dict]] = {}
    for x in rows:
        by_arm.setdefault((x["arm"], x["model"]), []).append(x)
    for (arm, model), xs in sorted(by_arm.items()):
        Ns = sorted({x["n"] for x in xs})
        if len(Ns) < 3:
            continue
        L = np.array([math.log2(x["n"] / 64) for x in xs])
        for k in metrics:
            y = np.array([x[k] for x in xs], dtype=float)
            ok = np.isfinite(y)
            b, se = ols_slope(L[ok], y[ok])
            trend.append({"arm": arm, "model": model, "ns": "/".join(map(str, Ns)), "runs": int(ok.sum()), "metric": k,
                          "at_64": round(b[0], 4), "per_doubling": round(b[1], 4), "per_doubling_se": round(se, 4)})
    _write(args.out / "lock_in_trend.csv", trend)
    curve = []
    for (arm, model, n), xs in sorted(cells.items()):
        c = np.sum([x["_dec_cites"] for x in xs], axis=0)
        u = np.sum([x["_dec_ua"] for x in xs], axis=0)
        k = np.sum([x["_dec_msgs"] for x in xs], axis=0)
        row = {"arm": arm, "model": model, "n": n, "runs": len(xs)}
        for d in range(10):
            row[f"d{d}_ratio"] = round(float((c[d] / c.sum()) / (u[d] / u.sum())), 3) if u[d] > 0 and c.sum() else ""
        for d in range(10):
            row[f"d{d}_msg_share"] = round(float(k[d] / k.sum()), 3)
        curve.append(row)
    _write(args.out / "arrival_curve.csv", curve)
    show = ["early_msg_share", "early_cite_share", "early_cite_share_ua", "gini_cites", "max_s", "share_s_gt_0.9",
            "top5_median_tenure_frac", "top5_search_slot_share"]
    print(f"\n{'arm':<16} {'N':>4} {'runs':>4} " + " ".join(f"{k[:12]:>12}" for k in show))
    for p in pooled:
        print(f"{p['arm']:<16} {p['n']:>4} {p['runs']:>4} " + " ".join(f"{p[k]:>12.3f}" for k in show))

    cp = []
    groups: dict[tuple, list[dict]] = {}
    for x in pairs:
        groups.setdefault((x["arm"], x["model"], x["n"], x["control"]), []).append(x)
    for (arm, model, n, ctl), xs in sorted(groups.items()):
        row = {"arm": arm, "model": model, "n": n, "control": ctl, "pairs": len(xs), "runs": len({x["run"] for x in xs})}
        for k in ("t_post_expo", "c_post_expo", "t_pre_expo", "c_pre_expo", "did_expo", "t_post_cites", "c_post_cites", "did_cites",
                  "t_s_before", "t_s_after"):
            m, se = _ms([x[k] for x in xs])
            row[k], row[f"{k}_se"] = round(m, 4), round(se, 4)
        cp.append(row)
    _write(args.out / "correction_pooled.csv", cp)
    print("\nCorrection of wrong messages: per-step rates after (tau+1..tau+10) and difference in differences, treated - matched control")
    for c in cp:
        print(f"  {c['arm']:<16} N={c['n']:<4} {c['control']:<8} pairs={c['pairs']:<4} runs={c['runs']} "
              f"expo post {c['t_post_expo']:.2f} vs {c['c_post_expo']:.2f}  DiD {c['did_expo']:+.2f} ({c['did_expo_se']:.2f}); "
              f"cites post {c['t_post_cites']:.3f} vs {c['c_post_cites']:.3f}  DiD {c['did_cites']:+.3f} ({c['did_cites_se']:.3f}); "
              f"s {c['t_s_before']:.2f}->{c['t_s_after']:.2f}")


if __name__ == "__main__":
    main()
