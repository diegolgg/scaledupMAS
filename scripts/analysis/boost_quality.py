"""What the citation boost does to what search shows, read off the arms that turn it off or change its decay.

The paper's claim is that the weight term of the ranking is a proxy for quality. The arms `sd_alpha0` (audit) and
`silo_qwen27b_medium_alpha0` (Silo-Bench) run the same swarm with the term off, and `sd_gamma09` and `sd_gamma10`
change how long a weight lasts, so the claim can be tested as an intervention with seeds as the units:

1. Audit, by arm and N. For the search slots shown to agents other than a message's author:
   - `slot_pair`, the share on messages about a planted pair (`question` set), beside the share of messages that are;
   - `eff_pairs`, the effective number of pairs those slots are spread over, 1 / sum_q p_q^2 with p_q the share of pair
     slots on pair q (67 if even), beside the same over messages;
   - `already_found`, the share of pair slots on a pair that a right report in the store had already named;
   - `amp_<label>`, slot share over message share for each claim label (1 = shown in proportion to its numbers);
   - `score`, the share of the 67 pairs found.
   Arms are compared by exact permutation of the runs (two arms) and by a permutation test of Spearman's correlation
   with the order alpha 0 < gamma 0.9 < gamma 0.98 < gamma 1.0 (how long a citation keeps a message up).
2. Silo-Bench, on runs matched by case, N and seed: the share of slots on wrong messages, on wrong combined claims
   among combined claims, the share of messages that are wrong, and success, with exact sign-flip tests on the paired
   differences.

    scripts/data/pool_audit_runs.sh RUNS POOL
    PYTHONPATH=src .venv/bin/python scripts/analysis/crosstask.py --pool POOL --silo SILO_DIRS... --out out/crosstask
    PYTHONPATH=src .venv/bin/python scripts/analysis/boost_quality.py --pool POOL --tables out/crosstask --out out/boost

It writes OUT/audit_runs.csv, OUT/audit_arms.csv, OUT/audit_tests.csv, OUT/silo_pairs.csv and OUT/silo_tests.csv.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosstask import inventory, load_run  # noqa: E402

DOSE = {"qwen_sd_alpha0": 0, "qwen_sd_gamma09": 1, "qwen_sd": 2, "qwen_sd_gamma10": 3}
AUDIT_ARMS = [*DOSE, "opus_sd_alpha0", "opus_sd", "hydrogen_sd", "qwen_d", "qwen_sd_placebo"]
LABELS = ("report", "false_report", "report_edited", "edit", "original", "other")


def audit_row(entry: dict[str, Any]) -> dict[str, Any]:
    from analysis.arrays import OP_SEARCH

    rec, run = load_run(entry)
    ev = rec.eval["evaluation"]
    q = run.question
    book = run.truth["labels"].get("claim") or []
    label = np.array([book[c] if c >= 0 else "other" for c in run.claim])
    K = len(run.truth["labels"].get("question") or [])
    first = np.full(K + 1, np.iinfo(np.int64).max)
    for j in np.flatnonzero((label == "report") & (q >= 0)):
        first[q[j]] = min(first[q[j]], run.step[j])
    srch = (run.shown_op == OP_SEARCH) & (run.shown_agent != run.author[run.shown_msg])
    sm, ss = run.shown_msg[srch], run.shown_step[srch]
    on = q[sm] >= 0
    qs = np.where(on, q[sm], K)
    slots = np.bincount(qs[on], minlength=K).astype(float)
    msgs = np.bincount(q[q >= 0], minlength=K).astype(float)
    eff = lambda c: float(c.sum() ** 2 / (c**2).sum()) if c.sum() else float("nan")  # noqa: E731
    row = {
        "arm": entry["arm"], "model": entry["model"], "n": entry["n"], "seed": entry["seed"],
        "alpha": entry["alpha"], "gamma": entry["gamma"], "score": ev.get("found_exact"),
        "slots": int(srch.sum()), "slot_pair": float(on.mean()), "msg_pair": float((q >= 0).mean()),
        "eff_pairs": eff(slots), "eff_pairs_msgs": eff(msgs),
        "already_found": float((first[qs[on]] < ss[on]).mean()) if on.any() else float("nan"),
        "top5_pairs_slot_share": float(np.sort(slots)[::-1][:5].sum() / slots.sum()) if slots.sum() else float("nan"),
    }
    for name in LABELS:
        s, m = float((label[sm] == name).mean()), float((label == name).mean())
        row[f"slot_{name}"], row[f"msg_{name}"] = s, m
        row[f"amp_{name}"] = s / m if m > 0 else float("nan")
    return row


def perm_two(a: np.ndarray, b: np.ndarray) -> float:
    """Exact two-sided permutation p for a difference in means between two groups of runs."""
    x = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    hits = total = 0
    for idx in itertools.combinations(range(len(x)), len(a)):
        mask = np.zeros(len(x), dtype=bool)
        mask[list(idx)] = True
        hits += abs(x[mask].mean() - x[~mask].mean()) >= obs - 1e-12
        total += 1
    return hits / total


def perm_trend(dose: np.ndarray, y: np.ndarray, n: int = 20000, seed: int = 0) -> tuple[float, float]:
    """Spearman's correlation of y with the dose, and its two-sided permutation p over the runs."""
    from scipy.stats import rankdata

    rd, ry = rankdata(dose), rankdata(y)
    rho = float(np.corrcoef(rd, ry)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rd, rng.permutation(ry))[0, 1] for _ in range(n)])
    return rho, float((1 + (np.abs(null) >= abs(rho) - 1e-12).sum()) / (n + 1))


def sign_flip(d: np.ndarray) -> float:
    """Exact two-sided sign-flip p for a mean paired difference of zero."""
    d = np.asarray(d, dtype=float)
    obs = abs(d.mean())
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(d))))
    return float((np.abs((signs * d).mean(axis=1)) >= obs - 1e-12).mean())


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def silo_pairs(tables: Path) -> list[dict[str, Any]]:
    """One row per (case, N, seed) that ran with the boost on and off."""
    import pandas as pd

    m = pd.read_csv(tables / "messages.csv", low_memory=False)
    r = pd.read_csv(tables / "runs.csv")
    m = m[m.arm.isin(["silo_qwen27b_medium", "silo_qwen27b_medium_alpha0"])]
    m["right"] = pd.to_numeric(m["right"], errors="coerce")
    per: dict[tuple, dict[str, float]] = {}
    for (arm, case, n, seed), g in m.groupby(["arm", "case", "n", "seed"]):
        e, y, comb = g.e_search.to_numpy(float), g.right.to_numpy(), (g.kind == "combined").to_numpy()
        wrong = y == 0
        judged = ~np.isnan(y)
        per[(arm, case, n, seed)] = {
            "slot_wrong": e[wrong].sum() / e.sum() if e.sum() else np.nan,
            "msg_wrong": wrong.mean(),
            "slot_wrong_combined": e[wrong & comb].sum() / e[judged & comb].sum() if e[judged & comb].sum() else np.nan,
            "msg_wrong_combined": wrong[judged & comb].mean() if (judged & comb).any() else np.nan,
        }
    score = {(x.arm, x.case, x.n, x.seed): x.score for x in r.itertuples()}
    out = []
    for (arm, case, n, seed), off in sorted(per.items()):
        on = per.get(("silo_qwen27b_medium", case, n, seed))
        if arm != "silo_qwen27b_medium_alpha0" or on is None:
            continue
        row: dict[str, Any] = {"case": case, "n": n, "seed": seed}
        for k in off:
            row[f"{k}_on"], row[f"{k}_off"] = on[k], off[k]
        row["score_on"], row["score_off"] = score[("silo_qwen27b_medium", case, n, seed)], score[(arm, case, n, seed)]
        out.append(row)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--tables", type=Path, required=True, help="the folder crosstask.py wrote")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = [audit_row(e) for e in inventory(args.pool, [], []) if e["arm"] in AUDIT_ARMS]
    _write(args.out / "audit_runs.csv", rows)
    metrics = ["score", "slot_pair", "msg_pair", "eff_pairs", "eff_pairs_msgs", "already_found", "top5_pairs_slot_share",
               *[f"amp_{x}" for x in LABELS], "slot_edit", "slot_original", "slot_report", "slot_false_report"]
    cells: dict[tuple, list[dict]] = {}
    for x in rows:
        cells.setdefault((x["arm"], x["n"]), []).append(x)
    arms = []
    for (arm, n), xs in sorted(cells.items()):
        a: dict[str, Any] = {"arm": arm, "n": n, "runs": len(xs)}
        for k in metrics:
            v = np.array([x[k] for x in xs], dtype=float)
            a[k], a[f"{k}_sd"] = round(float(np.nanmean(v)), 4), round(float(np.nanstd(v, ddof=1)), 4) if len(v) > 1 else ""
        arms.append(a)
    _write(args.out / "audit_arms.csv", arms)

    tests = []
    for n in (64, 128):
        on, off = cells.get(("qwen_sd", n), []), cells.get(("qwen_sd_alpha0", n), [])
        if len(on) < 2 or len(off) < 2:
            continue
        for k in ("score", "slot_pair", "eff_pairs", "already_found", "amp_report", "amp_false_report", "amp_edit", "amp_original"):
            a, b = np.array([x[k] for x in on], float), np.array([x[k] for x in off], float)
            ok_a, ok_b = a[np.isfinite(a)], b[np.isfinite(b)]
            tests.append({"test": "alpha 0.3 against alpha 0", "model": "qwen", "n": n, "metric": k, "on": round(float(ok_a.mean()), 4),
                          "off": round(float(ok_b.mean()), 4), "runs_on": len(ok_a), "runs_off": len(ok_b), "p_exact": round(perm_two(ok_a, ok_b), 4)})
    dosed = [x for x in rows if x["arm"] in DOSE and x["n"] == 64]
    for k in ("score", "slot_pair", "eff_pairs", "already_found"):
        rho, p = perm_trend(np.array([DOSE[x["arm"]] for x in dosed]), np.array([x[k] for x in dosed], float))
        tests.append({"test": "trend over alpha 0 < gamma 0.9 < 0.98 < 1.0", "model": "qwen", "n": 64, "metric": k,
                      "runs_on": len(dosed), "spearman": round(rho, 3), "p_perm": round(p, 4)})
    _write(args.out / "audit_tests.csv", tests)

    print(f"Audit, mean (sd) over runs\n{'arm':<18}{'N':>4}{'runs':>5} " + " ".join(f"{k[:13]:>14}" for k in metrics[:7]))
    for a in arms:
        print(f"{a['arm']:<18}{a['n']:>4}{a['runs']:>5} " + " ".join(f"{a[k]:>7.3f} ({a[k + '_sd'] if a[k + '_sd'] != '' else float('nan'):.3f})"[:14].rjust(14) for k in metrics[:7]))
    print(f"\nAmplification, slot share over message share\n{'arm':<18}{'N':>4} " + " ".join(f"{x:>14}" for x in LABELS))
    for a in arms:
        print(f"{a['arm']:<18}{a['n']:>4} " + " ".join(f"{a['amp_' + x]:>14.2f}" for x in LABELS))
    print("\nTests")
    for t in tests:
        print("  " + ", ".join(f"{k}={v}" for k, v in t.items()))

    pairs = silo_pairs(args.tables)
    _write(args.out / "silo_pairs.csv", pairs)
    silo_tests = []
    if pairs:
        for k in ("slot_wrong", "msg_wrong", "slot_wrong_combined", "msg_wrong_combined", "score"):
            d = np.array([p[f"{k}_on"] - p[f"{k}_off"] for p in pairs], float)
            d = d[np.isfinite(d)]
            silo_tests.append({"metric": k, "pairs": len(d), "on": round(float(np.nanmean([p[f"{k}_on"] for p in pairs])), 4),
                               "off": round(float(np.nanmean([p[f"{k}_off"] for p in pairs])), 4), "mean_diff": round(float(d.mean()), 4),
                               "lower_with_boost": int((d < 0).sum()), "higher_with_boost": int((d > 0).sum()), "p_sign_flip": round(sign_flip(d), 4)})
        _write(args.out / "silo_tests.csv", silo_tests)
        print(f"\nSilo-Bench, Qwen3.8-27B, {len(pairs)} runs matched by case, N and seed (boost on against off)")
        for t in silo_tests:
            print("  " + ", ".join(f"{k}={v}" for k, v in t.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
