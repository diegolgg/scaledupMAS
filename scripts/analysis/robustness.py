"""Robustness pass on the headline results (T24).

A. Intervals that resample whole runs. Earlier intervals treated pairs or messages as independent, or were missing;
   runs are the independent units (3 for the frontier arms), so every interval here comes from a bootstrap over runs
   (1,000 draws, percentile intervals).
   A1  T12's causal effect of being shown (near-ties at the rank 8/9 cut, gap < 0.01) and of one place higher.
   A2  T15's ranking channel: showings bought per citation (exact replay) times A1's effect, both from the same draw.
   A3  T18's replay: change in wrong messages' showings under each rule.
   A4  T17's truth AUC per showing.
B. Why T17 and T13 disagree on Silo-Bench (Opus, gpt-oss: per showing, wrong claims look better; in the choice model,
   right claims do). Steps from T17's measure to T13's, for right against wrong combined claims:
   B1  AUC per showing with messages shown at least 1, 3 or 5 times;
   B2  pooled citations per showing, right against wrong (each showing counts once, not each message);
   B3  the same, counting only showings in displays the agent then cited from (T13's choice sets);
   B4  within each such display, cite rate of right minus wrong candidates, raw;
   B5  the conditional logit with kind only, then adding recency, popularity, exposure, and all of T13's controls.
C. T12's design. C1: the cut effect across bandwidths. C2: balance at the cut: near-tied messages just shown (rank 8) and
   just not shown (rank 9) compared on what was fixed before the search (weight, relevance, age, prior citations, kind,
   and how often this agent had already been shown the message). If being shown is as good as random among near-ties,
   these should match.
D. T15's duplicate twins. D1: how far apart the twins may be posted (1, 3, 6, 10 steps). D2: was the twin cited first
   already ahead before its first citation (more showings, posted first)? If so, its later lead may reflect exposure or
   appeal rather than luck.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/robustness.py
"""
from __future__ import annotations

import csv
import warnings
from collections import defaultdict

import numpy as np

from run_data import MODEL_COLOR, MODEL_NAME, OUT, audit_runs, load_run, msg_refs, savefig
from checkability import contrast, fit
from citation_choice import choice_rows, ops
from importance_truth import per_message, strat_auc
from position_causal import paired, run_pairs
from ranking_replay import replay
from rich_get_richer import REPORTS, exposure_replay
from silo_position_attachment import silo_refs

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(1)
B = 1000
AUDIT = [("qwen_sd", 64), ("qwen_sd", 128), ("qwen_sd_alpha0", 64), ("opus_sd", 64), ("hydrogen_sd", 64)]
SILO = [("silo_qwen27b_medium", "qwen"), ("silo_opus_medium", "opus"), ("silo_gptoss", "gptoss")]
BANDS = [0.002, 0.005, 0.01, 0.02, 0.05]
SILO_FEATS = ["rank", "times_shown", "visited", "rel", "log_cites", "visible_citers", "log_age", "log_len",
              "combined_right", "combined_wrong", "local_wrong", "unjudged"]


def alabel(arm, N):
    return f"{MODEL_NAME[arm.split('_')[0]]}{' boost off' if 'alpha0' in arm else ''} audit N={N}"


def ci(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > 10 else (np.nan, np.nan)


def draws(n):
    for _ in range(B):
        yield RNG.integers(0, n, n)


def fmt(est, lohi, scale=1.0, nd=3):
    return f"{est * scale:+.{nd}f} [{lohi[0] * scale:+.{nd}f}, {lohi[1] * scale:+.{nd}f}]"


# ------------------------------------------------------------------ C2: balance at the cut
def balance_rows(ref, h=0.01):
    rec = load_run(ref)
    alpha = rec.manifest["config"].get("alpha", 0.3)
    msgs = {m["msg_id"]: m for m in rec.messages}
    first, cites_at = {}, defaultdict(list)
    for m in rec.messages:
        for r in set(msg_refs(m)):
            if r in msgs and msgs[r]["author"] != m["author"]:
                first[(m["author"], r)] = min(first.get((m["author"], r), 10 ** 9), m["step"])
                cites_at[r].append(m["seq"])
    for r in cites_at:
        cites_at[r].sort()
    seen = defaultdict(list)
    E = rec.exposures
    for a, j, s in zip(E.agent.tolist(), E.msg.tolist(), E.seq.tolist()):
        seen[(a, j)].append(s)
    for k in seen:
        seen[k].sort()
    rows = []
    for d in ops(ref.path):
        if d.get("op") != "search" or not d.get("shown") or len(d["shown"]) + len(d.get("runners_up") or []) < 9:
            continue
        a, t, q = d["agent"], d["step"], d["seq"]
        ids = list(d["shown"]) + list(d["runners_up"])
        w, rel = np.array(d["w"]), np.array(d["rel"])
        sc = rel if alpha == 0 else w + rel
        if sc[7] - sc[8] >= h:
            continue
        pair = []
        for i in (7, 8):
            j = ids[i]
            if j not in msgs or msgs[j]["author"] == a:
                break
            f = first.get((a, j))
            if f is not None and f <= t:
                break
            L = msgs[j]["labels"]
            pair.append(dict(w=w[i], rel=rel[i], log_age=np.log1p(max(0, t - msgs[j]["step"])),
                             log_cites=np.log1p(np.searchsorted(cites_at[j], q)),
                             report=float(L.get("claim") in REPORTS or L.get("domain") == "combined"),
                             seen_before=np.log1p(np.searchsorted(seen[(a, j)], q))))
        if len(pair) == 2:
            rows.append(pair)
    return rows


# ------------------------------------------------------------------ D: twins with pre-citation balance
def twins(ref, gap):
    rec = load_run(ref)
    msgs = {m["msg_id"]: m for m in rec.messages}
    cites = defaultdict(list)
    for m in rec.messages:
        for r in set(msg_refs(m)):
            if r in msgs and msgs[r]["author"] != m["author"]:
                cites[r].append(m["seq"])
    shown = defaultdict(list)
    E = rec.exposures
    for a, j, s in zip(E.agent.tolist(), E.msg.tolist(), E.seq.tolist()):
        if j in msgs and msgs[j]["author"] != a:
            shown[j].append(s)
    by_snip = defaultdict(list)
    for m in rec.messages:
        L = m["labels"]
        if L.get("claim") in REPORTS or L.get("reported_pairs"):
            continue
        sn = L.get("snippets") or []
        if len(sn) == 1:
            by_snip[sn[0]].append(m)
    out = []
    for ms in by_snip.values():
        ms = sorted(ms, key=lambda m: (m["step"], m["seq"]))
        grp = [m for m in ms if m["step"] - ms[0]["step"] <= gap]
        if len({m["author"] for m in grp}) < 2:
            continue
        cited = [(min(cites[m["msg_id"]]), m) for m in grp if cites[m["msg_id"]]]
        if not cited:
            continue
        t1, win = min(cited, key=lambda f: f[0])
        later = {m["msg_id"]: sum(1 for s in cites[m["msg_id"]] if s > t1) for m in grp}
        pre = {m["msg_id"]: sum(1 for s in shown[m["msg_id"]] if s < t1) for m in grp}
        oth = [m for m in grp if m["msg_id"] != win["msg_id"]]
        out.append(dict(win_later=later[win["msg_id"]], oth_later=float(np.mean([later[m["msg_id"]] for m in oth])),
                        win_pre=pre[win["msg_id"]], oth_pre=float(np.mean([pre[m["msg_id"]] for m in oth])),
                        win_first_posted=float(win["msg_id"] == grp[0]["msg_id"]), size=len(grp)))
    return out


def main():
    import matplotlib.pyplot as plt
    table = []
    pairs_by, refs_by = {}, {}
    for arm, N in AUDIT:
        refs = list(audit_runs([arm], n=N))
        refs_by[alabel(arm, N)] = (arm.split("_")[0], refs)
    for exp, mdl in SILO[:2]:
        refs_by[f"{MODEL_NAME[mdl]} Silo"] = (mdl, list(silo_refs(exp, mdl)))
    for lab, (_, refs) in refs_by.items():
        pairs_by[lab] = [run_pairs(r)[0] for r in refs]

    # ---------------- A1 + C1
    print("A1/C1. Effect of being shown (near-ties at the cut) and of one place higher, 95% intervals over runs")
    curves = {}
    for lab, P in pairs_by.items():
        n = len(P)
        line = []
        curves[lab] = []
        for h in BANDS:
            est = paired(sum(P, []), "cut", h)
            bs = [paired(sum((P[i] for i in idx), []), "cut", h)[0] for idx in draws(n)]
            lo, hi = ci(bs)
            curves[lab].append((h, est[0], lo, hi, est[2]))
            line.append(f"h={h}: {fmt(est[0], (lo, hi))} (n={est[2]})")
            table.append(dict(part="A1 cut", group=lab, h=h, est=est[0], lo=lo, hi=hi, n=est[2], runs=n))
        pg = paired(sum(P, []), "page", 0.01)
        pbs = ci([paired(sum((P[i] for i in idx), []), "page", 0.01)[0] for idx in draws(n)])
        table.append(dict(part="A1 page", group=lab, h=0.01, est=pg[0], lo=pbs[0], hi=pbs[1], n=pg[2], runs=n))
        print(f"  {lab:28s} ({n} runs): " + "; ".join(line) + f" | one place higher (h=0.01) {fmt(pg[0], pbs, nd=4)}")

    # ---------------- C2
    print("\nC2. Balance at the cut (gap < 0.01): just shown (rank 8) minus just not shown (rank 9), standardised difference")
    bal_plot = {}
    for lab, (_, refs) in refs_by.items():
        R = sum((balance_rows(r) for r in refs), [])
        if len(R) < 30:
            continue
        keys = list(R[0][0])
        parts, sd = [], {}
        for k in keys:
            u = np.array([p[0][k] for p in R], float)
            l_ = np.array([p[1][k] for p in R], float)
            s = np.sqrt((u.var() + l_.var()) / 2)
            sd[k] = (u.mean() - l_.mean()) / s if s > 0 else 0.0
            parts.append(f"{k} {u.mean():.3f} vs {l_.mean():.3f} (std diff {sd[k]:+.2f})")
            table.append(dict(part="C2 balance", group=lab, covariate=k, upper=u.mean(), lower=l_.mean(), std_diff=sd[k],
                              n=len(R)))
        bal_plot[lab] = sd
        print(f"  {lab:28s} ({len(R)} pairs): " + "; ".join(parts))

    # ---------------- A2
    print("\nA2. Ranking channel: showings bought per citation x effect of being shown = later citations per citation")
    for arm, N in (("qwen_sd", 64), ("opus_sd", 64), ("hydrogen_sd", 64)):
        lab = alabel(arm, N)
        refs = refs_by[lab][1]
        R = [exposure_replay(r) for r in refs]
        bought = np.array([r["citations"] * r["mean_bought"] for r in R])
        cit = np.array([r["citations"] for r in R], float)
        P = pairs_by[lab]
        eff = paired(sum(P, []), "cut", 0.01)[0]
        est = bought.sum() / cit.sum() * eff
        bs, bb = [], []
        for idx in draws(len(R)):
            b_ = bought[idx].sum() / cit[idx].sum()
            bb.append(b_)
            bs.append(b_ * paired(sum((P[i] for i in idx), []), "cut", 0.01)[0])
        lo, hi = ci(bs)
        bl = ci(bb)
        print(f"  {lab:28s}: showings bought per citation {bought.sum() / cit.sum():.1f} [{bl[0]:.1f}, {bl[1]:.1f}], "
              f"effect {eff:+.4f}, later citations per citation {est:.2f} [{lo:.2f}, {hi:.2f}]")
        table.append(dict(part="A2 channel", group=lab, est=est, lo=lo, hi=hi, bought=bought.sum() / cit.sum(),
                          bought_lo=bl[0], bought_hi=bl[1], effect=eff))

    # ---------------- A3
    print("\nA3. Replay of ranking rules: change in wrong messages' showings, 95% intervals over runs")
    groups = [(alabel(a, n), [r.path for r in audit_runs([a], n=n)]) for a, n in AUDIT if "alpha0" not in a]
    groups += [(f"{MODEL_NAME[m]} Silo", [r.path for r in silo_refs(e, m)]) for e, m in SILO]
    for lab, paths in groups:
        per = [res[0] for res in (replay(p) for p in paths) if res is not None]
        parts = []
        for rule in ("signed, oracle", "discount, oracle", "ceiling", "signed, text-signed"):
            wa = np.array([s["actual"]["wrong"] for s in per], float)
            wr = np.array([s[rule]["wrong"] for s in per], float)
            est = wr.sum() / wa.sum() - 1
            lo, hi = ci([wr[i].sum() / max(1, wa[i].sum()) - 1 for i in draws(len(per))])
            parts.append(f"{rule} {est:+.0%} [{lo:+.0%}, {hi:+.0%}]")
            table.append(dict(part="A3 replay", group=lab, rule=rule, est=est, lo=lo, hi=hi, runs=len(per)))
        print(f"  {lab:28s} ({len(per)} runs): " + "; ".join(parts))

    # ---------------- A4 + B
    print("\nA4/B. Truth signal: T17 (per showing) against T13 (choice model), with intervals over runs")
    recon = {}
    for task, key, mdl, lab in ([("audit", (a, n), a.split("_")[0], alabel(a, n)) for a, n in AUDIT if "alpha0" not in a]
                                + [("silo", e, m, f"{MODEL_NAME[m]} Silo") for e, m in SILO]):
        if task == "audit":
            paths = [r.path for r in audit_runs([key[0]], n=key[1])]
        else:
            paths = [r.path for r in silo_refs(key, mdl) if r.n in (50, 100)]
        runs = [per_message(p, task) for p in paths]

        def auc_of(idx, mins=3):
            rows = []
            for k, i in enumerate(idx):
                for r in runs[i]:
                    if r["shown"] >= mins and r["truth"] is not None:
                        rows.append({**r, "run": k, "rate": r["cites"] / r["shown"]})
            return strat_auc(rows, "rate")[0]
        allidx = np.arange(len(runs))
        a3 = auc_of(allidx)
        lo, hi = ci([auc_of(i) for i in draws(len(runs))])
        msg = f"  {lab:28s} ({len(runs)} runs): AUC per showing {a3:.2f} [{lo:.2f}, {hi:.2f}]"
        table.append(dict(part="A4 auc", group=lab, est=a3, lo=lo, hi=hi, runs=len(runs)))
        if task == "silo":
            a1, a5 = auc_of(allidx, 1), auc_of(allidx, 5)
            comb = [[r for r in run if r["kind"] == "combined" and r["truth"] is not None] for run in runs]

            def pooled(idx):
                c = {True: [0, 0], False: [0, 0]}
                for i in idx:
                    for r in comb[i]:
                        c[r["truth"]][0] += r["cites"]
                        c[r["truth"]][1] += r["shown"]
                return (c[True][0] / max(1, c[True][1])) / max(1e-9, c[False][0] / max(1, c[False][1]))
            pr = pooled(allidx)
            prci = ci([pooled(i) for i in draws(len(runs))])
            rows_c = [choice_rows(p, "silo") for p in paths]

            def in_choice(idx):
                c = {1: [0, 0], 0: [0, 0]}
                diffs = []
                for i in idx:
                    disp = defaultdict(lambda: ([], []))
                    for did, y, f in rows_c[i]:
                        if f.get("combined_right"):
                            disp[did][0].append(y)
                        elif f.get("combined_wrong"):
                            disp[did][1].append(y)
                    for rr, ww in disp.values():
                        for v, t in ((rr, 1), (ww, 0)):
                            c[t][0] += sum(v)
                            c[t][1] += len(v)
                        if rr and ww:
                            diffs.append(np.mean(rr) - np.mean(ww))
                ratio = (c[1][0] / max(1, c[1][1])) / max(1e-9, c[0][0] / max(1, c[0][1]))
                return ratio, (np.mean(diffs) if diffs else np.nan), len(diffs)
            ic = in_choice(allidx)
            icb = [in_choice(i) for i in draws(len(runs))]
            icr, icd = ci([x[0] for x in icb]), ci([x[1] for x in icb])
            flat = [((p, did), y, f) for p, rows in zip(paths, rows_c) for did, y, f in rows]
            ladder = []
            for name, extra in (("kind only", []), ("+ recency", ["log_age"]), ("+ popularity", ["log_cites", "visible_citers"]),
                                ("+ exposure", ["rank", "times_shown", "visited", "rel"]), ("all T13 controls", SILO_FEATS)):
                feats = list(dict.fromkeys(["combined_right", "combined_wrong", "local_wrong", "unjudged"] + extra))
                fz, _, _ = fit(flat, feats)
                v, se = contrast(fz, ["combined_right"], ["combined_wrong"])
                ladder.append((name, v, se))
                table.append(dict(part="B5 logit", group=lab, rule=name, est=v, se=se))
            recon[lab] = (mdl, a1, a3, a5, pr, ic[0], ic[1], ladder)
            msg += (f" | B1 shown >= 1 / 3 / 5: {a1:.2f} / {a3:.2f} / {a5:.2f} | B2 pooled rate right/wrong {pr:.2f} "
                    f"[{prci[0]:.2f}, {prci[1]:.2f}] | B3 in choice sets {ic[0]:.2f} [{icr[0]:.2f}, {icr[1]:.2f}] | B4 within "
                    f"display right - wrong {ic[1]:+.3f} [{icd[0]:+.3f}, {icd[1]:+.3f}] ({ic[2]} displays) | B5 log odds: "
                    + ", ".join(f"{n_} {v:+.2f} ({se:.2f})" for n_, v, se in ladder))
            table.append(dict(part="B silo", group=lab, b1=a1, b3_auc=a3, b5_auc=a5, pooled_ratio=pr, pooled_lo=prci[0],
                              pooled_hi=prci[1], choice_ratio=ic[0], choice_lo=icr[0], choice_hi=icr[1],
                              within_display=ic[1], within_lo=icd[0], within_hi=icd[1]))
        print(msg)

    # ---------------- D
    print("\nD. Duplicate twins: later citations of the twin cited first against the others, by posting window; and "
          "whether it was already ahead before its first citation")
    twin_plot = defaultdict(list)
    for arm, N in AUDIT:
        lab = alabel(arm, N)
        refs = refs_by[lab][1]
        for gap in (1, 3, 6, 10):
            per = [twins(r, gap) for r in refs]
            G = sum(per, [])
            if len(G) < 10:
                continue
            wl, ol = np.mean([g["win_later"] for g in G]), np.mean([g["oth_later"] for g in G])
            ahead = np.mean([g["win_later"] > g["oth_later"] for g in G])

            def dstat(idx):
                gg = sum((per[i] for i in idx), [])
                return np.mean([g["win_later"] - g["oth_later"] for g in gg]) if gg else np.nan
            lo, hi = ci([dstat(i) for i in draws(len(per))])
            wp, op_ = np.mean([g["win_pre"] for g in G]), np.mean([g["oth_pre"] for g in G])
            fp = np.mean([g["win_first_posted"] for g in G])
            exp_fp = np.mean([1 / g["size"] for g in G])
            twin_plot[lab].append((gap, wl - ol, lo, hi))
            table.append(dict(part="D twins", group=lab, h=gap, est=wl - ol, lo=lo, hi=hi, n=len(G), win_later=wl,
                              oth_later=ol, ahead=ahead, win_pre=wp, oth_pre=op_, win_first_posted=fp, chance_first=exp_fp))
            print(f"  {lab:28s} window {gap:2d}: {len(G):4d} groups, later citations {wl:.2f} vs {ol:.2f} (difference "
                  f"{wl - ol:+.2f} [{lo:+.2f}, {hi:+.2f}]), ahead {ahead:.0%} | before the first citation: showings "
                  f"{wp:.1f} vs {op_:.1f}, posted first {fp:.0%} (chance {exp_fp:.0%})")

    keys = sorted({k for r in table for k in r}, key=lambda k: (k not in ("part", "group", "rule", "covariate", "h"), k))
    with open(OUT / "robustness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    for lab, cv in curves.items():
        mdl = refs_by[lab][0]
        hs = np.array([c[0] for c in cv])
        ax.errorbar(hs * (1 + 0.04 * list(curves).index(lab)), [c[1] for c in cv],
                    yerr=[[c[1] - c[2] for c in cv], [c[3] - c[1] for c in cv]], marker="o", capsize=2,
                    color=MODEL_COLOR[mdl], ls="--" if ("off" in lab or "Silo" in lab) else "-", label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(BANDS, [str(b) for b in BANDS])
    ax.minorticks_off()
    ax.set_xlabel("bandwidth: score gap at the cut")
    ax.set_ylabel("shown − not shown, P(later cited)")
    ax.set_title("C1. Effect of being shown across bandwidths (95% intervals over runs)", fontsize=9)
    ax.legend(fontsize=6)
    ax = axes[0, 1]
    covs = ["w", "rel", "log_age", "log_cites", "report", "seen_before"]
    for k, lab in enumerate(bal_plot):
        ax.barh(np.arange(len(covs)) + (k - len(bal_plot) / 2) * 0.12, [bal_plot[lab].get(c, 0) for c in covs], 0.12,
                color=MODEL_COLOR[refs_by[lab][0]], alpha=0.5 if ("off" in lab or "Silo" in lab) else 1, label=lab)
    ax.axvline(0, color="k", lw=0.6)
    for x in (-0.1, 0.1):
        ax.axvline(x, color="grey", lw=0.6, ls=":")
    ax.set_yticks(range(len(covs)), ["weight", "relevance", "log age", "log prior citations", "report / combined",
                                     "seen before by this agent"])
    ax.set_xlabel("standardised difference, just shown − just not shown")
    ax.set_title("C2. Balance at the cut (gap < 0.01)", fontsize=9)
    ax.legend(fontsize=6)
    ax = axes[1, 0]
    for k, (lab, r) in enumerate(recon.items()):
        ladder = r[7]
        ax.errorbar(np.arange(len(ladder)) + 0.1 * k, [x[1] for x in ladder], yerr=[1.96 * x[2] for x in ladder],
                    marker="o", capsize=3, color=MODEL_COLOR[r[0]], label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(5), ["kind only", "+ recency", "+ popularity", "+ exposure", "all T13\ncontrols"], fontsize=8)
    ax.set_ylabel("log odds, right − wrong combined claim")
    ax.set_title("B5. Silo-Bench: which control moves the right-over-wrong estimate", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1, 1]
    for lab, pts in twin_plot.items():
        mdl = refs_by[lab][0]
        ax.errorbar([p[0] * (1 + 0.03 * list(twin_plot).index(lab)) for p in pts], [p[1] for p in pts],
                    yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], marker="o", capsize=2,
                    color=MODEL_COLOR[mdl], ls="--" if "off" in lab else "-", label=lab)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("posting window for twins (steps)")
    ax.set_ylabel("later citations: first-cited twin − others")
    ax.set_title("D1. Duplicate twins across posting windows (95% intervals over runs)", fontsize=9)
    ax.legend(fontsize=6)
    fig.tight_layout()
    savefig(fig, "a24_robustness")


if __name__ == "__main__":
    main()
