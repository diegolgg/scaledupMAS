"""Position bias and preferential attachment on Silo-Bench (T16).

T2 (rank on the page), T12 (causal effect of being shown and of position) and T6 (the attachment kernel split into shown
and chosen) were run on the audit only, so we could not say whether Qwen's position bias belongs to the model or to the
audit. This reruns all three, with the same code, on Silo-Bench's shared-store runs (five cases, II-17 left out):
Qwen3.8-27B (also with the boost off, silo_qwen27b_medium_alpha0), Opus, Hydrogen, gpt-oss-120b and Qwen3.5-9B, at
N = 20, 50 and 100.

  rank curve     P(click | rank) on the page, and the rank-8 effect for the same message (message fixed effects; T2);
  near-ties      rank 8 (shown) against rank 9 (not shown), and one place higher within the page, for pairs whose scores
                 differ by < 0.01 (T12);
  attachment     A(k) = citations per available message of in-degree k, split into showings per available message and
                 clicks per showing; each fitted as rate ~ (k + 1)^beta by weighted least squares on log scales over the
                 in-degree bins; and the within-message slope of a click on log(k + 1) (T6).

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/silo_position_attachment.py
"""
from __future__ import annotations

import csv
import re

import numpy as np

from run_data import HUB, MODEL_COLOR, OUT, RunRef, load_run, savefig, search_showings
from position_causal import paired, run_pairs
from preferential_attachment import BINS, kernel_counts, within_message_slope
from rank_on_page import within_message_effect

EXPS = [("silo_qwen27b_medium", "qwen", "Qwen3.8-27B"), ("silo_qwen27b_medium_alpha0", "qwen", "Qwen3.8-27B, boost off"),
        ("silo_opus_medium", "opus", "Opus 5.5"), ("silo_hydrogen_medium", "hydrogen", "Hydrogen"),
        ("silo_gptoss", "gptoss", "gpt-oss-120b"), ("silo_qwen", "qwen9b", "Qwen3.5-9B")]


def silo_refs(exp, mdl):
    for d in sorted((HUB / exp).glob("*_shared_*")):
        mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_.*_s(\d+)$", d.name)
        if mt and int(mt.group(2)) in (20, 50, 100) and (d / "eval.json").exists():
            yield RunRef(exp, mdl, int(mt.group(2)), int(mt.group(3)), d)


def beta_fit(num, den):
    k = np.array(BINS[:-1], float)
    ok = (num > 0) & (den > 0)
    if ok.sum() < 3:
        return np.nan
    x, y, w = np.log1p(k[ok]), np.log(num[ok] / den[ok]), np.sqrt(num[ok])
    return float(np.polyfit(x, y, 1, w=w)[0])


def main():
    import matplotlib.pyplot as plt
    rows, curves = [], {}
    for exp, mdl, label in EXPS:
        refs = list(silo_refs(exp, mdl))
        if not refs:
            continue
        MS, PS, CL, P = [], [], [], []
        av = ci = sh = ck = 0
        W_ms, W_k, W_y = [], [], []
        for i, ref in enumerate(refs):
            rec = load_run(ref)
            ag, ms, st, ps, cl = search_showings(rec)
            MS.append(ms + 10_000_000 * i), PS.append(ps), CL.append(cl)
            p, _ = run_pairs(ref)
            P += p
            a_, c_, s_, k_, indeg, within = kernel_counts(rec)
            av, ci, sh, ck = av + a_, ci + c_, sh + s_, ck + k_
            if within is not None:
                W_ms.append(within[0] + 10_000_000 * i), W_k.append(within[1]), W_y.append(within[2].astype(float))
        ms, ps, cl = np.concatenate(MS), np.concatenate(PS), np.concatenate(CL)
        rate = np.array([cl[ps == r].mean() if (ps == r).any() else np.nan for r in range(8)])
        beta_fe, se_fe, nmult = within_message_effect(ms, ps, cl)
        cut = paired(P, "cut", 0.01)
        page = paired(P, "page", 0.01)
        bA, bS, bC = beta_fit(ci, av), beta_fit(sh, av), beta_fit(ck, sh)
        wb, wse = within_message_slope(np.concatenate(W_ms), np.concatenate(W_k), np.concatenate(W_y))
        curves[label] = (mdl, rate)
        print(f"{label:24s} ({len(refs)} runs): P(click) rank 1 {rate[0]:.3f}, rank 8 {rate[7]:.3f}, ratio {rate[0] / rate[7]:.1f}; "
              f"rank-8 effect same message {beta_fe[7]:+.3f} ({se_fe[7]:.3f})")
        print(f"  {'':24s} near-ties: shown - not shown {cut[0]:+.4f} ({cut[1]:.4f}, n={cut[2]}; {cut[3]:.3f} vs {cut[4]:.3f}); "
              f"one place higher {page[0]:+.4f} ({page[1]:.4f}, n={page[2]})")
        print(f"  {'':24s} attachment: beta A(k) {bA:.2f}, shown {bS:.2f}, chosen {bC:.2f}; within-message slope {wb:+.4f} ({wse:.4f})")
        rows.append(dict(group=label, runs=len(refs), rank1=rate[0], rank8=rate[7], ratio=rate[0] / rate[7],
                         fe_rank8=beta_fe[7], fe_rank8_se=se_fe[7], cut=cut[0], cut_se=cut[1], cut_pairs=cut[2],
                         page=page[0], page_se=page[1], beta_A=bA, beta_shown=bS, beta_chosen=bC,
                         within_slope=wb, within_se=wse))
    with open(OUT / "silo_position_attachment.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for label, (mdl, rate) in curves.items():
        axes[0].plot(range(1, 9), rate / rate[0], marker="o", ls="--" if "off" in label else "-",
                     color=MODEL_COLOR[mdl], label=label)
    axes[0].set_xlabel("rank on the results page")
    axes[0].set_ylabel("P(click) relative to rank 1")
    axes[0].set_title("Silo-Bench: citations by position on the page (N = 20 to 100)", fontsize=10)
    axes[0].legend(fontsize=7)
    ax = axes[1]
    for i, r in enumerate(rows):
        mdl = curves[r["group"]][0]
        ax.errorbar(i - 0.12, r["cut"], yerr=1.96 * r["cut_se"], fmt="o", color=MODEL_COLOR[mdl], capsize=3,
                    label="shown − not shown (cut)" if i == 0 else None)
        ax.errorbar(i + 0.12, r["page"], yerr=1.96 * r["page_se"], fmt="s", mfc="white", color=MODEL_COLOR[mdl],
                    capsize=3, label="one place higher" if i == 0 else None)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(rows)), [r["group"] for r in rows], rotation=30, fontsize=7, ha="right")
    ax.set_ylabel("difference in P(later cited), near-ties (gap < 0.01)")
    ax.set_title("Silo-Bench: causal effects from near-ties (T12 design)", fontsize=10)
    ax.legend(fontsize=7)
    fig.tight_layout()
    savefig(fig, "a16_silo_position_attachment")


if __name__ == "__main__":
    main()
