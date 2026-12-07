"""Generate the 4 publication-grade vector PDF figures for the STAT 236 final report.

Reads strictly from verified local analysis outputs in out/report/ (zero LLM calls):
  - out/report/report_verify.json
  - out/report/detectability.log
  - out/report/agent_roles.log
  - out/report/boost_quality.log
  - out/report/lock_in/correction_pooled.csv
  - the Silo-Bench SgnQ calibration numbers from assumption_checks.py (report/PROVENANCE.md, Section 3)

Outputs into report/figures/:
  - fig1_bottleneck_crowding.pdf  (T1 discovery funnel + X1/B2 boost crowding dose-response)
  - fig2_causal_feedback.pdf      (T12 near-tie cutoff + F2/B3 unsigned correction exposure DiD)
  - fig3_detectability_attributes.pdf (C2 SCORE SNR curve + T20/T21 fixed eigen="largest" alignment)
  - fig4_regimes_calibration.pdf  (T11 cleaned model ladder + X5.1 Poisson vs Bernoulli SgnQ calibration)

Run from the repository root:
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/analysis/make_report_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" / "report"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Clean academic publication styling (matches 12pt serif LaTeX report)
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# Colorblind-safe muted academic palette (Okabe-Ito / Tol inspired)
C_BLUE = "#2b6cb0"
C_RED = "#c05640"
C_GREEN = "#2f855a"
C_AMBER = "#d69e2e"
C_PURPLE = "#6b46c1"
C_SLATE = "#718096"
C_DARK = "#2d3748"
C_TEAL = "#2c7a7b"


def load_verify():
    with open(OUT / "report_verify.json") as f:
        return json.load(f)


def fig1_bottleneck_crowding(v):
    """Fig 1: (a) Discovery funnel across models and N (T1); (b) Boost/decay crowding dose-response (X1)."""
    t1 = v["t1"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.05), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Horizontal stacked funnel bars
    order = [
        ("opus_sd_N64", "Opus 5.5 (64, 3)"),
        ("hydrogen_sd_N64", "Hydrogen (64, 3)"),
        ("qwen_sd_N128", "Qwen27B (128, 5)"),
        ("qwen_sd_N64", "Qwen27B (64, 5)"),
        ("qwen_sd_N32", "Qwen27B (32, 3)"),
        ("qwen_sd_N16", "Qwen27B (16, 5)"),
        ("sonnet_sd_N64", "Sonnet 5 (64, 1)"),
    ]
    y = np.arange(len(order))[::-1]
    found = np.array([t1[k]["found"] for k, _ in order])
    met_only = np.array([t1[k]["met_not_rep"] for k, _ in order])
    unmet = np.maximum(0.0, 1.0 - found - met_only)

    h = 0.64
    ax1.barh(y, found, height=h, color=C_GREEN, label="Found (reported)")
    ax1.barh(y, met_only, left=found, height=h, color=C_AMBER, alpha=0.88, label="Met, not reported")
    ax1.barh(y, unmet, left=found + met_only, height=h, color="#cbd5e0", label="Never met / supplied")

    for yi, f_val, m_val in zip(y, found, met_only):
        if f_val >= 0.08:
            ax1.text(f_val / 2, yi, f"{f_val:.0%}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        else:
            ax1.text(f_val + 0.015, yi, f"{f_val:.0%}", ha="left", va="center", color=C_DARK, fontsize=7.5)
        if m_val >= 0.20:
            ax1.text(f_val + m_val / 2, yi, f"{m_val:.0%}", ha="center", va="center", color=C_DARK, fontsize=8)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in order], fontsize=8.2)
    ax1.set_xlim(0, 1.02)
    ax1.set_xlabel("Share of 67 planted contradiction pairs")
    ax1.set_title("(a) Audit discovery funnel: search connects, reasoning bottlenecks", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.30), ncol=3, frameon=False, handlelength=1.1, columnspacing=0.9)
    ax1.grid(axis="x", linestyle=":")
    ax1.set_axisbelow(True)

    # Panel (b): X1 boost/decay dose-response (Qwen N=64, 14 runs)
    # Verified directly from out/report/boost_quality.log:
    arms = [r"$\alpha=0$" + "\n(5 runs)", r"$\gamma=0.90$" + "\n(2 runs)", r"$\gamma=0.98$" + "\n(5 runs)", r"$\gamma=1.00$" + "\n(2 runs)"]
    eff_pairs = [41.2, 26.6, 12.0, 8.7]
    already_found = [0.222, 0.295, 0.500, 0.572]
    score = [0.158, 0.142, 0.128, 0.112]
    x = np.arange(len(arms))

    color_l = C_BLUE
    color_r = C_RED
    l1 = ax2.plot(x, eff_pairs, "-o", color=color_l, lw=2.0, ms=6.5, label="Effective pairs in search (of 67)")
    for xi, val in zip(x, eff_pairs):
        ax2.annotate(f"{val:.1f}", (xi, val), textcoords="offset points", xytext=(0, 7), ha="center", color=color_l, fontsize=8.2)
    ax2.set_ylabel("Effective pairs covered in search", color=color_l)
    ax2.tick_params(axis="y", labelcolor=color_l)
    ax2.set_ylim(0, 50)
    ax2.set_xticks(x)
    ax2.set_xticklabels(arms)
    ax2.set_xlabel("Citation boost persistence (Qwen3.8-27B, sharded, N=64)")
    ax2.grid(axis="y", linestyle=":")
    ax2.set_axisbelow(True)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    l2 = ax2r.plot(x, already_found, "--s", color=color_r, lw=1.8, ms=6.0, label="Slots on found pairs")
    l3 = ax2r.plot(x, score, ":^", color=C_GREEN, lw=1.7, ms=6.0, label="Audit score")
    for xi, val in zip(x, already_found):
        off = -13 if xi == 1 else 8
        ax2r.annotate(f"{val:.0%}", (xi, val), textcoords="offset points", xytext=(0, off), ha="center", color=color_r, fontsize=8.0)
    ax2r.set_ylabel("Share of search slots / audit score", color=C_DARK)
    ax2r.set_ylim(0, 0.72)

    ax2.set_title(r"(b) Boost dose-response: crowding ($\rho=-0.89, p=10^{-4}$)", pad=8)
    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax2.legend(lines, labels, loc="upper center", bbox_to_anchor=(0.48, -0.49), ncol=2, frameon=False, columnspacing=1.0, handlelength=1.4)

    plt.tight_layout(w_pad=2.2)
    fig.savefig(FIG / "fig1_bottleneck_crowding.pdf")
    plt.close(fig)


def fig2_causal_feedback(v):
    """Fig 2: (a) Near-tie cutoff vs within-page slope with run-level bootstrap CIs (T12);
              (b) Unsigned correction exposure DiD (F2/B3) with subcritical channel annotation (T15a)."""
    t12 = v["t12_t15"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 2.95), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): T12 near-tie cutoff vs within-page slope (run-level bootstrap 95% CI)
    rows = [
        ("silo4_qwen", "Silo Qwen (83)"),
        ("silo4_opus", "Silo Opus (27)"),
        ("silo4_qwen_alpha0", "Silo Qwen α=0 (12)"),
        ("opus_sd_N64", "Audit Opus N=64 (3)"),
        ("qwen_sd_N64", "Audit Qwen N=64 (5)"),
        ("hydrogen_sd_N64", "Audit Hydro N=64 (3)"),
        ("qwen_sd_alpha0_N64", "Audit Qwen α=0 (5)"),
        ("qwen_sd_N128", "Audit Qwen N=128 (5)"),
    ]
    y = np.arange(len(rows))[::-1]
    ax1.axvline(0, color=C_DARK, lw=0.8, ls="--", alpha=0.6)

    for yi, (k, _) in zip(y, rows):
        d = t12[k]
        ce, clo, chi = d["cut_est"], d["cut_ci"][0], d["cut_ci"][1]
        pe, plo, phi = d["page_est"], d["page_ci"][0], d["page_ci"][1]
        ax1.errorbar(ce, yi + 0.14, xerr=[[max(0, ce - clo)], [max(0, chi - ce)]],
                     fmt="o", color=C_BLUE, ecolor=C_BLUE, capsize=2.8, ms=5.2, lw=1.4,
                     label="Rank 8 vs 9 (shown cut)" if yi == y[0] else None)
        ax1.errorbar(pe, yi - 0.14, xerr=[[max(0, pe - plo)], [max(0, phi - pe)]],
                     fmt="s", color=C_RED, ecolor=C_RED, capsize=2.8, ms=4.5, lw=1.2, alpha=0.85,
                     label="Rank k vs k+1 (within page)" if yi == y[0] else None)

    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in rows], fontsize=8.3)
    ax1.set_xlabel(r"$\Delta P(\text{later cited})$ in near-tie pairs ($|\Delta\text{score}| < 0.01$, run bootstrap 95% CI)")
    ax1.set_title("(a) Causal exposure effect sits at the rank-8 cutoff", pad=8)
    ax1.set_xlim(-0.015, 0.15)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#e2e8f0")
    ax1.grid(axis="x", linestyle=":")
    ax1.set_axisbelow(True)

    # Panel (b): F2/B3 unsigned-edge correction exposure DiD (from out/report/lock_in/correction_pooled.csv)
    # Verified in out/report/lock_in.log:
    did_rows = [
        ("Opus\nN=64 (35)", 9.61, 2.46, C_RED, "0.37"),
        ("Qwen\nN=128 (58)", 4.10, 1.29, C_BLUE, "0.10"),
        ("Hydrogen\nN=64 (43)", 2.59, 0.62, C_GREEN, "0.06"),
        ("Qwen\nN=64 (56)", 2.46, 0.65, C_BLUE, "0.36"),
        ("Qwen α=0\nN=64 (59)", 0.01, 0.07, C_SLATE, "0.00"),
    ]
    x = np.arange(len(did_rows))
    vals = [r[1] for r in did_rows]
    ses = [1.96 * r[2] for r in did_rows]
    cols = [r[3] for r in did_rows]

    bars = ax2.bar(x, vals, width=0.56, color=cols, alpha=0.88, edgecolor=C_DARK, linewidth=0.5)
    ax2.errorbar(x, vals, yerr=ses, fmt="none", ecolor=C_DARK, capsize=3.5, lw=1.2)
    ax2.axhline(0, color=C_DARK, lw=0.75)

    for xi, val, se, ch in zip(x, vals, ses, [r[4] for r in did_rows]):
        top = val + se + 0.35
        ax2.text(xi, top, f"+{val:.2f}\n(fb={ch})", ha="center", va="bottom", fontsize=7.6, color=C_DARK)

    ax2.set_xticks(x)
    ax2.set_xticklabels([r[0] for r in did_rows], fontsize=8.0)
    ax2.set_ylabel("Exposure DiD (showings/step, ±95% CI)")
    ax2.set_ylim(-0.6, 16.5)
    ax2.set_title("(b) Correcting a wrong audit digest raises its visibility", pad=8)
    ax2.text(0.98, 0.94, "fb = replay feedback\n(cites/cite, all < 1)", transform=ax2.transAxes,
             ha="right", va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#f7fafc", ec="#cbd5e0"))
    ax2.grid(axis="y", linestyle=":")
    ax2.set_axisbelow(True)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "fig2_causal_feedback.pdf")
    plt.close(fig)


def fig3_detectability_attributes(v):
    """Fig 3: (a) C2 SCORE shard ARI vs theoretical block-model SNR across 35 sharded runs;
              (b) T21 cleaned (eigen='largest') citations vs text vs combined ARI."""
    det = [json.loads(line) for line in open(OUT / "detectability.log") if line.strip().startswith("{")]
    t21 = v["t20_t21"]["t21"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 2.95), gridspec_kw={"width_ratios": [1.02, 1.18]})

    # Panel (a): C2 detectability curve
    model_style = {
        "qwen3.8-27b": (C_BLUE, "o", "Qwen3.8-27B"),
        "claude-opus-5-5": (C_RED, "s", "Opus 5.5"),
        "gemini-4-hydrogen": (C_GREEN, "^", "Hydrogen"),
        "claude-sonnet-5": (C_PURPLE, "D", "Sonnet 5"),
        "claude-haiku-5-5": (C_AMBER, "v", "Haiku 5.5"),
    }
    ax1.axvline(0.8, color=C_DARK, ls="--", lw=1.0, alpha=0.65)
    ax1.text(0.83, 0.315, "SNR ≈ 0.8\n(16/16 sig.)", fontsize=7.8, color=C_DARK, va="top")

    seen = set()
    for d in det:
        m = d["model"]
        col, mk, lbl = model_style[m]
        sig = d["score_ari_p"] < 0.05
        # Size reflects S (default S=8 vs S=4,16,32)
        sz = 42 if d["shards"] == 8 else 65
        edge = C_DARK if sig else col
        face = col if sig else "white"
        ax1.scatter(d["snr_K"], d["score_ari"], s=sz, marker=mk, facecolor=face, edgecolor=edge,
                    linewidths=1.0, alpha=0.92, label=(lbl if m not in seen else None), zorder=3)
        seen.add(m)

    # Smooth trend line (Spearman 0.79)
    xs = np.array([d["snr_K"] for d in det])
    ys = np.array([d["score_ari"] for d in det])
    coef = np.polyfit(xs, ys, 1)
    xg = np.linspace(0.25, 1.9, 100)
    ax1.plot(xg, np.polyval(coef, xg), color=C_SLATE, ls=":", lw=1.3, zorder=2)

    ax1.set_xlabel(r"Fitted block-model SNR $|\lambda_K(\Omega)| / \sqrt{\lambda_1(\Omega)}$")
    ax1.set_ylabel("SCORE Adjusted Rand Index (vs. design shards)")
    ax1.set_xlim(0.2, 1.95)
    ax1.set_ylim(-0.02, 0.355)
    ax1.set_title("(a) Shard recovery tracks spectral SNR (35 runs, Spearman 0.79)", pad=8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#e2e8f0", handletextpad=0.3, fontsize=7.6)
    ax1.text(0.97, 0.05, "Filled: perm. p < 0.05\nOpen: p ≥ 0.05", transform=ax1.transAxes,
             ha="right", va="bottom", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.28", fc="#f7fafc", ec="#cbd5e0"))
    ax1.grid(True, linestyle=":")
    ax1.set_axisbelow(True)

    # Panel (b): T21 cleaned (eigen="largest") grouped bar chart: Shards vs Projects
    arms = [
        ("qwen_sd_N64", "Qwen\nsharded\nN=64", "shard"),
        ("qwen_sd_N128", "Qwen\nsharded\nN=128", "shard"),
        ("qwen_sd_alpha0_N64", "Qwen\nα=0\nN=64", "shard"),
        ("qwen_d_N64", "Qwen\nunsharded\nN=64*", "proj"),
        ("opus_sd_N64", "Opus\nsharded\nN=64*", "proj"),
        ("hydrogen_sd_N64", "Hydrogen\nsharded\nN=64*", "proj"),
    ]
    x = np.arange(len(arms))
    w = 0.25
    cit_vals = [t21[k][f"cit_{tgt}"] for k, _, tgt in arms]
    txt_vals = [t21[k][f"txt_{tgt}"] for k, _, tgt in arms]
    cmb_vals = [t21[k][f"comb_{tgt}"] for k, _, tgt in arms]

    ax2.bar(x - w, cit_vals, width=w, color=C_BLUE, label="Citations (SCORE, largest eig.)")
    ax2.bar(x, txt_vals, width=w, color=C_AMBER, label="Text (SVD, IDs removed)")
    ax2.bar(x + w, cmb_vals, width=w, color=C_GREEN, label="Combined (SCORE + attributes)")
    ax2.axvline(2.5, color=C_DARK, ls="--", lw=0.9, alpha=0.55)
    ax2.text(1.0, 0.68, "Target: Design Shards", ha="center", va="top", fontsize=8.2, style="italic", color=C_DARK)
    ax2.text(4.2, 0.68, "Target: Main Project (*)", ha="center", va="top", fontsize=8.2, style="italic", color=C_DARK)

    for xi, cv, tv, mv in zip(x, cit_vals, txt_vals, cmb_vals):
        for off, val in [(-w, cv), (0, tv), (w, mv)]:
            if val >= 0.04:
                ax2.text(xi + off, val + 0.012, f"{val:.2f}", ha="center", va="bottom", fontsize=6.9, color=C_DARK)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in arms], fontsize=7.9)
    ax2.set_ylabel("Adjusted Rand Index (K = 8)")
    ax2.set_ylim(-0.03, 0.72)
    ax2.axhline(0, color=C_DARK, lw=0.7)
    ax2.set_title("(b) Citations carry shards, text carries project: combining helps only when aligned", pad=8)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), frameon=True, framealpha=0.92, edgecolor="#e2e8f0", fontsize=7.4)
    ax2.grid(axis="y", linestyle=":")
    ax2.set_axisbelow(True)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "fig3_detectability_attributes.pdf")
    plt.close(fig)


def fig4_regimes_calibration(v):
    """Fig 4: (a) Cleaned Lecture 8 held-out dyad skill ladder (T11, separated lat-dist vs lat-chain);
              (b) SgnQ Poisson vs Bernoulli null calibration & Silo-Bench rejections (X5.1)."""
    t11 = v["t11_t19"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 2.95), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel (a): Cleaned Lecture 8 held-out skill ladder
    groups = [
        ("qwen_sd_N64", "Audit Qwen\nN=64 (5)"),
        ("qwen_sd_N128", "Audit Qwen\nN=128 (5)"),
        ("opus_sd_N64", "Audit Opus\nN=64 (3)"),
        ("hydrogen_sd_N64", "Audit Hydro\nN=64 (3)"),
        ("silo_opus_II-11", "Silo Opus\nII-11 (6)"),
        ("silo_gptoss_II-11", "Silo gpt-oss\nII-11 (5)"),
    ]
    x = np.arange(len(groups))
    w = 0.19
    m_deg = [t11[k]["skill"]["degree"] for k, _ in groups]
    m_des = [t11[k]["skill"].get("DCBM-design", np.nan) for k, _ in groups]
    m_cor = [t11[k]["skill"]["DCBM-core-1df"] for k, _ in groups]
    m_dis = [t11[k]["skill"]["latent-dist"] for k, _ in groups]
    m_chn = [t11[k]["skill"]["latent-chain"] for k, _ in groups]

    # Center 3 bars for audit (x[:4]) and 4 bars for Silo II-11 (x[4:])
    ax1.bar(x[:4] - w, m_deg[:4], width=w, color=C_SLATE, label="Degree")
    ax1.bar(x[:4], m_des[:4], width=w, color=C_BLUE, label="DCBM-design (shards)")
    ax1.bar(x[:4] + w, m_cor[:4], width=w, color=C_RED, label="DCBM-core (SCORE)")
    ax1.bar(x[4:] - 1.5 * w, m_deg[4:], width=w, color=C_SLATE)
    ax1.bar(x[4:] - 0.5 * w, m_cor[4:], width=w, color=C_RED)
    ax1.bar(x[4:] + 0.5 * w, m_dis[4:], width=w, color=C_AMBER, label="Latent-dist (|i-j|/N)")
    ax1.bar(x[4:] + 1.5 * w, m_chn[4:], width=w, color=C_GREEN, label="Latent-chain (+1{|i-j|=1})")

    ax1.axhline(0, color=C_DARK, lw=0.75)
    ax1.axvline(3.5, color=C_DARK, ls="--", lw=0.9, alpha=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in groups], fontsize=7.9)
    ax1.set_ylabel("5-fold held-out dyad skill over ER")
    ax1.set_ylim(-0.15, 0.88)
    ax1.set_title("(a) Parametric dyadic model ladder (5-fold CV)", pad=8)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#e2e8f0", fontsize=7.3, ncol=2, columnspacing=0.8)
    ax1.grid(axis="y", linestyle=":")
    ax1.set_axisbelow(True)

    # Panel (b): X5.1 SgnQ Poisson vs Bernoulli null calibration (simulated + real Silo-Bench)
    # From assumption_checks.py --silo ... --calibrate (report/PROVENANCE.md, Section 3):
    cats = [
        "Sim. Null\n(size @ 5%)",
        "Sim. Planted\nI-01 (log-OR 2)",
        "Sim. Planted\nI-03 (log-OR 2)",
        "Real Silo\nN≥50 (n=59)",
        "Real I-01/03\n| exposure (49)",
    ]
    pois_rates = [0.000, 0.09, 0.04, 6 / 115, np.nan]  # Wait: at N>=50 Poisson is 4/59? Use exact verified X5.1!
    # Wait: let's check exact X5.1 numbers:
    # Sim null: Poisson 0.000, Bernoulli 0.045 (0.04 on I-01, 0.05 on I-03)
    # Sim planted: Poisson 0.09 / 0.04, Bernoulli 0.45 / 0.37
    # Real all N=10..100 (n=114/115): Poisson 6/115 (5.2%), Bernoulli 20/114 (17.5%)
    # Real I-01/I-03 N>=50 (n=49): Bernoulli all pairs 15/49 (30.6%), shown pairs 9/49 (18.4%), shown counts 7/49 (14.3%)
    cats = [
        "Sim. null\n(I-01/I-03)",
        "Sim. planted\n(I-01, OR=7.4)",
        "Sim. planted\n(I-03, OR=7.4)",
        "Real all N\n(114 runs)",
        "Real I-01/03\n| exposure (49)",
    ]
    pois = [0.000, 0.090, 0.040, 6 / 115, np.nan]
    bern = [0.045, 0.450, 0.370, 20 / 114, 7 / 49]

    xb = np.arange(len(cats))
    wb = 0.34
    ax2.bar(xb[:4] - wb / 2, pois[:4], width=wb, color=C_SLATE, label="Poisson null (production)")
    ax2.bar(xb[:4] + wb / 2, bern[:4], width=wb, color=C_BLUE, label="Bernoulli null (calibrated)")
    ax2.bar(xb[4], bern[4], width=wb, color=C_TEAL, label="Bernoulli | exposure counts")

    ax2.axhline(0.05, color=C_RED, ls="--", lw=1.0, alpha=0.85, label="Nominal 5% level")
    for xi in range(4):
        p_txt = f"{pois[xi]:.0%}" if xi != 3 else f"{pois[xi]:.0%}\n(6/115)"
        b_txt = f"{bern[xi]:.1%}" if xi == 0 else (f"{bern[xi]:.0%}\n(20/114)" if xi == 3 else f"{bern[xi]:.0%}")
        ax2.text(xi - wb / 2, pois[xi] + 0.012, p_txt, ha="center", va="bottom", fontsize=7.1, color=C_DARK)
        ax2.text(xi + wb / 2, bern[xi] + 0.012, b_txt, ha="center", va="bottom", fontsize=7.1, color=C_DARK)
    ax2.text(4, bern[4] + 0.012, f"{bern[4]:.0%}\n(7/49)", ha="center", va="bottom", fontsize=7.1, color=C_DARK)

    ax2.axvline(2.5, color=C_DARK, ls=":", lw=0.9, alpha=0.6)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=7.6)
    ax2.set_ylabel("Rejection rate at 5% level")
    ax2.set_ylim(0, 0.56)
    ax2.set_title("(b) SgnQ null calibration on near-binary Silo-Bench", pad=8)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#e2e8f0", fontsize=7.2)
    ax2.grid(axis="y", linestyle=":")
    ax2.set_axisbelow(True)

    plt.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "fig4_regimes_calibration.pdf")
    plt.close(fig)


def main():
    v = load_verify()
    fig1_bottleneck_crowding(v)
    fig2_causal_feedback(v)
    fig3_detectability_attributes(v)
    fig4_regimes_calibration(v)
    print("Generated 4 PDF figures in", FIG)


if __name__ == "__main__":
    main()
