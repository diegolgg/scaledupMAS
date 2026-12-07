"""Multi-run statistical comparison pipeline across ScaleMAS regimes, rankers, and team sizes."""

from __future__ import annotations

import csv
import io
import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import Any
from collections.abc import Sequence

import numpy as np
from scipy import stats

from scalemas.io_utils import read_json_strict, write_json_atomic, write_text_atomic
from analysis.network import analyze_run
from analysis.viewer import discover_run_dirs


DEFAULT_COMPARISON_METRICS: tuple[str, ...] = (
    "headline_accuracy",
    "honest_mean_accuracy",
    "honest_stale_capture_rate",
    "honest_decoy_capture_rate",
    "num_messages",
    "num_edges",
    "cross_agent_edge_fraction",
    "in_degree_gini",
    "pagerank_gini",
    "pagerank_top1_share",
    "impression_hhi",
    "saturation_ge_0_8_fraction",
    "early_arrival_pagerank_rho",
    "citation_vs_bm25_displacement_rate",
    "score_asym_modularity",
    "score_cocitation_modularity",
    "author_homophily_modularity",
    "max_dag_depth",
    "depth_vs_in_degree_rho",
    "network_topic_nmi",
    "edge_alignment_gap",
    "cumulative_topic_drift",
    "delve_psi",
    "cycle_gof_q_stat",
    "hc_star",
    "total_tokens",
)


def _safe_num(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return float(val) if isinstance(val, bool) else None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def flatten_analysis_record(analysis: dict[str, Any]) -> dict[str, Any]:
    """Flatten a single `analyze_run()` report into a tidy row suitable for tables and statistical tests."""
    ev = analysis.get("evaluation", {}) or {}
    gs = analysis.get("graph_summary", {}) or {}
    conc = analysis.get("concentration", {}) or {}
    hub = analysis.get("hub_collapse", {}) or {}
    mod = analysis.get("modularity", {}) or {}
    du = analysis.get("depth_vs_utility", {}) or {}
    td = analysis.get("topic_alignment_drift", {}) or {}
    st = analysis.get("stat_tests", {}) or {}
    usage = analysis.get("usage_total", {}) or {}

    # Choose the canonical headline outcome accuracy across benchmarks
    headline = None
    for key in ("honest_mean_accuracy", "success_rate", "exact_match_mean", "mean_accuracy", "pass_at_n"):
        if key in ev and ev[key] is not None:
            headline = _safe_num(ev[key])
            break

    return {
        "run_id": analysis.get("run_id", ""),
        "run_dir": analysis.get("run_dir", ""),
        "experiment": analysis.get("experiment", ""),
        "benchmark": analysis.get("benchmark", ""),
        "task_id": analysis.get("task_id", ""),
        "regime": analysis.get("regime", "default"),
        "model": analysis.get("model", ""),
        "provider": analysis.get("provider", ""),
        "num_agents": int(analysis.get("num_agents", 0)),
        "substrate_mode": analysis.get("substrate_mode", ""),
        "ranker": analysis.get("ranker", ""),
        "schedule_mode": analysis.get("schedule_mode", ""),
        "seed": int(analysis.get("seed", 0)),
        "changepoint_step": analysis.get("changepoint_step"),
        "adversarial_fraction": float(analysis.get("adversarial_fraction", 0.0)),
        "headline_accuracy": headline,
        "pass_at_n": _safe_num(ev.get("pass_at_n", ev.get("exact_match_pass_at_n"))),
        "honest_mean_accuracy": _safe_num(ev.get("honest_mean_accuracy")),
        "honest_stale_capture_rate": _safe_num(ev.get("honest_stale_capture_rate")),
        "honest_decoy_capture_rate": _safe_num(ev.get("honest_decoy_capture_rate")),
        "num_messages": _safe_num(gs.get("num_nodes")),
        "num_edges": _safe_num(gs.get("num_edges")),
        "mean_in_degree": _safe_num(gs.get("mean_in_degree")),
        "max_in_degree": _safe_num(gs.get("max_in_degree")),
        "cross_agent_edge_fraction": _safe_num(gs.get("cross_agent_edge_fraction")),
        "replay_exact_match": bool(gs.get("replay_exact_match", False)),
        "in_degree_gini": _safe_num((conc.get("in_degree") or {}).get("gini")),
        "in_degree_hhi": _safe_num((conc.get("in_degree") or {}).get("hhi")),
        "pagerank_gini": _safe_num((conc.get("pagerank_directed") or {}).get("gini")),
        "pagerank_hhi": _safe_num((conc.get("pagerank_directed") or {}).get("hhi")),
        "pagerank_top1_share": _safe_num((conc.get("pagerank_directed") or {}).get("top1_share")),
        "pagerank_top3_share": _safe_num((conc.get("pagerank_directed") or {}).get("top3_share")),
        "impression_hhi": _safe_num((conc.get("search_impressions") or {}).get("hhi")),
        "impression_top1_share": _safe_num((conc.get("search_impressions") or {}).get("top1_share")),
        "saturation_ge_0_8_fraction": _safe_num(hub.get("saturation_ge_0_8_fraction")),
        "saturation_ge_0_9_fraction": _safe_num(hub.get("saturation_ge_0_9_fraction")),
        "early_arrival_pagerank_rho": _safe_num(hub.get("early_arrival_pagerank_rho")),
        "early_arrival_in_degree_rho": _safe_num(hub.get("early_arrival_in_degree_rho")),
        "citation_vs_bm25_displacement_rate": _safe_num(hub.get("citation_vs_bm25_displacement_rate")),
        "gold_to_nongold_citation_ratio": _safe_num(hub.get("gold_to_nongold_citation_ratio")),
        "wrong_hub_capture_pagerank": _safe_num(hub.get("wrong_hub_capture_pagerank")),
        "adversarial_pagerank_share": _safe_num(hub.get("adversarial_pagerank_share")),
        "stale_pagerank_share": _safe_num(hub.get("stale_pagerank_share")),
        "exact_duplicate_text_fraction": _safe_num(hub.get("exact_duplicate_text_fraction")),
        "score_asym_modularity": _safe_num(mod.get("score_asym_modularity")),
        "score_cocitation_modularity": _safe_num(mod.get("score_cocitation_modularity")),
        "score_bib_coupling_modularity": _safe_num(mod.get("score_bib_coupling_modularity")),
        "author_homophily_modularity": _safe_num(mod.get("author_homophily_modularity_asym")),
        "role_homophily_modularity": _safe_num(mod.get("role_homophily_modularity_asym")),
        "global_clustering_coefficient": _safe_num(mod.get("global_clustering_coefficient")),
        "theta_vs_early_arrival_rho": _safe_num(mod.get("theta_vs_early_arrival_rho")),
        "theta_vs_gold_quality_rho": _safe_num(mod.get("theta_vs_gold_quality_rho")),
        "max_dag_depth": _safe_num(du.get("max_depth")),
        "mean_dag_depth": _safe_num(du.get("mean_depth")),
        "depth_vs_in_degree_rho": _safe_num(du.get("depth_vs_in_degree_rho")),
        "depth_vs_pagerank_rho": _safe_num(du.get("depth_vs_pagerank_rho")),
        "depth_vs_conversion_rho": _safe_num(du.get("depth_vs_conversion_rho")),
        "network_topic_nmi": _safe_num(td.get("network_topic_nmi")),
        "network_topic_ari": _safe_num(td.get("network_topic_ari")),
        "ground_truth_topic_nmi": _safe_num(td.get("ground_truth_topic_nmi")),
        "edge_alignment_gap": _safe_num(td.get("edge_alignment_gap")),
        "edge_alignment_perm_p": _safe_num(td.get("edge_alignment_perm_p")),
        "cumulative_topic_drift": _safe_num(td.get("cumulative_topic_drift")),
        "mean_step_drift_velocity": _safe_num(td.get("mean_step_drift_velocity")),
        "diversity_slope_rho": _safe_num(td.get("diversity_slope_rho")),
        "pre_vs_post_changepoint_drift": _safe_num(td.get("pre_vs_post_changepoint_drift")),
        "delve_psi": _safe_num((st.get("delve_by_agent") or {}).get("psi")),
        "delve_p": _safe_num((st.get("delve_by_agent") or {}).get("p_value")),
        "cycle_gof_q_stat": _safe_num((st.get("cycle_count_gof_asym") or {}).get("q_stat")),
        "cycle_gof_q_p": _safe_num((st.get("cycle_count_gof_asym") or {}).get("q_p_value")),
        "hc_star": _safe_num((st.get("higher_criticism") or {}).get("hc_star")),
        "hc_null_p": _safe_num((st.get("higher_criticism") or {}).get("hc_null_p_value")),
        "hc_num_flagged": _safe_num((st.get("higher_criticism") or {}).get("num_flagged")),
        "total_tokens": _safe_num(usage.get("total_tokens")),
    }


# ---------------------------------------------------------------------------
# Statistical Primitives (Bootstrap, Effect Sizes, Permutation, FDR/Holm)
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    stat_fn: str = "mean",
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Deterministic seeded percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    samples = arr[idx]
    est = np.median(samples, axis=1) if stat_fn == "median" else np.mean(samples, axis=1)
    lo = float(np.quantile(est, alpha / 2.0))
    hi = float(np.quantile(est, 1.0 - alpha / 2.0))
    return lo, hi


def cliffs_delta(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float:
    """Nonparametric Cliff's delta dominance effect size in [-1, 1] (positive => x > y)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if len(a) == 0 or len(b) == 0:
        return 0.0
    diff = a[:, None] - b[None, :]
    gt = int(np.sum(diff > 0.0))
    lt = int(np.sum(diff < 0.0))
    return float((gt - lt) / (len(a) * len(b)))


def hedges_g(x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> float | None:
    """Small-sample bias-corrected Hedges' g standardized mean difference (x - y)."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return None
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    pooled_var = ((na - 1) * va + (nb - 1) * vb) / float(na + nb - 2)
    if pooled_var <= 1e-15:
        return 0.0 if abs(float(a.mean() - b.mean())) <= 1e-15 else None
    d = float(a.mean() - b.mean()) / math.sqrt(pooled_var)
    df = na + nb - 2
    j_corr = 1.0 - (3.0 / (4.0 * df - 1.0)) if df > 1 else 1.0
    return float(d * j_corr)


def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR q-values preserving None positions."""
    valid = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    out: list[float | None] = [None] * len(p_values)
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda kv: kv[1])
    q_vals = [0.0] * m
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        rank = rank_rev + 1
        p = valid[rank_rev][1]
        q = min(running_min, p * m / rank)
        running_min = min(1.0, max(0.0, q))
        q_vals[rank_rev] = running_min
    for (orig_idx, _), qv in zip(valid, q_vals):
        out[orig_idx] = qv
    return out


def holm_bonferroni(p_values: Sequence[float | None]) -> list[float | None]:
    """Holm-Bonferroni step-down family-wise error rate adjusted p-values preserving None positions."""
    valid = [(idx, float(p)) for idx, p in enumerate(p_values) if p is not None and math.isfinite(float(p))]
    out: list[float | None] = [None] * len(p_values)
    m = len(valid)
    if m == 0:
        return out
    valid.sort(key=lambda kv: kv[1])
    running_max = 0.0
    for pos, (orig_idx, p) in enumerate(valid):
        adj = min(1.0, max(running_max, p * (m - pos)))
        running_max = adj
        out[orig_idx] = adj
    return out


def summarize_group(values: Sequence[float], *, seed: int = 0) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    ci_lo, ci_hi = bootstrap_ci(arr, stat_fn="mean", seed=seed)
    return {
        "n": int(n),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
    }


def unpaired_comparison(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_permutations: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Two-sample Mann-Whitney U, permutation mean-difference test, bootstrap CI, Cliff's delta, Hedges' g."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return {"applicable": False, "n_a": na, "n_b": nb}

    mean_diff = float(a.mean() - b.mean())
    median_diff = float(np.median(a) - np.median(b))
    delta = cliffs_delta(a, b)
    g = hedges_g(a, b)

    mw_stat, mw_p = stats.mannwhitneyu(a, b, alternative="two-sided")

    # Seeded two-sided permutation test for difference in means
    rng = np.random.default_rng(seed)
    pooled = np.concatenate([a, b])
    obs_abs = abs(mean_diff)
    ge_cnt = 0
    for _ in range(n_permutations):
        perm = rng.permutation(pooled)
        d = abs(float(perm[:na].mean() - perm[na:].mean()))
        if d >= obs_abs - 1e-12:
            ge_cnt += 1
    perm_p = float((ge_cnt + 1) / (n_permutations + 1))

    # Bootstrap CI on mean difference (a - b)
    ia = rng.integers(0, na, size=(2000, na))
    ib = rng.integers(0, nb, size=(2000, nb))
    diffs = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    ci_lo = float(np.quantile(diffs, 0.025))
    ci_hi = float(np.quantile(diffs, 0.975))

    return {
        "applicable": True,
        "test_mode": "unpaired",
        "n_a": int(na),
        "n_b": int(nb),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "diff_ci95_low": ci_lo,
        "diff_ci95_high": ci_hi,
        "cliffs_delta": delta,
        "hedges_g": g,
        "mannwhitney_u": float(mw_stat),
        "mannwhitney_p": float(mw_p),
        "perm_p": perm_p,
        "primary_p": perm_p,
    }


def paired_comparison(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_permutations: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank, paired sign-flip permutation test, bootstrap CI, and Cohen's d_z."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    n = len(a)
    if n == 0 or len(b) != n:
        return {"applicable": False, "n_pairs": 0}

    diffs = a - b
    mean_diff = float(diffs.mean())
    median_diff = float(np.median(diffs))
    ci_lo, ci_hi = bootstrap_ci(diffs, stat_fn="mean", seed=seed)
    sd_diff = float(diffs.std(ddof=1)) if n > 1 else 0.0
    cohen_dz = (mean_diff / sd_diff) if sd_diff > 1e-15 else (0.0 if abs(mean_diff) <= 1e-15 else None)
    delta = cliffs_delta(a, b)

    nonzero = diffs[np.abs(diffs) > 1e-15]
    if len(nonzero) == 0:
        wilcoxon_stat: float | None = 0.0
        wilcoxon_p: float | None = 1.0
    else:
        w_res = stats.wilcoxon(nonzero, alternative="two-sided")
        wilcoxon_stat = float(w_res.statistic)
        wilcoxon_p = float(w_res.pvalue)

    # Exact sign-flip permutation when n <= 12, else deterministic Monte Carlo sign flips
    obs_abs = abs(mean_diff)
    if n <= 12:
        total_flips = 1 << n
        ge_cnt = 0
        for bits in range(total_flips):
            signs = np.array([1.0 if ((bits >> k) & 1) else -1.0 for k in range(n)], dtype=np.float64)
            if abs(float(np.mean(diffs * signs))) >= obs_abs - 1e-12:
                ge_cnt += 1
        perm_p = float(ge_cnt / total_flips)
    else:
        rng = np.random.default_rng(seed)
        signs_mat = rng.choice(np.array([-1.0, 1.0]), size=(n_permutations, n))
        perm_means = np.abs((signs_mat * diffs[None, :]).mean(axis=1))
        perm_p = float((int(np.sum(perm_means >= obs_abs - 1e-12)) + 1) / (n_permutations + 1))

    return {
        "applicable": True,
        "test_mode": "paired",
        "n_pairs": int(n),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": mean_diff,
        "median_diff": median_diff,
        "diff_ci95_low": ci_lo,
        "diff_ci95_high": ci_hi,
        "cliffs_delta": delta,
        "cohens_dz": cohen_dz,
        "wilcoxon_stat": wilcoxon_stat,
        "wilcoxon_p": wilcoxon_p,
        "perm_p": perm_p,
        "primary_p": perm_p,
    }


def _render_markdown_summary(report: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# ScaleMAS Statistical Comparison (`group_by={report['group_by']}`)",
        "",
        f"- Total runs analyzed: **{report['num_runs']}**",
        f"- Groups ({len(report['groups'])}): `{', '.join(report['groups'])}`",
        f"- Pairing keys: `{', '.join(report['pair_on']) if report['pair_on'] else 'unpaired'}`",
        "",
        "## Group Summaries (Mean [95% Bootstrap CI])",
        "",
    ]
    groups = report["groups"]
    header = "| Metric | " + " | ".join(groups) + " | Kruskal-Wallis p |"
    sep = "|---|" + "|".join(["---"] * len(groups)) + "|---|"
    lines.extend([header, sep])

    for metric, mdata in report["metrics"].items():
        cells = [f"`{metric}`"]
        for g in groups:
            gs = mdata["group_summaries"].get(g)
            if not gs or gs["n"] == 0 or gs["mean"] is None:
                cells.append("—")
            else:
                cells.append(f"{gs['mean']:.3f} [{gs['ci95_low']:.3f}, {gs['ci95_high']:.3f}] (n={gs['n']})")
        kw = mdata.get("kruskal_wallis") or {}
        kw_p = kw.get("p_value")
        cells.append(f"{kw_p:.4g}" if kw_p is not None else "—")
        lines.append("| " + " | ".join(cells) + " |")

    if report["pairwise_tests"]:
        lines.extend(
            [
                "",
                "## Pairwise Comparisons (FDR & Holm Adjusted)",
                "",
                "| Metric | Group A vs B | Mode | Diff (A - B) | 95% CI | Cliff's δ | Raw p | BH q | Holm p |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
        )
        for row in report["pairwise_tests"]:
            p_raw = f"{row['primary_p']:.4g}" if row.get("primary_p") is not None else "—"
            q_bh = f"{row['bh_fdr_q']:.4g}" if row.get("bh_fdr_q") is not None else "—"
            p_holm = f"{row['holm_p']:.4g}" if row.get("holm_p") is not None else "—"
            lines.append(
                f"| `{row['metric']}` | `{row['group_a']}` vs `{row['group_b']}` | {row['test_mode']} | "
                f"{row['mean_diff']:+.4f} | [{row['diff_ci95_low']:+.4f}, {row['diff_ci95_high']:+.4f}] | "
                f"{row['cliffs_delta']:+.3f} | {p_raw} | {q_bh} | {p_holm} |"
            )

    if report.get("scaling_trends"):
        lines.extend(
            [
                "",
                "## Team-Size Scaling Trends (Metric vs. N)",
                "",
                "| Metric | n | Spearman ρ | Spearman p | Kendall τ | Kendall p |",
                "|---|---|---|---|---|---|",
            ]
        )
        for metric, tr in report["scaling_trends"].items():
            lines.append(
                f"| `{metric}` | {tr['n']} | {tr['spearman_rho']:+.3f} | {tr['spearman_p']:.4g} | "
                f"{tr['kendall_tau']:+.3f} | {tr['kendall_p']:.4g} |"
            )

    return "\n".join(lines) + "\n"


def _write_csv_atomic(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        write_text_atomic(path, "")
        return
    fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for r in rows:
        writer.writerow(r)
    write_text_atomic(path, buf.getvalue())


def compare_runs(
    runs_root: Path | str | Sequence[Path | str],
    *,
    group_by: str = "ranker",
    pair_on: Sequence[str] = ("benchmark", "task_id", "num_agents", "substrate_mode", "schedule_mode", "seed"),
    metrics: Sequence[str] = DEFAULT_COMPARISON_METRICS,
    recompute_analysis: bool = False,
    out_dir: Path | str | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Compile run diagnostics and run paired/unpaired/omnibus/trend statistical tests with FDR control."""
    if isinstance(runs_root, (str, Path)):
        run_dirs = discover_run_dirs(runs_root)
    else:
        run_dirs = []
        for item in runs_root:
            run_dirs.extend(discover_run_dirs(item))
    if not run_dirs:
        raise FileNotFoundError(f"No ScaleMAS run directories found under {runs_root!r}.")

    rows: list[dict[str, Any]] = []
    for rdir in run_dirs:
        analysis_path = rdir / "network" / "analysis.json"
        if analysis_path.exists() and not recompute_analysis:
            analysis = read_json_strict(analysis_path)
        else:
            analysis = analyze_run(rdir, save=True, seed=seed)
        rows.append(flatten_analysis_record(analysis))

    # Active grouping keys
    def _group_label(row: dict[str, Any]) -> str:
        if group_by not in row:
            raise ValueError(f"Unknown group_by column {group_by!r}. Available: {sorted(row.keys())}")
        return str(row[group_by])

    effective_pair_on = tuple(k for k in pair_on if k != group_by and k in rows[0])
    groups = sorted({_group_label(r) for r in rows}, key=lambda s: (int(s) if s.isdigit() else 10**9, s))

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[_group_label(r)].append(r)

    metrics_out: dict[str, Any] = {}
    pairwise_records: list[dict[str, Any]] = []
    scaling_trends: dict[str, Any] = {}

    for m_idx, metric in enumerate(metrics):
        # Skip metrics that are None across all runs
        all_vals = [(r, r.get(metric)) for r in rows if r.get(metric) is not None]
        if not all_vals:
            continue

        group_summaries: dict[str, Any] = {}
        nonempty_arrays: list[np.ndarray] = []
        for g in groups:
            g_vals = [float(r[metric]) for r in by_group[g] if r.get(metric) is not None]
            group_summaries[g] = summarize_group(g_vals, seed=seed + m_idx)
            if g_vals:
                nonempty_arrays.append(np.asarray(g_vals, dtype=np.float64))

        # Omnibus Kruskal-Wallis across groups
        kw_block: dict[str, Any] | None = None
        if len(nonempty_arrays) >= 2 and all(len(a) >= 1 for a in nonempty_arrays):
            all_concat = np.concatenate(nonempty_arrays)
            if float(np.std(all_concat)) <= 1e-15:
                kw_block = {"statistic": 0.0, "p_value": 1.0, "num_groups": len(nonempty_arrays)}
            else:
                h_stat, h_p = stats.kruskal(*nonempty_arrays)
                kw_block = {
                    "statistic": float(h_stat),
                    "p_value": float(h_p),
                    "num_groups": len(nonempty_arrays),
                }

        # Pairwise comparisons (paired if >= 2 matched pairs exist, else unpaired)
        for g_a, g_b in itertools.combinations(groups, 2):
            rows_a = [r for r in by_group[g_a] if r.get(metric) is not None]
            rows_b = [r for r in by_group[g_b] if r.get(metric) is not None]
            if not rows_a or not rows_b:
                continue

            comp: dict[str, Any]
            if effective_pair_on:
                map_a = {tuple(r.get(k) for k in effective_pair_on): float(r[metric]) for r in rows_a}
                map_b = {tuple(r.get(k) for k in effective_pair_on): float(r[metric]) for r in rows_b}
                shared_keys = sorted(set(map_a.keys()) & set(map_b.keys()))
                if len(shared_keys) >= 2:
                    comp = paired_comparison(
                        [map_a[k] for k in shared_keys],
                        [map_b[k] for k in shared_keys],
                        seed=seed + m_idx,
                    )
                else:
                    comp = unpaired_comparison(
                        [float(r[metric]) for r in rows_a],
                        [float(r[metric]) for r in rows_b],
                        seed=seed + m_idx,
                    )
            else:
                comp = unpaired_comparison(
                    [float(r[metric]) for r in rows_a],
                    [float(r[metric]) for r in rows_b],
                    seed=seed + m_idx,
                )

            if comp.get("applicable"):
                pairwise_records.append(
                    {
                        "metric": metric,
                        "group_a": g_a,
                        "group_b": g_b,
                        **comp,
                    }
                )

        # Team-size scaling trend test (metric vs num_agents) when >= 2 distinct N values exist
        ns_arr = np.array([float(r["num_agents"]) for r, _ in all_vals], dtype=np.float64)
        ys_arr = np.array([float(v) for _, v in all_vals], dtype=np.float64)
        if len(set(ns_arr.tolist())) >= 2 and len(ys_arr) >= 3 and float(np.std(ys_arr)) > 1e-15:
            sp = stats.spearmanr(ns_arr, ys_arr)
            kt = stats.kendalltau(ns_arr, ys_arr)
            if math.isfinite(float(sp.statistic)) and math.isfinite(float(kt.statistic)):
                scaling_trends[metric] = {
                    "n": len(ys_arr),
                    "distinct_n_values": sorted(int(x) for x in set(ns_arr.tolist())),
                    "spearman_rho": float(sp.statistic),
                    "spearman_p": float(sp.pvalue),
                    "kendall_tau": float(kt.statistic),
                    "kendall_p": float(kt.pvalue),
                }

        metrics_out[metric] = {
            "group_summaries": group_summaries,
            "kruskal_wallis": kw_block,
        }

    # Apply Benjamini-Hochberg FDR and Holm-Bonferroni across all pairwise tests
    raw_ps = [r.get("primary_p") for r in pairwise_records]
    bh_qs = benjamini_hochberg(raw_ps)
    holm_ps = holm_bonferroni(raw_ps)
    for rec, qv, hp in zip(pairwise_records, bh_qs, holm_ps):
        rec["bh_fdr_q"] = qv
        rec["holm_p"] = hp

    report: dict[str, Any] = {
        "num_runs": len(rows),
        "group_by": group_by,
        "pair_on": list(effective_pair_on),
        "groups": groups,
        "runs_table": rows,
        "metrics": metrics_out,
        "pairwise_tests": pairwise_records,
        "scaling_trends": scaling_trends,
    }

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out_path / "comparison_report.json", report, indent=2, sort_keys=False)
        _write_csv_atomic(out_path / "runs_table.csv", rows)
        _write_csv_atomic(out_path / "pairwise_tests.csv", pairwise_records)
        write_text_atomic(out_path / "summary.md", _render_markdown_summary(report))

    return report
