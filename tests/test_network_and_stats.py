"""Unit and end-to-end tests for STAT 236 network topology, spectral/topic methods, tests, and comparisons."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse

from swarm.cli import main as cli_main
from analysis.compare import (
    benjamini_hochberg,
    bootstrap_ci,
    cliffs_delta,
    hedges_g,
    holm_bonferroni,
    paired_comparison,
    unpaired_comparison,
)
from analysis.network import (
    adjusted_rand_index,
    compute_modularity,
    compute_pagerank,
    concentration_metrics,
    cycle_count_gof_test,
    delve_by_agent_test,
    fit_score_and_mixed_score,
    fit_topic_score,
    higher_criticism_anomaly_test,
    normalized_mutual_info,
)


def test_concentration_metrics_and_pagerank_exactness() -> None:
    # Perfectly uniform -> Gini = 0, HHI = 1/n, normalized entropy = 1
    u = concentration_metrics([5.0, 5.0, 5.0, 5.0])
    assert math.isclose(u["gini"], 0.0, abs_tol=1e-12)
    assert math.isclose(u["hhi"], 0.25, abs_tol=1e-12)
    assert math.isclose(u["effective_count"], 4.0, abs_tol=1e-12)
    assert math.isclose(u["normalized_entropy"], 1.0, abs_tol=1e-12)

    # Pure hub collapse -> single node captures 100%
    h = concentration_metrics([100.0, 0.0, 0.0, 0.0])
    assert math.isclose(h["gini"], 0.75, abs_tol=1e-12)
    assert math.isclose(h["hhi"], 1.0, abs_tol=1e-12)
    assert math.isclose(h["top1_share"], 1.0, abs_tol=1e-12)
    assert math.isclose(h["normalized_entropy"], 0.0, abs_tol=1e-12)

    # Directed star DAG: nodes 1..5 all cite root node 0 -> node 0 has highest PageRank
    rows = [1, 2, 3, 4, 5]
    cols = [0, 0, 0, 0, 0]
    A = sparse.csr_matrix((np.ones(5), (rows, cols)), shape=(6, 6))
    pr = compute_pagerank(A, damping=0.85)
    assert math.isclose(float(pr.sum()), 1.0, rel_tol=1e-9)
    assert int(np.argmax(pr)) == 0
    assert pr[0] > 3.0 * pr[1]


def test_score_mixed_score_modularity_and_cycle_gof_on_planted_sbm() -> None:
    """SCORE recovers a 2-community degree-corrected SBM and Q_n rejects H_0: K=1 cleanly."""
    rng = np.random.default_rng(42)
    n_per_block = 20
    n = 2 * n_per_block
    truth = np.array([0] * n_per_block + [1] * n_per_block, dtype=np.int64)
    theta = rng.uniform(0.6, 1.4, size=n)

    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            p_base = 0.55 if truth[i] == truth[j] else 0.04
            p = min(0.95, p_base * theta[i] * theta[j])
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    A_sp = sparse.csr_matrix(A)

    res = fit_score_and_mixed_score(A_sp, num_communities=2, seed=0)
    assert res["fitted"] is True
    assert res["lcc_size"] == n
    nmi = normalized_mutual_info(truth, res["labels"])
    ari = adjusted_rand_index(truth, res["labels"])
    assert nmi > 0.85
    assert ari > 0.85
    assert res["modularity"] > 0.35
    assert compute_modularity(A_sp, truth) > 0.35

    # Signed-Quadrilateral Q_n strongly rejects H_0: K=1 on the planted 2-block SBM
    gof_sbm = cycle_count_gof_test(A_sp)
    assert gof_sbm["applicable"] is True
    assert gof_sbm["q_stat"] is not None and gof_sbm["q_stat"] > 4.0
    assert gof_sbm["q_p_value"] is not None and gof_sbm["q_p_value"] < 1e-4

    # Under homogeneous Erdos-Renyi K=1 null, Q_n is small (not wildly inflated)
    A_er = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.25:
                A_er[i, j] = A_er[j, i] = 1.0
    gof_er = cycle_count_gof_test(sparse.csr_matrix(A_er))
    assert gof_er["applicable"] is True
    assert gof_er["q_stat"] is not None and abs(gof_er["q_stat"]) < 3.0


def test_topic_score_recovers_planted_topics_and_delve_detects_agents_who_write_differently() -> None:
    """Topic-SCORE separates 3 planted topics on a connected corpus; DELVE by agent rejects only when agents differ."""
    vocab_groups = [
        ["orbital", "telemetry", "sensor", "beacon", "wavelength", "calibrator"],
        ["procurement", "invoice", "ledger", "vendor", "tariff", "shipment"],
        ["clinical", "biomarker", "dosage", "cohort", "assay", "pathology"],
    ]
    rng = np.random.default_rng(7)
    texts: list[str] = []
    truth: list[int] = []
    for k, words in enumerate(vocab_groups):
        for _ in range(10):
            sample = rng.choice(words, size=14, replace=True)
            texts.append(" ".join(sample.tolist()))
            truth.append(k)

    # Three vocabularies that share no word are three corpora, and Topic-SCORE needs a connected one.
    ts = fit_topic_score(texts, num_topics=3)
    assert ts["fitted"] is False
    assert ts["reason"] == "disconnected_corpus"
    assert ts["coverage"] < 0.5

    connected_texts = [f"audit report summary verified {t}" for t in texts]
    ts_conn = fit_topic_score(connected_texts, num_topics=3)
    assert ts_conn["fitted"] is True
    assert ts_conn["coverage"] == 1.0
    assert ts_conn["k"] == 3
    assert normalized_mutual_info(truth, ts_conn["hard_topics"]) > 0.85

    # DELVE with agents as groups. Six agents write from one vocabulary: no rejection.
    same = [" ".join(rng.choice(vocab_groups[0], size=14).tolist()) for _ in range(36)]
    authors = [f"agent_{i % 6}" for i in range(36)]
    null = delve_by_agent_test(same, authors)
    assert null["applicable"] is True
    assert null["psi"] < 3.0
    # Each agent favours two words of its own: rejection.
    differ = [" ".join(rng.choice(vocab_groups[0], size=14, p=np.roll([0.4, 0.4, 0.05, 0.05, 0.05, 0.05], i % 6)).tolist()) for i in range(36)]
    alt = delve_by_agent_test(differ, authors)
    assert alt["psi"] > 4.0 and alt["p_value"] < 1e-4
    # Agents on different sub-tasks differ in words but not in how they write, which strata remove.
    by_task = [texts[i] for i in range(30)]
    task_authors = [f"agent_{truth[i]}" for i in range(30)]
    assert delve_by_agent_test(by_task, task_authors)["psi"] > 4.0
    assert delve_by_agent_test(by_task, task_authors, strata=truth)["applicable"] is False


def test_higher_criticism_on_citations_given_showings() -> None:
    """HC rejects a common citation rate when some messages are cited far less than shown, and not otherwise."""
    rng = np.random.default_rng(3)
    shown = 5 + rng.integers(0, 40, size=300)

    def as_nodes(cited: np.ndarray) -> list[dict]:
        return [{"msg_id": i, "in_degree": int(cited[i]), "search_impressions": int(shown[i]), "visit_count": 0} for i in range(300)]

    null = higher_criticism_anomaly_test(as_nodes(rng.binomial(shown, 0.3)), n_null_sims=300, seed=0)
    assert null["applicable"] is True
    assert null["hc_null_p_value"] > 0.01
    assert null["num_tested"] == 300

    wrong = np.arange(300) < 30
    cited = rng.binomial(shown, np.where(wrong, 0.03, 0.3))
    alt = higher_criticism_anomaly_test(as_nodes(cited), n_null_sims=300, seed=0)
    assert alt["hc_null_p_value"] < 0.01
    assert alt["hc_star"] > alt["hc_95_critical"]
    flagged = set(alt["flagged_msg_ids"])
    assert len(flagged & set(range(30))) >= 20


def test_statistical_comparison_primitives_and_fdr() -> None:
    # Bootstrap CI brackets true mean
    lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], seed=0)
    assert lo < 3.0 < hi

    # Complete separation -> Cliff's delta = +1.0, large positive Hedges' g
    a = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    b = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert math.isclose(cliffs_delta(a, b), 1.0)
    g = hedges_g(a, b)
    assert g is not None and g > 4.0

    unp = unpaired_comparison(a, b, n_permutations=500, seed=0)
    assert unp["applicable"] is True
    assert unp["mannwhitney_p"] < 0.01
    assert unp["perm_p"] < 0.01

    prd = paired_comparison(a, b, n_permutations=500, seed=0)
    assert prd["applicable"] is True
    assert prd["n_pairs"] == 6
    assert prd["perm_p"] < 0.05
    assert prd["wilcoxon_p"] is not None and prd["wilcoxon_p"] < 0.05

    # Exact BH-FDR and Holm-Bonferroni monotonicity & None preservation
    raw_p = [0.001, 0.04, None, 0.20, 0.80]
    qs = benjamini_hochberg(raw_p)
    hs = holm_bonferroni(raw_p)
    assert qs[2] is None and hs[2] is None
    assert math.isclose(qs[0] or 0.0, 0.004)
    assert math.isclose(hs[0] or 0.0, 0.004)
    assert (qs[0] or 0.0) <= (qs[1] or 0.0) <= (qs[3] or 0.0) <= (qs[4] or 0.0)
    assert (hs[0] or 0.0) <= (hs[1] or 0.0) <= (hs[3] or 0.0) <= (hs[4] or 0.0)


def test_cli_mock_analyze_and_compare(tmp_path: Path, capsys) -> None:
    rc = cli_main(
        [
            "run",
            "--benchmark",
            "mock",
            "--task-id",
            "mock_0,mock_1",
            "--experiment",
            "cli_mock",
            "--runs-root",
            str(tmp_path),
            "--n",
            "6",
            "--ranker",
            "scalemas,bm25_only",
            "--seeds",
            "0,1",
            "--max-steps",
            "12",
            "--verify-replay",
            "--analyze",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    # Run `scalemas analyze` on one run dir
    sample_dir = tmp_path / "cli_mock" / "mock_mock_1_N6_shared_bm25_only_s0"
    rc_an = cli_main(["analyze", str(sample_dir)])
    assert rc_an == 0
    an_json = json.loads(capsys.readouterr().out)
    assert an_json["ranker"] == "bm25_only"
    assert an_json["graph_summary"]["replay_exact_match"] is True

    # Run `scalemas compare` across the experiment
    cmp_out = tmp_path / "cli_cmp"
    rc_cmp = cli_main(
        [
            "compare",
            str(tmp_path / "cli_mock"),
            "--group-by",
            "ranker",
            "--out-dir",
            str(cmp_out),
        ]
    )
    assert rc_cmp == 0
    cmp_json = json.loads(capsys.readouterr().out)
    assert cmp_json["num_runs"] == 8
    assert cmp_json["num_pairwise_tests"] > 0
    assert (cmp_out / "summary.md").exists()
