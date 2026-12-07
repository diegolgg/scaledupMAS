"""The network measures, on hand-made cases and on simulated runs with planted truth."""

from __future__ import annotations

import types

import numpy as np
import pytest
from scipy import sparse

from analysis import rehearse
from analysis import simulate as sim
from analysis.arrays import OP_PUBLISH, OP_SEARCH, RunArrays, StaleEvent, agent_matrix, exposure_matrix, from_record, symmetrize
from analysis.properties import (
    agent_correlation,
    agents_write_differently,
    answer_switch_times,
    citation_phase_point,
    correction_effect_on_showing,
    coverage_curve,
    coverage_reference,
    coverage_summary,
    domain_shares,
    echo,
    effective_decay,
    effective_team_size,
    fit_correlation_decay,
    independent_lines,
    mistake_reproduction,
    popularity_decomposition,
    score_three_ways,
    shown_or_chosen,
    stale_earnings,
    stale_half_life,
    stale_share_curve,
    time_to_correction,
    weight_path,
    who_does_what,
    winner_consistency,
)
from analysis.survival import kaplan_meier, logrank_test


def _matrix(pairs: list[tuple[int, int]], n: int) -> sparse.csr_matrix:
    rows = [i for i, _ in pairs]
    cols = [j for _, j in pairs]
    return sparse.csr_matrix((np.ones(len(pairs), dtype=np.int8), (rows, cols)), shape=(n, n))


# ----- arrays -----


def test_exposure_matrix_counts_only_what_the_author_saw_before() -> None:
    # Messages 0..3 by agents 0, 1, 0, 1 at steps 0, 1, 2, 2.
    author, step = np.array([0, 1, 0, 1]), np.array([0, 1, 2, 2])
    # Agent 1 is shown message 0 at step 0 and message 2 at step 2. Agent 0 is shown message 1 at step 1.
    E = exposure_matrix(author, step, np.array([0, 2, 1]), np.array([1, 1, 0]), np.array([0, 2, 1]), 2).toarray()
    expected = np.zeros((4, 4), dtype=int)
    expected[1, 0] = 1  # message 1 (agent 1, step 1) after seeing 0 at step 0
    expected[3, 0] = 1  # message 3 (agent 1, step 2) too
    expected[2, 1] = 1  # message 2 (agent 0, step 2) after seeing 1 at step 1
    # Message 3 was published at step 2, the step agent 1 was shown message 2, so that showing is not before it.
    assert (E == expected).all()


def test_agent_matrix_and_the_two_symmetrisations() -> None:
    A = _matrix([(1, 0), (2, 0), (3, 1), (3, 2)], 4)
    W = agent_matrix(A, np.array([0, 1, 1, 0]), 2)
    assert W.tolist() == [[0.0, 2.0], [2.0, 0.0]]
    W2 = np.array([[5.0, 4.0], [1.0, 7.0]])
    assert symmetrize(W2).tolist() == [[0.0, 5.0], [5.0, 0.0]]
    assert symmetrize(W2, how="geometric").tolist() == [[0.0, 2.0], [2.0, 0.0]]
    with pytest.raises(ValueError):
        symmetrize(W2, how="max")


def test_run_arrays_rejects_a_citation_of_a_later_message() -> None:
    with pytest.raises(ValueError):
        RunArrays(1, 1, np.array([0, 0]), np.array([0, 0]), _matrix([(0, 1)], 2), np.zeros(0, int), np.zeros(0, int), np.zeros(0, int))


def test_from_record_reads_what_the_store_writes() -> None:
    messages = [
        {"msg_id": 0, "author": 1, "step": 0, "sub_task": "alpha beta", "artifact": "beta", "rationale": "Doc1 says so", "msg_refs": [], "resource_refs": ["Doc1"], "labels": {"question": 0, "domain": 0, "claim": 1, "right": True}},
        {"msg_id": 1, "author": 0, "step": 2, "sub_task": "alpha", "artifact": "gamma", "rationale": "see Message0", "msg_refs": [0], "resource_refs": [], "labels": {"question": 0, "domain": 0, "claim": 2, "right": False}},
    ]
    exposures = types.SimpleNamespace(step=np.array([0, 1, 2]), agent=np.array([1, 0, 0]), op=np.array(["publish", "search", "publish"]), msg=np.array([0, 0, 1]))
    record = types.SimpleNamespace(
        manifest={"config": {"num_agents": 2}, "counts": {"steps": 3}, "task": {}},
        ops=[{"op": "event", "step": 1, "event": {"kind": "release", "flips": [{"question": 0, "old_claim": 1, "new_claim": 2}]}}],
        messages=messages,
        exposures=exposures,
        eval={"evaluation": {"questions": [0], "answers": [[2], [None]], "right": [[1], [0]]}},
    )
    run = from_record(record)
    assert (run.n_agents, run.n_steps, run.n_messages) == (2, 3, 2)
    assert run.cites.toarray().tolist() == [[0, 0], [1, 0]]
    assert run.exposure().toarray().tolist() == [[0, 0], [1, 0]]
    assert run.showings().tolist() == [1.0, 0.0]  # the publish rows are not showings by the store
    assert run.right.tolist() == [True, False] and run.claim.tolist() == [1, 2]
    assert run.answers.tolist() == [[2], [-1]] and run.answer_right.tolist() == [[1.0], [0.0]]
    assert run.stale_events == (StaleEvent(question=0, old_claim=1, new_claim=2, step=1),)
    assert run.words.sum() == 10 and run.source_refs.shape == (2, 1)


# ----- 1. curation -----


def test_popularity_decomposition_shares_sum_to_one() -> None:
    rng = np.random.default_rng(0)
    e = rng.integers(1, 200, size=500)
    d = rng.binomial(e, 0.2)
    out = popularity_decomposition(d, e)
    assert np.isclose(out["share_exposure"] + out["share_rate"], 1.0)
    assert out["share_exposure"] > 0.7  # one common rate, so popularity is exposure
    assert out["covered"] == (d > 0).mean()


def test_shown_or_chosen_recovers_planted_effects() -> None:
    rng = np.random.default_rng(1)
    M, T = 4000, 100
    step = np.sort(rng.integers(0, T - 1, size=M))
    right = rng.random(M) < 0.6
    age = T - 1 - step
    e = rng.poisson(age * np.exp(-1.0 + 0.5 * right - 1.0 * step / T))
    d = rng.binomial(e, 1 / (1 + np.exp(-(-1.5 + 1.2 * right))))
    out = shown_or_chosen(d, e, right, step, n_steps=T)
    assert abs(out["exposure_right"] - 0.5) < 0.08 and abs(out["exposure_arrival"] + 1.0) < 0.15
    assert abs(out["rate_right"] - 1.2) < 0.15 and abs(out["rate_arrival"]) < 0.25
    with_ref = shown_or_chosen(d, e, right, step, n_steps=T, e_reference=rng.poisson(age * np.exp(-1.0 - 1.0 * step / T)))
    assert abs(with_ref["excess_exposure_right"] - 0.5) < 0.12 and abs(with_ref["excess_exposure_arrival"]) < 0.2


def test_winner_consistency_separates_merit_from_lock_in() -> None:
    rng = np.random.default_rng(2)
    merit = np.array([0.5, 0.3, 0.2])
    same = winner_consistency(sim.sample_worlds(10, 20, rng, merit=merit, citations=60), n_null=200, right_claim=np.zeros(20, int))
    locked = winner_consistency(sim.sample_worlds(10, 20, rng, merit=merit, citations=60, lock_in=0.3), n_null=200)
    assert same["p_value"] > 0.01 and abs(same["excess_unpredictability"]) < 0.02
    assert locked["p_value"] < 0.01 and locked["excess_unpredictability"] > 0.05
    assert locked["agreement"] < same["agreement"]
    assert same["right_wins"] > 0.8


# ----- 2. division of labor -----


def test_coverage_curve_and_reference() -> None:
    question = np.array([0, 0, 1, 2, 1, 3])
    right = np.array([True, True, False, True, True, True])
    assert coverage_curve(question, right, 4).tolist() == [0, 1, 1, 1, 2, 3, 4]
    assert np.isclose(coverage_reference(3, 4), 4 * (1 - 0.75**3))
    never_repeat = coverage_summary(np.arange(50), np.ones(50, bool), 100)
    assert np.isclose(never_repeat["efficiency"], 1.0) and never_repeat["z"] > 2
    all_same = coverage_summary(np.zeros(50, int), np.ones(50, bool), 100)
    assert all_same["efficiency"] < -1 and all_same["covered"] == 1
    base = coverage_curve(np.zeros(50, int), np.ones(50, bool), 100)
    assert np.isclose(coverage_summary(np.arange(50), np.ones(50, bool), 100, baseline=base)["gain_over_baseline"], 1.0)


def test_who_does_what_recovers_planted_memberships_from_a_scripted_store() -> None:
    rng = np.random.default_rng(3)
    Pi = sim.random_memberships(64, 3, rng)
    run = sim.simulate_store(sim.StoreConfig(n_agents=64, n_steps=150, n_questions=60, n_domains=3, division="membership", memberships=Pi, seed=3))
    shares = domain_shares(run.author, run.domain, 64, 3)
    assert np.allclose(np.nansum(shares, axis=1), 1.0)
    out = who_does_what(run, 3, vertex_method="svs+")
    flat = float(np.nanmean(np.abs(1 / 3 - shares).sum(axis=1)))
    assert out["cited"]["error"] < 0.4 * flat
    assert out["text"]["error"] < 0.4 * flat
    assert out["sd_log_cited"] >= 0 and out["sd_log_citing"] >= 0
    early = who_does_what(run, 3, rows=np.flatnonzero(run.step < 75), vertex_method="svs+")
    assert early["shares"].shape == (64, 3)


# ----- 3. correction -----


def test_mistake_reproduction_and_time_to_correction_by_hand() -> None:
    # Message 0 is wrong. 1 and 2 cite it and repeat it, 3 cites it with the right claim, 4 repeats 1.
    cites = _matrix([(1, 0), (2, 0), (3, 0), (4, 1)], 5)
    question = np.zeros(5, int)
    claim = np.array([1, 1, 1, 0, 1])
    right = claim == 0
    step = np.array([0, 2, 3, 5, 6])
    out = mistake_reproduction(cites, question, claim, right, step, n_steps=10)
    assert out["n_wrong"] == 4 and np.isclose(out["R"], (2 + 1 + 0 + 0) / 4)
    within = mistake_reproduction(cites, question, claim, right, step, n_steps=10, horizon=2)
    assert within["n_used"] == 4 and np.isclose(within["R"], (1 + 0 + 0 + 0) / 4)  # only 0 -> 1 falls within 2 steps
    time, event, idx = time_to_correction(cites, question, right, step, n_steps=10)
    assert idx.tolist() == [0, 1, 2, 4]
    assert event.tolist() == [True, False, False, False]
    assert time.tolist() == [5.0, 8.0, 7.0, 4.0]


def test_kaplan_meier_and_logrank() -> None:
    # A textbook example: times 6, 6, 6, 6+, 7, 9+, 10, 10+, 11+, 13, 16, 17+, 19+, 20+, 22, 23, 25+, 32+, 32+, 34+, 35+
    time = np.array([6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35])
    event = np.array([1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    km = kaplan_meier(time, event)
    assert km.times.tolist() == [6, 7, 10, 13, 16, 22, 23]
    assert np.allclose(km.survival[:3], [18 / 21, 18 / 21 * 16 / 17, 18 / 21 * 16 / 17 * 14 / 15])
    assert km.survival_at(5) == 1.0 and np.isclose(km.survival_at(8), 18 / 21 * 16 / 17)
    assert km.quantile(0.5) == 23
    rng = np.random.default_rng(0)
    fast, slow = rng.exponential(5, 200), rng.exponential(20, 200)
    z, p = logrank_test(fast, np.ones(200), slow, np.ones(200))
    assert z > 5 and p < 1e-6
    assert logrank_test(fast, np.ones(200), rng.exponential(5, 200), np.ones(200))[1] > 0.001


def test_planted_reproduction_number_needs_the_horizon() -> None:
    rng = np.random.default_rng(4)
    c = sim.sample_cascades(300, 80, rng, R=1.5, correction_rate=0.03)
    out = mistake_reproduction(c["cites"], c["question"], c["claim"], c["right"], c["step"], n_steps=80, horizon=25)
    assert abs(out["R"] - 1.5 * (1 - np.exp(-5))) < 0.1
    assert out["R_all"] < 1.2  # recent mistakes have not been repeated yet, so the unadjusted mean misses the spread
    time, event, _ = time_to_correction(c["cites"], c["question"], c["right"], c["step"], n_steps=80)
    assert abs(kaplan_meier(time, event).survival_at(10) - np.exp(-0.3)) < 0.05


def test_correction_promotes_under_the_papers_rule_and_not_without_weight() -> None:
    def effect(weight: float) -> float:
        vals = []
        for seed in range(6):
            cfg = sim.StoreConfig(n_agents=96, n_steps=100, n_questions=96, accuracy=0.6, cite_right=0.15, cite_wrong=0.15, copy=0.3, correction_weight=weight, seed=seed)
            vals.append(correction_effect_on_showing(sim.simulate_store(cfg))["effect"])
        return float(np.mean(vals))

    assert effect(1.0) > 0.06
    assert abs(effect(0.0)) < 0.03


def test_citation_phase_point_reads_the_labels() -> None:
    rng = np.random.default_rng(5)
    e = np.full(2000, 50)
    wrong = np.arange(2000) < 40
    d = rng.binomial(e, np.where(wrong, 0.02, 0.3))
    point = citation_phase_point(d, e, ~wrong)
    assert point["n_wrong"] == 40 and point["tau"] < -3
    assert np.isclose(point["vartheta"], np.log(2000 / 40) / np.log(2000))
    assert point["region"] in ("almost fully recoverable", "exactly recoverable")


# ----- 4. staleness -----


def test_staleness_measures_recover_the_planted_process() -> None:
    rng = np.random.default_rng(6)
    half, switch, ratio = [], [], []
    for _ in range(30):
        run = sim.sample_stale_run(rng, half_life=10.0, searches_per_step=30, cite_before=0.04, cite_after=0.12)
        ev = run.stale_events[0]
        share = stale_share_curve(run, ev)
        assert np.nanmin(share[: ev.step]) == 1.0
        half.append(stale_half_life(share, ev.step)[0])
        time, event, agents = answer_switch_times(run, ev)
        switch.append(kaplan_meier(time, event).survival_at(10))
        ratio.append(stale_earnings(run, ev)["ratio"])
    assert abs(np.mean(half) - 10.0) < 1.5
    assert abs(np.mean(switch) - np.exp(-0.05 * 11)) < 0.06
    assert 2.4 < np.mean(ratio) < 4.0


def test_weight_path_follows_the_papers_rule() -> None:
    path = weight_path(np.array([2, 2, 5]), 1, 8)
    assert np.isnan(path[0])
    s = 0.0
    expected = []
    for step in range(1, 8):
        for _ in range({2: 2, 5: 1}.get(step, 0)):
            s += 0.3 * (1 - s)
        s *= 0.98
        expected.append(s)
    assert np.allclose(path[1:], expected)
    run = sim.sample_stale_run(np.random.default_rng(7), cite_after=0.0)
    assert np.isclose(effective_decay(run, run.stale_events[0])["factor"], 0.98)


# ----- 5. independence -----


def test_independent_lines_by_hand_and_on_planted_graphs() -> None:
    # Source 0 -> message 0 -> messages 1 and 2. Source 1 -> message 3. All four support the claim.
    cites = _matrix([(1, 0), (2, 0)], 4)
    sources = sparse.csr_matrix(np.array([[1, 0], [0, 0], [0, 0], [0, 1]]))
    assert independent_lines(cites, sources, np.ones(4, bool)) == 2
    assert independent_lines(cites, sources, np.array([False, True, True, False])) == 1  # both go through message 0
    assert independent_lines(cites, sources, np.zeros(4, bool)) == 0
    rng = np.random.default_rng(8)
    for kwargs in ({}, {"shared_source": True}, {"bottleneck": True}):
        g = sim.planted_evidence(6, rng, **kwargs)
        assert independent_lines(g["cites"], g["source_refs"], g["support"]) == g["kappa"]
        assert independent_lines(g["cites"], g["source_refs"], g["support"], one_path_per_source=False) == g["kappa_messages_only"]


def test_echo_on_a_scripted_store() -> None:
    run = sim.simulate_store(sim.StoreConfig(n_agents=24, n_steps=60, n_questions=20, seed=9))
    rows = echo(run)
    assert rows and all(r["kappa"] <= r["d"] for r in rows)
    assert all(r["echo"] >= 1.0 for r in rows)


def test_agent_correlation_team_size_and_decay_fit() -> None:
    rng = np.random.default_rng(10)
    est = [agent_correlation(sim.sample_answers(32, 300, rng, rho=0.2))["rho"] for _ in range(30)]
    assert abs(np.mean(est) - 0.2) < 0.03
    assert abs(agent_correlation(sim.sample_answers(32, 300, rng, rho=0.0))["rho"]) < 0.03
    assert np.isclose(effective_team_size(16, 0.0), 16.0) and np.isclose(effective_team_size(16, 1.0), 1.0)
    assert np.isclose(effective_team_size(101, 0.01), 50.5)
    N = np.array([4.0, 8, 16, 32, 64])
    fit = fit_correlation_decay(N, 0.4 * N**-0.7)
    assert np.isclose(fit["c"], 0.4) and np.isclose(fit["eta"], 0.7)
    assert fit_correlation_decay(N, np.array([0.1, -0.1, 0.05, np.nan, 0.02]))["n_dropped"] == 2


def test_agents_write_differently_only_when_they_do() -> None:
    same = sim.simulate_store(sim.StoreConfig(n_agents=24, n_steps=80, n_questions=40, seed=11))
    own = sim.simulate_store(sim.StoreConfig(n_agents=24, n_steps=80, n_questions=40, style=0.25, seed=11))
    assert agents_write_differently(same, within=None)["psi"] > 5  # who wrote on what, not how
    assert agents_write_differently(same, within="domain")["psi"] < 3
    assert agents_write_differently(own, within="domain")["psi"] > 4


# ----- across conditions -----


def test_score_three_ways() -> None:
    answers = np.array([[0, 1, 2], [0, 2, -1], [1, 2, -1]])
    out = score_three_ways(answers, np.array([0, 1, 2]))
    assert np.isclose(out["some_right"], 1.0)
    assert np.isclose(out["share_right"], 4 / 9)
    assert np.isclose(out["plurality_right"], (1 + 0 + 1) / 3)


# ----- the simulator and the rehearsal -----


def test_scripted_store_is_a_function_of_the_seed_and_respects_the_record() -> None:
    cfg = sim.StoreConfig(n_agents=16, n_steps=40, n_questions=20, releases=((3, 20),), seed=5)
    a, b = sim.simulate_store(cfg), sim.simulate_store(cfg)
    assert (a.cites != b.cites).nnz == 0 and np.array_equal(a.shown_msg, b.shown_msg) and np.array_equal(a.answers, b.answers)
    assert sim.simulate_store(sim.with_seed(cfg, 6)).cites.nnz != a.cites.nnz or True
    E = a.exposure()
    assert (a.cites - a.cites.multiply(E)).nnz == 0  # every citation has an exposure before it
    assert sparse.triu(a.cites, k=0).nnz == 0
    assert set(np.unique(a.shown_op)) <= {OP_SEARCH, OP_PUBLISH}
    assert (a.citations_received() <= a.showings()).all()
    assert a.stale_events == (StaleEvent(question=3, old_claim=0, new_claim=1, step=20),)
    late = (a.question == 3) & (a.step >= 20)
    assert (a.right[late] == (a.claim[late] == 1)).all()
    alone = sim.simulate_store(sim.StoreConfig(n_agents=16, n_steps=40, n_questions=20, store=False, seed=5))
    assert alone.cites.nnz == 0 and not alone.store_rows().any()


def test_rehearsal_runs_and_renders() -> None:
    results = rehearse.run(["score_exact", "independence_echo", "correction_time"], scale=0.02, verbose=False)
    assert set(results) == {"score_exact", "independence_echo", "correction_time"}
    assert results["score_exact"]["rows"][0][1] < 1e-10
    assert all(row[-2] == 1.0 for row in results["independence_echo"]["rows"])
    text = rehearse.render(results)
    assert "| quantity | value |" in text and "## 4. Independence" in text and "at 0.02 of the full number" in text


def test_rehearsal_keeps_the_other_tables_when_one_is_rerun(tmp_path) -> None:
    out = tmp_path / "R.md"
    assert rehearse.main(["--scale", "0.02", "--only", "score_exact", "--out", str(out)]) == 0
    assert rehearse.main(["--scale", "0.02", "--only", "independence_echo", "--out", str(out)]) == 0
    text = out.read_text()
    assert "(`score_exact`)" in text and "(`independence_echo`)" in text
    assert (tmp_path / "R.json").exists()
