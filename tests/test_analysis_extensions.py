"""The tools beyond the brief's four: co-citation networks, SgnQ, SCORE+, text as node
attributes, and Higher Criticism when citations depend on place, question and each other."""

from __future__ import annotations

import itertools
import json
import types

import numpy as np
import pytest
from scipy import sparse, stats

from analysis import simulate as sim
from analysis.arrays import OP_PUBLISH, OP_SEARCH, RunArrays, choice_sets, cocitation, from_record, symmetrize
from analysis.hc import (
    binomial_pvalues,
    choice_hc_test,
    citation_hc_test,
    higher_criticism,
    innovated_pvalues,
    pc_adjusted_pvalues,
    pvalues_from_z,
)
from analysis.properties import (
    chosen_if_right,
    chosen_when_shown,
    citation_structure_test,
    echo,
    mistake_reproduction,
    position_propensities,
    shown_or_chosen,
    time_to_correction,
    who_does_what,
)
from analysis.report import report, summary
from analysis.score import clustering_error, membership_error, mixed_score, score, score_plus, score_with_attributes
from analysis.sgnq import sgnq_cocitation_test, sgnq_directed_test, sgnq_statistic, sgnq_test, signed_quadrilateral
from analysis.topic_score import topic_score


def _matrix(pairs: list[tuple[int, int]], n: int) -> sparse.csr_matrix:
    rows = [i for i, _ in pairs]
    cols = [j for _, j in pairs]
    return sparse.csr_matrix((np.ones(len(pairs), dtype=np.int8), (rows, cols)), shape=(n, n))


# ----- co-citation networks -----


def test_cocitation_counts_messages_by_a_third_agent() -> None:
    # Messages 0, 1, 2 by agents 0, 1, 2, then three citing messages by agents 2, 0, 1.
    author = np.array([0, 1, 2, 2, 0, 1])
    cites = _matrix([(3, 0), (3, 1), (4, 1), (4, 2), (5, 0), (5, 1)], 6)
    citee = cocitation(cites, author, 3)
    # Message 3 cites agents 0 and 1, message 4 cites 1 and 2, and message 5 cites agent 0 and its own author.
    assert citee.tolist() == [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    citer = cocitation(cites, author, 3, kind="citer")
    # Message 0 is cited by agents 2 and 1, message 1 by agents 2 and 0 (and its own author), message 2 by agent 0 alone.
    assert citer.tolist() == [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]]
    assert cocitation(cites, author, 3, min_weight=2).sum() == 0
    with pytest.raises(ValueError):
        cocitation(cites, author, 3, kind="both")


def _network_errors(seed: int, *, citing_sd: float, cited_sd: float) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n, K = 64, 4
    Pi = sim.random_memberships(n, K, rng)
    draw = sim.sample_citing_messages(
        Pi, 0.2 + 0.8 * np.eye(K), rng, n_messages=1000 * n, own_messages=300,
        reading=np.exp(rng.normal(0.0, citing_sd, size=n)), visibility=np.exp(rng.normal(0.0, cited_sd, size=n)),
    )
    nets = {
        "sum": symmetrize(draw["W"]),
        "co_cited": cocitation(draw["cites"], draw["author"], n),
        "co_citing": cocitation(draw["cites"], draw["author"], n, kind="citer"),
    }
    out = {}
    for name, net in nets.items():
        try:
            out[name] = membership_error(mixed_score(net, K).memberships, Pi)
        except ValueError:
            out[name] = 2.0
    return out


def test_each_cocitation_network_removes_one_spread_and_keeps_the_other() -> None:
    # Little noise. Agents who cite unequally: the co-cited network recovers pi, and W + W' and co-citing do not.
    citing = [_network_errors(seed, citing_sd=1.0, cited_sd=0.0) for seed in range(3)]
    assert np.median([e["co_cited"] for e in citing]) < 0.25
    assert np.median([e["sum"] for e in citing]) > 0.35 and np.median([e["co_citing"] for e in citing]) > 0.8
    # Agents who are cited unequally: the other way round.
    cited = [_network_errors(seed, citing_sd=0.0, cited_sd=1.0) for seed in range(3)]
    assert np.median([e["co_citing"] for e in cited]) < 0.25
    assert np.median([e["sum"] for e in cited]) > 0.35 and np.median([e["co_cited"] for e in cited]) > 0.8
    # With neither spread W + W' is the best of the three, since the co-citation networks square the contrast.
    even = _network_errors(0, citing_sd=0.0, cited_sd=0.0)
    assert even["sum"] < even["co_cited"] < 0.2 and even["sum"] < even["co_citing"] < 0.2


def test_sample_citing_messages_never_cites_the_author() -> None:
    rng = np.random.default_rng(1)
    Pi = sim.random_memberships(12, 2, rng)
    draw = sim.sample_citing_messages(Pi, np.eye(2) + 0.3, rng, n_messages=300, own_messages=5)
    assert draw["cites"].shape == (360, 360) and len(draw["author"]) == 360 and len(draw["domain"]) == 360
    assert np.diag(draw["W"]).sum() == 0 and draw["W"].sum() == draw["cites"].nnz
    coo = draw["cites"].tocoo()
    assert (coo.row >= 60).all() and (coo.col < 60).all()  # citing messages cite earlier ones only
    assert (draw["author"][coo.row] != draw["author"][coo.col]).all()
    # A message in a domain cites messages of that domain five times as often as of the other.
    same = draw["domain"][coo.row] == draw["domain"][coo.col]
    assert same.mean() > 0.6


# ----- choice sets -----


def test_choice_sets_take_the_latest_showing_before_each_publish() -> None:
    # Agent 0 writes message 0. Agent 1 is shown it twice, cites it in message 1, is shown it again, and writes message 2.
    run = RunArrays(
        n_agents=2,
        n_steps=6,
        author=np.array([0, 1, 1]),
        step=np.array([0, 3, 5]),
        cites=_matrix([(1, 0)], 3),
        shown_step=np.array([0, 1, 2, 3, 3, 5]),
        shown_agent=np.array([0, 1, 1, 1, 1, 1]),
        shown_msg=np.array([0, 0, 0, 1, 0, 2]),
        shown_op=np.array([OP_PUBLISH, OP_SEARCH, OP_SEARCH, OP_PUBLISH, OP_SEARCH, OP_PUBLISH]),
        shown_pos=np.array([0, 0, 3, 0, 5, 0]),
        shown_call=np.array([0, 1, 2, 3, 4, 5]),
    )
    cs = choice_sets(run)
    # One candidate per publish: message 0 for message 1 (latest place 3, cited) and for message 2 (place 5, not cited).
    assert cs.publish.tolist() == [1, 2] and cs.msg.tolist() == [0, 0]
    assert cs.cited.tolist() == [True, False] and cs.pos.tolist() == [3, 5]
    assert cs.last.tolist() == [True, True] and cs.covered == 1.0


def test_from_record_reads_place_and_operation() -> None:
    messages = [
        {"msg_id": 0, "author": 0, "step": 0, "sub_task": "a", "artifact": "b", "rationale": "c", "msg_refs": [], "resource_refs": []},
        {"msg_id": 1, "author": 1, "step": 2, "sub_task": "a", "artifact": "b", "rationale": "c", "msg_refs": [0], "resource_refs": []},
    ]
    exposures = types.SimpleNamespace(
        seq=np.array([4, 7, 9]), step=np.array([0, 1, 2]), agent=np.array([0, 1, 1]),
        op=np.array(["publish", "search", "publish"]), pos=np.array([0, 2, 0]), msg=np.array([0, 0, 1]),
    )
    record = types.SimpleNamespace(manifest={"config": {"num_agents": 2}}, ops=[], messages=messages, exposures=exposures, eval={})
    run = from_record(record)
    assert run.shown_pos.tolist() == [0, 2, 0] and run.shown_call.tolist() == [4, 7, 9]
    cs = choice_sets(run)
    assert cs.msg.tolist() == [0] and cs.pos.tolist() == [2] and cs.cited.tolist() == [True]


def test_scripted_store_records_places_and_plants_their_effect() -> None:
    run = sim.simulate_store(sim.StoreConfig(n_agents=64, n_steps=100, position_decay=0.7, seed=4))
    assert run.shown_pos is not None and run.shown_pos.max() == 7
    cs = choice_sets(run)
    assert cs.covered == 1.0
    assert not cs.cited[~cs.last].any()  # the scripted agent cites only from its latest search
    fit = position_propensities(cs)
    last = fit["levels"][:, 0] == 1
    by_place = fit["propensity"][last][np.argsort(fit["levels"][last][:, 2])]
    assert np.allclose(by_place[:5] / by_place[0], 0.7 ** np.arange(5), atol=0.1)
    with pytest.raises(ValueError):
        position_propensities(cs, method="each")


# ----- SgnQ -----


def test_signed_quadrilateral_matches_its_definition() -> None:
    rng = np.random.default_rng(0)
    for n in (5, 7):
        A = np.triu(rng.poisson(1.0, size=(n, n)).astype(float), 1)
        A = A + A.T
        eta = A.sum(axis=1) / np.sqrt(A.sum())
        At = A - np.outer(eta, eta)
        brute = sum(At[i, j] * At[j, k] * At[k, m] * At[m, i] for i, j, k, m in itertools.permutations(range(n), 4))
        Q, norm2 = signed_quadrilateral(A)
        assert Q == pytest.approx(brute, rel=1e-9) and norm2 == pytest.approx(eta @ eta)
        psi, _ = sgnq_statistic(A)
        assert psi == pytest.approx((Q - 2 * (norm2 - 1) ** 2) / np.sqrt(8 * (norm2 - 1) ** 4))


def test_sgnq_is_standard_normal_under_one_community_and_large_under_two() -> None:
    rng = np.random.default_rng(2)
    n = 300
    null, alt = [], []
    for _ in range(40):
        theta = rng.uniform(0.1, 0.4, size=n)
        A = sim.sample_dcmm(theta, np.ones((n, 1)), np.ones((1, 1)), rng)
        null.append(sgnq_test(A).psi)
        Pi = sim.random_memberships(n, 2, rng)
        alt.append(sgnq_test(sim.sample_dcmm(theta * 1.4, Pi, 0.3 + 0.7 * np.eye(2), rng)).psi)
    assert abs(np.mean(null)) < 0.6 and 0.6 < np.std(null) < 1.4
    assert np.mean(alt) > 3 and np.mean(np.array(alt) > 1.645) > 0.9
    with pytest.raises(ValueError):
        sgnq_test(np.array([[0.0, 1.0], [0.0, 0.0]]))


def test_sgnq_for_directed_citations_needs_its_simulated_null() -> None:
    # One community, agents cited very unequally: W + W' has rank two, so the normal p-value rejects.
    rng = np.random.default_rng(3)
    n = 32
    normal_on_sum, simulated = [], []
    for rep in range(12):
        visibility = np.exp(rng.normal(0.0, 1.0, size=n))
        draw = sim.sample_citing_messages(np.ones((n, 1)), np.ones((1, 1)), rng, n_messages=60 * n, visibility=visibility, own_messages=20)
        normal_on_sum.append(sgnq_test(symmetrize(draw["W"])).p_normal < 0.05)
        simulated.append(sgnq_directed_test(draw["W"], n_sim=60, seed=rep).p_value < 0.05)
    assert np.mean(normal_on_sum) > 0.7
    assert np.mean(simulated) < 0.3
    # Two communities are found by all three tests with a simulated null.
    Pi = sim.random_memberships(n, 2, rng, pure_share=1.0)
    draw = sim.sample_citing_messages(Pi, 0.2 + 0.8 * np.eye(2), rng, n_messages=60 * n, own_messages=20)
    assert sgnq_directed_test(draw["W"], n_sim=60).p_value < 0.05
    assert sgnq_cocitation_test(draw["cites"], draw["author"], n, n_sim=60).p_value < 0.05
    assert sgnq_cocitation_test(draw["cites"], draw["author"], n, kind="citer", n_sim=60).p_value < 0.05


# ----- which eigenvectors -----


def test_the_k_largest_eigenvalues_are_what_sixteen_agents_need() -> None:
    rng = np.random.default_rng(11)
    n, K = 16, 4
    by_rule: dict[str, list[float]] = {"absolute": [], "largest": []}
    for _ in range(30):
        Pi = sim.random_memberships(n, K, rng)
        P = 0.02 + 0.98 * np.eye(K)
        Om = sim.dcmm_mean(np.ones(n), Pi, P)
        np.fill_diagonal(Om, 0.0)
        A = sim.sample_dcmm(np.full(n, np.sqrt(200.0 / Om.sum(axis=1).mean())), Pi, P, rng, counts=True)
        for rule, errors in by_rule.items():
            try:
                errors.append(membership_error(mixed_score(A, K, eigen=rule).memberships, Pi))
            except ValueError:
                errors.append(np.nan)
    # Under the slides' rule a negative eigenvalue left by the missing diagonal takes the place of a domain.
    assert np.nanmean(by_rule["absolute"]) > 0.35
    assert not np.isnan(by_rule["largest"]).any() and np.mean(by_rule["largest"]) < 0.2


def test_the_slides_rule_is_needed_when_agents_cite_the_other_domain() -> None:
    rng = np.random.default_rng(12)
    n = 200
    Pi = sim.random_memberships(n, 2, rng, pure_share=1.0)
    A = sim.sample_dcmm(np.full(n, 0.25), Pi, np.array([[0.2, 1.0], [1.0, 0.2]]), rng)
    truth = Pi.argmax(axis=1)
    assert clustering_error(score(A, 2).labels, truth) < 0.1
    assert clustering_error(score(A, 2, eigen="largest").labels, truth) > 0.3
    with pytest.raises(ValueError):
        score(A, 2, eigen="smallest")


# ----- SCORE+ and SCORE with attributes -----


def test_score_plus_recovers_labels_and_may_keep_one_more_eigenvector() -> None:
    rng = np.random.default_rng(5)
    n, K = 300, 3
    Pi = sim.random_memberships(n, K, rng, pure_share=1.0)
    theta = rng.uniform(0.3, 1.0, size=n)
    A = sim.sample_dcmm(theta, Pi, 0.15 + 0.85 * np.eye(K), rng)
    fit = score_plus(A, K)
    assert clustering_error(fit.labels, Pi.argmax(axis=1)) < 0.05
    assert fit.eigenvectors.shape[1] in (K, K + 1) and fit.ratios.shape[1] == fit.eigenvectors.shape[1] - 1
    forced = score_plus(A, K, t=2.0)  # the weak-signal rule always fires
    assert forced.eigenvectors.shape[1] == K + 1


def test_score_with_attributes_uses_the_text_when_the_network_says_nothing() -> None:
    rng = np.random.default_rng(6)
    n, K = 60, 2
    Pi = sim.random_memberships(n, K, rng, pure_share=1.0)
    truth = Pi.argmax(axis=1)
    A = sim.sample_dcmm(np.full(n, 0.5), Pi, np.ones((K, K)), rng)  # no communities in the network
    topics = sim.random_topics(300, K, rng)
    X = sim.sample_topic_corpus(topics, Pi, np.full(n, 300), rng).astype(float)
    X = X / X.sum(axis=1, keepdims=True)
    assert clustering_error(score(A, K).labels, truth) > 0.25
    fit = score_with_attributes(A, X, K)
    assert clustering_error(fit.labels, truth) < 0.1
    assert fit.ratios.shape == (n, (K - 1) + K)
    with pytest.raises(ValueError):
        score_with_attributes(A, X[:-1], K)


# ----- Higher Criticism -----


def test_exact_binomial_pvalues_are_the_usual_tails() -> None:
    d, e = np.array([0.0, 2.0, 5.0]), np.array([4.0, 6.0, 5.0])
    upper = binomial_pvalues(d, e, 0.3, alternative="greater", conservative=True)
    lower = binomial_pvalues(d, e, 0.3, alternative="less", conservative=True)
    assert np.allclose(upper, stats.binom.sf(d - 1, e, 0.3)) and np.allclose(lower, stats.binom.cdf(d, e, 0.3))
    mid = binomial_pvalues(d, e, 0.3, alternative="greater")
    assert (mid <= upper).all() and np.allclose(mid, stats.binom.sf(d, e, 0.3) + 0.5 * stats.binom.pmf(d, e, 0.3))
    two = binomial_pvalues(d, e, 0.3, conservative=True)
    assert np.allclose(two, np.minimum(1.0, 2 * np.minimum(upper, lower)))


def test_citation_hc_with_strata_and_scale() -> None:
    rng = np.random.default_rng(7)
    M = 600
    e = rng.integers(8, 40, size=M)
    question = rng.integers(0, 6, size=M)
    by_question = np.array([0.08, 0.12, 0.2, 0.3, 0.4, 0.5])
    d = rng.binomial(e, by_question[question])
    assert citation_hc_test(d, e, n_null=200).p_value < 0.02  # one rate does not fit
    assert citation_hc_test(d, e, strata=question, n_null=200).p_value > 0.05
    scale = by_question[question] / by_question.max()
    with_scale = citation_hc_test(d, e, scale=scale, n_null=200)
    assert with_scale.p_value > 0.05 and np.allclose(with_scale.rates / scale, with_scale.rates[0] / scale[0])
    # A stratum in which nothing is cited cannot be tested and is left out.
    d2 = np.where(question == 0, 0, d)
    assert not np.isin(np.flatnonzero(question == 0), citation_hc_test(d2, e, strata=question, n_null=50).used).any()
    with pytest.raises(ValueError):
        citation_hc_test(d, e, scale=np.zeros(M))


def _choices(rng: np.random.Generator, n_messages: int = 300, n_sets: int = 900, k: int = 8, disliked: float = 0.0):
    appeal = np.ones(n_messages)
    appeal[: int(disliked * n_messages)] = 0.3
    sets, msgs, cited = [], [], []
    for s in range(n_sets):
        cand = rng.choice(n_messages, size=k, replace=False)
        keen = np.clip(0.3 * np.exp(rng.normal(0.0, 1.0)), 0.02, 0.9)  # publishes differ in how much they cite
        sets += [s] * k
        msgs += list(cand)
        cited += list(rng.random(k) < keen * appeal[cand])
    return np.array(sets), np.array(msgs), np.array(cited)


def test_choice_hc_test_holds_its_level_and_finds_disliked_messages() -> None:
    null_p, alt_p = [], []
    for seed in range(24):
        rng = np.random.default_rng(100 + seed)
        null_p.append(choice_hc_test(*_choices(rng), n_null=100, seed=seed).p_value)
        alt_p.append(choice_hc_test(*_choices(rng, disliked=0.1), n_null=100, seed=seed).p_value)
    assert np.mean(np.array(null_p) < 0.05) <= 0.25 and 0.3 < np.mean(null_p) < 0.7
    assert np.mean(np.array(alt_p) < 0.05) >= 0.9


def test_choice_hc_test_uses_the_weights_and_drops_sets_that_say_nothing() -> None:
    rng = np.random.default_rng(8)
    sets, msgs, cited = _choices(rng, n_sets=300)
    res = choice_hc_test(sets, msgs, cited, n_null=50)
    informative = np.array([0 < cited[sets == s].sum() < 8 for s in range(300)])
    assert res.n_sets == informative.sum() and res.n_rows == 8 * informative.sum()
    assert res.expected.sum() == pytest.approx(res.cited.sum())  # the number cited in each set is held fixed
    # A candidate with zero weight cannot be cited under the null, so it is not a candidate.
    weight = np.where(msgs % 2 == 0, 1.0, 0.0)
    halved = choice_hc_test(sets, msgs, cited & (msgs % 2 == 0), weight=weight, n_null=50)
    assert (halved.used % 2 == 0).all()
    with pytest.raises(ValueError):
        choice_hc_test(sets, msgs, np.zeros_like(cited), n_null=10)


def test_innovated_and_pc_adjusted_pvalues() -> None:
    rng = np.random.default_rng(9)
    p = 60
    Sigma = np.eye(p) + 0.4 * (np.eye(p, k=1) + np.eye(p, k=-1))
    Omega = np.linalg.inv(Sigma)
    x = rng.normal(size=(4000, p)) @ np.linalg.cholesky(Sigma).T
    z = stats.norm.isf(innovated_pvalues(x, Omega))
    assert abs(z.mean()) < 0.03 and abs(z.std() - 1.0) < 0.03
    # The innovated transform raises HC when a few coordinates are shifted (Lec 4, slide 14).
    shifted = x[:400].copy()
    shifted[:, [5, 20, 40]] += 2.5
    plain = np.mean([higher_criticism(pvalues_from_z(row, "greater")).hc for row in shifted])
    innovated = np.mean([higher_criticism(row).hc for row in innovated_pvalues(shifted, Omega)])
    assert innovated > plain + 0.5

    loading = rng.normal(size=p)
    low = 9.0 * np.outer(loading, loading) / (loading @ loading) + np.eye(p)
    y = rng.normal(size=(4000, p)) @ np.linalg.cholesky(low).T
    z = stats.norm.isf(pc_adjusted_pvalues(y, low, 1))
    assert abs(z.std() - 1.0) < 0.03
    assert abs(np.corrcoef(z[:, 0], z[:, 1])[0, 1]) < abs(np.corrcoef(y[:, 0], y[:, 1])[0, 1])


# ----- on the scripted store -----


def test_chosen_when_shown_allows_for_place() -> None:
    kwargs = dict(n_agents=48, n_steps=100, position_decay=0.7)
    ignoring, allowing = [], []
    for seed in range(6):
        run = sim.simulate_store(sim.StoreConfig(seed=seed, **kwargs))
        ignoring.append(chosen_when_shown(run, position=None, n_null=100, seed=seed)["test"].p_value)
        allowing.append(chosen_when_shown(run, n_null=100, seed=seed)["test"].p_value)
    assert np.mean(np.array(ignoring) < 0.05) >= 0.8  # place alone makes messages look preferred
    assert np.mean(np.array(allowing) < 0.05) <= 0.34
    found = []
    for seed in range(4):
        curated = sim.simulate_store(sim.StoreConfig(seed=seed, n_agents=64, n_steps=100, position_decay=0.8, cite_right=0.45, cite_wrong=0.1))
        res = chosen_when_shown(curated, n_null=100, seed=seed)
        assert res["covered"] == 1.0
        found.append(res["test"].p_value < 0.05)
        found.append(chosen_when_shown(curated, conditional=False, n_null=100, seed=seed)["test"].p_value < 0.05)
    assert np.mean(found) >= 0.75


def test_chosen_if_right_holds_place_fixed() -> None:
    null = sim.simulate_store(sim.StoreConfig(n_agents=64, n_steps=100, position_decay=0.8, seed=1))
    fit = chosen_if_right(null)
    assert abs(fit["right"]) < 3 * fit["right_se"] and fit["right_se"] < 0.2
    curated = sim.simulate_store(sim.StoreConfig(n_agents=64, n_steps=100, position_decay=0.8, cite_right=0.45, cite_wrong=0.15, seed=1))
    fit = chosen_if_right(curated)
    assert 1.0 < fit["right"] < 1.7 and fit["p_value"] < 1e-6  # planted between 1.16 and 1.53


def test_who_does_what_with_two_domains_and_sixteen_agents() -> None:
    rng = np.random.default_rng(0)
    Pi = sim.random_memberships(16, 2, rng)
    run = sim.simulate_store(sim.StoreConfig(n_agents=16, n_steps=200, n_domains=2, division="membership", memberships=Pi, seed=1))
    out = who_does_what(run, 2)
    for key in ("cited", "co_cited", "co_citing", "text"):
        assert out[key]["error"] < 0.3, key
    assert set(out["labels"]) >= {"score", "score_plus", "score_co_cited", "text", "score_with_text"}
    assert out["labels"]["score_with_text"]["error"] <= 0.2
    tests = citation_structure_test(run, n_sim=60)
    assert all(tests[k]["p_value"] < 0.05 for k in ("directed", "co_cited", "co_citing"))


def test_topic_score_can_merge_rare_words() -> None:
    rng = np.random.default_rng(10)
    A = sim.random_topics(400, 3, rng)
    W = sim.random_memberships(60, 3, rng)
    X = sim.sample_topic_corpus(A, W, rng.integers(200, 600, size=60), rng)
    plain = topic_score(X, 3)
    merged = topic_score(X, 3, merge_rare=0.05)
    assert len(merged.words) < len(plain.words)
    assert np.isnan(merged.topics).any(axis=1).sum() == 400 - len(merged.words)
    assert (np.nansum(merged.topics, axis=0) < 1.0).all()
    assert membership_error(merged.weights, W) < membership_error(plain.weights, W) + 0.05


# ----- one run, five properties -----


def test_report_covers_the_five_properties_and_is_json() -> None:
    rng = np.random.default_rng(0)
    Pi = sim.random_memberships(24, 4, rng)
    config = sim.StoreConfig(
        n_agents=24, n_steps=120, division="membership", memberships=Pi, releases=((0, 50),),
        cite_right=0.45, cite_wrong=0.15, position_decay=0.85, seed=2,
    )
    result = report(sim.simulate_store(config), n_null=100)
    assert set(result) == {"size", "curation", "division", "correction", "staleness", "independence"}
    assert json.loads(json.dumps(result)) == result

    def failures(tree: object) -> list[str]:
        if isinstance(tree, dict):
            own = [str(tree["failed"])] if isinstance(tree.get("failed"), str) else []
            return own + [f for v in tree.values() for f in failures(v)]
        if isinstance(tree, list):
            return [f for v in tree for f in failures(v)]
        return []

    assert failures(result) == []
    assert result["curation"]["right_chosen_when_shown"]["right"] > 0.8  # planted between 1.1 and 1.5
    assert result["division"]["who_does_what"]["memberships_against_shares"]["cited"]["error"] < 0.35
    assert result["staleness"]["releases"] == 1 and result["staleness"]["events"][0]["question"] == 0
    text = summary(result)
    assert "1. Curation" in text and "5. Independence" in text

    # A run whose task attaches no labels still gets what needs none, and the rest is marked as skipped.
    bare = sim.simulate_store(sim.StoreConfig(n_agents=12, n_steps=60, seed=1))
    bare = type(bare)(
        n_agents=bare.n_agents, n_steps=bare.n_steps, author=bare.author, step=bare.step, cites=bare.cites,
        shown_step=bare.shown_step, shown_agent=bare.shown_agent, shown_msg=bare.shown_msg, shown_op=bare.shown_op,
        shown_pos=bare.shown_pos, shown_call=bare.shown_call, words=bare.words,
    )
    result = report(bare, n_null=50)
    assert "skipped" in result["curation"]["right_chosen_when_shown"] and "skipped" in result["correction"]
    assert "p_value" in result["curation"]["any_message_preferred"] and "psi" in result["independence"]["writing"]



def _audit_like_record() -> types.SimpleNamespace:
    """Seven messages labelled as the contradiction audit labels them, with names, and unset where it cannot say."""

    def message(i: int, author: int, step: int, refs: list[int], **labels: object) -> dict:
        return {
            "msg_id": i, "author": author, "step": step, "sub_task": "a", "artifact": f"word{i}", "rationale": "c",
            "msg_refs": refs, "resource_refs": [f"Snippet<{i % 2}>"], "labels": labels,
        }

    messages = [
        message(0, 0, 0, [], question="pair_b", domain="numpy", claim="edit", right=False),
        message(1, 1, 1, [0], question="pair_b", domain="numpy", claim="edit", right=False),
        message(2, 2, 1, [], question=None, domain="mixed", claim=None, right=None),
        message(3, 0, 2, [2], question=None, domain=None, claim=None, right=None),
        message(4, 1, 3, [2], question="pair_a", domain="kubernetes", claim=None, right=None),
        message(5, 2, 4, [0], question="pair_b", domain="numpy", claim="report", right=True),
        message(6, 0, 5, [0], question="pair_b", domain="numpy", claim="report_edited", right=None),
    ]
    exposures = types.SimpleNamespace(
        seq=np.arange(9), step=np.array([0, 0, 1, 1, 2, 3, 3, 4, 5]), agent=np.array([0, 1, 1, 2, 0, 1, 2, 2, 0]),
        op=np.array(["publish", "search", "publish", "publish", "publish", "publish", "search", "publish", "publish"]),
        pos=np.array([0, 0, 0, 0, 0, 0, 1, 0, 0]), msg=np.array([0, 0, 1, 2, 3, 4, 0, 5, 6]),
    )
    evaluation = {"questions": ["pair_a", "pair_b"], "answers": [["exact", None], [None, "edited"], [None, None]], "right": [[1, 0], [0, 0], [0, 0]]}
    return types.SimpleNamespace(manifest={"config": {"num_agents": 3}}, ops=[], messages=messages, exposures=exposures, eval={"evaluation": evaluation})


def test_from_record_numbers_named_labels_and_marks_the_unjudged() -> None:
    run = from_record(_audit_like_record())
    # Questions are numbered in the order of the evaluation's columns, the rest in sorted order.
    assert run.question.tolist() == [1, 1, -1, -1, 0, 1, 1]
    assert run.domain.tolist() == [1, 1, -1, -1, 0, 1, 1]  # "mixed" is no one domain
    assert run.claim.tolist() == [0, 0, -1, -1, -1, 1, 2]
    assert run.truth["labels"]["question"] == ["pair_a", "pair_b"]
    assert run.truth["labels"]["claim"] == ["edit", "report", "report_edited", "exact", "edited"]
    assert run.answers.tolist() == [[3, -1], [-1, 4], [-1, -1]] and run.answer_right.tolist() == [[1, 0], [0, 0], [0, 0]]
    assert run.right.tolist() == [False, False, False, False, False, True, False]
    assert run.right_known.tolist() == run.judged().tolist() == [True, True, False, False, False, True, False]

    # A task that numbers its labels keeps its numbers, and all of its messages are judged.
    record = _audit_like_record()
    for i, m in enumerate(record.messages):
        m["labels"] = {"question": i % 2, "domain": 0, "claim": 2 - i % 2, "right": bool(i % 2)}
    record.eval = {}
    numbered = from_record(record)
    assert numbered.question.tolist() == [0, 1, 0, 1, 0, 1, 0] and numbered.claim.tolist() == [2, 1, 2, 1, 2, 1, 2]
    assert numbered.right_known is None and numbered.judged().all() and numbered.truth["labels"]["claim"] is None


def test_a_message_the_task_did_not_judge_is_not_a_mistake() -> None:
    run = from_record(_audit_like_record())
    judged = run.judged()
    args = (run.cites, run.question, run.claim, run.right, run.step)

    # Messages 0 and 1 are the mistakes, and 1 repeats 0. Message 6 cites 0 on the same question but was not judged.
    res = mistake_reproduction(*args, n_steps=run.n_steps, known=judged)
    assert res["n_wrong"] == 2 and res["R_all"] == 0.5
    assert mistake_reproduction(*args, n_steps=run.n_steps)["n_wrong"] == 3  # what counting the unjudged as wrong gives

    time, event, idx = time_to_correction(run.cites, run.question, run.right, run.step, n_steps=run.n_steps, known=judged)
    assert idx.tolist() == [0, 1] and event.tolist() == [True, False] and time[0] == 4

    # A message with a question and no claim asserts nothing, so it is not a claim of its own.
    assert sorted((int(r["question"]), int(r["claim"])) for r in echo(run)) == [(1, 0), (1, 1), (1, 2)]

    d, e = np.array([3.0, 0, 2, 0, 0, 0, 0]), np.array([6.0, 4, 5, 3, 3, 2, 1])
    assert shown_or_chosen(d, e, run.right, run.step, n_steps=run.n_steps, known=judged)["n_messages"] == 3

    result = report(run, n_null=20)
    assert json.loads(json.dumps(result)) == result
    assert result["size"]["share_judged"] == pytest.approx(3 / 7) and result["size"]["share_right"] == pytest.approx(1 / 3)
    assert result["correction"]["reproduction"]["n_wrong"] == 2

