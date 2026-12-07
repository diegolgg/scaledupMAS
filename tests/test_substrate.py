"""Unit and invariant tests for the store, the BM25 index, and the rankers."""

from __future__ import annotations

import json
import math
import random
from collections import Counter

from scalemas.ranker import BM25Index, BM25OnlyRanker, RandomMatchingRanker, ScaleMASRanker, tokenize
from scalemas.substrate import Datastore, parse_message_address, rationale_mentions_ref


def _reference_bm25(docs: dict[int, str], query: str, k1: float = 1.5, b: float = 0.75) -> dict[int, float]:
    """The earlier implementation: a loop over every document, kept here as the reference for the index."""
    tf = {d: Counter(tokenize(t)) for d, t in docs.items()}
    dl = {d: sum(c.values()) for d, c in tf.items()}
    n = len(docs)
    avgdl = sum(dl.values()) / n
    q_tf = Counter(tokenize(query))
    df = {t: sum(1 for c in tf.values() if t in c) for t in q_tf}
    idf = {t: math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in q_tf if df[t] > 0}
    scores = {}
    for d in docs:
        denom_base = k1 * (1.0 - b + b * (dl[d] / avgdl))
        s = 0.0
        for t, qc in q_tf.items():
            f = tf[d].get(t, 0)
            if f > 0 and idf.get(t, 0.0) > 0.0:
                s += qc * idf[t] * (f * (k1 + 1.0)) / (f + denom_base)
        if s > 0.0:
            scores[d] = s
    return scores


def _publish(ds: Datastore, agent: str, sub: str, art: str, rat: str, refs: list[str], step: int = 0):
    return ds.publish(agent_id=agent, step=step, sub_task=sub, artifact=art, rationale=rat, refs=refs)


def test_parse_and_rationale_boundary_matching() -> None:
    assert parse_message_address("Message0") == 0
    assert parse_message_address("Message42") == 42
    assert parse_message_address("message42") is None
    assert parse_message_address("Doc12") is None
    # 'Message1' must not match 'Message10'
    assert rationale_mentions_ref("Used Message10 for evidence.", "Message1") is False
    assert rationale_mentions_ref("Used Message1 and Message10.", "Message1") is True
    assert rationale_mentions_ref("Built on (Message12), confirmed by Doc3.", "Message12") is True
    assert rationale_mentions_ref("Built on (Message12), confirmed by Doc3.", "Doc3") is True


def test_bm25_small_corpus_non_negative_and_exact_match() -> None:
    idx = BM25Index(k1=1.5, b=0.75)
    idx.add_document(0, "SymPy sets membership TypeError")
    scores_n1 = idx.score_all("SymPy TypeError")  # even with N = 1 (df = N), Lucene IDF stays positive
    assert 0 in scores_n1 and scores_n1[0] > 0.0
    idx.add_document(1, "Docker container lifecycle cleanup Ryuk")
    assert set(idx.score_all("SymPy TypeError")) == {0}
    assert idx.score_all("nonexistent_token_xyz") == {}


def test_inverted_index_scores_are_bit_identical_to_the_loop_over_every_document() -> None:
    rng = random.Random(7)
    vocab = [f"w{i}" for i in range(60)]
    docs = {d: " ".join(rng.choices(vocab, k=rng.randint(3, 25))) for d in range(300)}
    idx = BM25Index()
    for d, text in docs.items():
        idx.add_document(d, text)
    for _ in range(200):
        query = " ".join(rng.choices(vocab, k=rng.randint(1, 5)))
        assert idx.score_all(query) == _reference_bm25(docs, query)  # exact float equality, not approximate
    # A pool restricts document counts and lengths to its members (tasks use this for documents released so far)
    pool = list(range(0, 300, 3))
    sub = {d: docs[d] for d in pool}
    for _ in range(50):
        query = " ".join(rng.choices(vocab, k=3))
        assert idx.score_all(query, candidate_ids=pool) == _reference_bm25(sub, query)


def test_search_touches_only_messages_that_share_a_word_with_the_query() -> None:
    """Invariant 6: the cost of a search does not grow with messages that share no word with the query."""

    class CountingDict(dict):
        reads = 0

        def __getitem__(self, key):
            CountingDict.reads += 1
            return super().__getitem__(key)

    idx = BM25Index()
    for d in range(5000):
        idx.add_document(d, f"filler{d % 50} padding text")
    for d in range(5000, 5010):
        idx.add_document(d, "rare zirconium probe")
    idx._doc_len = CountingDict(idx._doc_len)  # the per-document lookup scoring makes
    scores = idx.score_all("zirconium")
    assert set(scores) == set(range(5000, 5010))
    assert CountingDict.reads == 10


def test_citation_weight_update_dedup_and_decay() -> None:
    ranker = ScaleMASRanker(alpha=0.3, gamma=0.98, s0=0.0)
    ds = Datastore(ranker=ranker)
    r0 = _publish(ds, "agent_0", "Found candidate A", "Candidate A matches clue 1.", "Initial finding.", [])
    assert r0.accepted and r0.message is not None and r0.message.msg_id == 0
    assert ranker.weight(0) == 0.0

    s1 = ds.search(agent_id="agent_1", step=0, query="Candidate A")
    assert s1.shown == (0,)
    # Citing Message0 twice in one message moves its weight once
    r1 = _publish(ds, "agent_1", "Verified candidate A", "Confirmed clue 2.", "Message0 gave clue 1.", ["Message0", "Message0"], step=1)
    assert r1.accepted and r1.message is not None and r1.message.msg_refs == (0,)
    assert math.isclose(ranker.weight(0), 0.3, rel_tol=1e-12)
    ds.end_step(1)
    assert math.isclose(ranker.weight(0), 0.3 * 0.98, rel_tol=1e-12)

    ds.visit(agent_id="agent_2", step=0, message_ids=["Message0"])
    assert _publish(ds, "agent_2", "Extended candidate A", "Confirmed clue 3.", "Extended Message0 with clue 3.", ["Message0"], step=2).accepted
    expected = (0.3 * 0.98) + 0.3 * (1.0 - 0.3 * 0.98)
    assert math.isclose(ranker.weight(0), expected, rel_tol=1e-12)


def test_self_citation_weight_toggle() -> None:
    ranker = ScaleMASRanker(alpha=0.3, gamma=0.98, allow_self_citation_weight=False)
    ds = Datastore(ranker=ranker)
    _publish(ds, "agent_0", "Step one", "Draft result", "Initial work.", [])
    res = _publish(ds, "agent_0", "Step two", "Refined result", "Refined Message0 with extra check.", ["Message0"], step=1)
    assert res.accepted  # an author may cite its own message: publishing showed it to the author
    assert ranker.weight(0) == 0.0


def test_weight_reorders_but_never_surfaces_irrelevant_and_ties_go_to_the_earlier_message() -> None:
    ranker = ScaleMASRanker(alpha=0.3, gamma=1.0)
    ds = Datastore(ranker=ranker, enforce_seen_refs=False)
    _publish(ds, "agent_0", "Checked mushroom zinc extraction", "Author candidate alpha", "First pass.", [])
    _publish(ds, "agent_1", "Checked mushroom zinc extraction", "Author candidate alpha", "First pass.", [])
    _publish(ds, "agent_2", "Quantum gravity tensor calculus", "Unrelated payload", "Off topic.", [])
    for k in range(3):
        _publish(ds, f"agent_{k}", f"Followup gravity {k}", "More unrelated text", "Builds on Message2 heavily.", ["Message2"], step=1)
    assert ranker.weight(2) > 0.65

    s = ds.search(agent_id="agent_3", step=0, query="mushroom zinc extraction")
    assert s.shown == (0, 1) and s.matches == 2  # the heavily cited Message2 has no matching word, so it never shows
    _publish(ds, "agent_3", "Confirmed alpha", "Yes alpha", "Message1 verified the extraction claim.", ["Message1"], step=2)
    s2 = ds.search(agent_id="agent_4", step=0, query="mushroom zinc extraction")
    assert s2.shown[0] == 1
    assert s2.w[0] > s2.w[1] and s2.rel[0] == s2.rel[1] == 1.0  # same relevance; the weight decides


def test_search_returns_k_shown_runners_up_and_aligned_scores() -> None:
    ds = Datastore(search_k=3, runners_up=2, enforce_seen_refs=False)
    for i in range(10):
        _publish(ds, f"agent_{i}", f"cobalt note {i}", "cobalt " * (1 + i % 3), "Observation.", [])
    s = ds.search(agent_id="agent_x", step=0, query="cobalt")
    assert len(s.shown) == 3 and len(s.runners_up) == 2 and s.matches == 10
    assert len(s.w) == len(s.rel) == 5
    scores = [w + r for w, r in zip(s.w, s.rel)]
    assert scores == sorted(scores, reverse=True)
    assert max(s.rel) == 1.0
    assert ds.seen_messages_of("agent_x") == frozenset(s.shown)  # runners-up are recorded, not shown


def test_write_validation_rules_and_atomic_rejection() -> None:
    def res_validator(agent_id: str, ref: str, seen: set[str], enforce_seen: bool) -> str | None:
        del agent_id
        if ref not in {"Doc0", "Doc1"}:
            return "unknown doc"
        if enforce_seen and ref not in seen:
            return "unseen doc"
        return None

    def quote_validator(agent_id: str, sub: str, art: str, rat: str, refs: tuple[str, ...]) -> str | None:
        del agent_id, sub, art
        if "Doc0" in refs and "EXACT_QUOTE" not in rat:
            return "missing verbatim quote for Doc0"
        return None

    ds = Datastore(max_message_tokens=20, max_refs=2, resource_validator=res_validator, publish_validator=quote_validator)
    ds.register_agent("agent_0", initial_resources={"Doc0"})
    ds.register_agent("agent_1")

    r_big = _publish(ds, "agent_0", " ".join(["word"] * 25), "payload", "Done.", [])
    assert not r_big.accepted and "tokens" in (r_big.error or "") and len(ds) == 0
    r_missing = _publish(ds, "agent_0", "Work", "Result", "Used Message0 for context.", ["Message0"])
    assert not r_missing.accepted and r_missing.offending_ref == "Message0" and len(ds) == 0
    r_quote = _publish(ds, "agent_0", "Digested Doc0", "Summary of Doc0", "Doc0 had useful info.", ["Doc0"])
    assert not r_quote.accepted and "verbatim" in (r_quote.error or "") and len(ds) == 0
    assert _publish(ds, "agent_0", "Digested Doc0", "Summary of Doc0", "Doc0 states EXACT_QUOTE clearly.", ["Doc0"]).accepted

    # agent_1 may not cite Message0 before it has been shown it
    r_unseen = _publish(ds, "agent_1", "Build on 0", "Next step", "Message0 gave the initial digest.", ["Message0"], step=1)
    assert not r_unseen.accepted and r_unseen.offending_ref == "Message0" and len(ds) == 1
    ds.visit(agent_id="agent_1", step=0, message_ids=["Message0"])
    r_no_mention = _publish(ds, "agent_1", "Build on 0", "Next step", "Built on earlier summary.", ["Message0"], step=1)
    assert not r_no_mention.accepted and r_no_mention.offending_ref == "Message0"
    assert not _publish(ds, "agent_1", "Build on 0", "Next step", "Message0", ["Message0"], step=1).accepted
    ds.record_seen_resources("agent_1", ["Doc0", "Doc1"])
    r_many = _publish(ds, "agent_1", "Combine", "All", "Message0, Doc0 (EXACT_QUOTE), and Doc1 combined.", ["Message0", "Doc0", "Doc1"], step=1)
    assert not r_many.accepted and "Too many refs" in (r_many.error or "") and len(ds) == 1


def test_render_hides_author_weight_and_labels_and_caps_recent_citers() -> None:
    ds = Datastore(max_citers_shown=8, visit_k=8, enforce_seen_refs=False, message_tagger=lambda m: {"secret_gold": True})
    _publish(ds, "agent_secret_0", "Root claim", "Key value 99", "Initial.", [])
    for k in range(1, 12):
        _publish(ds, f"agent_secret_{k}", f"Citer {k}", f"Val {k}", "Confirmed Message0 directly.", ["Message0"], step=k)
    s = ds.search(agent_id="agent_reader", step=0, query="Root claim")
    text = json.dumps(ds.render(s.shown))
    assert "agent_secret" not in text and "secret_gold" not in text and "weight" not in text
    root = next(x for x in ds.render(s.shown) if x["id"] == "Message0")
    assert root["referenced_by"] == [f"Message{k}" for k in range(4, 12)]  # the 8 most recent citers
    assert ds.message(0).labels == {"secret_gold": True}  # recorded, never rendered
    too_many = ds.visit(agent_id="agent_reader", step=0, message_ids=[f"Message{k}" for k in range(9)])
    assert too_many.error is not None and too_many.shown == ()


def test_visit_returns_in_request_order_dedups_and_reports_missing() -> None:
    ds = Datastore(enforce_seen_refs=False)
    for i in range(3):
        _publish(ds, "agent_0", f"note {i}", "x", "y", [])
    v = ds.visit(agent_id="agent_1", step=0, message_ids=["Message2", "Message0", "Message2", "Message7", "Doc3"])
    assert v.shown == (2, 0) and v.missing == ("Message7", "Doc3")
    assert ds.seen_messages_of("agent_1") == frozenset({0, 2})


def test_ablation_rankers_bm25_only_and_random_matching() -> None:
    bm25_r = BM25OnlyRanker(alpha=0.3, gamma=0.98)
    ds_b = Datastore(ranker=bm25_r, enforce_seen_refs=False)
    _publish(ds_b, "a0", "foo bar", "x", "init", [])
    _publish(ds_b, "a1", "foo bar", "x", "init", [])
    _publish(ds_b, "a2", "cite", "y", "Message1 confirmed", ["Message1"], step=1)
    assert bm25_r.weight(1) > 0.0  # weights are kept for the record
    assert ds_b.search(agent_id="a3", step=0, query="foo bar").shown[0] == 0  # but the order ignores them

    r1, r2 = RandomMatchingRanker(seed=123), RandomMatchingRanker(seed=123)
    for r in (r1, r2):
        r._w = [0.0] * 10
    rel = {i: 1.0 for i in range(10)}
    o1 = [m for m, _, _ in r1.order(rel, 10, query="q", search_seq=1)]
    o2 = [m for m, _, _ in r2.order(rel, 10, query="q", search_seq=1)]
    assert o1 == o2 and o1 != list(range(10))
