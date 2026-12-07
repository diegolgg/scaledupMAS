"""Simulated data with planted truth, on which every tool is rehearsed.

Two kinds of generator.

1. Direct draws from the model a tool assumes (a DCMM, a topic model, a rare/weak
   mixture, multinomial groups, a branching process of mistakes), where the truth is
   a parameter and recovery can be scored exactly.
2. ``simulate_store``, a small scripted swarm on a store with the paper's ranking
   rule. Its exposures and citations feed back on each other as in a real run, so it
   shows what a measure does when the tool's own model does not hold.

Everything is a function of the seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import sparse

from analysis.arrays import OP_PUBLISH, OP_SEARCH, RunArrays, StaleEvent

__all__ = [
    "StoreConfig",
    "dcmm_mean",
    "planted_evidence",
    "random_memberships",
    "random_topics",
    "sample_answers",
    "sample_cascades",
    "sample_citation_counts",
    "sample_citing_messages",
    "sample_dcmm",
    "sample_group_documents",
    "sample_rare_weak",
    "sample_shown_and_cited",
    "sample_stale_run",
    "sample_topic_corpus",
    "sample_worlds",
    "simulate_store",
]


# ---------------------------------------------------------------------------
# DCMM, with and without exposure
# ---------------------------------------------------------------------------


def random_memberships(n: int, K: int, rng: np.random.Generator, *, pure_share: float = 0.5, concentration: float = 1.0) -> np.ndarray:
    """Membership vectors with a share of pure nodes (at least one per community) and Dirichlet mixed nodes."""
    n_pure = max(K, int(round(pure_share * n)))
    n_pure = min(n_pure, n)
    Pi = np.zeros((n, K))
    Pi[np.arange(n_pure), np.arange(n_pure) % K] = 1.0
    if n > n_pure:
        Pi[n_pure:] = rng.dirichlet(np.full(K, concentration), size=n - n_pure)
    return Pi[rng.permutation(n)]


def dcmm_mean(theta: np.ndarray, Pi: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Omega = Theta Pi P Pi' Theta."""
    H = np.asarray(theta)[:, None] * np.asarray(Pi)
    return H @ np.asarray(P) @ H.T


def sample_dcmm(theta: np.ndarray, Pi: np.ndarray, P: np.ndarray, rng: np.random.Generator, *, counts: bool = False) -> np.ndarray:
    """A symmetric matrix with zero diagonal and mean Omega off it, Bernoulli or (``counts``) Poisson."""
    Om = dcmm_mean(theta, Pi, P)
    n = Om.shape[0]
    iu = np.triu_indices(n, k=1)
    if counts:
        draws = rng.poisson(Om[iu]).astype(np.float64)
    else:
        if Om[iu].max() > 1.0:
            raise ValueError("edge probabilities exceed one; lower theta or use counts=True")
        draws = (rng.random(iu[0].size) < Om[iu]).astype(np.float64)
    A = np.zeros((n, n))
    A[iu] = draws
    return A + A.T


def sample_shown_and_cited(
    Pi: np.ndarray,
    P: np.ndarray,
    rng: np.random.Generator,
    *,
    shows: float,
    cite: float,
    appeal: np.ndarray | None = None,
    reading: np.ndarray | None = None,
    visibility: np.ndarray | None = None,
    Q: np.ndarray | None = None,
    directed: bool = True,
) -> dict[str, np.ndarray]:
    """Agent-level exposures and citations in which what is shown and what is chosen are separate.

    Agent a is shown messages of agent b a Poisson number of times with mean

        shows * reading_a * visibility_b * (pi_a' Q pi_b),

    and cites each showing with probability cite * appeal_b * (pi_a' P pi_b). So
    ``visibility`` and ``Q`` are what search does and ``appeal`` and ``P`` what agents
    choose. With ``directed=False`` the pair (a, b) is drawn once with
    reading = visibility and appeal_a appeal_b in the choice, which is the symmetric
    multiplicative form the argument of section 2 is written for.

    Returns W (cited), E (shown), both directed counts, and the symmetrised W_bar, E_bar.
    """
    Pi = np.asarray(Pi, dtype=np.float64)
    n, K = Pi.shape
    appeal = np.ones(n) if appeal is None else np.asarray(appeal, dtype=np.float64)
    visibility = np.ones(n) if visibility is None else np.asarray(visibility, dtype=np.float64)
    reading = np.ones(n) if reading is None else np.asarray(reading, dtype=np.float64)
    Qm = np.ones((K, K)) if Q is None else np.asarray(Q, dtype=np.float64)
    match_shown = Pi @ Qm @ Pi.T
    match_chosen = Pi @ np.asarray(P, dtype=np.float64) @ Pi.T
    if directed:
        lam = shows * reading[:, None] * visibility[None, :] * match_shown
        prob = cite * appeal[None, :] * match_chosen
        np.fill_diagonal(lam, 0.0)
        if prob.max() > 1.0:
            raise ValueError("a citation probability exceeds one")
        E = rng.poisson(lam).astype(np.float64)
        W = rng.binomial(E.astype(np.int64), prob).astype(np.float64)
        return {"W": W, "E": E, "W_bar": W + W.T, "E_bar": E + E.T}
    lam = shows * visibility[:, None] * visibility[None, :] * match_shown
    prob = cite * appeal[:, None] * appeal[None, :] * match_chosen
    if prob.max() > 1.0:
        raise ValueError("a citation probability exceeds one")
    iu = np.triu_indices(n, k=1)
    e = rng.poisson(lam[iu])
    w = rng.binomial(e, prob[iu])
    E_bar, W_bar = np.zeros((n, n)), np.zeros((n, n))
    E_bar[iu], W_bar[iu] = e, w
    E_bar, W_bar = E_bar + E_bar.T, W_bar + W_bar.T
    return {"W": np.triu(W_bar), "E": np.triu(E_bar), "W_bar": W_bar, "E_bar": E_bar}


def sample_citing_messages(
    Pi: np.ndarray,
    P: np.ndarray,
    rng: np.random.Generator,
    *,
    n_messages: int,
    refs: float = 3.0,
    reading: np.ndarray | None = None,
    visibility: np.ndarray | None = None,
    own_messages: int = 20,
) -> dict[str, np.ndarray | sparse.csr_matrix]:
    """Citations as messages make them, for the co-citation networks.

    Every message is in one domain, drawn from its author's memberships, as a message
    of the store is on one question although its author may work on several. Each
    agent first has ``own_messages`` earlier messages. Then ``n_messages`` citing
    messages are written, each by an author a drawn in proportion to ``reading``. A
    citing message in domain g makes 1 + Poisson(refs - 1) citations, each of an
    earlier message j with chance proportional to visibility_a(j) P[g, g(j)], and a
    draw of the author's own message or of one already cited is dropped.

    Returns ``cites`` (messages x messages, the earlier ones first, agent b's at
    b * own_messages onwards), ``author``, ``domain`` (of every message) and the
    agent-level counts ``W``.
    """
    Pi = np.asarray(Pi, dtype=np.float64)
    P = np.asarray(P, dtype=np.float64)
    n, K = Pi.shape
    reading = np.ones(n) if reading is None else np.asarray(reading, dtype=np.float64)
    visibility = np.ones(n) if visibility is None else np.asarray(visibility, dtype=np.float64)

    def draw_domains(owners: np.ndarray) -> np.ndarray:
        cum = np.cumsum(Pi[owners], axis=1)
        return np.minimum((rng.random(len(owners))[:, None] > cum).sum(axis=1), K - 1)

    earlier_author = np.repeat(np.arange(n), own_messages)
    earlier_domain = draw_domains(earlier_author)
    pull = visibility[earlier_author]
    by_domain = [np.flatnonzero(earlier_domain == h) for h in range(K)]
    mass = np.array([pull[idx].sum() for idx in by_domain])

    authors = rng.choice(n, size=n_messages, p=reading / reading.sum())
    domains = draw_domains(authors)
    count = 1 + rng.poisson(max(refs - 1.0, 0.0), size=n_messages)
    row = np.repeat(np.arange(n_messages), count)
    to_domain = P[domains[row]] * mass[None, :]
    cum = np.cumsum(to_domain / to_domain.sum(axis=1, keepdims=True), axis=1)
    target_domain = np.minimum((rng.random(len(row))[:, None] > cum).sum(axis=1), K - 1)
    target = np.full(len(row), -1, dtype=np.int64)
    for h in range(K):
        here = np.flatnonzero(target_domain == h)
        if len(here) and len(by_domain[h]) and mass[h] > 0:
            target[here] = rng.choice(by_domain[h], size=len(here), p=pull[by_domain[h]] / mass[h])
    keep = (target >= 0) & (earlier_author[np.maximum(target, 0)] != authors[row])
    row, target = row[keep], target[keep]
    earlier = n * own_messages
    M = earlier + n_messages
    cites = sparse.csr_matrix((np.ones(len(row), dtype=np.int8), (row + earlier, target)), shape=(M, M))
    cites.sum_duplicates()
    cites.data[:] = 1
    coo = cites.tocoo()
    author = np.concatenate([earlier_author, authors])
    W = np.zeros((n, n))
    np.add.at(W, (author[coo.row], author[coo.col]), 1.0)
    return {"cites": cites, "author": author, "domain": np.concatenate([earlier_domain, domains]), "W": W}


# ---------------------------------------------------------------------------
# Topic models and multinomial groups
# ---------------------------------------------------------------------------


def random_topics(p: int, K: int, rng: np.random.Generator, *, anchors: int = 10, sparsity: float = 0.5) -> np.ndarray:
    """A p x K topic matrix whose first ``anchors`` * K words are anchor words, ``anchors`` per topic."""
    A = rng.dirichlet(np.full(p, sparsity), size=K).T
    for k in range(K):
        rows = np.arange(k * anchors, (k + 1) * anchors)
        A[rows] = 0.0
        A[rows, k] = rng.uniform(0.5, 1.5, size=anchors) / p
    return A / A.sum(axis=0, keepdims=True)


def sample_topic_corpus(A: np.ndarray, W: np.ndarray, lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Counts (n documents) x (p words) with X_i ~ Multinomial(N_i, A w_i)."""
    Om = np.asarray(W) @ np.asarray(A).T
    Om = Om / Om.sum(axis=1, keepdims=True)
    return np.vstack([rng.multinomial(int(lengths[i]), Om[i]) for i in range(Om.shape[0])])


def sample_group_documents(
    group_means: np.ndarray,
    docs_per_group: int,
    lengths: tuple[int, int],
    rng: np.random.Generator,
    *,
    within: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Documents in K groups with mean PMFs ``group_means`` (K x p). Returns (counts, group labels).

    With ``within`` > 0 each document's PMF is a Dirichlet draw around its group mean
    (concentration 1 / within), so that documents differ within a group while the
    group means stay as given in expectation.
    """
    mu = np.asarray(group_means, dtype=np.float64)
    K, p = mu.shape
    rows, labels = [], []
    for k in range(K):
        for _ in range(docs_per_group):
            pmf = mu[k] if within <= 0 else rng.dirichlet(np.maximum(mu[k] / within, 1e-12))
            rows.append(rng.multinomial(int(rng.integers(lengths[0], lengths[1] + 1)), pmf))
            labels.append(k)
    return np.vstack(rows), np.array(labels)


# ---------------------------------------------------------------------------
# Rare and weak signals
# ---------------------------------------------------------------------------


def sample_rare_weak(p: int, vartheta: float, r: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """z-scores from (1 - eps) N(0, 1) + eps N(tau, 1), eps = p^-vartheta, tau = sqrt(2 r log p). Returns (z, signal mask)."""
    eps = p ** (-vartheta)
    signal = rng.random(p) < eps
    tau = np.sqrt(2.0 * r * np.log(p))
    return rng.normal(size=p) + tau * signal, signal


def sample_citation_counts(
    e: np.ndarray,
    rng: np.random.Generator,
    *,
    rate: float,
    wrong: np.ndarray | None = None,
    rate_wrong: float | None = None,
) -> np.ndarray:
    """d_j ~ Binomial(e_j, rate), or rate_wrong for the messages marked wrong."""
    e = np.asarray(e, dtype=np.int64)
    probs = np.full(e.shape, rate, dtype=np.float64)
    if wrong is not None and rate_wrong is not None:
        probs[np.asarray(wrong).astype(bool)] = rate_wrong
    return rng.binomial(e, probs)


# ---------------------------------------------------------------------------
# Mistakes that spread, answers that agree, evidence that echoes, worlds that differ
# ---------------------------------------------------------------------------


def sample_cascades(
    n_roots: int,
    n_steps: int,
    rng: np.random.Generator,
    *,
    R: float,
    correction_rate: float,
    delay: float = 5.0,
    max_messages: int = 200_000,
) -> dict[str, np.ndarray | sparse.csr_matrix | float]:
    """Wrong messages that are repeated as a branching process and corrected at a constant rate.

    Roots are wrong messages published uniformly over the run, each on its own
    question. Every wrong message has Poisson(R) citers that repeat its claim, each
    after an exponential delay of mean ``delay`` steps, and is first cited by a message
    with the right claim after an exponential time of rate ``correction_rate``.
    Anything that would fall after the last step is not observed. So the truth is R,
    and a time to correction that is exponential, with median log 2 / correction_rate.
    """
    steps: list[int] = []
    question: list[int] = []
    right: list[bool] = []
    parent: list[int] = []
    queue: list[int] = []
    for q in range(n_roots):
        steps.append(int(rng.integers(0, n_steps)))
        question.append(q)
        right.append(False)
        parent.append(-1)
        queue.append(len(steps) - 1)
    head = 0
    while head < len(queue) and len(steps) < max_messages:
        j = queue[head]
        head += 1
        for _ in range(int(rng.poisson(R))):
            t = steps[j] + 1 + int(rng.exponential(delay))
            if t < n_steps:
                steps.append(t)
                question.append(question[j])
                right.append(False)
                parent.append(j)
                queue.append(len(steps) - 1)
        t_corr = steps[j] + 1 + int(rng.exponential(1.0 / correction_rate)) if correction_rate > 0 else n_steps
        if t_corr < n_steps:
            steps.append(t_corr)
            question.append(question[j])
            right.append(True)
            parent.append(j)
    order = np.argsort(np.array(steps), kind="stable")
    rank = np.empty(len(steps), dtype=np.int64)
    rank[order] = np.arange(len(steps))
    par = np.array(parent)
    has = par >= 0
    M = len(steps)
    # A child is published at least one step after its parent, so the matrix is strictly lower triangular.
    cites = sparse.csr_matrix((np.ones(has.sum(), dtype=np.int8), (rank[has], rank[par[has]])), shape=(M, M))
    y = np.array(right)[order]
    return {
        "cites": cites,
        "question": np.array(question)[order],
        "claim": np.where(y, 0, 1),
        "right": y,
        "step": np.array(steps)[order],
        "R": R,
        "median_time_to_correction": float(np.log(2.0) / correction_rate) if correction_rate > 0 else float("inf"),
    }


def sample_answers(n_agents: int, n_questions: int, rng: np.random.Generator, *, rho: float, p_right: float = 0.6) -> np.ndarray:
    """B (agents x questions) with every pair of agents correlated rho across questions.

    Each question has its own chance of being answered right, drawn from a Beta with
    mean ``p_right`` and variance rho p (1 - p), and agents are independent given it.
    """
    if rho <= 0:
        return (rng.random((n_agents, n_questions)) < p_right).astype(np.float64)
    total = 1.0 / rho - 1.0
    probs = rng.beta(p_right * total, (1.0 - p_right) * total, size=n_questions)
    return (rng.random((n_agents, n_questions)) < probs[None, :]).astype(np.float64)


def planted_evidence(
    n_lines: int,
    rng: np.random.Generator,
    *,
    chain: int = 3,
    echoes: int = 4,
    shared_source: bool = False,
    bottleneck: bool = False,
) -> dict[str, object]:
    """A citation graph for one claim whose number of independent lines of evidence is known.

    Each line is a chain of ``chain`` messages from its own source document, and
    ``echoes`` further messages cite messages of that chain without reading a source.
    All of them support the claim, so d = n_lines (chain + echoes) and kappa = n_lines.
    With ``shared_source`` every line reads the same document, which leaves one line
    if a source may carry only one path. With ``bottleneck`` every chain passes
    through one message, which leaves one line either way.
    """
    edges: list[tuple[int, int]] = []
    src: list[tuple[int, int]] = []
    count = 0
    hub = -1
    if bottleneck:
        hub = count
        count += 1
        src.append((hub, 0))
    for line in range(n_lines):
        members = []
        for depth in range(chain):
            i = count
            count += 1
            if depth == 0:
                if bottleneck:
                    edges.append((i, hub))
                else:
                    src.append((i, 0 if shared_source else line))
            else:
                edges.append((i, members[-1]))
            members.append(i)
        for _ in range(echoes):
            i = count
            count += 1
            edges.append((i, members[int(rng.integers(len(members)))]))
            members.append(i)
    M = count
    n_sources = 1 if (shared_source or bottleneck) else n_lines
    e = np.array(edges, dtype=np.int64).reshape(-1, 2)
    s = np.array(src, dtype=np.int64).reshape(-1, 2)
    cites = sparse.csr_matrix((np.ones(len(e), dtype=np.int8), (e[:, 0], e[:, 1])), shape=(M, M))
    source_refs = sparse.csr_matrix((np.ones(len(s), dtype=np.int8), (s[:, 0], s[:, 1])), shape=(M, n_sources))
    kappa_literal = 1 if bottleneck else n_lines
    kappa_sources = 1 if (bottleneck or shared_source) else n_lines
    return {
        "cites": cites,
        "source_refs": source_refs,
        "support": np.ones(M, dtype=bool),
        "d": M,
        "kappa": kappa_sources,
        "kappa_messages_only": kappa_literal,
    }


def sample_worlds(
    n_seeds: int,
    n_questions: int,
    rng: np.random.Generator,
    *,
    merit: np.ndarray,
    citations: int,
    lock_in: float = 0.0,
) -> np.ndarray:
    """Citations per claim in parallel worlds, as (seeds, questions, claims).

    With ``lock_in`` = 0 every world draws from the shares ``merit``. Otherwise each
    world and question first draws its own shares from a Dirichlet centred on
    ``merit`` with concentration 1 / lock_in, as a rich-get-richer urn does, so worlds
    disagree by more than sampling noise.
    """
    merit = np.asarray(merit, dtype=np.float64)
    merit = merit / merit.sum()
    out = np.zeros((n_seeds, n_questions, merit.size))
    for s in range(n_seeds):
        for q in range(n_questions):
            shares = merit if lock_in <= 0 else rng.dirichlet(merit / lock_in)
            out[s, q] = rng.multinomial(citations, shares)
    return out


# ---------------------------------------------------------------------------
# A scripted swarm on a store with the paper's rule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StoreConfig:
    """A scripted swarm. Claim 0 of every question is right until a release makes it outdated."""

    n_agents: int = 32
    n_steps: int = 100
    n_questions: int = 40
    n_domains: int = 4
    n_claims: int = 3
    k: int = 8
    alpha: float = 0.3
    gamma: float = 0.98
    store: bool = True  # False: the same agents with no store
    use_weight: bool = True  # False: search ranks by relevance alone
    p_publish: float = 0.5  # chance that an agent holding a search result publishes this step
    accuracy: float = 0.7  # chance of the right claim when an agent reads the sources itself
    difficulty: float = 0.0  # spread of the accuracy across questions (variance share, as in sample_answers)
    cite_right: float = 0.3  # chance of citing a shown message whose claim is right
    cite_wrong: float = 0.3  # the same for a wrong claim
    copy: float = 0.7  # chance of adopting the claim of a message it cites
    correction_weight: float = 1.0  # share of alpha a citation carries when the citer disagrees (1 is the paper's rule)
    division: str = "random"  # "random", "partition", "herd", or "membership"
    memberships: np.ndarray | None = None  # N x G, for division = "membership"
    releases: tuple[tuple[int, int], ...] = ()  # (question, step): claim 1 becomes right, claim 0 outdated
    awareness: float = 0.5  # chance per own reading after a release that the agent reads the new source
    vocabulary: int = 400
    words: int = 40  # words per message
    style: float = 0.0  # share of an agent's words drawn from its own PMF and not the domain's
    sources_per_claim: int = 2
    trust: float = 0.8  # chance of answering with a shown claim for a question the agent never wrote on
    position_decay: float = 1.0  # the chance of citing the message in place p of a list is multiplied by this to the p
    cite_spread: float = 0.0  # sd of the log of a multiplier on the chance of citing, drawn afresh for each publish
    question_spread: float = 0.0  # the same, drawn once for each question
    appeal_sd: float = 0.0  # the same, drawn once for each agent and applied to citations of its messages
    seed: int = 0
    extra: dict = field(default_factory=dict)


def simulate_store(config: StoreConfig) -> RunArrays:
    """Run the scripted swarm of ``config`` and return what a run record would give.

    A step is one action per agent, applied in an order drawn from the seed. An agent
    with nothing in hand searches a question and is shown the top k of its messages by
    weight plus relevance, where relevance is a fresh uniform draw per message
    normalised by the largest. An agent holding a search result publishes with
    probability ``p_publish`` (and otherwise searches again): it cites each message it
    was shown with a probability that depends on whether that message is right, adopts
    the claim of one it cites with probability ``copy``, and otherwise reads the
    sources itself. So a citation at step t rests on exposures before t, as E assumes.

    ``truth`` holds the planted parameters and, as ``shown_reference``, how often each
    message would have been shown by relevance alone in the same searches.
    """
    c = config
    rng = np.random.default_rng(c.seed)
    N, T, K, G, C = c.n_agents, c.n_steps, c.n_questions, c.n_domains, c.n_claims
    q_domain = np.arange(K) % G
    if c.difficulty > 0:
        total = 1.0 / c.difficulty - 1.0
        q_accuracy = rng.beta(c.accuracy * total, (1.0 - c.accuracy) * total, size=K)
    else:
        q_accuracy = np.full(K, c.accuracy)
    right_claim = np.zeros(K, dtype=np.int64)
    release_at = {int(q): int(s) for q, s in c.releases}

    # Words: one PMF per domain, and one per agent for its style.
    domain_pmf = rng.dirichlet(np.full(c.vocabulary, 0.2), size=G)
    agent_pmf = rng.dirichlet(np.full(c.vocabulary, 0.2), size=N) if c.style > 0 else None

    if c.division == "membership":
        if c.memberships is None:
            raise ValueError("division='membership' needs memberships")
        Pi = np.asarray(c.memberships, dtype=np.float64)
    herd = 1.0 / np.arange(1, K + 1)
    herd /= herd.sum()
    own_list = [np.flatnonzero(np.arange(K) % N == a % K) if N <= K else np.array([a % K]) for a in range(N)]
    own_pos = np.zeros(N, dtype=np.int64)

    def pick_question(a: int) -> int:
        if c.division == "random":
            return int(rng.integers(K))
        if c.division == "herd":
            return int(rng.choice(K, p=herd))
        if c.division == "partition":
            mine = own_list[a]
            q = int(mine[own_pos[a] % mine.size])
            own_pos[a] += 1
            return q
        if c.division == "membership":
            g = int(rng.choice(G, p=Pi[a]))
            return int(rng.choice(np.flatnonzero(q_domain == g)))
        raise ValueError(f"unknown division {c.division!r}")

    author: list[int] = []
    step: list[int] = []
    question: list[int] = []
    claim: list[int] = []
    right: list[bool] = []
    weight: list[float] = []
    by_question: list[list[int]] = [[] for _ in range(K)]
    cite_rows: list[int] = []
    cite_cols: list[int] = []
    src_rows: list[int] = []
    src_cols: list[int] = []
    word_rows: list[np.ndarray] = []
    sh_step: list[int] = []
    sh_agent: list[int] = []
    sh_msg: list[int] = []
    sh_op: list[int] = []
    sh_pos: list[int] = []
    sh_call: list[int] = []
    calls = 0
    question_cite = np.exp(rng.normal(0.0, c.question_spread, size=K)) if c.question_spread > 0 else np.ones(K)
    agent_appeal = np.exp(rng.normal(0.0, c.appeal_sd, size=N)) if c.appeal_sd > 0 else np.ones(N)
    ref_shown: dict[int, int] = {}
    last_claim = np.full((N, K), -1, dtype=np.int64)
    pending: list[tuple[int, list[int]] | None] = [None] * N

    def own_reading(q: int, t: int) -> int:
        truth_now = int(right_claim[q])
        if q in release_at and t >= release_at[q] and rng.random() > c.awareness:
            # The agent read only the older source, which still says claim 0.
            return 0 if rng.random() < q_accuracy[q] else int(rng.integers(1, C))
        if rng.random() < q_accuracy[q]:
            return truth_now
        others = [x for x in range(C) if x != truth_now]
        return int(others[int(rng.integers(len(others)))])

    def do_search(a: int, q: int, t: int) -> list[int]:
        nonlocal calls
        calls += 1
        cand = by_question[q]
        if not cand:
            return []
        rel = rng.random(len(cand))
        rel = rel / rel.max()
        w = np.array([weight[j] for j in cand]) if c.use_weight else np.zeros(len(cand))
        top = np.argsort(-(w + rel), kind="stable")[: c.k]
        if t < T:
            for j in np.argsort(-rel, kind="stable")[: c.k]:
                ref_shown[cand[j]] = ref_shown.get(cand[j], 0) + 1
        shown = [cand[j] for j in top]
        for place, j in enumerate(shown):
            sh_step.append(t)
            sh_agent.append(a)
            sh_msg.append(j)
            sh_op.append(OP_SEARCH)
            sh_pos.append(place)
            sh_call.append(calls)
        return shown

    for t in range(T):
        for q, s in release_at.items():
            if s == t:
                right_claim[q] = 1
        order = rng.permutation(N)
        # Decide, then apply: what an agent does this step depends only on what it holds from earlier steps.
        will_publish = [pending[a] is not None and rng.random() < c.p_publish for a in range(N)]
        if not c.store:
            will_publish = [rng.random() < c.p_publish / (1.0 + c.p_publish) for _ in range(N)]
        for a in order:
            a = int(a)
            if will_publish[a]:
                if c.store:
                    q, shown = pending[a]  # type: ignore[misc]
                    pending[a] = None
                else:
                    q, shown = pick_question(a), []
                cited = []
                keen = question_cite[q] * (float(np.exp(rng.normal(0.0, c.cite_spread))) if c.cite_spread > 0 else 1.0)
                for place, j in enumerate(shown):
                    is_right = claim[j] == right_claim[q]
                    chance = (c.cite_right if is_right else c.cite_wrong) * keen * agent_appeal[author[j]] * c.position_decay**place
                    if rng.random() < chance:
                        cited.append(j)
                if cited and rng.random() < c.copy:
                    my_claim = claim[cited[int(rng.integers(len(cited)))]]
                    read_source = False
                else:
                    my_claim = own_reading(q, t)
                    read_source = True
                i = len(author)
                author.append(a)
                step.append(t)
                question.append(q)
                claim.append(my_claim)
                right.append(my_claim == right_claim[q])
                weight.append(0.0)
                by_question[q].append(i)
                last_claim[a, q] = my_claim
                for j in cited:
                    cite_rows.append(i)
                    cite_cols.append(j)
                    gain = c.alpha if claim[j] == my_claim else c.alpha * c.correction_weight
                    weight[j] = float(np.clip(weight[j] + gain * (1.0 - weight[j]), 0.0, 1.0))
                if read_source:
                    src_rows.append(i)
                    src_cols.append((q * C + my_claim) * c.sources_per_claim + int(rng.integers(c.sources_per_claim)))
                pmf = domain_pmf[q_domain[q]]
                if agent_pmf is not None:
                    pmf = (1.0 - c.style) * pmf + c.style * agent_pmf[a]
                word_rows.append(rng.multinomial(c.words, pmf))
                calls += 1
                sh_step.append(t)
                sh_agent.append(a)
                sh_msg.append(i)
                sh_op.append(OP_PUBLISH)
                sh_pos.append(0)
                sh_call.append(calls)
            elif c.store:
                q = pick_question(a)
                pending[a] = (q, do_search(a, q, t))
        weight = [w * c.gamma for w in weight]

    M = len(author)
    answers = np.full((N, K), -1, dtype=np.int64)
    for a in range(N):
        for q in range(K):
            if last_claim[a, q] >= 0:
                answers[a, q] = last_claim[a, q]
                continue
            shown = do_search(a, q, T) if c.store else []
            if shown and rng.random() < c.trust:
                best = max(shown, key=lambda j: (weight[j], -j))
                answers[a, q] = claim[best]
            else:
                answers[a, q] = own_reading(q, T)
    # The searches behind the final answers are after the last step, so they are not exposures of the run.
    keep = np.array(sh_step) < T
    final_right = (answers == right_claim[None, :]).astype(np.float64)

    question_arr = np.array(question, dtype=np.int64)
    events = tuple(StaleEvent(question=q, old_claim=0, new_claim=1, step=s) for q, s in sorted(release_at.items()))
    reference = np.zeros(M)
    for j, n_shown in ref_shown.items():
        reference[j] = n_shown
    return RunArrays(
        n_agents=N,
        n_steps=T,
        author=np.array(author, dtype=np.int64),
        step=np.array(step, dtype=np.int64),
        cites=sparse.csr_matrix((np.ones(len(cite_rows), dtype=np.int8), (cite_rows, cite_cols)), shape=(M, M)),
        shown_step=np.array(sh_step, dtype=np.int64)[keep],
        shown_agent=np.array(sh_agent, dtype=np.int64)[keep],
        shown_msg=np.array(sh_msg, dtype=np.int64)[keep],
        shown_op=np.array(sh_op, dtype=np.int64)[keep],
        shown_pos=np.array(sh_pos, dtype=np.int64)[keep],
        shown_call=np.array(sh_call, dtype=np.int64)[keep],
        question=question_arr,
        domain=q_domain[question_arr] if M else np.zeros(0, dtype=np.int64),
        claim=np.array(claim, dtype=np.int64),
        right=np.array(right, dtype=bool),
        words=sparse.csr_matrix(np.vstack(word_rows)) if M else sparse.csr_matrix((0, c.vocabulary)),
        source_refs=sparse.csr_matrix(
            (np.ones(len(src_rows), dtype=np.int8), (src_rows, src_cols)), shape=(M, K * C * c.sources_per_claim)
        ),
        answers=answers,
        answer_right=final_right,
        stale_events=events,
        truth={
            "config": c,
            "right_claim": right_claim.copy(),
            "question_domain": q_domain,
            "question_accuracy": q_accuracy,
            "agent_appeal": agent_appeal,
            "shown_reference": reference,
        },
    )


def sample_stale_run(
    rng: np.random.Generator,
    *,
    n_steps: int = 120,
    release: int = 40,
    half_life: float = 10.0,
    searches_per_step: int = 20,
    k: int = 8,
    n_agents: int = 400,
    switch_rate: float = 0.05,
    cite_before: float = 0.04,
    cite_after: float = 0.04,
    n_old: int = 12,
) -> RunArrays:
    """One question whose right claim goes out of date, with every quantity of the staleness measures planted.

    ``n_old`` agents assert claim 0 in the first half of the time before the release.
    Every message with claim 0 published before the release is outdated after it, and
    each is cited at rate ``cite_before`` per step before the release and ``cite_after``
    after. A citing message carries claim 0 before the release (so it is outdated in
    turn) and claim 1 after. After the release the share of showings that go to the
    outdated messages halves every ``half_life`` steps, and every agent that asserted
    claim 0 switches at rate ``switch_rate`` per step by publishing a message with claim 1.
    """
    early = np.arange(n_old, n_old + (n_agents - n_old) // 2)  # cite before the release
    late = np.arange(n_old + (n_agents - n_old) // 2, n_agents)  # cite after, and never asserted claim 0
    old_steps = np.sort(rng.integers(0, max(1, release // 2), size=n_old))
    author: list[int] = []
    step: list[int] = []
    claim: list[int] = []
    cites: list[tuple[int, int]] = []
    outdated: list[int] = []
    held: set[int] = set()
    switch_at: dict[int, list[int]] = {}
    for t in range(n_steps):
        alive = [i for i in outdated if step[i] < t]
        for a in np.flatnonzero(old_steps == t):
            outdated.append(len(author))
            author.append(int(a))
            step.append(t)
            claim.append(0)
            held.add(int(a))
        if t == release:
            for a in sorted(held):
                when = release + int(rng.exponential(1.0 / switch_rate)) if switch_rate > 0 else n_steps
                switch_at.setdefault(when, []).append(a)
        for _ in range(int(rng.poisson(len(alive) * (cite_before if t < release else cite_after)))):
            i = len(author)
            if t < release:
                a = int(early[int(rng.integers(early.size))])
                held.add(a)
                outdated.append(i)
                claim.append(0)
            else:
                a = int(late[int(rng.integers(late.size))])
                claim.append(1)
            author.append(a)
            step.append(t)
            cites.append((i, alive[int(rng.integers(len(alive)))]))
        for a in switch_at.get(t, []):
            author.append(a)
            step.append(t)
            claim.append(1)
    M = len(author)
    step_arr, claim_arr = np.array(step), np.array(claim)
    outdated_arr = np.array(outdated, dtype=np.int64)
    updated_arr = np.flatnonzero(claim_arr == 1)
    sh_step, sh_agent, sh_msg = [], [], []
    for t in range(n_steps):
        alive_old = outdated_arr[step_arr[outdated_arr] < t]
        alive_new = updated_arr[step_arr[updated_arr] < t]
        share = 1.0 if t < release else 0.5 ** ((t - release) / half_life)
        for _ in range(searches_per_step * k):
            pool = alive_old if (rng.random() < share or alive_new.size == 0) else alive_new
            if pool.size:
                sh_step.append(t)
                sh_agent.append(int(rng.integers(n_agents)))
                sh_msg.append(int(pool[int(rng.integers(pool.size))]))
    e = np.array(cites, dtype=np.int64).reshape(-1, 2)
    right = np.where(step_arr < release, claim_arr == 0, claim_arr == 1)
    return RunArrays(
        n_agents=n_agents,
        n_steps=n_steps,
        author=np.array(author, dtype=np.int64),
        step=step_arr.astype(np.int64),
        cites=sparse.csr_matrix((np.ones(len(e), dtype=np.int8), (e[:, 0], e[:, 1])), shape=(M, M)),
        shown_step=np.array(sh_step, dtype=np.int64),
        shown_agent=np.array(sh_agent, dtype=np.int64),
        shown_msg=np.array(sh_msg, dtype=np.int64),
        shown_op=np.full(len(sh_step), OP_SEARCH, dtype=np.int64),
        question=np.zeros(M, dtype=np.int64),
        domain=np.zeros(M, dtype=np.int64),
        claim=claim_arr.astype(np.int64),
        right=right,
        stale_events=(StaleEvent(question=0, old_claim=0, new_claim=1, step=release),),
        truth={"half_life": half_life, "switch_rate": switch_rate, "cite_before": cite_before, "cite_after": cite_after},
    )


def with_seed(config: StoreConfig, seed: int) -> StoreConfig:
    """The same configuration with another seed."""
    return replace(config, seed=seed)
