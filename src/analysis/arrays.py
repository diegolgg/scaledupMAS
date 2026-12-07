"""The citation and exposure matrices as plain arrays.

``RunArrays`` holds what one run gives the analysis, with the field names of the run
record (docs/system.md, Section 3): agents and messages are integers
from 0, messages are in order of publication, and steps count from 0. Nothing here
reads a run directory. A run comes either from ``analysis.simulate`` or, through
``from_record``, from what ``scalemas.record.load`` returns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse

__all__ = [
    "OP_PUBLISH",
    "OP_SEARCH",
    "OP_VISIT",
    "ChoiceSets",
    "RunArrays",
    "StaleEvent",
    "agent_matrix",
    "choice_sets",
    "cocitation",
    "exposure_matrix",
    "from_record",
    "symmetrize",
]

OP_SEARCH, OP_VISIT, OP_PUBLISH = 0, 1, 2


@dataclass(frozen=True)
class StaleEvent:
    """A source released at ``step`` makes ``old_claim`` on ``question`` outdated and ``new_claim`` right."""

    question: int
    old_claim: int
    new_claim: int
    step: int


@dataclass(frozen=True)
class RunArrays:
    """One run. M messages, N agents, T steps. Optional fields are None when the task has none."""

    n_agents: int
    n_steps: int
    author: np.ndarray  # (M,) a(i)
    step: np.ndarray  # (M,) t(i), nondecreasing
    cites: sparse.csr_matrix  # A, (M, M), A[i, j] = 1 if i cites j, strictly lower triangular
    shown_step: np.ndarray  # one entry per exposure row
    shown_agent: np.ndarray
    shown_msg: np.ndarray
    shown_op: np.ndarray | None = None  # OP_SEARCH, OP_VISIT or OP_PUBLISH per row
    shown_pos: np.ndarray | None = None  # place of the message in the list returned, from 0
    shown_call: np.ndarray | None = None  # the operation a row belongs to (seq in the record)
    question: np.ndarray | None = None  # (M,)
    domain: np.ndarray | None = None  # (M,) g(i)
    claim: np.ndarray | None = None  # (M,)
    right: np.ndarray | None = None  # (M,) y_i, whether the claim was right when written
    right_known: np.ndarray | None = None  # (M,) False where the task could not say, None if it always could
    words: sparse.csr_matrix | None = None  # X, (M, p) word counts
    source_refs: sparse.csr_matrix | None = None  # (M, n_sources), 1 if the message cites the source
    answers: np.ndarray | None = None  # (N, K) the claim each agent gave, -1 for none
    answer_right: np.ndarray | None = None  # B, (N, K)
    stale_events: tuple[StaleEvent, ...] = ()
    truth: dict = field(default_factory=dict)  # whatever a simulator planted

    def __post_init__(self) -> None:
        M = len(self.author)
        if len(self.step) != M or self.cites.shape != (M, M):
            raise ValueError("author, step and cites disagree on the number of messages")
        if M and np.any(np.diff(self.step) < 0):
            raise ValueError("messages must be in order of publication")
        if sparse.triu(self.cites, k=0).nnz:
            raise ValueError("a message cites itself or a later message")
        if not (len(self.shown_step) == len(self.shown_agent) == len(self.shown_msg)):
            raise ValueError("exposure rows have unequal lengths")
        for extra in (self.shown_op, self.shown_pos, self.shown_call):
            if extra is not None and len(extra) != len(self.shown_step):
                raise ValueError("exposure rows have unequal lengths")
        if self.right_known is not None and (self.right is None or len(self.right_known) != M):
            raise ValueError("right_known needs right, with one entry per message")

    @property
    def n_messages(self) -> int:
        return len(self.author)

    def judged(self) -> np.ndarray:
        """Mask of the messages the task labelled right or wrong.

        A task may leave ``right`` unset on a message that asserts nothing it can check.
        Such a message is neither right nor wrong, so every measure that contrasts the
        two leaves it out, and none counts it as wrong.
        """
        if self.right is None:
            return np.zeros(self.n_messages, dtype=bool)
        if self.right_known is None:
            return np.ones(self.n_messages, dtype=bool)
        return np.asarray(self.right_known, dtype=bool)

    def store_rows(self) -> np.ndarray:
        """Mask of the exposure rows the store produced, namely searches and visits."""
        if self.shown_op is None:
            return np.ones(len(self.shown_step), dtype=bool)
        return self.shown_op != OP_PUBLISH

    def exposure(self, *, store_only: bool = False) -> sparse.csr_matrix:
        """E, with E[i, j] = 1 if j was shown to a(i) at a step before t(i).

        The record counts publishing as showing a message to its author. With
        ``store_only`` those rows are left out, which is what the curation measures
        want, since they ask what search showed.
        """
        rows = self.store_rows() if store_only else np.ones(len(self.shown_step), dtype=bool)
        return exposure_matrix(
            self.author,
            self.step,
            self.shown_step[rows],
            self.shown_agent[rows],
            self.shown_msg[rows],
            self.n_agents,
        )

    def citations_received(self) -> np.ndarray:
        """d_j = sum_i A[i, j]."""
        return np.asarray(self.cites.sum(axis=0)).ravel()

    def times_shown(self, *, store_only: bool = False) -> np.ndarray:
        """e_j = sum_i E[i, j], the later messages whose author had been shown j."""
        return np.asarray(self.exposure(store_only=store_only).sum(axis=0)).ravel()

    def showings(self, *, through: int | None = None) -> np.ndarray:
        """The number of times the store showed each message, namely its search and visit rows.

        This is not sum_i E[i, j]. That sum counts every later message of an agent
        that ever saw j, so it grows with the age of j whether or not j is shown
        again, whereas this counts the occasions on which j could be cited.

        A showing in the last steps of a run cannot be cited before the run ends, so
        with ``through`` only showings at steps up to it are counted. Leaving them
        in makes late messages look less cited than they would have been.
        """
        rows = self.store_rows()
        if through is not None:
            rows = rows & (self.shown_step <= through)
        return np.bincount(self.shown_msg[rows], minlength=self.n_messages).astype(np.float64)


# A task that names domains writes this for a message that draws on several, which is no one domain.
NO_SINGLE_LABEL = ("mixed",)


def _encode(values: Sequence[Any], *, first: Sequence[Any] = ()) -> tuple[np.ndarray, list[Any] | None]:
    """Integer codes for one label, -1 where it is unset, and the list that maps a code back to its label.

    A task that numbers its labels from 0 keeps its numbers, and the list is None. Any
    other label (the audit task names a question by its planted pair and a claim by its
    kind) is numbered in the order of ``first`` and then in sorted order, so that the
    codes do not depend on the order of the messages.
    """
    given = [v for v in values if v is not None]
    if all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in given):
        return np.array([-1 if v is None else int(v) for v in values], dtype=np.int64), None
    key = [v if v is None or isinstance(v, str) else str(v) for v in values]
    book: list[Any] = [v if isinstance(v, str) else str(v) for v in first]
    book += sorted({v for v in key if v is not None} - set(book))
    index = {v: i for i, v in enumerate(book)}
    return np.array([-1 if v is None else index[v] for v in key], dtype=np.int64), book


def from_record(record: Any) -> RunArrays:
    """Build a ``RunArrays`` from a loaded run record (``scalemas.record.load``).

    Only the record's attributes are used, namely ``manifest``, ``ops``, ``messages``,
    ``exposures`` (columns seq, step, agent, op, pos, msg) and ``eval``, so this module
    does not import the record's code. Words are counted over sub_task, artifact and rationale
    with ``scalemas.ranker.tokenize``, which is what search matches on.

    A label the task did not attach, or left unset on a message, is -1. Labels that are
    names are numbered by ``_encode``, questions in the order of the evaluation's
    ``questions`` so that they match the columns of B, and ``truth["labels"]`` maps each
    number back. Where ``right`` is unset the message is marked in ``right_known`` as
    not judged, and ``right`` is False there only as a placeholder.
    """
    from scalemas.ranker import tokenize

    messages = record.messages
    M = len(messages)
    if any(int(m["msg_id"]) != i for i, m in enumerate(messages)):
        raise ValueError("messages must be in address order with no gaps")
    author = np.array([int(m["author"]) for m in messages], dtype=np.int64)
    step = np.array([int(m["step"]) for m in messages], dtype=np.int64)
    rows = [i for i, m in enumerate(messages) for _ in m.get("msg_refs", ())]
    cols = [int(j) for m in messages for j in m.get("msg_refs", ())]
    cites = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(M, M))
    cites.sum_duplicates()
    cites.data[:] = 1

    evaluation = (record.eval or {}).get("evaluation") or {}
    books: dict[str, list[Any] | None] = {}

    def label(key: str, *, first: Sequence[Any] = (), unset: tuple[Any, ...] = ()) -> np.ndarray | None:
        values = [(m.get("labels") or {}).get(key) for m in messages]
        values = [None if v in unset else v for v in values]
        if all(v is None for v in values):
            return None
        codes, books[key] = _encode(values, first=first)
        return codes

    question = label("question", first=evaluation.get("questions") or ())
    domain = label("domain", unset=NO_SINGLE_LABEL)
    claim = label("claim")

    def code(key: str, value: Any) -> int:
        """The code of a label met outside the messages, such as a claim that only a release names."""
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and books.get(key) is None:
            return int(value)
        book = books.get(key)
        if book is None:
            if key in books:
                raise ValueError(f"the messages number their {key} labels, but {value!r} is not a number")
            book = books[key] = []
        value = value if isinstance(value, str) else str(value)
        if value not in book:
            book.append(value)
        return book.index(value)

    right = right_known = None
    told = [(m.get("labels") or {}).get("right") for m in messages]
    if any(v is not None for v in told):
        right = np.array([bool(v) for v in told], dtype=bool)
        known = np.array([v is not None for v in told], dtype=bool)
        right_known = None if known.all() else known

    vocabulary: dict[str, int] = {}
    w_rows, w_cols = [], []
    for i, m in enumerate(messages):
        text = " ".join(str(m.get(part, "")) for part in ("sub_task", "artifact", "rationale"))
        for token in tokenize(text):
            w_rows.append(i)
            w_cols.append(vocabulary.setdefault(token, len(vocabulary)))
    words = sparse.csr_matrix((np.ones(len(w_rows)), (w_rows, w_cols)), shape=(M, max(len(vocabulary), 1)))
    words.sum_duplicates()

    sources: dict[str, int] = {}
    s_rows, s_cols = [], []
    for i, m in enumerate(messages):
        for ref in m.get("resource_refs", ()):
            s_rows.append(i)
            s_cols.append(sources.setdefault(str(ref), len(sources)))
    source_refs = sparse.csr_matrix((np.ones(len(s_rows), dtype=np.int8), (s_rows, s_cols)), shape=(M, max(len(sources), 1)))
    source_refs.sum_duplicates()
    source_refs.data[:] = 1

    ex = record.exposures
    codes = {"search": OP_SEARCH, "visit": OP_VISIT, "publish": OP_PUBLISH}
    shown_op = np.array([codes[str(op)] for op in ex.op], dtype=np.int64)
    shown_step = np.asarray(ex.step, dtype=np.int64)

    config = record.manifest.get("config", {})
    n_agents = int(config.get("num_agents", author.max() + 1 if M else 0))
    counted = int((record.manifest.get("counts") or {}).get("steps", 0))
    n_steps = max(counted, int(step.max()) + 1 if M else 0, int(shown_step.max()) + 1 if shown_step.size else 0)

    events = []
    for line in record.ops:
        event = line.get("event") if line.get("op") == "event" else None
        if event and event.get("kind") == "release":
            for flip in event.get("flips", ()):
                events.append(
                    StaleEvent(code("question", flip["question"]), code("claim", flip["old_claim"]), code("claim", flip["new_claim"]), int(line["step"]))
                )

    answers = answer_right = None
    if "answers" in evaluation and "right" in evaluation:
        answers = np.array([[-1 if x is None else code("claim", x) for x in row] for row in evaluation["answers"]], dtype=np.int64)
        answer_right = np.array(evaluation["right"], dtype=np.float64)

    return RunArrays(
        n_agents=n_agents,
        n_steps=n_steps,
        author=author,
        step=step,
        cites=cites,
        shown_step=shown_step,
        shown_agent=np.asarray(ex.agent, dtype=np.int64),
        shown_msg=np.asarray(ex.msg, dtype=np.int64),
        shown_op=shown_op,
        shown_pos=np.asarray(ex.pos, dtype=np.int64) if hasattr(ex, "pos") else None,
        shown_call=np.asarray(ex.seq, dtype=np.int64) if hasattr(ex, "seq") else None,
        question=question,
        domain=domain,
        claim=claim,
        right=right,
        right_known=right_known,
        words=words,
        source_refs=source_refs,
        answers=answers,
        answer_right=answer_right,
        stale_events=tuple(events),
        truth={"task": record.manifest.get("task", {}), "vocabulary": vocabulary, "sources": sources, "labels": books},
    )


def exposure_matrix(
    author: np.ndarray,
    step: np.ndarray,
    shown_step: np.ndarray,
    shown_agent: np.ndarray,
    shown_msg: np.ndarray,
    n_agents: int,
) -> sparse.csr_matrix:
    """E[i, j] = 1 if some exposure row has agent a(i), message j and a step before t(i)."""
    author = np.asarray(author, dtype=np.int64)
    step = np.asarray(step, dtype=np.int64)
    M = len(author)
    if len(shown_step) == 0 or M == 0:
        return sparse.csr_matrix((M, M), dtype=np.int8)
    # The first step at which each (agent, message) pair occurs.
    key = np.asarray(shown_agent, dtype=np.int64) * M + np.asarray(shown_msg, dtype=np.int64)
    order = np.lexsort((np.asarray(shown_step, dtype=np.int64), key))
    key_sorted = key[order]
    first = np.ones(len(key_sorted), dtype=bool)
    first[1:] = key_sorted[1:] != key_sorted[:-1]
    pair_agent = key_sorted[first] // M
    pair_msg = key_sorted[first] % M
    pair_step = np.asarray(shown_step, dtype=np.int64)[order][first]

    by_agent = np.lexsort((pair_step, pair_agent))
    pair_agent, pair_msg, pair_step = pair_agent[by_agent], pair_msg[by_agent], pair_step[by_agent]
    starts = np.searchsorted(pair_agent, np.arange(n_agents + 1))

    indptr = np.zeros(M + 1, dtype=np.int64)
    chunks: list[np.ndarray] = []
    for i in range(M):
        lo, hi = starts[author[i]], starts[author[i] + 1]
        count = int(np.searchsorted(pair_step[lo:hi], step[i], side="left"))
        seen = pair_msg[lo : lo + count]
        seen = seen[seen < i]
        chunks.append(np.sort(seen))
        indptr[i + 1] = indptr[i] + len(seen)
    indices = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int64)
    data = np.ones(len(indices), dtype=np.int8)
    return sparse.csr_matrix((data, indices, indptr), shape=(M, M))


def agent_matrix(between_messages: sparse.spmatrix, author: np.ndarray, n_agents: int) -> np.ndarray:
    """Aggregate a message-by-message matrix to agents: W[a, b] = sum over a(i) = a, a(j) = b."""
    author = np.asarray(author, dtype=np.int64)
    M = len(author)
    P = sparse.csr_matrix((np.ones(M), (np.arange(M), author)), shape=(M, n_agents))
    return np.asarray((P.T @ sparse.csr_matrix(between_messages, dtype=np.float64) @ P).todense())


def symmetrize(W: np.ndarray, *, how: str = "sum", zero_diagonal: bool = True) -> np.ndarray:
    """Make an agent-by-agent matrix of counts symmetric.

    ``how="sum"`` is W + W^T, as in section 2. ``how="geometric"`` is sqrt(W * W^T)
    entrywise. If agent a cites agent b at a rate u_a v_b pi_a' P pi_b, with u how much
    a reads and v how much b is seen, the sum has mean (u_a v_b + u_b v_a) pi_a' P pi_b,
    which is not a DCMM unless u is proportional to v, whereas the product of the two
    means is (u_a v_a)(u_b v_b)(pi_a' P pi_b)^2, whose square root is one. The price is
    that a pair cited in one direction only becomes a zero, so it needs dense counts.

    The diagonal holds an agent's citations of itself, which the DCMM has no place for.
    """
    M = np.asarray(W, dtype=np.float64)
    if how == "sum":
        out = M + M.T
    elif how == "geometric":
        out = np.sqrt(M * M.T)
    else:
        raise ValueError(f"how must be 'sum' or 'geometric', got {how!r}")
    if zero_diagonal:
        np.fill_diagonal(out, 0.0)
    return out


def cocitation(
    cites: sparse.spmatrix,
    author: np.ndarray,
    n_agents: int,
    *,
    kind: str = "citee",
    min_weight: int | None = None,
) -> np.ndarray:
    """The co-citation networks of Ji, Jin, Ke and Li (2022), between agents.

    ``kind="citee"``: the weight between agents b and c is the number of messages by a
    third agent that cite a message of b and a message of c, which is how the paper
    builds the network it fits Mixed-SCORE to (its section 2.1). ``kind="citer"``: the
    number of messages by a third agent that both a and b have cited.

    Both are symmetric by construction, so no choice of W + W' against sqrt(W * W') is
    needed. If a message in domain g cites agent b at a rate rho v_b (P pi_b)_g, the
    citee weight has mean v_b v_c pi_b' (P D P) pi_c with D diagonal, a DCMM whose
    degree is how much an agent is cited, whatever the spread of how much agents cite.
    The citer weight is the same with the roles exchanged, so its degree is how much
    an agent cites. Each therefore removes one of the two spreads and keeps the other
    in full: an agent that is rarely cited has almost no edges in the citee network.
    Their community matrix is P D P and not P, so the contrast between domains is
    roughly squared and they need more citations than W + W'. The rehearsal
    (``ext_cocitation``) shows each working under the spread it removes and failing
    under the one it keeps.

    With ``min_weight`` the result is 0/1, an edge where the weight reaches it, as the
    paper thresholds at 2. Left as counts otherwise.
    """
    a = np.asarray(author, dtype=np.int64)
    M = len(a)
    A = sparse.csr_matrix(cites, dtype=np.float64)
    by_author = sparse.csr_matrix((np.ones(M), (np.arange(M), a)), shape=(M, n_agents))
    if kind == "citee":
        # B[i, b] = 1 if message i cites some message of agent b other than its own author.
        B = sparse.csr_matrix(A @ by_author)
    elif kind == "citer":
        # B[j, a] = 1 if agent a, not the author of j, has cited message j.
        B = sparse.csr_matrix(A.T @ by_author)
    else:
        raise ValueError(f"kind must be 'citee' or 'citer', got {kind!r}")
    B = B.tocoo()
    other = B.col != a[B.row]
    B = sparse.csr_matrix((np.ones(int(other.sum())), (B.row[other], B.col[other])), shape=(M, n_agents))
    C = np.asarray((B.T @ B).todense())
    np.fill_diagonal(C, 0.0)
    if min_weight is not None:
        C = (C >= min_weight).astype(np.float64)
    return C


@dataclass(frozen=True)
class ChoiceSets:
    """The messages an agent could cite at each of its publishes, one row per candidate.

    ``publish`` is the citing message, ``msg`` the candidate, ``cited`` whether it was
    cited, ``pos`` its place in the list that showed it, ``op`` what showed it, and
    ``last`` whether that was the agent's latest read before publishing. ``covered`` is
    the share of all citations that fall on a candidate.
    """

    publish: np.ndarray
    msg: np.ndarray
    cited: np.ndarray
    pos: np.ndarray
    op: np.ndarray
    last: np.ndarray
    covered: float


def choice_sets(run: RunArrays) -> ChoiceSets:
    """For every message, what its author had been shown since that author's previous message.

    A showing at step s is a candidate for the agent's first publish at a step after s,
    which is the first one that may cite it. A message shown several times in that
    stretch is one candidate, with the place and operation of its latest showing.
    Citations of something seen before the previous publish are left out, and
    ``covered`` says how many remain.
    """
    M, T = run.n_messages, run.n_steps
    rows = np.flatnonzero(run.store_rows())
    s_step, s_agent, s_msg = run.shown_step[rows], run.shown_agent[rows], run.shown_msg[rows]
    s_pos = run.shown_pos[rows] if run.shown_pos is not None else np.zeros(len(rows), dtype=np.int64)
    s_op = run.shown_op[rows] if run.shown_op is not None else np.zeros(len(rows), dtype=np.int64)
    s_call = run.shown_call[rows] if run.shown_call is not None else s_step * 4 + s_op

    # The publish each showing is a candidate for: the agent's first message at a later step.
    order = np.lexsort((run.step, run.author))
    pub_agent, pub_step, pub_id = run.author[order], run.step[order], order
    key_pub = pub_agent.astype(np.int64) * (T + 2) + pub_step
    key_show = s_agent.astype(np.int64) * (T + 2) + s_step
    at = np.searchsorted(key_pub, key_show, side="right")
    ok = (at < len(key_pub)) & (pub_agent[np.minimum(at, len(key_pub) - 1)] == s_agent)
    target = np.where(ok, pub_id[np.minimum(at, len(key_pub) - 1)], -1)
    keep = (target >= 0) & (s_msg < np.where(target >= 0, target, 0))
    target, s_msg, s_pos, s_op, s_call, s_step = target[keep], s_msg[keep], s_pos[keep], s_op[keep], s_call[keep], s_step[keep]
    if len(target) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return ChoiceSets(empty, empty, empty.astype(bool), empty, empty, empty.astype(bool), 0.0)

    # The latest read before each publish, and the latest showing of each candidate.
    recency = s_step.astype(np.int64) * (int(s_call.max()) + 2) + s_call
    latest_read = np.full(M, -1, dtype=np.int64)
    np.maximum.at(latest_read, target, recency)
    by_pair = np.lexsort((recency, s_msg, target))
    target, s_msg, s_pos, s_op, recency = target[by_pair], s_msg[by_pair], s_pos[by_pair], s_op[by_pair], recency[by_pair]
    final = np.ones(len(target), dtype=bool)
    final[:-1] = (target[1:] != target[:-1]) | (s_msg[1:] != s_msg[:-1])
    target, s_msg, s_pos, s_op, recency = target[final], s_msg[final], s_pos[final], s_op[final], recency[final]

    A = sparse.csr_matrix(run.cites)
    cited = np.asarray(A[target, s_msg]).ravel() > 0
    covered = float(cited.sum() / A.nnz) if A.nnz else 0.0
    return ChoiceSets(
        publish=target,
        msg=s_msg,
        cited=cited,
        pos=s_pos.astype(np.int64),
        op=s_op.astype(np.int64),
        last=recency == latest_read[target],
        covered=covered,
    )
