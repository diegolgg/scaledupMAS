"""The tokenizer, the BM25 index, the ranking interface, the paper's rule, and its two ablations."""

from __future__ import annotations

import hashlib
import heapq
import math
import random
import re
from collections import Counter
from typing import Any, Protocol, runtime_checkable
from collections.abc import Sequence

from scalemas.types import Message


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")

VALID_RANKERS: tuple[str, ...] = ("scalemas", "bm25_only", "random_matching")

# One ranked match: (msg_id, citation weight, normalized relevance Rel(q, m) / max Rel).
Ranked = tuple[int, float, float]


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric words (joined across underscores); what search matches and X counts."""
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Incremental Okapi BM25 over an inverted index, with Lucene's non-negative IDF.

    Each word keeps the documents containing it, so a query touches only documents that share one of its
    words. Scores are computed in the same order of floating-point operations as a loop over every document
    (per document, query words in order of first appearance), so they are identical to it bit for bit.
    IDF log(1 + (N - df + 0.5) / (df + 0.5)) is positive whenever a word matches, even when N is 1 or 2.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0.0:
            raise ValueError(f"BM25 k1 must be >= 0, got {k1}")
        if not (0.0 <= b <= 1.0):
            raise ValueError(f"BM25 b must be in [0, 1], got {b}")
        self.k1 = k1
        self.b = b
        self._postings: dict[str, tuple[list[int], list[int]]] = {}  # word -> (doc ids, term frequencies)
        self._doc_len: dict[int, int] = {}
        self._total_len = 0

    @property
    def num_docs(self) -> int:
        return len(self._doc_len)

    def add_document(self, doc_id: int, text: str) -> None:
        if doc_id in self._doc_len:
            raise ValueError(f"Duplicate doc_id in BM25Index: {doc_id}")
        tokens = tokenize(text)
        self._doc_len[doc_id] = len(tokens)
        self._total_len += len(tokens)
        postings = self._postings
        for term, freq in Counter(tokens).items():
            plist = postings.get(term)
            if plist is None:
                postings[term] = ([doc_id], [freq])
            else:
                plist[0].append(doc_id)
                plist[1].append(freq)

    def score_all(self, query: str, candidate_ids: Sequence[int] | None = None) -> dict[int, float]:
        """BM25 scores of the documents that share a word with `query`, all of them positive.

        With `candidate_ids`, document counts and lengths are taken over that pool only (tasks use this to
        search the documents available at a step); the store always scores the whole index.
        """
        n_docs = len(self._doc_len)
        if n_docs == 0:
            return {}
        q_tf = Counter(tokenize(query))
        if not q_tf:
            return {}

        if candidate_ids is None:
            pool: set[int] | None = None
            pool_n = n_docs
            avgdl = self._total_len / pool_n
        else:
            pool_ids = [d for d in candidate_ids if d in self._doc_len]
            pool_n = len(pool_ids)
            if pool_n == 0:
                return {}
            pool = set(pool_ids)
            pool_total = sum(self._doc_len[d] for d in pool_ids)
            avgdl = (pool_total / pool_n) if pool_total > 0 else 1.0
        if avgdl <= 0.0:
            avgdl = 1.0

        k1 = self.k1
        b = self.b
        doc_len = self._doc_len
        scores: dict[int, float] = {}
        for term, q_count in q_tf.items():
            plist = self._postings.get(term)
            if plist is None:
                continue
            docs, tfs = plist
            if pool is None:
                df = len(docs)
            else:
                df = sum(1 for d in docs if d in pool)
                if df == 0:
                    continue
            idf = math.log(1.0 + (pool_n - df + 0.5) / (df + 0.5))
            if idf <= 0.0:
                continue
            w = q_count * idf
            for d, freq in zip(docs, tfs):
                if pool is not None and d not in pool:
                    continue
                denom_base = k1 * (1.0 - b + b * (doc_len[d] / avgdl))
                scores[d] = scores.get(d, 0.0) + w * (freq * (k1 + 1.0)) / (freq + denom_base)
        return scores


@runtime_checkable
class Ranker(Protocol):
    """A ranking rule: what a citation does, what a step does, and how a query orders its matches."""

    @property
    def name(self) -> str: ...

    def params(self) -> dict[str, Any]:
        """Everything needed to rebuild this rule (written to the manifest)."""
        ...

    def on_publish(self, msg: Message, messages: Sequence[Message]) -> None:
        """A new message enters at the initial weight, and each message it cites gains weight."""
        ...

    def on_end_step(self, step: int) -> None:
        """The end of a step, at which all weights decay."""
        ...

    def weight(self, msg_id: int) -> float:
        """The current weight s_m (recorded, never shown)."""
        ...

    def weights(self) -> list[float]:
        """Every message's current weight, indexed by msg_id."""
        ...

    def order(self, rel: dict[int, float], n: int, *, query: str = "", search_seq: int = 0) -> list[Ranked]:
        """The `n` best matches, best first, from raw relevance scores that are all positive."""
        ...


class ScaleMASRanker:
    """The paper's rule (Eq. 1 and Section 2.3 of Qi et al., 2026).

    A message starts at s0; each citing message moves it by s <- s + alpha (1 - s), once per citing message;
    every step ends with s <- gamma s; a search scores a match by s_m + Rel(q, m) / max Rel and ties go to the
    earlier message.
    """

    def __init__(
        self,
        alpha: float = 0.3,
        gamma: float = 0.98,
        s0: float = 0.0,
        allow_self_citation_weight: bool = True,
    ) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {gamma}")
        if not (0.0 <= s0 < 1.0):
            raise ValueError(f"s0 must be in [0, 1), got {s0}")
        self.alpha = alpha
        self.gamma = gamma
        self.s0 = s0
        self.allow_self_citation_weight = allow_self_citation_weight
        self._w: list[float] = []

    @property
    def name(self) -> str:
        return "scalemas"

    def params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "s0": self.s0,
            "allow_self_citation_weight": self.allow_self_citation_weight,
        }

    def on_publish(self, msg: Message, messages: Sequence[Message]) -> None:
        if msg.msg_id != len(self._w):
            raise ValueError(f"Messages must be published in address order (expected {len(self._w)}, got {msg.msg_id})")
        self._w.append(self.s0)
        w = self._w
        for cited in msg.msg_refs:  # deduplicated, so each cited message moves once per citing message
            if not self.allow_self_citation_weight and messages[cited].author == msg.author:
                continue
            cur = w[cited]
            w[cited] = cur + self.alpha * (1.0 - cur)

    def on_end_step(self, step: int) -> None:
        del step
        g = self.gamma
        self._w = [s * g for s in self._w]

    def weight(self, msg_id: int) -> float:
        return self._w[msg_id]

    def weights(self) -> list[float]:
        return list(self._w)

    def order(self, rel: dict[int, float], n: int, *, query: str = "", search_seq: int = 0) -> list[Ranked]:
        del query, search_seq
        if not rel or n <= 0:
            return []
        max_rel = max(rel.values())
        w = self._w
        items = [(mid, w[mid], raw / max_rel) for mid, raw in rel.items()]
        return heapq.nsmallest(n, items, key=lambda it: (-(it[1] + it[2]), it[0]))


class BM25OnlyRanker(ScaleMASRanker):
    """Ablation: order by relevance alone, while still keeping weights so that the record can show them."""

    @property
    def name(self) -> str:
        return "bm25_only"

    def order(self, rel: dict[int, float], n: int, *, query: str = "", search_seq: int = 0) -> list[Ranked]:
        del query, search_seq
        if not rel or n <= 0:
            return []
        max_rel = max(rel.values())
        w = self._w
        items = [(mid, w[mid], raw / max_rel) for mid, raw in rel.items()]
        return heapq.nsmallest(n, items, key=lambda it: (-it[2], it[0]))


class RandomMatchingRanker(ScaleMASRanker):
    """Ablation (the paper's Fig. 10): a random order among matches, fixed by the seed, the search, and the query."""

    def __init__(
        self,
        seed: int = 0,
        alpha: float = 0.3,
        gamma: float = 0.98,
        s0: float = 0.0,
        allow_self_citation_weight: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, gamma=gamma, s0=s0, allow_self_citation_weight=allow_self_citation_weight)
        self.seed = seed

    @property
    def name(self) -> str:
        return "random_matching"

    def params(self) -> dict[str, Any]:
        p = super().params()
        p["seed"] = self.seed
        return p

    def order(self, rel: dict[int, float], n: int, *, query: str = "", search_seq: int = 0) -> list[Ranked]:
        if not rel or n <= 0:
            return []
        max_rel = max(rel.values())
        digest = hashlib.sha256(f"{self.seed}:{search_seq}:{query}".encode()).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        keyed = [(rng.random(), mid) for mid in sorted(rel)]
        best = heapq.nsmallest(n, keyed, key=lambda kv: (-kv[0], kv[1]))
        w = self._w
        return [(mid, w[mid], rel[mid] / max_rel) for _, mid in best]


def build_ranker(
    name: str,
    *,
    alpha: float = 0.3,
    gamma: float = 0.98,
    s0: float = 0.0,
    seed: int = 0,
    allow_self_citation_weight: bool = True,
    extra_params: dict[str, Any] | None = None,
) -> Ranker:
    """Build a rule by name; the CLI and replay both go through here."""
    key = name.strip().lower()
    common = {"alpha": alpha, "gamma": gamma, "s0": s0, "allow_self_citation_weight": allow_self_citation_weight}
    if key == "scalemas":
        return ScaleMASRanker(**common)
    if key in ("bm25_only", "bm25"):
        return BM25OnlyRanker(**common)
    if key in ("random", "random_matching"):
        return RandomMatchingRanker(seed=int((extra_params or {}).get("seed", seed)), **common)
    raise ValueError(f"Unknown ranker {name!r}. Valid rankers: {', '.join(VALID_RANKERS)}")


def ranker_from_params(params: dict[str, Any]) -> Ranker:
    """Rebuild the exact rule a run used from `manifest['ranker']`."""
    if not isinstance(params, dict) or not params.get("name"):
        raise ValueError(f"Invalid ranker params in manifest: {params!r}")
    return build_ranker(
        str(params["name"]),
        alpha=float(params.get("alpha", 0.3)),
        gamma=float(params.get("gamma", 0.98)),
        s0=float(params.get("s0", 0.0)),
        seed=int(params.get("seed", 0)),
        allow_self_citation_weight=bool(params.get("allow_self_citation_weight", True)),
        extra_params=params,
    )
