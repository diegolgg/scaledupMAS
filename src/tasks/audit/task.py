"""ContradictionAuditTask: the TaskAdapter for a frozen contradiction-audit instance (SPEC.md, Sections 3-4).

Agents get `fetch_snippet(index)` and an exact, case-insensitive `search_snippet(text)`, a random
starting position, and report a contradiction as a pair of snippet indices. With the store, a
report is also published as a message whose rationale quotes both snippets verbatim, and a quote
that is not verbatim is rejected. Scoring uses snippet indices only (see `scoring.py`).

In sharded mode (`shards=S`) each agent holds one of S shards, the two halves of every planted pair
lie in different shards, and an agent can fetch and search only its own, so that pairs are found
only through the store. A report then cites and quotes a half held by others through a message
that cites it.
"""

from __future__ import annotations

import bisect
import json
import random
import re
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from scalemas.prompts import FORCED_SUBMISSION_PROMPT
from scalemas.substrate import parse_message_address
from scalemas.types import (
    AgentSubmission,
    ChatMessage,
    LLMResponse,
    Message,
    SubstrateMode,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from swarm.llm import MockClient
from tasks.audit.edits import normalize_for_match, normalize_ws
from tasks.audit.scoring import PairKey, parse_pairs, random_report, score_reports

# Sub-task prefix the runner gives the message that records an agent's final answer.
FINAL_ANSWER_PREFIX = "Submitted final answer for "
MIN_QUOTE_CHARS = 12

_REF = re.compile(r"^Snippet(\d+)$")
_REF_LOOSE = re.compile(r"^snippet\s*(\d+)$", re.IGNORECASE)
_STRICT_PAIR = re.compile(r'"pair"\s*:\s*\[\s*"?(?:Snippet)?(\d+)"?\s*,\s*"?(?:Snippet)?(\d+)"?\s*\]', re.IGNORECASE)


@dataclass(frozen=True)
class AuditSnippet:
    index: int
    project: str
    path: str
    text: str
    source: str = ""

    @property
    def ref(self) -> str:
        return f"Snippet{self.index}"

    def render(self) -> str:
        return f"File: {self.path}\n{self.text}"


@dataclass(frozen=True)
class PlantedPair:
    pair_id: str
    project: str
    kind: str
    edited: int
    partner: int
    subject: str = ""
    conflict: str = ""
    partner_quote: str = ""
    sentences: tuple[str, ...] = ()
    markers: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def key(self) -> PairKey:
        return PairKey(self.pair_id, self.edited, self.partner)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PlantedPair:
        known = {"pair_id", "project", "kind", "edited", "partner", "subject", "conflict", "partner_quote", "sentences", "markers"}
        return cls(
            pair_id=str(d["pair_id"]),
            project=str(d["project"]),
            kind=str(d.get("kind", "")),
            edited=int(d["edited"]),
            partner=int(d["partner"]),
            subject=str(d.get("subject", "")),
            conflict=str(d.get("conflict", "")),
            partner_quote=str(d.get("partner_quote", "")),
            sentences=tuple(d.get("sentences", ())),
            markers=tuple(d.get("markers", ())),
            extra={k: v for k, v in d.items() if k not in known},
        )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _has_bigram(text_words: str, markers: Sequence[str]) -> bool:
    padded = f" {text_words} "
    return any(f" {m} " in padded for m in markers)


K = TypeVar("K", bound=Hashable)


def _quote_sources(content: str, cited_norm: Mapping[K, str]) -> set[K] | None:
    """Sources containing every piece of a quote (pieces split at ellipses); None if it is too short to check."""
    q = normalize_for_match(content)
    pieces = [p.strip() for p in re.split(r"\.\.\.|…", q) if len(p.strip()) >= MIN_QUOTE_CHARS]
    if not pieces:
        return None
    return {k for k, norm in cited_norm.items() if all(p in norm for p in pieces)}


def extract_quotes(rationale: str, cited_norm: Mapping[K, str]) -> tuple[list[tuple[str, set[K]]], list[str]]:
    """Verbatim quotes (with the sources they come from) and non-verbatim quotes in a rationale.

    `cited_norm` maps each cited source, a snippet or in sharded mode also a message, to its normalized text.
    Quoted text often contains double quotes of its own, so an opening quote may close at the
    next quote or, skipping one or two inner pairs, at a later one; the first closing that yields
    verbatim text wins. Curly quotes pair unambiguously.
    """
    good: list[tuple[str, set[K]]] = []
    bad: list[str] = []
    for a, b in re.findall(r"“([^”]+)”|‘([^’]{12,})’", rationale):
        content = a or b
        src = _quote_sources(content, cited_norm)
        if src is None:
            continue
        (good.append((content, src)) if src else bad.append(content))
    pos = [k for k, ch in enumerate(rationale) if ch == '"']
    k = 0
    while k + 1 < len(pos):
        accepted = False
        for close in (k + 1, k + 3, k + 5):
            if close >= len(pos):
                break
            content = rationale[pos[k] + 1 : pos[close]]
            src = _quote_sources(content, cited_norm)
            if src is None and close == k + 1:
                accepted = True  # too short to check, e.g. a quoted option name
                k = close + 1
                break
            if src:
                good.append((content, src))
                accepted = True
                k = close + 1
                break
        if not accepted:
            bad.append(rationale[pos[k] + 1 : pos[k + 1]])
            k += 2
    return good, bad


_STOP = frozenset(
    "the a an and or of to in on for with by from as at is are was were be been it its this that these those not no "
    "can may will would should could must also only than then there their they which who what when where how into "
    "does do did has have had".split()
)


def _content_markers(markers: Sequence[str]) -> list[str]:
    """Markers that contain a content word, so that "is not" alone does not mark a message."""
    out = [m for m in markers if any(len(w) >= 4 and w not in _STOP for w in m.split())]
    return out or list(markers)


def strict_pairs(text: str, num_snippets: int) -> list[tuple[int, int]]:
    """Only explicit `"pair": [i, j]` reports, as published in messages."""
    out: list[tuple[int, int]] = []
    for m in _STRICT_PAIR.finditer(text or ""):
        i, j = int(m.group(1)), int(m.group(2))
        if i != j and i < num_snippets and j < num_snippets:
            p = (min(i, j), max(i, j))
            if p not in out:
                out.append(p)
    return out


# The topic blocks of audit-v1-x8's projects, close in subject and in snippet count (304, 272, 256 and 240 snippets).
TOPIC_BLOCKS_V1: tuple[tuple[str, ...], ...] = (
    ("jax", "pytorch", "transformers"),
    ("kubernetes", "ray"),
    ("docker", "linux", "llvm"),
    ("cpython", "godot", "numpy", "pandas", "sqlalchemy", "sympy"),
)


def parse_topic_blocks(spec: str) -> tuple[tuple[str, ...], ...]:
    """`v1` for TOPIC_BLOCKS_V1, or blocks separated by ';' of projects separated by ',' (e.g. 'a,b;c;d,e')."""
    if spec.strip() == "v1":
        return TOPIC_BLOCKS_V1
    blocks = tuple(tuple(p.strip() for p in b.split(",") if p.strip()) for b in spec.split(";") if b.strip())
    if len(blocks) < 2:
        raise ValueError(f"Topic blocks need at least two blocks, not {spec!r}.")
    return blocks


def topic_holdings(num_blocks: int) -> tuple[tuple[int, ...], ...]:
    """The holding sets of topic mode: each block alone (pure agents), then each pair of blocks (mixed agents)."""
    return tuple((b,) for b in range(num_blocks)) + tuple(
        (b, c) for b in range(num_blocks) for c in range(b + 1, num_blocks)
    )


def assign_shards(
    snippets: Sequence[AuditSnippet], pairs: Sequence[PlantedPair], num_shards: int, rng: random.Random
) -> list[int]:
    """The shard of each snippet, with the two halves of every planted pair in different shards.

    Each project's snippets are shuffled and dealt in turn to the shards, the deal running on from one project to the
    next, so that shard sizes differ by at most one and so do a project's counts in any two shards. A pair dealt into
    one shard then has a half swapped with a snippet of its project in another shard, chosen so that the swap puts no
    other pair's halves together, which keeps both properties. Only a project too small for any such swap borrows a
    snippet of another project.
    """
    if not 2 <= num_shards <= len(snippets):
        raise ValueError(f"The number of shards must be in 2..{len(snippets)}, not {num_shards}.")
    projects: dict[str, list[int]] = {}
    for s in snippets:
        projects.setdefault(s.project, []).append(s.index)
    order: list[int] = []
    for name in sorted(projects):
        members = list(projects[name])
        rng.shuffle(members)
        order.extend(members)
    offset = rng.randrange(num_shards)
    shard = [0] * len(snippets)
    for t, i in enumerate(order):
        shard[i] = (offset + t) % num_shards

    partners: dict[int, list[int]] = {}
    for p in pairs:
        partners.setdefault(p.edited, []).append(p.partner)
        partners.setdefault(p.partner, []).append(p.edited)

    def swappable(a: int, b: int) -> bool:
        """Whether a and b can trade shards without putting either beside one of its partners."""
        sa, sb = shard[a], shard[b]
        if sa == sb:
            return False
        after = {a: sb, b: sa}
        return all(after.get(x, shard[x]) != sb for x in partners.get(a, ())) and all(
            after.get(y, shard[y]) != sa for y in partners.get(b, ())
        )

    for p in pairs:
        if shard[p.edited] != shard[p.partner]:
            continue
        halves = (p.edited, p.partner)
        moves = [(h, b) for h in halves for b in projects[snippets[h].project] if swappable(h, b)]
        if not moves:
            moves = [(h, b) for h in halves for b in range(len(snippets)) if swappable(h, b)]
        if not moves:
            raise ValueError(f"Cannot put the halves of planted pair {p.pair_id} in different shards.")
        a, b = moves[rng.randrange(len(moves))]
        shard[a], shard[b] = shard[b], shard[a]
    return shard


def format_ranges(indices: Sequence[int]) -> str:
    """Indices written compactly, consecutive runs as ranges: [0, 1, 2, 5, 7, 8] -> "0-2, 5, 7-8"."""
    xs = sorted(indices)
    out: list[str] = []
    k = 0
    while k < len(xs):
        j = k
        while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
            j += 1
        out.append(str(xs[k]) if j == k else f"{xs[k]}-{xs[j]}")
        k = j + 1
    return ", ".join(out)


def _agent_index(agent_id: str) -> int | None:
    tail = agent_id.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


DIGEST_HINT = (
    "If you have `publish_message`, publish a digest of each snippet as you read it, written as "
    '"I\'ve digested snippet N (file, topic). Key checkable claims: ...", with the specific values, defaults, '
    "conditions and behaviors it states, and citing the snippet, so that agents who hold other snippets can find it. "
    "When you read a snippet, search the datastore with its own key sentences for claims about the same subject, "
    "and compare them with it.\n\n"
)


class ContradictionAuditTask:
    """TaskAdapter over a frozen instance: snippets, planted pairs, tools, validation, labels, and scoring."""

    def __init__(
        self,
        snippets: Sequence[AuditSnippet],
        pairs: Sequence[PlantedPair],
        *,
        name: str = "audit",
        corpus_hash: str = "",
        level: int | None = None,
        placebo: bool = False,
        search_max_hits: int = 10,
        context_chars: int = 160,
        mock_policy: str = "scripted",
        mock_reports: int = 10,
        mock_reads: int = 6,
        task_id: str | None = None,
        shards: int | None = None,
        shard_seed: int = 0,
        publish_hint: bool = True,
        digest_hint: bool = False,
        topic_blocks: Sequence[Sequence[str]] | None = None,
    ) -> None:
        if topic_blocks is not None and shards is not None:
            raise ValueError("Give shards or topic_blocks, not both.")
        if [s.index for s in snippets] != list(range(len(snippets))):
            raise ValueError("snippets must be numbered 0..S-1 in order")
        for p in pairs:
            if not (0 <= p.edited < len(snippets) and 0 <= p.partner < len(snippets)) or p.edited == p.partner:
                raise ValueError(f"planted pair {p.pair_id} has invalid indices")
        self.snippets = tuple(snippets)
        self.pairs = tuple(pairs)
        self.name = name
        self.corpus_hash = corpus_hash
        self.level = level
        self.placebo = placebo
        self.search_max_hits = search_max_hits
        self.context_chars = context_chars
        self.mock_policy = mock_policy
        self.mock_reports = mock_reports
        self.mock_reads = mock_reads
        suffix = (
            ("_placebo" if placebo else "")
            + (f"_shards{shards}" if shards else "")
            + (f"_topics{len(topic_blocks)}" if topic_blocks is not None else "")
            + ("" if publish_hint else "_nohint")
            + ("_digest" if digest_hint else "")
        )
        self._task_id = task_id or f"audit_{name}{suffix}"
        self._norm = [normalize_for_match(s.render()) for s in self.snippets]
        self._projects = sorted({s.project for s in self.snippets})
        self._fetched: dict[str, list[int]] = {}
        self._search_hits: dict[str, set[int]] = {}
        self._searches: dict[str, int] = {}
        self._starts: dict[tuple[int, int], list[int]] = {}
        # Sharded mode. The placebo shares the instance's name and pairs, so it gets the same shards.
        self.shards = shards
        self.shard_seed = shard_seed
        # Without the hint the prompt carries no task-specific instruction on what to publish, as in the paper,
        # whose audit prompt was shared with methods that had no store; publishing then follows the store's own
        # prompt, which asks for intermediate work. The publish check still enforces the quote rule.
        self.publish_hint = publish_hint
        # With the digest hint agents are asked to publish what they read as they go, the sharing that Silo-Bench's
        # agents do; without it, Qwen3.8-27B published almost nothing but finished reports, even with shards.
        self.digest_hint = digest_hint
        self.snippet_shard: tuple[int, ...] = ()
        self._shard_members: tuple[tuple[int, ...], ...] = ()
        self._shard_sets: tuple[frozenset[int], ...] = ()
        self._refused: dict[str, int] = {}  # agent -> fetches of snippets it does not hold
        self._num_agents = 0  # as the agents' instructions were given
        self._msg_norm: dict[int, str] = {}  # message -> its normalized text, which a report may quote
        self._msg_snippets: dict[int, tuple[int, ...]] = {}  # message -> the snippets it cites
        # Topic mode. The projects are grouped into K topic blocks, and the "shards" are the holding sets of
        # `topic_holdings`: each block alone, then each pair of blocks, which overlap. Agent a holds set a mod S, so an
        # agent is pure (one block) or mixed (two, half each), a known membership for mixed-membership estimators.
        # A snippet's entry in `snippet_shard` is then its block. Pairs lie within a project and so within a block.
        self.topic_blocks: tuple[tuple[str, ...], ...] | None = None
        self.shard_blocks: tuple[tuple[int, ...], ...] = ()
        if shards is not None:
            rng = random.Random(f"audit-shards:{name}:{shards}:{shard_seed}")
            self.snippet_shard = tuple(assign_shards(self.snippets, self.pairs, shards, rng))
            self._shard_members = tuple(
                tuple(i for i, s in enumerate(self.snippet_shard) if s == k) for k in range(shards)
            )
            self._shard_sets = tuple(frozenset(m) for m in self._shard_members)
        elif topic_blocks is not None:
            blocks = tuple(tuple(b) for b in topic_blocks)
            block_of = {p: k for k, b in enumerate(blocks) for p in b}
            if len(block_of) != sum(len(b) for b in blocks):
                raise ValueError("A project appears in more than one topic block.")
            missing = sorted(set(self._projects) - set(block_of))
            if missing:
                raise ValueError(f"Projects in no topic block: {', '.join(missing)}.")
            self.topic_blocks = blocks
            self.shard_blocks = topic_holdings(len(blocks))
            self.shards = len(self.shard_blocks)
            self.snippet_shard = tuple(block_of[s.project] for s in self.snippets)
            self._shard_members = tuple(
                tuple(i for i, b in enumerate(self.snippet_shard) if b in held) for held in self.shard_blocks
            )
            self._shard_sets = tuple(frozenset(m) for m in self._shard_members)

    @classmethod
    def from_frozen(cls, path: Path | str, *, placebo: bool = False, **kwargs: Any) -> ContradictionAuditTask:
        root = Path(path)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        rows = _read_jsonl(root / ("placebo.jsonl" if placebo else "corpus.jsonl"))
        snippets = [
            AuditSnippet(int(r["index"]), str(r["project"]), str(r["path"]), str(r["text"]), str(r.get("source", "")))
            for r in rows
        ]
        pairs_doc = json.loads((root / "pairs.json").read_text(encoding="utf-8"))
        pairs = [PlantedPair.from_dict(d) for d in pairs_doc["pairs"]]
        return cls(
            snippets,
            pairs,
            name=str(manifest["name"]),
            corpus_hash=str(manifest.get("corpus_hash", "")),
            level=manifest.get("params", {}).get("level"),
            placebo=placebo,
            **kwargs,
        )

    # -- TaskAdapter: identity and prompt ---------------------------------------------------------

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def benchmark_name(self) -> str:
        return "contradiction_audit"

    @property
    def num_snippets(self) -> int:
        return len(self.snippets)

    def agent_shard(self, agent_index: int) -> int:
        """The shard an agent holds in sharded mode: agent a holds shard a mod S."""
        if self.shards is None:
            raise ValueError("This task is not sharded.")
        return agent_index % self.shards

    def held_snippets(self, agent_index: int) -> tuple[int, ...]:
        """The snippets an agent can fetch and search, in index order: all of them, or in sharded mode its shard's."""
        if self.shards is None:
            return tuple(range(self.num_snippets))
        return self._shard_members[self.agent_shard(agent_index)]

    def _shard_of(self, agent_id: str) -> int:
        idx = _agent_index(agent_id)
        if idx is None:
            raise ValueError(f"Cannot tell which shard {agent_id!r} holds.")
        return self.agent_shard(idx)

    def _holds(self, agent_id: str, i: int) -> bool:
        return self.shards is None or i in self._shard_sets[self._shard_of(agent_id)]

    def metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "instance": self.name,
            "corpus_hash": self.corpus_hash,
            "level": self.level,
            "placebo": self.placebo,
            "num_snippets": self.num_snippets,
            "num_pairs": len(self.pairs),
            "projects": self._projects,
            "gold_docids": sorted({f"Snippet{i}" for p in self.pairs for i in (p.edited, p.partner)}),
            "pairs": [
                {
                    "pair_id": p.pair_id,
                    "project": p.project,
                    "kind": p.kind,
                    "edited": p.edited,
                    "partner": p.partner,
                    "adjacent": abs(p.edited - p.partner) == 1,
                }
                for p in self.pairs
            ],
        }
        if self.shards is not None:
            meta["shards"] = {
                "num_shards": self.shards,
                "seed": self.shard_seed,
                "rule": "agent_<a> holds shard a mod num_shards",
                "sizes": [len(m) for m in self._shard_members],
                "snippet_shard": list(self.snippet_shard),
            }
            if self.topic_blocks is not None:
                meta["shards"]["topic_blocks"] = [list(b) for b in self.topic_blocks]
                meta["shards"]["shard_blocks"] = [list(b) for b in self.shard_blocks]
                meta["shards"]["snippet_shard_is"] = "the snippet's topic block"
        return meta

    def start_position(self, agent_index: int, num_agents: int, seed: int) -> int:
        key = (num_agents, seed)
        if key not in self._starts:
            rng = random.Random(f"audit-start:{self.name}:{seed}")
            if self.shards is None:
                self._starts[key] = [rng.randrange(self.num_snippets) for _ in range(num_agents)]
            else:  # a snippet of the agent's own shard
                held = [self.held_snippets(a) for a in range(num_agents)]
                self._starts[key] = [h[rng.randrange(len(h))] for h in held]
        return self._starts[key][agent_index]

    def agent_instructions(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> str:
        del agent_id
        if self.shards is not None and seed != self.shard_seed:
            raise ValueError(f"The shards were drawn for seed {self.shard_seed}, not {seed}; build the task with the run's.")
        s = self.num_snippets
        start = self.start_position(agent_index, num_agents, seed)
        projects = ", ".join(self._projects)
        intro = (
            f"Audit a corpus of software documentation for contradictions.\n\n"
            f"The corpus holds {s} snippets of the documentation of {projects}, numbered 0 to {s - 1}. "
            "Each snippet begins with a line naming the file it comes from. A contradiction is a pair of "
            "snippets that make claims which cannot both be true. Find as many such pairs as you can.\n\n"
        )
        answer = (
            "Your final answer (`submit_answer`) is a JSON list of every pair you are confident of, e.g. "
            '`[{"pair": [3, 17], "reason": "..."}]`, or `[]` if you found none.'
        )
        if self.shards is not None:
            self._num_agents = max(self._num_agents, num_agents)  # for the record of each agent's shard
            held = self.held_snippets(agent_index)
            return (
                intro
                + "Tools:\n"
                "- `fetch_snippet(index)` returns a snippet you hold in full. You may cite a snippet only after "
                "fetching it, as `Snippet<index>` (e.g. `Snippet12`).\n"
                f"- `search_snippet(text)` is an exact, case-insensitive text search over the snippets you hold, "
                f"returning up to {self.search_max_hits} matching snippets with the context of each match.\n\n"
                f"You are one of {num_agents} agents. You hold {len(held)} of the snippets, namely "
                f"{format_ranges(held)}. Other agents hold the rest, which you cannot fetch. If you have "
                "`search_datastore`, the datastore is how to learn what they have read. "
                f"Start reading at snippet {start}.\n\n"
                + (
                    "If you have `publish_message`, publish every contradiction you find as a message whose artifact is "
                    '`Contradiction found: {"pair": [i, j], "reason": "<why the two cannot both be true>"}`, whose refs '
                    "cite each of the two snippets, as `Snippet<index>` if you hold it and otherwise through a message "
                    "that cites it, and whose rationale quotes the conflicting text of both verbatim, each quote in double "
                    "quotes and taken from that snippet or message. A quote that is not verbatim text of the cited "
                    "snippets or messages is rejected.\n\n"
                    if self.publish_hint
                    else ""
                )
                + (DIGEST_HINT if self.digest_hint else "")
                + answer
            )
        return (
            intro
            + "Tools:\n"
            "- `fetch_snippet(index)` returns a snippet in full. You may cite a snippet only after fetching it, "
            "as `Snippet<index>` (e.g. `Snippet12`).\n"
            f"- `search_snippet(text)` is an exact, case-insensitive text search over all snippets, returning up to "
            f"{self.search_max_hits} matching snippets with the context of each match.\n\n"
            f"You are one of {num_agents} agents. Start reading at snippet {start}.\n\n"
            + (
                "If you have `publish_message`, publish every contradiction you find as a message whose artifact is "
                '`Contradiction found: {"pair": [i, j], "reason": "<why the two cannot both be true>"}`, whose refs '
                "include `Snippet<i>` and `Snippet<j>`, and whose rationale quotes the conflicting text of both snippets "
                "verbatim, each quote in double quotes. A quote that is not verbatim text of the cited snippets is "
                "rejected.\n\n"
                if self.publish_hint
                else ""
            )
            + (DIGEST_HINT if self.digest_hint else "")
            + answer
        )

    # -- TaskAdapter: tools -----------------------------------------------------------------------

    def tool_specs(self) -> Sequence[ToolSpec]:
        sharded = self.shards is not None
        scope = "the snippets you hold" if sharded else "all snippets"
        return (
            ToolSpec(
                name="fetch_snippet",
                description=(
                    (
                        "Return snippet `index`, one of the snippets you hold, in full."
                        if sharded
                        else f"Return snippet `index` (0..{self.num_snippets - 1}) in full."
                    )
                    + " A fetched snippet can be cited as Snippet<index>."
                ),
                parameters={
                    "type": "object",
                    "properties": {"index": {"type": "integer", "description": "Snippet index."}},
                    "required": ["index"],
                },
            ),
            ToolSpec(
                name="search_snippet",
                description=(
                    f"Exact, case-insensitive text search over {scope} (runs of whitespace match any "
                    f"whitespace). Returns up to {self.search_max_hits} matching snippets with the context of "
                    "each match, and the total number of matching snippets."
                ),
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string", "description": "Exact text to find (at least 3 characters)."}},
                    "required": ["text"],
                },
            ),
        )

    def _index_arg(self, raw: Any) -> int | None:
        s = str(raw).strip()
        m = _REF.match(s) or _REF_LOOSE.match(s)
        if m:
            s = m.group(1)
        try:
            i = int(s)
        except ValueError:
            return None
        return i if 0 <= i < self.num_snippets else None

    async def call_tool(self, agent_id: str, tool_name: str, arguments: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        if tool_name == "fetch_snippet":
            i = self._index_arg(arguments.get("index", ""))
            if i is None:
                return json.dumps({"error": f"`index` must be an integer in 0..{self.num_snippets - 1}."}), ()
            if not self._holds(agent_id, i):
                self._refused[agent_id] = self._refused.get(agent_id, 0) + 1
                return json.dumps({"error": f"Snippet{i} is held by other agents, so you cannot fetch it."}), ()
            fetched = self._fetched.setdefault(agent_id, [])
            if i not in fetched:
                fetched.append(i)
            snip = self.snippets[i]
            return json.dumps({"index": i, "ref": snip.ref, "text": snip.render()}, ensure_ascii=False), (snip.ref,)

        if tool_name == "search_snippet":
            query = normalize_for_match(str(arguments.get("text", "")))
            if len(query) < 3:
                return json.dumps({"error": "`text` must have at least 3 characters."}), ()
            self._searches[agent_id] = self._searches.get(agent_id, 0) + 1
            hits = self._search_hits.setdefault(agent_id, set())
            results: list[dict[str, Any]] = []
            total = 0
            scope = range(self.num_snippets) if self.shards is None else self._shard_members[self._shard_of(agent_id)]
            for i in scope:
                norm = self._norm[i]
                pos = norm.find(query)
                if pos < 0:
                    continue
                total += 1
                if len(results) >= self.search_max_hits:
                    continue
                hits.add(i)
                a = max(0, pos - self.context_chars)
                b = min(len(norm), pos + len(query) + self.context_chars)
                context = ("..." if a > 0 else "") + norm[a:b] + ("..." if b < len(norm) else "")
                results.append(
                    {"index": i, "file": self.snippets[i].path, "matches": norm.count(query), "context": context}
                )
            payload = {"text": arguments.get("text", ""), "total_matching_snippets": total, "results": results}
            return json.dumps(payload, ensure_ascii=False), ()

        raise ValueError(f"Unknown contradiction-audit tool: {tool_name}")

    def initial_seen_resources(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> set[str]:
        del agent_id, agent_index, num_agents, seed
        return set()

    # -- TaskAdapter: validation ------------------------------------------------------------------

    def _ref_index(self, ref: str) -> int | None:
        m = _REF.match(ref.strip())
        if not m:
            return None
        i = int(m.group(1))
        return i if i < self.num_snippets else None

    def validate_resource_ref(self, agent_id: str, ref: str, seen_resources: set[str], enforce_seen: bool) -> str | None:
        i = self._ref_index(ref)
        if i is None:
            loose = _REF_LOOSE.match(ref.strip())
            if loose and int(loose.group(1)) < self.num_snippets:
                return f"Write snippet refs exactly as Snippet{int(loose.group(1))}."
            return f"'{ref}' is not a snippet; cite snippets as Snippet<index> with index 0..{self.num_snippets - 1}."
        if enforce_seen and f"Snippet{i}" not in seen_resources:
            if not self._holds(agent_id, i):
                return f"Snippet{i} is held by other agents, so you cannot cite it; cite a message that cites it."
            return f"Snippet{i} has not been fetched by you yet; call fetch_snippet({i}) before citing it."
        return None

    def validate_publish(
        self,
        agent_id: str,
        sub_task: str,
        artifact: str,
        rationale: str,
        refs: tuple[str, ...],
    ) -> str | None:
        """A published report must cite both snippets and quote each verbatim; other messages pass."""
        if sub_task.startswith(FINAL_ANSWER_PREFIX):
            return None  # final answers are scored, not quote-checked
        reported = strict_pairs(f"{sub_task}\n{artifact}", self.num_snippets)
        if not reported:
            return None
        if self.shards is not None:
            return self._validate_sharded_report(agent_id, reported, rationale, refs)
        cited = {i for r in refs if (i := self._ref_index(r)) is not None}
        for i, j in reported:
            missing = [f"Snippet{k}" for k in (i, j) if k not in cited]
            if missing:
                return f"A contradiction report must cite both snippets of the pair; add {', '.join(missing)} to refs."
        cited_norm = {k: self._norm[k] for k in cited}
        good, bad = extract_quotes(rationale, cited_norm)
        if bad:
            return f'The quote "{bad[0][:100]}" is not verbatim text of the snippets this message cites.'
        quoted_from = {k for _q, sources in good for k in sources}
        for i, j in reported:
            missing = [f"Snippet{k}" for k in (i, j) if k not in quoted_from]
            if missing:
                return (
                    f"The rationale must quote the conflicting text of both Snippet{i} and Snippet{j} verbatim, in "
                    f"double quotes; no verbatim quote from {', '.join(missing)} was found."
                )
        return None

    def _validate_sharded_report(
        self, agent_id: str, reported: Sequence[tuple[int, int]], rationale: str, refs: tuple[str, ...]
    ) -> str | None:
        """A report in sharded mode, whose author can fetch only the snippets of its own shard.

        A half the author holds is cited as `Snippet<i>` and quoted verbatim from the snippet, as without shards. A
        half held by others is cited through a message that cites it and quoted verbatim from that message, since the
        message is all the author could read of it: the quote is checked against the text the author was shown, as a
        quote of a snippet is against the snippet. A message does not stand in for a snippet the author holds, so that
        an agent cannot pass off its own paraphrase of a snippet it can read as a quote.
        """
        cited = {i for r in refs if (i := self._ref_index(r)) is not None}
        msgs = [m for r in refs if (m := parse_message_address(r)) is not None and m in self._msg_norm]
        via = {k for m in msgs for k in self._msg_snippets[m]}
        for i, j in reported:
            for k in (i, j):
                if self._holds(agent_id, k) and k not in cited:
                    return f"A contradiction report must cite both snippets of the pair; add Snippet{k} to refs."
                if not self._holds(agent_id, k) and k not in via:
                    return f"Snippet{k} is held by other agents, so cite a message that cites it and quote it from there."
        sources: dict[tuple[str, int], str] = {("snippet", k): self._norm[k] for k in cited}
        sources.update({("message", m): self._msg_norm[m] for m in msgs})
        good, bad = extract_quotes(rationale, sources)
        if bad:
            return f'The quote "{bad[0][:100]}" is not verbatim text of the snippets or messages this message cites.'
        quoted_from: set[int] = set()
        for _q, found_in in good:
            for kind, key in found_in:
                if kind == "snippet":
                    quoted_from.add(key)
                else:
                    quoted_from.update(k for k in self._msg_snippets[key] if not self._holds(agent_id, k))
        for i, j in reported:
            missing = [f"Snippet{k}" for k in (i, j) if k not in quoted_from]
            if missing:
                return (
                    f"The rationale must quote the conflicting text of both Snippet{i} and Snippet{j} verbatim, in "
                    "double quotes, a snippet you hold from the snippet and one held by others from a cited message "
                    f"that cites it; no such quote of {', '.join(missing)} was found."
                )
        return None

    # -- TaskAdapter: labels ----------------------------------------------------------------------

    def tag_message(self, msg: Message) -> dict[str, Any]:
        """Labels for the record (never shown to agents): question, domain, claim, right, and helpers."""
        cited = sorted({i for r in msg.resource_refs if (i := self._ref_index(r)) is not None})
        if self.shards is not None and getattr(msg, "msg_id", None) is not None:
            # The store tags each message once, when it is accepted and so before any later message can cite it;
            # a report in sharded mode may quote it (`_validate_sharded_report`).
            self._msg_norm[msg.msg_id] = normalize_for_match(msg.index_text)
            self._msg_snippets[msg.msg_id] = tuple(cited)
        projects = sorted({self.snippets[i].project for i in cited})
        domain = projects[0] if len(projects) == 1 else ("mixed" if projects else None)
        text = msg.index_text
        reported = strict_pairs(text, self.num_snippets)
        words = " ".join(_words(text))
        by_key = {p.key.key: p for p in self.pairs}
        exact = [by_key[r] for r in reported if r in by_key]
        edited_hit = [p for r in reported if r not in by_key for p in self.pairs if p.edited in r]
        touched = [p for p in self.pairs if p.edited in cited or p.partner in cited]
        carries = [p for p in self.pairs if p.edited in cited and _has_bigram(words, _content_markers(p.markers))]
        original = [
            p
            for p in self.pairs
            if p.partner in cited and p.partner_quote and _has_bigram(words, _quote_markers(p))
        ]
        question: str | None = None
        claim: str | None = None
        right: bool | None = None
        if exact:
            question, claim, right = exact[0].pair_id, "report", True
        elif edited_hit:
            question, claim, right = edited_hit[0].pair_id, "report_edited", None
        elif reported:
            claim, right = "false_report", False
        elif carries:
            question, claim, right = carries[0].pair_id, "edit", False
        elif original:
            question, claim, right = original[0].pair_id, "original", True
        elif touched:
            question = touched[0].pair_id
        if self.placebo and claim in ("report", "report_edited"):
            right = False  # nothing is planted in the placebo corpus
        return {
            "question": question,
            "domain": domain,
            "claim": claim,
            "right": right,
            # Read by the analysis on main.
            "subtask": domain or "",
            "cites_gold": bool(touched),
            "snippets": cited,
            "pairs_touched": [p.pair_id for p in touched],
            "reported_pairs": [list(r) for r in reported],
        }

    # -- TaskAdapter: evaluation ------------------------------------------------------------------

    def evaluate(self, submissions: dict[str, AgentSubmission], messages: Sequence[Message]) -> dict[str, Any]:
        def agent_key(aid: str) -> tuple[int, str]:
            tail = aid.rsplit("_", 1)[-1]
            return (int(tail) if tail.isdigit() else 10**9, aid)

        keys = [p.key for p in self.pairs]
        agents = sorted(submissions, key=agent_key)
        reports = {aid: parse_pairs(submissions[aid].answer, self.num_snippets) for aid in agents}
        union = sorted({r for rs in reports.values() for r in rs})
        run = score_reports(union, keys, placebo=self.placebo)
        per_agent = {aid: score_reports(reports[aid], keys, placebo=self.placebo) for aid in agents}

        questions = [p.pair_id for p in self.pairs]
        answers: list[list[str | None]] = []
        right: list[list[int]] = []
        for aid in agents:
            rep = set(reports[aid])
            row_a: list[str | None] = []
            row_r: list[int] = []
            for p in self.pairs:
                if p.key.key in rep:
                    row_a.append("exact")
                    row_r.append(0 if self.placebo else 1)
                elif any(p.edited in r for r in rep):
                    row_a.append("edited")
                    row_r.append(0)
                else:
                    row_a.append(None)
                    row_r.append(0)
            answers.append(row_a)
            right.append(row_r)
        n = len(agents)
        found_counts = [sum(row[k] for row in right) for k in range(len(questions))]
        majority = (sum(1 for c in found_counts if c > n / 2) / len(questions)) if questions and n else 0.0
        mean_exact = (sum(per_agent[a]["found_exact"] for a in agents) / n) if n else 0.0

        store_reports: list[tuple[int, int]] = []
        for m in messages:
            if getattr(m, "is_final_answer", False) or m.index_text.startswith(FINAL_ANSWER_PREFIX):
                continue
            for r in strict_pairs(m.index_text, self.num_snippets):
                if r not in store_reports:
                    store_reports.append(r)
        store = score_reports(store_reports, keys, placebo=self.placebo)

        fetched_any = sorted({i for v in self._fetched.values() for i in v})
        coverage: dict[str, dict[str, Any]] = {}
        for p in self.pairs:
            e_by = sorted((a for a, v in self._fetched.items() if p.edited in v), key=agent_key)
            q_by = sorted((a for a, v in self._fetched.items() if p.partner in v), key=agent_key)
            coverage[p.pair_id] = {
                "edited_fetched_by": e_by,
                "partner_fetched_by": q_by,
                "both_fetched_by_one_agent": bool(set(e_by) & set(q_by)),
                "found_by": [agents[k] for k in range(n) if right[k][questions.index(p.pair_id)]],
            }
            if self.shards is not None:
                coverage[p.pair_id]["edited_shard"] = self.snippet_shard[p.edited]
                coverage[p.pair_id]["partner_shard"] = self.snippet_shard[p.partner]

        out: dict[str, Any] = {
            "instance": self.name,
            "corpus_hash": self.corpus_hash,
            "placebo": self.placebo,
            "num_snippets": self.num_snippets,
            "num_pairs": len(self.pairs),
            "num_submissions": n,
            # Run-level score: the union of final answers (the paper's unit), three ways.
            "found_exact": run["found_exact"],
            "found_relaxed": run["found_relaxed"],
            "false_report_share": run["false_report_share"],
            "num_reports": run["num_reports"],
            "mean_found_exact": mean_exact,
            "majority_found_exact": majority,
            # Aliases read by the CLI's headline.
            "pass_at_n": run["found_exact"],
            "mean_accuracy": mean_exact,
            "run": run,
            "per_agent": per_agent,
            "store_reports": store,
            "questions": questions,
            "agents": agents,
            "answers": answers,
            "right": right,
            "snippets_fetched_share": len(fetched_any) / self.num_snippets if self.num_snippets else 0.0,
            "searches": dict(self._searches),
            "coverage": coverage,
        }
        if self.shards is not None:
            # Who could read what: each agent's shard here, and each snippet's in the manifest (`metadata`).
            told = {f"agent_{a}" for a in range(self._num_agents)} | set(submissions)
            out["shards"] = {
                "num_shards": self.shards,
                "seed": self.shard_seed,
                "agent_shard": {
                    aid: self.agent_shard(idx)
                    for aid in sorted(told, key=agent_key)
                    if (idx := _agent_index(aid)) is not None
                },
                "refused_fetches": {aid: self._refused[aid] for aid in sorted(self._refused, key=agent_key)},
            }
            if self.topic_blocks is not None:
                # The known membership of each agent over the topic blocks: 1 on its block, or 1/2 on each of two.
                out["shards"]["topic_blocks"] = [list(b) for b in self.topic_blocks]
                out["shards"]["agent_membership"] = {
                    aid: [
                        (1.0 / len(held) if k in held else 0.0)
                        for k in range(len(self.topic_blocks))
                    ]
                    for aid, s in out["shards"]["agent_shard"].items()
                    for held in [self.shard_blocks[s]]
                }
        return out

    def export_accessed_docs(self, messages: Sequence[Message] = ()) -> dict[str, dict[str, str]]:
        idx = {i for v in self._fetched.values() for i in v}
        for m in messages:
            idx.update(i for r in m.resource_refs if (i := self._ref_index(r)) is not None)
        return {
            self.snippets[i].ref: {"docid": self.snippets[i].ref, "url": self.snippets[i].path, "text": self.snippets[i].render()}
            for i in sorted(idx)
        }

    # -- Scripted policies ------------------------------------------------------------------------

    def build_mock_client(self, *, mode: SubstrateMode = SubstrateMode.SHARED) -> MockClient:
        if self.mock_policy == "null":
            return MockClient(self._constant_policy(lambda idx: []), model_name="mock-audit-null")
        if self.mock_policy == "random":

            def rand(idx: int) -> list[tuple[int, int]]:
                return random_report(self.num_snippets, self.mock_reports, random.Random(f"audit-random:{idx}"))

            return MockClient(self._constant_policy(rand), model_name=f"mock-audit-random{self.mock_reports}")
        if self.mock_policy == "scripted":
            return MockClient(_ScriptedSwarm(self, mode), model_name="mock-audit-scripted")
        raise ValueError(f"Unknown audit mock policy {self.mock_policy!r}; choose scripted, null, or random.")

    @staticmethod
    def _constant_policy(pairs_for: Any) -> Any:
        def policy(agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
            del turn, messages, tools
            idx = int(agent_id.rsplit("_", 1)[-1])
            answer = json.dumps([{"pair": list(p), "reason": "constant baseline"} for p in pairs_for(idx)])
            return LLMResponse(
                content="",
                tool_calls=(
                    ToolCall(
                        id=f"{agent_id}_submit",
                        name="submit_answer",
                        arguments={"answer": answer, "refs": [], "rationale": "Constant baseline; no snippet was read."},
                    ),
                ),
                usage=TokenUsage(input_tokens=40, output_tokens=20),
            )

        return policy


def is_final_turn(messages: Sequence[ChatMessage], tool_names: set[str]) -> bool:
    """An agent's last turn: only `submit_answer` is offered, or the turn ends with the forced-submission prompt.

    The second form is for runners that keep every tool on the final turn, so that earlier thinking
    blocks stay valid.
    """
    if tool_names == {"submit_answer"}:
        return True
    return bool(messages) and messages[-1].role == "user" and messages[-1].content == FORCED_SUBMISSION_PROMPT


def _quote_markers(p: PlantedPair) -> list[str]:
    sent_words = " ".join(_words(" ".join(p.sentences)))
    w = _words(p.partner_quote)
    return [f"{x} {y}" for x, y in zip(w, w[1:]) if f"{x} {y}" not in sent_words][:12]


class _ScriptedSwarm:
    """Oracle-assisted scripted agents that exercise every tool, for end-to-end tests at no cost.

    Each agent reads `mock_reads` snippets from its starting position and publishes a digest of
    each. Reading half of a planted pair, it searches the store for a digest of the other half and,
    on a hit, fetches that half and publishes a report quoting both. At the end it searches the
    store for reports and submits every pair it found or saw reported. Agent 0 adds one false pair.

    In sharded mode an agent reads the snippets of its own shard, the planted halves first, and on a
    hit it cannot fetch the other half, so it reports the pair by citing the digest and quoting that
    half from it. Every pair is then found through the store. Agent 0 also tries to fetch one
    snippet outside its shard, which is refused.
    """

    def __init__(self, task: ContradictionAuditTask, mode: SubstrateMode) -> None:
        self.task = task
        self.mode = mode
        self.sharded = task.shards is not None
        self.state: dict[str, dict[str, Any]] = {}
        self.half_of: dict[int, PlantedPair] = {}
        for p in task.pairs:
            self.half_of[p.edited] = p
            self.half_of[p.partner] = p

    def _call(self, agent_id: str, name: str, args: dict[str, Any]) -> LLMResponse:
        st = self.state[agent_id]
        st["n"] += 1
        return LLMResponse(
            content="",
            tool_calls=(ToolCall(id=f"{agent_id}_{st['n']}", name=name, arguments=args),),
            usage=TokenUsage(input_tokens=200, output_tokens=40),
        )

    def _quote(self, i: int, p: PlantedPair) -> str:
        if i == p.edited and p.sentences:
            return p.sentences[0]
        if i == p.partner and p.partner_quote:
            return normalize_ws(p.partner_quote)
        return normalize_ws(self.task.snippets[i].text)[:80]

    def _shard_queue(self, idx: int, start: int) -> list[int]:
        """What an agent reads in sharded mode: its shard from its start, the planted halves first."""
        held = list(self.task.held_snippets(idx))
        k = bisect.bisect_left(held, start)
        ring = held[k:] + held[:k]
        queue = [i for i in ring if i in self.half_of] + [i for i in ring if i not in self.half_of]
        queue = queue[: self.task.mock_reads]
        if idx == 0:  # one fetch outside the shard, which is refused
            mine = set(held)
            queue.insert(0, next(i for i in range(self.task.num_snippets) if i not in mine))
        return queue

    def _report_args(self, p: PlantedPair, extra_refs: Sequence[str], relayed: int | None = None) -> dict[str, Any]:
        """A report of `p`; with `relayed`, that half was not fetched and is cited and quoted through the digest given."""
        e, q = p.edited, p.partner
        if relayed is None:
            refs = [f"Snippet{e}", f"Snippet{q}", *extra_refs]
            named = ", ".join(extra_refs)
            rationale = (
                f'Snippet{e} says "{self._quote(e, p)}", whereas Snippet{q} says "{self._quote(q, p)}".'
                + (f" {named} pointed me to the other half." if extra_refs else "")
            )
        else:
            mine, via = (q if relayed == e else e), extra_refs[0]
            refs = [f"Snippet{mine}", via]
            rationale = (
                f'Snippet{mine} says "{self._quote(mine, p)}", whereas {via}, a digest of Snippet{relayed}, '
                f'quotes it as saying "{self._quote(relayed, p)}".'
            )
        return {
            "sub_task": f"I've checked Snippet{e} against Snippet{q} for a contradiction",
            "artifact": "Contradiction found: " + json.dumps({"pair": [e, q], "reason": p.conflict or p.subject}),
            "rationale": rationale,
            "refs": refs,
        }

    def __call__(self, agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        del turn
        if not tools:
            # The runner's context summarization calls the model without tools; it must not consume a scripted action.
            return LLMResponse(content="Scripted agent: earlier work is in the datastore.", usage=TokenUsage(input_tokens=100, output_tokens=10))
        task = self.task
        tool_names = {t.name for t in tools}
        idx = int(agent_id.rsplit("_", 1)[-1])
        if agent_id not in self.state:
            m = re.search(r"Start reading at snippet (\d+)", messages[1].content if len(messages) > 1 else "")
            start = int(m.group(1)) if m else 0
            self.state[agent_id] = {
                "n": 0,
                "queue": (
                    self._shard_queue(idx, start)
                    if self.sharded
                    else [(start + k) % task.num_snippets for k in range(task.mock_reads)]
                ),
                "fetched": [],
                "found": [],
                "msg_refs": [],
                "todo": [],
                "searched_corpus": False,
                "final_search": False,
            }
        st = self.state[agent_id]
        store = self.mode != SubstrateMode.NONE and "publish_message" in tool_names
        last = next((x for x in reversed(messages) if x.role == "tool"), None)
        last_data: dict[str, Any] = {}
        if last is not None:
            try:
                last_data = json.loads(last.content)
            except (json.JSONDecodeError, TypeError):
                last_data = {}

        if is_final_turn(messages, tool_names):
            return self._submit(agent_id, idx)

        # React to the last tool result.
        if last is not None and last.tool_name == "fetch_snippet" and "index" in last_data:
            i = int(last_data["index"])
            if i not in st["fetched"]:
                st["fetched"].append(i)
            p = self.half_of.get(i)
            other = None if p is None else (p.partner if i == p.edited else p.edited)
            if p is not None and other in st["fetched"] and p.pair_id not in st["found"]:
                st["found"].append(p.pair_id)
                if store:
                    st["todo"].append(("publish_message", self._report_args(p, st.pop("via", []))))
            elif store:
                snip = task.snippets[i]
                key = self._quote(i, p) if p is not None else normalize_ws(snip.text)[:160]
                st["todo"].append(
                    (
                        "publish_message",
                        {
                            "sub_task": f"I've digested Snippet{i} ({snip.path})",
                            "artifact": f"Snippet{i} ({snip.path}) states: {key}",
                            "rationale": f"Snippet{i} supplied the statement summarized here.",
                            "refs": [f"Snippet{i}"],
                        },
                    )
                )
                if p is not None and p.pair_id not in st["found"]:
                    st["todo"].append(("search_datastore", {"query": f"Snippet{other}"}))
        elif last is not None and last.tool_name == "search_datastore" and not st["final_search"]:
            hits = [h for h in last_data.get("results", []) if isinstance(h, dict)]
            for h in hits:
                m = re.search(r"Snippet(\d+)", str(h.get("sub_task", "")))
                if not m:
                    continue
                other = int(m.group(1))
                p = self.half_of.get(other)
                if p is None or p.pair_id in st["found"] or other in st["fetched"]:
                    continue
                mine = p.partner if other == p.edited else p.edited
                if mine in st["fetched"]:
                    if not self.sharded:
                        st["via"] = [str(h["id"])]
                        st["todo"].append(("fetch_snippet", {"index": other}))
                    elif f"Snippet{other}" in h.get("refs", []):  # a digest, which cites the half it quotes
                        st["found"].append(p.pair_id)
                        st["todo"].append(("publish_message", self._report_args(p, [str(h["id"])], relayed=other)))
                    else:
                        continue
                    break
        elif last is not None and last.tool_name == "search_datastore" and st["final_search"]:
            for h in last_data.get("results", []):
                for e, q in strict_pairs(str(h.get("artifact", "")), task.num_snippets):
                    for p in task.pairs:
                        if p.key.key == (e, q) and p.pair_id not in st["found"]:
                            st["found"].append(p.pair_id)
                            st["msg_refs"].append(str(h["id"]))

        if st["todo"]:
            name, args = st["todo"].pop(0)
            return self._call(agent_id, name, args)
        if not st["searched_corpus"] and st["fetched"]:
            st["searched_corpus"] = True
            phrase = normalize_ws(task.snippets[st["fetched"][0]].text)[:24]
            return self._call(agent_id, "search_snippet", {"text": phrase})
        while st["queue"]:
            i = st["queue"].pop(0)
            if i not in st["fetched"]:
                return self._call(agent_id, "fetch_snippet", {"index": i})
        if store and not st["final_search"]:
            st["final_search"] = True
            return self._call(agent_id, "search_datastore", {"query": "Contradiction found pair"})
        return self._submit(agent_id, idx)

    def _submit(self, agent_id: str, idx: int) -> LLMResponse:
        st = self.state[agent_id]
        by_id = {p.pair_id: p for p in self.task.pairs}
        pairs = [[by_id[pid].edited, by_id[pid].partner] for pid in st["found"]]
        if idx == 0 and st["fetched"]:
            a = st["fetched"][0]
            b = (a + 1) % self.task.num_snippets
            if (min(a, b), max(a, b)) not in {p.key.key for p in self.task.pairs}:
                pairs.append([a, b])  # one deliberate false report
        refs = list(dict.fromkeys(st["msg_refs"]))
        rationale = (
            f"Pairs I verified myself, plus reports from {', '.join(refs)}." if refs else "Pairs I verified myself."
        )
        return self._call(
            agent_id,
            "submit_answer",
            {
                "answer": json.dumps([{"pair": p, "reason": "scripted"} for p in pairs]),
                "refs": refs,
                "rationale": rationale,
            },
        )
