"""The store: an append-only log of messages, publish/search/visit with the paper's checks, and what each agent was shown.

The store does no I/O and keeps no clock. It returns data, and the runner writes the record and renders text for
models, so that the runner and replay drive it the same way.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable, Sequence

import tiktoken

from scalemas.ranker import BM25Index, Ranker, ScaleMASRanker
from scalemas.types import Message


_MSG_REF_RE = re.compile(r"^Message(0|[1-9]\d*)$")


def parse_message_address(ref: str) -> int | None:
    """'Message<k>' -> k, or None if `ref` is not a message address (one spelling per message: no leading zeros)."""
    m = _MSG_REF_RE.match(ref.strip())
    return int(m.group(1)) if m else None


def _ref_pattern(ref: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![A-Za-z0-9_]){re.escape(ref)}(?![A-Za-z0-9_])", re.IGNORECASE)


def rationale_mentions_ref(rationale: str, ref: str) -> bool:
    """True iff `ref` appears in `rationale` as a whole word, so that 'Message1' does not match 'Message10'."""
    return _ref_pattern(ref).search(rationale) is not None


def _strip_refs_from_rationale(rationale: str, refs: Sequence[str]) -> str:
    cleaned = rationale
    for ref in sorted(refs, key=len, reverse=True):
        cleaned = _ref_pattern(ref).sub(" ", cleaned)
    return re.sub(r"[^A-Za-z0-9]+", " ", cleaned).strip()


class TokenCounter:
    """Token counts under tiktoken o200k_base, the measure of the limit on sub-task plus artifact."""

    def __init__(self, encoding_name: str = "o200k_base") -> None:
        self._enc = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        return len(self._enc.encode(text, disallowed_special=()))


@dataclass(frozen=True)
class PublishResult:
    accepted: bool
    message: Message | None = None
    error: str | None = None
    offending_ref: str | None = None


@dataclass(frozen=True)
class SearchResult:
    """What a search showed, in rank order, then the runners-up, with each one's weight and normalized relevance."""

    query: str
    shown: tuple[int, ...]
    runners_up: tuple[int, ...]
    w: tuple[float, ...]  # weights of shown + runners_up, in that order
    rel: tuple[float, ...]  # Rel(q, m) / max Rel of shown + runners_up, in that order
    matches: int  # messages with positive relevance


@dataclass(frozen=True)
class VisitResult:
    requested: tuple[str, ...]
    shown: tuple[int, ...]
    missing: tuple[str, ...]
    error: str | None = None


ResourceRefValidator = Callable[[str, str, set[str], bool], str | None]
PublishHookValidator = Callable[[str, str, str, str, tuple[str, ...]], str | None]
MessageTagger = Callable[[Message], dict[str, Any]]


class Datastore:
    """The ScaleMAS store, shared by all agents, or with `private` partitioned by author.

    A private store is the paper's ablation (its Table 2): each agent searches, visits, and cites only its own
    messages, ranked as they would be in a store holding nothing else, so that it differs from the shared store only
    in what it shows. Authors, weights, and labels are kept for the record and the ranking and never appear in `render`.
    """

    def __init__(
        self,
        *,
        ranker: Ranker | None = None,
        search_k: int = 8,
        visit_k: int = 8,
        max_citers_shown: int = 8,
        max_refs: int = 32,
        max_message_tokens: int = 1024,
        runners_up: int = 8,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        private: bool = False,
        enforce_seen_refs: bool = True,
        require_rationale_substance: bool = True,
        resource_validator: ResourceRefValidator | None = None,
        publish_validator: PublishHookValidator | None = None,
        message_tagger: MessageTagger | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        if search_k < 1:
            raise ValueError(f"search_k must be >= 1, got {search_k}")
        if visit_k < 1:
            raise ValueError(f"visit_k must be >= 1, got {visit_k}")
        if max_citers_shown < 0:
            raise ValueError(f"max_citers_shown must be >= 0, got {max_citers_shown}")
        if max_refs < 0:
            raise ValueError(f"max_refs must be >= 0, got {max_refs}")
        if max_message_tokens < 1:
            raise ValueError(f"max_message_tokens must be >= 1, got {max_message_tokens}")
        if runners_up < 0:
            raise ValueError(f"runners_up must be >= 0, got {runners_up}")

        self.ranker: Ranker = ranker if ranker is not None else ScaleMASRanker()
        self.search_k = search_k
        self.visit_k = visit_k
        self.max_citers_shown = max_citers_shown
        self.max_refs = max_refs
        self.max_message_tokens = max_message_tokens
        self.runners_up = runners_up
        self.enforce_seen_refs = enforce_seen_refs
        self.require_rationale_substance = require_rationale_substance
        self._resource_validator = resource_validator
        self._publish_validator = publish_validator
        self._message_tagger = message_tagger
        self._token_counter = token_counter

        self.private = private
        self._bm25 = BM25Index(k1=bm25_k1, b=bm25_b)
        self._own_index: dict[str, BM25Index] = {}  # private store: author -> an index of that author's messages
        self._messages: list[Message] = []
        self._citers: list[list[int]] = []  # msg_id -> ids of the messages citing it, oldest first
        self._seen: dict[str, dict[int, int]] = {}  # agent -> {message: the first step it was shown}, own ones included
        self._seen_resources: dict[str, set[str]] = {}
        self._searches = 0

    # ----- state -----

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def message(self, msg_id: int) -> Message:
        return self._messages[msg_id]

    def __len__(self) -> int:
        return len(self._messages)

    def citers(self, msg_id: int) -> tuple[int, ...]:
        return tuple(self._citers[msg_id])

    def weight(self, msg_id: int) -> float:
        return self.ranker.weight(msg_id)

    def register_agent(self, agent_id: str, initial_resources: set[str] | None = None) -> None:
        self._seen.setdefault(agent_id, {})
        res = self._seen_resources.setdefault(agent_id, set())
        if initial_resources:
            res.update(initial_resources)

    def record_seen_resources(self, agent_id: str, resource_refs: Sequence[str]) -> None:
        """Note task sources an agent has now read, which it may then cite."""
        self._seen_resources.setdefault(agent_id, set()).update(resource_refs)

    def seen_messages_of(self, agent_id: str) -> frozenset[int]:
        return frozenset(self._seen.get(agent_id, {}))

    def _show(self, agent_id: str, step: int, msg_ids: Sequence[int]) -> None:
        seen = self._seen[agent_id]
        for mid in msg_ids:
            seen.setdefault(mid, step)

    def seen_resources_of(self, agent_id: str) -> frozenset[str]:
        return frozenset(self._seen_resources.get(agent_id, ()))

    def _readable(self, agent_id: str, msg_id: int) -> bool:
        """Whether the message exists in the store this agent reads, which in a private store holds only its own."""
        return msg_id < len(self._messages) and (not self.private or self._messages[msg_id].author == agent_id)

    def _index(self, agent_id: str) -> BM25Index:
        """The index this agent searches, whose word counts and lengths are therefore those of the store it reads."""
        if not self.private:
            return self._bm25
        index = self._own_index.get(agent_id)
        if index is None:
            index = self._own_index[agent_id] = BM25Index(k1=self._bm25.k1, b=self._bm25.b)
        return index

    # ----- operations -----

    def _reject(self, error: str, ref: str | None = None) -> PublishResult:
        return PublishResult(accepted=False, error=error, offending_ref=ref)

    def publish(
        self,
        *,
        agent_id: str,
        step: int,
        sub_task: str,
        artifact: str,
        rationale: str,
        refs: Sequence[str],
        is_final_answer: bool = False,
        enforce_token_limit: bool = True,
    ) -> PublishResult:
        """Check a message against the rules and append it, or reject it and change nothing."""
        self.register_agent(agent_id)
        sub_task_s = (sub_task or "").strip()
        artifact_s = (artifact or "").strip()
        rationale_s = (rationale or "").strip()
        for name, val in (("sub_task", sub_task_s), ("artifact", artifact_s), ("rationale", rationale_s)):
            if not val:
                return self._reject(f"REJECTED: `{name}` must be non-empty.")

        raw_refs: list[str] = []
        distinct: set[str] = set()
        for r in refs:
            rs = str(r).strip()
            if rs and rs not in distinct:
                distinct.add(rs)
                raw_refs.append(rs)
        if len(raw_refs) > self.max_refs:
            return self._reject(f"REJECTED: Too many refs ({len(raw_refs)} > max {self.max_refs}).")

        if enforce_token_limit:
            if self._token_counter is None:
                self._token_counter = TokenCounter()
            n_tokens = self._token_counter.count(f"{sub_task_s}\n{artifact_s}")
            if n_tokens > self.max_message_tokens:
                return self._reject(
                    f"REJECTED: `sub_task` + `artifact` is {n_tokens} tokens "
                    f"(max {self.max_message_tokens}). Shorten the payload."
                )

        seen = self._seen[agent_id]
        seen_res = self._seen_resources[agent_id]
        cited: set[int] = set()
        msg_refs: list[int] = []
        resource_refs: list[str] = []
        for ref in raw_refs:
            mid = parse_message_address(ref)
            if mid is not None:
                if not self._readable(agent_id, mid):
                    hint = (
                        f" Did you mean external resource ref '{mid}' instead of '{ref}'?"
                        if str(mid) in seen_res
                        else ""
                    )
                    return self._reject(f"REJECTED: Offending ref '{ref}' does not exist in the datastore.{hint}", ref)
                # Shown at an earlier step: an agent decides its whole step at once, so what this step shows it
                # cannot have informed this message, and every citation rests on an exposure before it.
                if self.enforce_seen_refs and seen.get(mid, step) >= step:
                    return self._reject(
                        f"REJECTED: Offending ref '{ref}' has not been read/seen by you yet. "
                        "Use `visit_messages` or `search_datastore` before citing it.",
                        ref,
                    )
                if mid not in cited:
                    cited.add(mid)
                    msg_refs.append(mid)
            else:
                if self._resource_validator is not None:
                    res_err = self._resource_validator(agent_id, ref, seen_res, self.enforce_seen_refs)
                    if res_err is not None:
                        return self._reject(f"REJECTED: Offending ref '{ref}': {res_err}", ref)
                elif self.enforce_seen_refs and ref not in seen_res:
                    return self._reject(f"REJECTED: Offending ref '{ref}' is not a known message or seen task resource.", ref)
                resource_refs.append(ref)

        for ref in raw_refs:
            if not rationale_mentions_ref(rationale_s, ref):
                return self._reject(
                    f"REJECTED: Offending ref '{ref}' is not named in `rationale`. "
                    "Your rationale must explicitly name every ref and state what it contributed.",
                    ref,
                )
        if self.require_rationale_substance and raw_refs:
            if len(_strip_refs_from_rationale(rationale_s, raw_refs)) < 4:
                return self._reject(
                    "REJECTED: `rationale` lists refs without stating what they contributed. "
                    "Briefly explain how each ref was used."
                )
        if self._publish_validator is not None:
            hook_err = self._publish_validator(agent_id, sub_task_s, artifact_s, rationale_s, tuple(raw_refs))
            if hook_err is not None:
                return self._reject(f"REJECTED: {hook_err}")

        msg = Message(
            msg_id=len(self._messages),
            author=agent_id,
            step=step,
            sub_task=sub_task_s,
            artifact=artifact_s,
            rationale=rationale_s,
            refs=tuple(raw_refs),
            msg_refs=tuple(msg_refs),
            resource_refs=tuple(resource_refs),
            is_final_answer=is_final_answer,
        )
        if self._message_tagger is not None:
            labels = self._message_tagger(msg)
            if labels:
                msg = dataclasses.replace(msg, labels=dict(labels))

        self._messages.append(msg)
        self._citers.append([])
        for cited in msg.msg_refs:
            self._citers[cited].append(msg.msg_id)
        self._index(agent_id).add_document(msg.msg_id, msg.index_text)
        self.ranker.on_publish(msg, self._messages)
        seen.setdefault(msg.msg_id, step)  # publishing shows a message to its author
        return PublishResult(accepted=True, message=msg)

    def search(self, *, agent_id: str, step: int, query: str) -> SearchResult:
        """Show the agent the top k matches of `query`, and return them with the runners-up."""
        self.register_agent(agent_id)
        self._searches += 1
        rel = self._index(agent_id).score_all(query)
        ranked = self.ranker.order(rel, self.search_k + self.runners_up, query=query, search_seq=self._searches)
        shown = tuple(mid for mid, _, _ in ranked[: self.search_k])
        self._show(agent_id, step, shown)
        return SearchResult(
            query=query,
            shown=shown,
            runners_up=tuple(mid for mid, _, _ in ranked[self.search_k :]),
            w=tuple(w for _, w, _ in ranked),
            rel=tuple(r for _, _, r in ranked),
            matches=len(rel),
        )

    def visit(self, *, agent_id: str, step: int, message_ids: Sequence[str]) -> VisitResult:
        """Show the agent up to k messages named by address, in the order requested."""
        self.register_agent(agent_id)
        req = tuple(str(x).strip() for x in message_ids if str(x).strip())
        if len(req) > self.visit_k:
            return VisitResult(
                requested=req,
                shown=(),
                missing=(),
                error=f"At most {self.visit_k} message IDs allowed per visit_messages call (got {len(req)}).",
            )
        shown: list[int] = []
        missing: list[str] = []
        for addr in req:
            mid = parse_message_address(addr)
            if mid is None or not self._readable(agent_id, mid):
                missing.append(addr)
            elif mid not in shown:
                shown.append(mid)
        self._show(agent_id, step, shown)
        return VisitResult(requested=req, shown=tuple(shown), missing=tuple(missing))

    def end_step(self, step: int) -> None:
        """The end of a step, at which the ranker decays every weight."""
        self.ranker.on_end_step(step)

    # ----- what agents see -----

    def render(self, msg_ids: Sequence[int]) -> list[dict[str, Any]]:
        """Messages as an agent sees them: address, four fields, and recent citers, never author, weight, or labels."""
        out = []
        for mid in msg_ids:
            msg = self._messages[mid]
            citers = self._citers[mid][-self.max_citers_shown :] if self.max_citers_shown else []
            out.append(
                {
                    "id": msg.address,
                    "sub_task": msg.sub_task,
                    "artifact": msg.artifact,
                    "rationale": msg.rationale,
                    "refs": list(msg.refs),
                    "referenced_by": [f"Message{c}" for c in citers],
                }
            )
        return out

    def evidence_chain(self, seed_msg_ids: Sequence[int]) -> list[int]:
        """The given messages and every message they reach through references (the paper's evidence chain)."""
        visited: set[int] = set()
        stack = [mid for mid in seed_msg_ids if 0 <= mid < len(self._messages)]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(p for p in self._messages[cur].msg_refs if p not in visited)
        return sorted(visited)
