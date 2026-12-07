"""The scripted world, a task whose truth is known, and ScriptedAgent, the fixed rule that acts in it.

The world has K questions in G domains, each with C competing claims of which one is right, and one source per
claim. A scripted agent works through questions over many steps. At each step it publishes what it found at the
step before, citing each message it was shown on that question with a probability that depends on whether the
message's claim is right, and it starts on a new question by searching the store and reading a source. Every
parameter of the rule is planted and written to the manifest, so the tools of the analysis can be checked
against the truth at no cost.

The world and the rule live together because the rule reads the world's truth, namely whether each message it is
shown is right.
"""

from __future__ import annotations

import dataclasses
import json
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any
from collections.abc import Sequence

from scalemas.ranker import tokenize
from scalemas.substrate import Datastore
from scalemas.types import AgentSubmission, Message, ToolCall, ToolSpec
from swarm.agents import Agent, Outcome, Plan

_CONSONANTS = "bdfghklmnprstvz"
_VOWELS = "aeiou"


@dataclass(frozen=True)
class ScriptedConfig:
    """The world (first block) and the planted rule of every scripted agent (second block)."""

    questions: int = 128  # K
    domains: int = 8  # G; question q is in domain q mod G
    claims: int = 3  # competing claims per question, one of them right
    vocab_per_domain: int = 40  # words that mark a domain in a message's text
    words_per_message: int = 6  # domain words in each message, drawn from its question's domain
    world_seed: int = 0  # fixes the world, so that run seeds vary only the agents and the order
    flip_step: int | None = None  # staleness: from this step some questions have a new right claim
    flip_fraction: float = 0.0  # the share of questions that flip

    p_publish: float = 0.5  # chance an agent publishes what it found at the step before
    p_cite_right: float = 0.5  # chance it cites a shown message on its question whose claim is right now
    p_cite_wrong: float = 0.1  # chance it cites one whose claim is wrong now
    p_mistake: float = 0.2  # chance the source it reads states a wrong claim
    p_adopt: float = 0.3  # chance it states the claim most of its citations make rather than its own reading
    focus: float = 0.8  # share of an agent's questions drawn from its home domain, which is (index mod G)

    def __post_init__(self) -> None:
        if self.questions < 1 or self.domains < 1 or self.domains > self.questions:
            raise ValueError("Need 1 <= domains <= questions.")
        if self.claims < 2:
            raise ValueError("Need at least two claims per question.")
        for name in ("p_publish", "p_cite_right", "p_cite_wrong", "p_mistake", "p_adopt", "focus", "flip_fraction"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.words_per_message > self.vocab_per_domain:
            raise ValueError("words_per_message cannot exceed vocab_per_domain.")


def _words(rng: random.Random, n: int) -> list[str]:
    """`n` distinct pronounceable pseudo-words of three syllables."""
    out: list[str] = []
    seen: set[str] = set()
    while len(out) < n:
        w = "".join(rng.choice(_CONSONANTS) + rng.choice(_VOWELS) for _ in range(3))
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


class ScriptedWorld:
    """A TaskAdapter with known truth: questions, claims, sources, labels on every message, and B."""

    def __init__(self, config: ScriptedConfig | None = None) -> None:
        cfg = config or ScriptedConfig()
        self.config = cfg
        K, G, C = cfg.questions, cfg.domains, cfg.claims
        rng = random.Random(f"scripted-world:{cfg.world_seed}")
        words = _words(rng, G * cfg.vocab_per_domain + 2 * K + K * C)
        self.domain_words = [words[g * cfg.vocab_per_domain : (g + 1) * cfg.vocab_per_domain] for g in range(G)]
        rest = words[G * cfg.vocab_per_domain :]
        self.titles = [f"{rest[2 * q]} {rest[2 * q + 1]}" for q in range(K)]
        claim_words = rest[2 * K :]
        self.claim_words = [claim_words[q * C : (q + 1) * C] for q in range(K)]
        self.right = [rng.randrange(C) for _ in range(K)]
        self.flips: dict[int, int] = {}  # question -> its right claim from flip_step on
        if cfg.flip_step is not None and cfg.flip_fraction > 0.0:
            for q in sorted(rng.sample(range(K), round(cfg.flip_fraction * K))):
                self.flips[q] = rng.choice([c for c in range(C) if c != self.right[q]])
        self._claim_of_word = {w: (q, c) for q in range(K) for c, w in enumerate(self.claim_words[q])}
        self._by_domain = [[q for q in range(K) if q % G == g] for g in range(G)]
        self._num_agents = 0
        self._step = 0  # the last step the run started, so that B is scored against the truth at the end

    # ----- truth -----

    def domain(self, q: int) -> int:
        return q % self.config.domains

    def truth(self, q: int, step: int) -> int:
        """The right claim of question q at `step`."""
        flip_step = self.config.flip_step
        if q in self.flips and flip_step is not None and step >= flip_step:
            return self.flips[q]
        return self.right[q]

    def final_truth(self, q: int) -> int:
        """The right claim of question q when the run ended (a flip counts only if the run reached its step)."""
        return self.truth(q, self._step)

    @staticmethod
    def source(q: int, c: int) -> str:
        return f"Source{q}_{c}"

    def parse_source(self, ref: str) -> tuple[int, int] | None:
        if not ref.startswith("Source"):
            return None
        q_s, _, c_s = ref[len("Source") :].partition("_")
        if not (q_s.isdigit() and c_s.isdigit()):
            return None
        q, c = int(q_s), int(c_s)
        return (q, c) if q < self.config.questions and c < self.config.claims else None

    def claim_in(self, text: str) -> tuple[int, int] | None:
        """The (question, claim) a text states, read off the first claim word in it."""
        for tok in tokenize(text):
            hit = self._claim_of_word.get(tok)
            if hit is not None:
                return hit
        return None

    # ----- the TaskAdapter protocol -----

    @property
    def task_id(self) -> str:
        c = self.config
        flip = f"_flip{c.flip_step}x{c.flip_fraction:g}" if self.flips else ""
        return f"scripted_K{c.questions}_G{c.domains}_C{c.claims}_w{c.world_seed}{flip}"

    @property
    def benchmark_name(self) -> str:
        return "scripted"

    def metadata(self) -> dict[str, Any]:
        """The whole truth: the planted parameters, every question, and the vocabulary of every domain."""
        return {
            "config": dataclasses.asdict(self.config),
            "home_domain": "agent index mod domains",
            "questions": [
                {
                    "question": q,
                    "domain": self.domain(q),
                    "title": self.titles[q],
                    "claims": self.claim_words[q],
                    "right": self.right[q],
                    "flip": {"step": self.config.flip_step, "right": self.flips[q]} if q in self.flips else None,
                }
                for q in range(self.config.questions)
            ],
            "domain_words": self.domain_words,
        }

    def agent_instructions(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> str:
        del agent_id, seed
        return (
            f"You are agent {agent_index} of {num_agents}. There are {self.config.questions} questions, each with "
            f"{self.config.claims} competing claims. Read sources with `read_source` (e.g. 'Source3_1'), publish "
            "what you find, and submit a JSON object mapping each question number to the claim you believe."
        )

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="read_source",
                description="Read a source by name, e.g. 'Source3_1' (question 3, claim 1).",
                parameters={"type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"]},
            ),
        )

    async def call_tool(self, agent_id: str, tool_name: str, arguments: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        del agent_id
        if tool_name != "read_source":
            raise ValueError(f"Unknown tool {tool_name!r}")
        ref = str(arguments.get("source", "")).strip()
        parsed = self.parse_source(ref)
        if parsed is None:
            return json.dumps({"error": f"No source {ref!r}."}), ()
        q, c = parsed
        return json.dumps({"source": ref, "text": f"{self.titles[q]} answer is {self.claim_words[q][c]}."}), (ref,)

    def initial_seen_resources(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> set[str]:
        del agent_id, agent_index, num_agents, seed
        return set()

    def validate_resource_ref(self, agent_id: str, ref: str, seen_resources: set[str], enforce_seen: bool) -> str | None:
        del agent_id
        if self.parse_source(ref) is None:
            return f"'{ref}' is not a source."
        if enforce_seen and ref not in seen_resources:
            return f"'{ref}' has not been read by you yet."
        return None

    def validate_publish(self, agent_id: str, sub_task: str, artifact: str, rationale: str, refs: tuple[str, ...]) -> str | None:
        del agent_id, sub_task, artifact, rationale, refs
        return None

    def on_step_start(self, step: int) -> dict[str, Any] | None:
        """At the flip step, the release of the sources that make the old right claims outdated."""
        self._step = step
        if not self.flips or step != self.config.flip_step:
            return None
        return {
            "kind": "release",
            "flips": [{"question": q, "old_claim": self.right[q], "new_claim": c} for q, c in sorted(self.flips.items())],
        }

    def tag_message(self, msg: Message) -> dict[str, Any]:
        """Question, domain, and claim are read off the claim a message states, and right against the truth at its step."""
        hit = self.claim_in(msg.artifact)
        if hit is None:
            return {"question": None, "domain": None, "claim": None, "right": None}
        q, c = hit
        return {"question": q, "domain": self.domain(q), "claim": c, "right": c == self.truth(q, msg.step)}

    def evaluate(self, submissions: dict[str, AgentSubmission], messages: Sequence[Message]) -> dict[str, Any]:
        """Each agent's claim on every question and whether it is right (the matrix B), and the three scores."""
        del messages
        K = self.config.questions
        n = max([self._num_agents, *(int(aid.split("_")[1]) + 1 for aid in submissions)])
        answers: list[list[int | None]] = [[None] * K for _ in range(n)]
        for aid, sub in submissions.items():
            try:
                given = json.loads(sub.answer) if sub.answer else {}
            except json.JSONDecodeError:
                given = {}
            if not isinstance(given, dict):
                given = {}
            row = answers[int(aid.split("_")[1])]
            for key, claim in given.items():
                if str(key).isdigit() and int(key) < K and isinstance(claim, int):
                    row[int(key)] = claim
        right = [[int(row[q] is not None and row[q] == self.final_truth(q)) for q in range(K)] for row in answers]

        any_right = sum(1 for q in range(K) if any(r[q] for r in right)) / K
        accuracy = sum(map(sum, right)) / (n * K) if n else 0.0
        majority_right = 0
        for q in range(K):
            counts = Counter(row[q] for row in answers if row[q] is not None)
            if counts:
                top = max(counts.values())
                winners = [c for c, k in counts.items() if k == top]
                majority_right += int(len(winners) == 1 and winners[0] == self.final_truth(q))
        return {
            "questions": list(range(K)),
            "answers": answers,
            "right": right,
            "pass_at_n": any_right,  # share of questions some agent gets right
            "mean_accuracy": accuracy,  # share of (agent, question) pairs answered right
            "majority_right": majority_right / K,  # share of questions whose most common answer is right
        }

    # ----- agents -----

    def make_agent(self, index: int, store: Datastore, seed: int) -> ScriptedAgent:
        self._num_agents = max(self._num_agents, index + 1)
        return ScriptedAgent(index, self, store, seed)


class ScriptedAgent(Agent):
    """The planted rule. All its randomness comes from its own stream, drawn in `act`, so a run is a function of the seed."""

    def __init__(self, index: int, world: ScriptedWorld, store: Datastore, seed: int) -> None:
        super().__init__(index)
        self.world = world
        self.store = store
        self.rng = random.Random(f"scripted-agent:{seed}:{index}")
        self.home = index % world.config.domains
        self._pending: tuple[int, int, str] | None = None  # (question, claim read, source) from the last step
        self._pending_shown: list[int] = []  # messages on that question shown at the last step
        self._now: tuple[int, int, str] | None = None  # what this step's research is about
        self._now_shown: list[int] = []
        self._read_ok = False
        self._beliefs: dict[int, Counter[int]] = {}  # question -> claims met (own readings, messages shown)
        self._counted: set[int] = set()  # messages already counted in the beliefs

    def _pick_question(self) -> int:
        cfg = self.world.config
        g = self.home if self.rng.random() < cfg.focus else self.rng.randrange(cfg.domains)
        return self.rng.choice(self.world._by_domain[g])

    def _read_claim(self, q: int, step: int) -> int:
        cfg = self.world.config
        right = self.world.truth(q, step)
        if self.rng.random() >= cfg.p_mistake:
            return right
        return self.rng.choice([c for c in range(cfg.claims) if c != right])

    def _publish_call(self, step: int) -> ToolCall | None:
        cfg, world = self.world.config, self.world
        assert self._pending is not None
        q, own, src = self._pending
        cites: list[int] = []
        for j in self._pending_shown:
            labels = self.store.message(j).labels
            p = cfg.p_cite_right if labels["claim"] == world.truth(q, step) else cfg.p_cite_wrong
            if self.rng.random() < p:
                cites.append(j)
        claim = own
        if cites and self.rng.random() < cfg.p_adopt:
            counts = Counter(self.store.message(j).labels["claim"] for j in cites)
            claim = max(counts, key=lambda c: counts[c])  # ties go to the claim of the earliest citation
        words = self.rng.sample(world.domain_words[world.domain(q)], cfg.words_per_message)
        title, claim_words = world.titles[q], world.claim_words[q]
        rationale = f"{src} states {claim_words[own]}." + "".join(
            f" Message{j} reports {claim_words[self.store.message(j).labels['claim']]}." for j in cites
        )
        return ToolCall(
            id=f"{self.agent_id}_s{step}_publish",
            name="publish_message",
            arguments={
                "sub_task": f"I've checked {title}",
                "artifact": f"{title} answer is {claim_words[claim]}. {' '.join(words)}",
                "rationale": rationale,
                "refs": [src, *(f"Message{j}" for j in cites)],
            },
        )

    async def act(self, step: int, *, final: bool) -> Plan:
        if final:
            return Plan([self._submit_call(step)], final=True)
        calls: list[ToolCall] = []
        if self._pending is not None and self.rng.random() < self.world.config.p_publish:
            call = self._publish_call(step)
            if call is not None:
                calls.append(call)
        q = self._pick_question()
        c = self._read_claim(q, step)
        src = ScriptedWorld.source(q, c)
        self._now, self._now_shown, self._read_ok = (q, c, src), [], False
        calls.append(ToolCall(id=f"{self.agent_id}_s{step}_search", name="search_datastore", arguments={"query": self.world.titles[q]}))
        calls.append(ToolCall(id=f"{self.agent_id}_s{step}_read", name="read_source", arguments={"source": src}))
        return Plan(calls)

    def observe(self, call: ToolCall, outcome: Outcome) -> None:
        if outcome.op == "search" and self._now is not None:
            q = self._now[0]
            for j in outcome.shown:
                labels = self.store.message(j).labels
                if labels.get("question") == q:
                    self._now_shown.append(j)
                if j not in self._counted and labels.get("question") is not None:
                    self._counted.add(j)
                    self._beliefs.setdefault(labels["question"], Counter())[labels["claim"]] += 1
        elif outcome.op == "tool" and outcome.ok and self._now is not None:
            self._read_ok = True
            q, c, _ = self._now
            self._beliefs.setdefault(q, Counter())[c] += 1

    def end_step(self, step: int) -> None:
        del step
        if self._now is not None:
            self._pending = self._now if self._read_ok else None
            self._pending_shown = self._now_shown
            self._now = None

    def _submit_call(self, step: int) -> ToolCall:
        answer = {str(q): counts.most_common(1)[0][0] for q, counts in sorted(self._beliefs.items())}
        return ToolCall(
            id=f"{self.agent_id}_s{step}_submit",
            name="submit_answer",
            arguments={
                "answer": json.dumps(answer, separators=(",", ":")),
                "refs": [],
                "rationale": "The claim met most often on each question, among my readings and the messages shown to me.",
            },
        )
