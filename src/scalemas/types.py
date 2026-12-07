"""Types other code is written against: messages, run configuration, the task protocol, and tool and chat types."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any, Protocol, runtime_checkable
from collections.abc import Sequence


SCHEMA_VERSION = "scalemas.v3"


class SubstrateMode(str, Enum):
    """Whether agents share a store, each keep their own (the paper's Table 2 ablation), or work alone (the reference)."""

    SHARED = "shared"
    PRIVATE = "private"  # partitioned by author, so each agent reads only its own messages
    NONE = "none"


@dataclass(frozen=True)
class ToolSpec:
    """JSON-schema tool definition compatible with OpenAI, Anthropic, and Gemini."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema object: {"type": "object", "properties": ..., "required": ...}


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation, as a model returned it or as a scripted agent wrote it."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str | None = None
    parse_error: str | None = None


@dataclass(frozen=True)
class TokenUsage:
    """Token accounting for one model call, or a sum of calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_creation_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> TokenUsage:
        d = d or {}
        return cls(**{f.name: int(d.get(f.name, 0) or 0) for f in fields(cls)})


@dataclass(frozen=True)
class ChatMessage:
    """Provider-neutral conversation message."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None
    # The provider's own blocks (e.g. thinking signatures) that a later call must send back verbatim
    raw_provider_content: Any = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from a ModelClient."""

    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str | None = None
    latency_s: float = 0.0
    raw_provider_content: Any = None


@dataclass(frozen=True)
class Message:
    """One message of the store, m = (u, a, r, R), with what is recorded about it and never shown.

    The field names `msg_id`, `msg_refs`, `resource_refs`, `author`, and `step` are read by task adapters.
    """

    msg_id: int
    author: str  # "agent_<i>"; never shown to agents
    step: int
    sub_task: str
    artifact: str
    rationale: str
    refs: tuple[str, ...]  # as written, deduplicated, in order
    msg_refs: tuple[int, ...]  # earlier messages cited
    resource_refs: tuple[str, ...]  # task sources cited
    is_final_answer: bool = False
    labels: dict[str, Any] = field(default_factory=dict)  # attached by the task at publish; never shown

    @property
    def address(self) -> str:
        return f"Message{self.msg_id}"

    @property
    def index_text(self) -> str:
        """The three fields a search matches on."""
        return f"{self.sub_task}\n{self.artifact}\n{self.rationale}"


@dataclass(frozen=True)
class AgentSubmission:
    """An agent's final answer."""

    agent_id: str
    answer: str
    refs: tuple[str, ...]
    rationale: str
    step: int
    forced: bool = False
    msg_id: int | None = None
    fallback: bool = False  # a forced final turn made no submit_answer call, so its text became the answer

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "answer": self.answer,
            "refs": list(self.refs),
            "rationale": self.rationale,
            "step": self.step,
            "forced": self.forced,
            "fallback": self.fallback,
            "msg_id": self.msg_id,
        }


@dataclass(frozen=True)
class RunConfig:
    """Everything that fixes a run apart from the task, the agents' model, and the ranker (defaults follow Table 6)."""

    experiment: str = "default"
    run_id: str | None = None
    num_agents: int = 4
    seed: int = 0
    substrate_mode: SubstrateMode = SubstrateMode.SHARED

    # Store (Table 6)
    search_k: int = 8
    visit_k: int = 8
    max_citers_shown: int = 8
    max_refs: int = 32
    max_message_tokens: int = 1024
    enforce_seen_refs: bool = True
    require_rationale_substance: bool = True
    runners_up: int = 8  # searches record this many messages past the top k

    # Ranking (Table 6)
    alpha: float = 0.3
    gamma: float = 0.98
    s0: float = 0.0
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    allow_self_citation_weight: bool = True
    ranker_params: dict[str, Any] = field(default_factory=dict)

    # Budgets (Table 6)
    max_actions_per_agent: int = 250
    max_steps: int = 250
    publish_final_answer: bool = True
    # A final answer published as a message is held to max_message_tokens unless this is False. Silo-Bench's
    # whole-array answers (II-17's difference array is 1,511 tokens at N = 50) need it off.
    cap_final_answer: bool = True

    # Summarization of a model's history (Appendix C.2)
    enable_summarization: bool = True
    summarize_trigger_turns: int = 10
    summarize_keep_recent: int = 3
    summarize_max_tokens: int = 1024

    # Model calls (Table 6)
    temperature: float = 1.0
    max_generation_tokens: int = 16384
    max_concurrent_llm_calls: int = 32

    # Faults (the paper's Figs. 7 and 11)
    dropout_prob: float = 0.0
    num_failing_agents: int = 0

    # Record
    overwrite_run_dir: bool = False
    fsync_trace: bool = False
    gzip_record: bool = False  # gzip the line files when the run completes (about a fifth of the size)

    def __post_init__(self) -> None:
        if self.num_agents < 1:
            raise ValueError(f"num_agents must be >= 1, got {self.num_agents}")
        if not (0.0 <= self.dropout_prob < 1.0):
            raise ValueError(f"dropout_prob must be in [0, 1), got {self.dropout_prob}")
        if not (0 <= self.num_failing_agents <= self.num_agents):
            raise ValueError(f"num_failing_agents must be in [0, {self.num_agents}], got {self.num_failing_agents}")
        if self.max_actions_per_agent < 1:
            raise ValueError(f"max_actions_per_agent must be >= 1, got {self.max_actions_per_agent}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.max_concurrent_llm_calls < 1:
            raise ValueError(f"max_concurrent_llm_calls must be >= 1, got {self.max_concurrent_llm_calls}")
        if self.runners_up < 0:
            raise ValueError(f"runners_up must be >= 0, got {self.runners_up}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            val = getattr(self, f.name)
            if isinstance(val, Enum):
                val = val.value
            elif isinstance(val, dict):
                val = dict(val)
            out[f.name] = val
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RunConfig:
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in d.items() if k in known}
        if "substrate_mode" in kwargs:
            kwargs["substrate_mode"] = SubstrateMode(kwargs["substrate_mode"])
        return cls(**kwargs)


@runtime_checkable
class TaskAdapter(Protocol):
    """A benchmark as the runner sees it: instructions, tools, source checks, labels, and a scorer."""

    @property
    def task_id(self) -> str: ...

    @property
    def benchmark_name(self) -> str: ...

    def metadata(self) -> dict[str, Any]:
        """Task-level metadata stamped into manifest.json."""
        ...

    def agent_instructions(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> str:
        """Initial user/task prompt for a specific agent (supports per-agent private info or start offsets).

        A task whose prompt describes the store also defines `agent_instructions_without_store`, with the same
        arguments, which the runner gives the reference condition instead, since agents without a store must not be
        told to use one. A task without it gets the same prompt in every condition.
        """
        ...

    def tool_specs(self) -> Sequence[ToolSpec]:
        """Task-specific tools (excluding substrate tools and submit_answer)."""
        ...

    async def call_tool(
        self,
        agent_id: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, tuple[str, ...]]:
        """Execute a task tool.

        Returns:
            (rendered_output, revealed_resource_refs) where revealed_resource_refs
            are resource IDs this agent has now seen and may legitimately cite in publish_message.
        """
        ...

    def initial_seen_resources(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> set[str]:
        """Resource IDs already visible in agent_instructions at t=0 (e.g., private facts in HiddenBench)."""
        ...

    def validate_resource_ref(
        self,
        agent_id: str,
        ref: str,
        seen_resources: set[str],
        enforce_seen: bool,
    ) -> str | None:
        """Return None if `ref` is a valid task resource ref, else an error message."""
        ...

    def validate_publish(
        self,
        agent_id: str,
        sub_task: str,
        artifact: str,
        rationale: str,
        refs: tuple[str, ...],
    ) -> str | None:
        """Optional task-specific write check (e.g., verbatim snippet quote check). Return error or None."""
        ...

    def tag_message(
        self,
        msg: Message,
    ) -> dict[str, Any]:
        """Labels for the record, never shown to agents (question, domain, claim, right where the task has them)."""
        ...

    def evaluate(
        self,
        submissions: dict[str, AgentSubmission],
        messages: Sequence[Message],
    ) -> dict[str, Any]:
        """Compute deterministic benchmark score and per-agent breakdown."""
        ...
