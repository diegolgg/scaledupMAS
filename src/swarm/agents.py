"""Agents: the interface the runner drives, and the model-backed agent.

The runner calls `act` on every agent at once at the start of a step and `observe` right after each of the
agent's actions is applied, so the same loop drives a model and a fixed rule, and no agent reacts within a step to
what that step showed it.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from collections.abc import Sequence

from scalemas.prompts import FORCED_SUBMISSION_PROMPT, SUMMARIZATION_SYSTEM_PROMPT
from scalemas.types import AgentSubmission, ChatMessage, LLMResponse, RunConfig, TokenUsage, ToolCall, ToolSpec
from swarm.llm import ModelClient

CONTINUE_PROMPT = "Please continue using your tools or call `submit_answer` when ready."


def is_final_turn(messages: Sequence[ChatMessage]) -> bool:
    """Whether a model call is an agent's final turn, which ends with the forced-submission prompt.

    The final turn offers the same tools as every other turn (so that earlier thinking blocks stay valid), so a
    mock policy or a client tells it apart by this prompt and not by the tool list.
    """
    return bool(messages) and messages[-1].role == "user" and messages[-1].content == FORCED_SUBMISSION_PROMPT


@dataclass
class Plan:
    """What an agent will do in a step, fixed before any of it is applied."""

    calls: list[ToolCall]
    outputs: list[dict[str, Any]] = field(default_factory=list)  # model outputs to record, in the order made
    final: bool = False  # the agent's last turn, in which only `submit_answer` is applied
    forced: bool = False  # a model was made to answer (recorded as `forced` on the submission)
    text: str = ""  # a model's text, which becomes the answer if a forced turn makes no submit_answer call


@dataclass(frozen=True)
class Outcome:
    """The result of one applied action, as the runner hands it back to the agent."""

    op: str  # "search" | "visit" | "publish" | "tool" | "submit" | "invalid"
    ok: bool = True
    text: str = ""  # rendered only for agents that read text
    shown: tuple[int, ...] = ()
    msg_id: int | None = None
    error: str | None = None
    sources: tuple[str, ...] = ()


class Agent:
    """What the runner keeps for every agent. Subclasses decide (`act`) and learn (`observe`)."""

    reads_text = False  # whether the runner renders outcomes as text for this agent

    def __init__(self, index: int) -> None:
        self.index = index
        self.agent_id = f"agent_{index}"
        self.done = False
        self.status = "active"  # "active" | "submitted" | "api_error" | "permanently_failed"
        self.submission: AgentSubmission | None = None
        self.actions = 0
        self.publishes = 0
        self.rejected = 0
        self.searches = 0
        self.visits = 0
        self.turns_taken = 0
        self.usage = TokenUsage()
        self.usage_summary = TokenUsage()

    async def act(self, step: int, *, final: bool) -> Plan:
        raise NotImplementedError

    def observe(self, call: ToolCall, outcome: Outcome) -> None:
        del call, outcome

    def end_step(self, step: int) -> None:
        del step

    def stats(self) -> dict[str, Any]:
        return {
            "agent": self.index,
            "status": self.status,
            "turns": self.turns_taken,
            "actions": self.actions,
            "publishes": self.publishes,
            "rejected": self.rejected,
            "searches": self.searches,
            "visits": self.visits,
            "usage": self.usage.to_dict(),
            "usage_summary": self.usage_summary.to_dict(),
        }


def _jsonable(raw: Any) -> Any:
    """A provider's own blocks in a form JSON can hold, or None if there is nothing to keep."""
    if raw is None:
        return None
    if hasattr(raw, "model_dump"):  # Gemini returns pydantic objects
        return raw.model_dump(mode="json", exclude_none=True)
    try:
        json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError):
        return None
    return raw


def output_line(agent: int, step: int, call: str, resp: LLMResponse) -> dict[str, Any]:
    """The `outputs.jsonl` line of one model call."""
    out: dict[str, Any] = {
        "agent": agent,
        "step": step,
        "call": call,
        "content": resp.content,
        "tool_calls": [
            {
                "id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
                "raw_arguments": tc.raw_arguments,
                "parse_error": tc.parse_error,
            }
            for tc in resp.tool_calls
        ],
        "usage": resp.usage.to_dict(),
        "finish": resp.finish_reason,
        "latency_s": round(resp.latency_s, 4),
    }
    raw = _jsonable(resp.raw_provider_content)
    if raw is not None:
        out["raw"] = raw
    return out


def response_from_output(rec: dict[str, Any]) -> LLMResponse:
    """Rebuild a model's response from its `outputs.jsonl` line, so a resumed run need not call the model again."""
    return LLMResponse(
        content=rec.get("content", ""),
        tool_calls=tuple(
            ToolCall(
                id=tc["id"],
                name=tc["name"],
                arguments=tc.get("arguments") or {},
                raw_arguments=tc.get("raw_arguments"),
                parse_error=tc.get("parse_error"),
            )
            for tc in rec.get("tool_calls", [])
        ),
        usage=TokenUsage.from_dict(rec.get("usage")),
        finish_reason=rec.get("finish"),
        latency_s=float(rec.get("latency_s", 0.0)),
        raw_provider_content=rec.get("raw"),
    )


def _without_thinking(turn: list[ChatMessage]) -> list[ChatMessage]:
    """A turn with its thinking blocks removed, as preserved thinking requires after the turns before it are summarized.

    A thinking block is bound to everything sent before it, so once older turns are replaced by a summary the blocks
    of the turns kept verbatim would be rejected (a 400 on enforced Claude accounts). Text and tool calls stay.
    Only list-shaped provider blocks (Claude's) carry thinking this way; other providers' content is left alone.
    """
    out = []
    for m in turn:
        raw = m.raw_provider_content
        if m.role == "assistant" and isinstance(raw, list):
            kept = [b for b in raw if not (isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking"))]
            m = dataclasses.replace(m, raw_provider_content=kept)
        out.append(m)
    return out


class ResumeMismatch(RuntimeError):
    """A resumed run asked for a model output other than the one the crashed run recorded next."""


class ModelAgent(Agent):
    """An agent backed by a model: one model call per step, with summaries of old turns (Appendix C.2)."""

    reads_text = True

    def __init__(
        self,
        index: int,
        *,
        client: ModelClient,
        config: RunConfig,
        system_prompt: str,
        user_prompt: str,
        tools: Sequence[ToolSpec],
        semaphore: asyncio.Semaphore,
        recorded: Sequence[dict[str, Any]] = (),
    ) -> None:
        super().__init__(index)
        self.client = client
        self.config = config
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.tools = tuple(tools)  # the same in every call, the final one included, so that the prefix never changes
        self._sem = semaphore
        self._recorded = deque(recorded)  # outputs of a crashed run, served in order before the model is called
        self.turns: list[list[ChatMessage]] = []  # each turn is the assistant message and the results of its calls
        self.summary: str | None = None
        self._turn: list[ChatMessage] | None = None

    def build_messages(self, extra_user_prompt: str | None = None) -> list[ChatMessage]:
        msgs = [ChatMessage(role="system", content=self.system_prompt), ChatMessage(role="user", content=self.user_prompt)]
        if self.summary:
            msgs.append(ChatMessage(role="user", content=f"## Summary of your earlier work\n{self.summary}\n\nContinue from here."))
        for turn in self.turns:
            msgs.extend(turn)
        if extra_user_prompt:
            msgs.append(ChatMessage(role="user", content=extra_user_prompt))
        return msgs

    async def _complete(
        self,
        step: int,
        call: str,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        max_tokens: int,
        tool_choice: str | None = None,
    ) -> tuple[LLMResponse | None, dict[str, Any]]:
        """One model call, or the recorded one when resuming. Returns the response (None on error) and its line."""
        if self._recorded:
            rec = self._recorded.popleft()
            if rec.get("step") != step or rec.get("call") != call:
                raise ResumeMismatch(
                    f"{self.agent_id} needs a {call!r} output at step {step}, "
                    f"but the record has {rec.get('call')!r} at step {rec.get('step')}"
                )
            return (None if "error" in rec else response_from_output(rec)), rec
        try:
            async with self._sem:
                resp = await self.client.complete(
                    messages,
                    tools,
                    temperature=self.config.temperature,
                    max_tokens=max_tokens,
                    tool_choice=tool_choice,
                    agent_id=self.agent_id,
                    turn=self.turns_taken,
                )
        except Exception as exc:  # one agent's failed call must not stop the swarm; it is recorded
            return None, {"agent": self.index, "step": step, "call": call, "error": str(exc), "error_type": type(exc).__name__}
        return resp, output_line(self.index, step, call, resp)

    async def _maybe_summarize(self, step: int, outputs: list[dict[str, Any]]) -> None:
        cfg = self.config
        if not cfg.enable_summarization or len(self.turns) < cfg.summarize_trigger_turns:
            return
        keep = min(cfg.summarize_keep_recent, len(self.turns))
        to_compact = self.turns[:-keep] if keep else self.turns
        remaining = self.turns[-keep:] if keep else []
        lines: list[str] = []
        if self.summary:
            lines.append(f"Earlier summary:\n{self.summary}\n")
        lines.append("New trajectory turns to fold into the summary:")
        for idx, turn in enumerate(to_compact):
            lines.append(f"--- Turn {idx + 1} ---")
            for m in turn:
                if m.role == "assistant":
                    if m.content:
                        lines.append(f"Assistant: {m.content}")
                    for tc in m.tool_calls:
                        lines.append(f"ToolCall {tc.name}({json.dumps(tc.arguments, ensure_ascii=False)})")
                elif m.role == "tool":
                    lines.append(f"ToolResult[{m.tool_name}]: {m.content}")
                else:
                    lines.append(f"{m.role}: {m.content}")
        prompt = [
            ChatMessage(role="system", content=SUMMARIZATION_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=(
                    f"Summarize the work below in at most {cfg.summarize_max_tokens} tokens, "
                    "preserving all exact Message IDs, resource IDs, verified facts, contradictions, "
                    "ruled-out leads, and open questions.\n\n" + "\n".join(lines)
                ),
            ),
        ]
        resp, out = await self._complete(step, "summary", prompt, (), max_tokens=cfg.summarize_max_tokens)
        outputs.append(out)
        if resp is not None:
            self.usage_summary = self.usage_summary + resp.usage
            if resp.content.strip():
                self.summary = resp.content.strip()
                self.turns = [_without_thinking(t) for t in remaining]

    async def act(self, step: int, *, final: bool) -> Plan:
        outputs: list[dict[str, Any]] = []
        if not final:
            await self._maybe_summarize(step, outputs)
        resp, out = await self._complete(
            step,
            "final" if final else "turn",
            self.build_messages(FORCED_SUBMISSION_PROMPT if final else None),
            self.tools,
            max_tokens=self.config.max_generation_tokens,
            tool_choice="submit_answer" if final else None,
        )
        outputs.append(out)
        if resp is None:
            self.done = True
            self.status = "api_error"
            return Plan([], outputs)
        self.turns_taken += 1
        self.usage = self.usage + resp.usage
        self._turn = [
            ChatMessage(
                role="assistant",
                content=resp.content,
                tool_calls=resp.tool_calls,
                raw_provider_content=resp.raw_provider_content,
            )
        ]
        if not resp.tool_calls and not final:
            self._turn.append(ChatMessage(role="user", content=CONTINUE_PROMPT))
        return Plan(list(resp.tool_calls), outputs, final=final, forced=final, text=resp.content)

    def observe(self, call: ToolCall, outcome: Outcome) -> None:
        if self._turn is not None:
            self._turn.append(ChatMessage(role="tool", content=outcome.text, tool_call_id=call.id, tool_name=call.name))

    def end_step(self, step: int) -> None:
        del step
        if self._turn is not None:
            self.turns.append(self._turn)
            self._turn = None
