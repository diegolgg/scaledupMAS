"""Async ModelClient adapters: OpenAI-compatible (OpenAI/vLLM/SGLang), Anthropic, Gemini, and Mock."""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable
from collections.abc import Awaitable, Callable, Sequence

from scalemas.types import ChatMessage, LLMResponse, TokenUsage, ToolCall, ToolSpec


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 5
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    jitter_fraction: float = 0.25


def _is_retryable_exception(exc: Exception) -> bool:
    """Return True for transient network/429/5xx/timeout errors; False for 400/401/403."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status, int):
        return status in (408, 409, 429, 500, 502, 503, 504)
    name = type(exc).__name__.lower()
    if any(k in name for k in ("ratelimit", "timeout", "connection", "internalserver", "serviceunavailable", "overloaded")):
        return True
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("rate limit", "429", "503", "502", "504", "overloaded", "temporarily unavailable", "timed out"))


async def _with_retry(
    fn: Callable[[], Awaitable[Any]],
    policy: RetryPolicy,
    semaphore: asyncio.Semaphore | None = None,
) -> Any:
    attempt = 0
    while True:
        try:
            if semaphore is not None:
                async with semaphore:
                    return await fn()
            return await fn()
        except Exception as exc:
            if attempt >= policy.max_retries or not _is_retryable_exception(exc):
                raise
            delay = min(policy.max_delay_s, policy.base_delay_s * (2**attempt))
            jitter = delay * policy.jitter_fraction * (2.0 * random.random() - 1.0)
            await asyncio.sleep(max(0.05, delay + jitter))
            attempt += 1


def _safe_parse_json_args(raw: str | dict[str, Any] | None) -> tuple[dict[str, Any], str | None, str | None]:
    if raw is None:
        return {}, None, None
    if isinstance(raw, dict):
        return raw, json.dumps(raw), None
    raw_s = str(raw).strip()
    if not raw_s:
        return {}, raw_s, None
    try:
        parsed = json.loads(raw_s)
        if isinstance(parsed, dict):
            return parsed, raw_s, None
        return {}, raw_s, f"Expected JSON object for tool arguments, got {type(parsed).__name__}"
    except json.JSONDecodeError as e:
        return {}, raw_s, f"Malformed JSON in tool arguments: {e}"


@runtime_checkable
class ModelClient(Protocol):
    """Provider-agnostic async LLM client supporting native tool calling."""

    @property
    def model_name(self) -> str: ...

    @property
    def provider_name(self) -> str: ...

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 1.0,
        max_tokens: int = 16384,
        tool_choice: str | None = None,
        agent_id: str | None = None,
        turn: int = 0,
    ) -> LLMResponse: ...


class OpenAICompatibleClient:
    """Async client for OpenAI API and OpenAI-compatible servers (vLLM, SGLang, Together, OpenRouter)."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        provider_label: str | None = None,
        use_max_completion_tokens: bool | None = None,
        reasoning_effort: str | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout_s: float = 180.0,
        max_concurrency: int = 32,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        from openai import AsyncOpenAI

        self._model = model
        self._base_url = base_url
        self._provider = provider_label or ("openai" if base_url is None else "openai_compatible")
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or ("EMPTY" if base_url else None)
        self._client = AsyncOpenAI(api_key=resolved_key, base_url=base_url, timeout=timeout_s)
        if use_max_completion_tokens is None:
            m_low = model.lower()
            self._use_max_completion_tokens = base_url is None and (
                m_low.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))
            )
        else:
            self._use_max_completion_tokens = use_max_completion_tokens
        self._reasoning_effort = reasoning_effort
        self._extra_body = dict(extra_body) if extra_body else None
        self._sem = asyncio.Semaphore(max_concurrency)
        self._retry = retry_policy or RetryPolicy()

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return self._provider

    @staticmethod
    def _to_openai_messages(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.tool_call_id or "",
                        "content": m.content,
                    }
                )
            elif m.role == "assistant" and m.tool_calls:
                item: dict[str, Any] = {
                    "role": "assistant",
                    "content": m.content if m.content else None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.raw_arguments
                                if tc.raw_arguments is not None
                                else json.dumps(tc.arguments),
                            },
                        }
                        for tc in m.tool_calls
                    ],
                }
                out.append(item)
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    @staticmethod
    def _to_openai_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 1.0,
        max_tokens: int = 16384,
        tool_choice: str | None = None,
        agent_id: str | None = None,
        turn: int = 0,
    ) -> LLMResponse:
        del agent_id, turn
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": self._to_openai_messages(messages),
            "temperature": temperature,
        }
        if self._use_max_completion_tokens:
            kwargs["max_completion_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = self._to_openai_tools(tools)
            if tool_choice is not None:
                if tool_choice in ("auto", "none", "required"):
                    kwargs["tool_choice"] = tool_choice
                else:
                    kwargs["tool_choice"] = {"type": "function", "function": {"name": tool_choice}}
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        if self._extra_body is not None:
            kwargs["extra_body"] = self._extra_body

        t0 = time.monotonic()
        resp = await _with_retry(
            lambda: self._client.chat.completions.create(**kwargs),
            self._retry,
            self._sem,
        )
        latency_s = time.monotonic() - t0

        if not getattr(resp, "choices", None):
            raise RuntimeError(f"OpenAI-compatible model {self._model!r} returned empty choices list.")
        choice = resp.choices[0]
        msg = choice.message
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.tool_calls or ()):
            args, raw_s, err = _safe_parse_json_args(tc.function.arguments)
            parsed_calls.append(
                ToolCall(
                    id=tc.id or f"call_{idx}",
                    name=tc.function.name,
                    arguments=args,
                    raw_arguments=raw_s,
                    parse_error=err,
                )
            )

        u = resp.usage
        in_tok = int(getattr(u, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(u, "completion_tokens", 0) or 0)
        p_details = getattr(u, "prompt_tokens_details", None)
        c_details = getattr(u, "completion_tokens_details", None)
        cached_tok = int(getattr(p_details, "cached_tokens", 0) or 0) if p_details else 0
        reason_tok = int(getattr(c_details, "reasoning_tokens", 0) or 0) if c_details else 0

        return LLMResponse(
            content=msg.content or "",
            tool_calls=tuple(parsed_calls),
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                reasoning_tokens=reason_tok,
            ),
            finish_reason=choice.finish_reason,
            latency_s=latency_s,
        )


class AnthropicClient:
    """Async client for the Claude Messages API (API version 2026-10-21, SDK 2.x) with tools and prompt caching.

    Current models think adaptively by default and take their depth from `effort`, reject sampling parameters,
    and reject a forced `tool_choice` (Claude Opus 5.5 and Sonnet 5.5), so a request to force a tool is sent as
    `auto` with the prompt naming the tool. Every content block of a reply, thinking blocks included, is kept as
    returned so that the next request can send it back unchanged, as preserved thinking requires.
    """

    required_temperature = 1.0  # the API takes no sampling parameters, so only the default is honest to record

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        enable_prompt_caching: bool = True,
        effort: str | None = None,
        timeout_s: float = 180.0,
        max_concurrency: int = 24,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        from anthropic import AsyncAnthropic

        if effort is not None and effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError(f"effort must be one of low, medium, high, xhigh, max; got {effort!r}")
        self._model = model
        # With no key given, the SDK resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, or an `ant auth login` profile.
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout_s) if api_key else AsyncAnthropic(timeout=timeout_s)
        self._enable_prompt_caching = enable_prompt_caching
        self._effort = effort
        self._sem = asyncio.Semaphore(max_concurrency)
        self._retry = retry_policy or RetryPolicy()

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "anthropic"

    @property
    def settings(self) -> dict[str, Any]:
        """What else fixes the model's behavior, written to the manifest (effort None means the model's default)."""
        return {"effort": self._effort, "prompt_caching": self._enable_prompt_caching}

    def _to_anthropic_payload(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        system_blocks: list[dict[str, Any]] = []
        convo: list[dict[str, Any]] = []

        for m in messages:
            if m.role == "system":
                if m.content:
                    system_blocks.append({"type": "text", "text": m.content})
                continue

            if m.role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id or "",
                    "content": m.content,
                }
                if convo and convo[-1]["role"] == "user" and isinstance(convo[-1]["content"], list):
                    convo[-1]["content"].append(block)
                else:
                    convo.append({"role": "user", "content": [block]})
                continue

            if m.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if isinstance(m.raw_provider_content, list) and m.raw_provider_content:
                    blocks = list(m.raw_provider_content)
                else:
                    if m.content:
                        blocks.append({"type": "text", "text": m.content})
                    for tc in m.tool_calls:
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": tc.arguments,
                            }
                        )
                if not any(b.get("type") != "text" or b.get("text") for b in blocks):
                    # An empty turn (a refusal with no content, or a turn whose thinking was stripped) still needs a
                    # non-empty block, or the next request is rejected.
                    blocks = [*(b for b in blocks if b.get("type") != "text"), {"type": "text", "text": "(no response)"}]
                convo.append({"role": "assistant", "content": blocks})
                continue

            # user role
            user_block = {"type": "text", "text": m.content}
            if convo and convo[-1]["role"] == "user" and isinstance(convo[-1]["content"], list):
                convo[-1]["content"].append(user_block)
            else:
                convo.append({"role": "user", "content": [user_block]})

        anth_tools = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            }
            for t in tools
        ]

        if self._enable_prompt_caching:
            if system_blocks:
                system_blocks[-1]["cache_control"] = {"type": "ephemeral"}
            if anth_tools:
                anth_tools[-1]["cache_control"] = {"type": "ephemeral"}
            # Cache checkpoint on the latest user/tool turn so multi-turn ReAct prefixes hit cache
            for msg in reversed(convo):
                if msg["role"] == "user" and msg["content"]:
                    msg["content"][-1]["cache_control"] = {"type": "ephemeral"}
                    break

        return system_blocks, convo, anth_tools

    def request_kwargs(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        max_tokens: int,
        tool_choice: str | None = None,
    ) -> dict[str, Any]:
        """The `messages.create` arguments: no sampling parameters, no forced tool, effort if set."""
        system_blocks, convo, anth_tools = self._to_anthropic_payload(messages, tools)
        kwargs: dict[str, Any] = {"model": self._model, "messages": convo, "max_tokens": max_tokens}
        if system_blocks:
            kwargs["system"] = system_blocks
        if anth_tools:
            kwargs["tools"] = anth_tools
            if tool_choice == "none":
                kwargs["tool_choice"] = {"type": "none"}
            elif tool_choice is not None:
                # Claude Opus 5.5 and Sonnet 5.5 reject forcing a tool ("any" or a named "tool"); the prompt names it.
                kwargs["tool_choice"] = {"type": "auto"}
        if self._effort is not None:
            kwargs["output_config"] = {"effort": self._effort}
        return kwargs

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 1.0,
        max_tokens: int = 16384,
        tool_choice: str | None = None,
        agent_id: str | None = None,
        turn: int = 0,
    ) -> LLMResponse:
        del agent_id, turn
        if temperature != 1.0:
            raise ValueError(
                "The Claude API no longer accepts sampling parameters (API version 2026-10-21), "
                f"so temperature must stay at its default of 1.0, not {temperature}."
            )
        kwargs = self.request_kwargs(messages, tools, max_tokens=max_tokens, tool_choice=tool_choice)

        t0 = time.monotonic()
        resp = await _with_retry(
            lambda: self._client.messages.create(**kwargs),
            self._retry,
            self._sem,
        )
        latency_s = time.monotonic() - t0

        text_parts: list[str] = []
        calls: list[ToolCall] = []
        raw_blocks: list[dict[str, Any]] = []
        for block in resp.content:
            # Every block goes back unchanged on the next request (thinking blocks carry signatures bound to it).
            raw_blocks.append(block.to_dict(mode="json", exclude_none=True))
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                args, raw_s, err = _safe_parse_json_args(block.input)
                calls.append(
                    ToolCall(
                        id=block.id,
                        name=block.name,
                        arguments=args,
                        raw_arguments=raw_s,
                        parse_error=err,
                    )
                )

        u = resp.usage
        in_tok = int(getattr(u, "input_tokens", 0) or 0)
        out_tok = int(getattr(u, "output_tokens", 0) or 0)
        cache_read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
        cache_create = int(getattr(u, "cache_creation_input_tokens", 0) or 0)

        return LLMResponse(
            content="\n".join(text_parts),
            tool_calls=tuple(calls),
            usage=TokenUsage(
                # Anthropic reports non-cached input separately; sum for total prompt tokens seen
                input_tokens=in_tok + cache_read + cache_create,
                output_tokens=out_tok,
                cached_input_tokens=cache_read,
                cache_creation_tokens=cache_create,
            ),
            finish_reason=resp.stop_reason,
            latency_s=latency_s,
            raw_provider_content=raw_blocks,
        )


class GeminiClient:
    """Async client for Google Gemini via `google-genai`, preserving thought signatures across tool turns.

    With an API key (given, or GEMINI_API_KEY or GOOGLE_API_KEY) it calls the Gemini API. Without one it calls
    Vertex AI with Application Default Credentials, in the project and location given, else GOOGLE_CLOUD_PROJECT
    and GOOGLE_CLOUD_LOCATION, else the credentials' own project and the global endpoint.
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        vertex_project: str | None = None,
        vertex_location: str | None = None,
        thinking_budget: int | None = None,
        thinking_level: str | None = None,
        max_concurrency: int = 24,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        from google import genai

        self._model = model
        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if resolved_key:
            self._client = genai.Client(api_key=resolved_key)
            self.backend = "gemini_api"
        else:
            project = vertex_project or os.environ.get("GOOGLE_CLOUD_PROJECT")
            location = vertex_location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
            try:
                self._client = genai.Client(vertexai=True, project=project, location=location)
            except ValueError as exc:  # raised when ADC has no project to fall back on
                raise ValueError(
                    "Gemini needs an API key (GEMINI_API_KEY or GOOGLE_API_KEY) or a Vertex AI project for "
                    "Application Default Credentials (GOOGLE_CLOUD_PROJECT, or vertex_project)."
                ) from exc
            self.backend = "vertex"
        self._thinking_budget = thinking_budget
        self._thinking_level = thinking_level  # minimal, low, medium, high, or xhigh; the model's default if None
        self._sem = asyncio.Semaphore(max_concurrency)
        self._retry = retry_policy or RetryPolicy()

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "gemini"

    def _build_contents_and_config(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec],
        *,
        temperature: float,
        max_tokens: int,
        tool_choice: str | None,
    ) -> tuple[list[Any], Any]:
        from google.genai import types as gtypes

        system_parts: list[str] = []
        contents: list[gtypes.Content] = []
        pending_tool_parts: list[gtypes.Part] = []

        def holds_results(c: gtypes.Content) -> bool:
            return any(getattr(p, "function_response", None) is not None for p in (c.parts or []))

        # Gemini counts a turn of function responses as part of the model's turn, so text merged into it leaves the
        # request "ending with a model turn" (a 400): responses and text each get a user turn of their own.
        def flush_tools() -> None:
            if pending_tool_parts:
                if contents and contents[-1].role == "user" and holds_results(contents[-1]):
                    contents[-1].parts.extend(pending_tool_parts)
                else:
                    contents.append(gtypes.Content(role="user", parts=list(pending_tool_parts)))
                pending_tool_parts.clear()

        for m in messages:
            if m.role == "system":
                if m.content:
                    system_parts.append(m.content)
                continue
            if m.role == "tool":
                pending_tool_parts.append(
                    gtypes.Part.from_function_response(
                        name=m.tool_name or "tool",
                        response={"result": m.content},
                    )
                )
                continue
            flush_tools()
            if m.role == "assistant":
                if isinstance(m.raw_provider_content, gtypes.Content):
                    contents.append(m.raw_provider_content)
                elif isinstance(m.raw_provider_content, dict):  # a recorded Content, as a resumed run reads it back
                    contents.append(gtypes.Content.model_validate(m.raw_provider_content))
                else:
                    parts: list[gtypes.Part] = []
                    if m.content:
                        parts.append(gtypes.Part.from_text(text=m.content))
                    for tc in m.tool_calls:
                        parts.append(gtypes.Part.from_function_call(name=tc.name, args=tc.arguments))
                    contents.append(
                        gtypes.Content(role="model", parts=parts or [gtypes.Part.from_text(text="")])
                    )
            else:
                text_part = gtypes.Part.from_text(text=m.content)
                if contents and contents[-1].role == "user" and not holds_results(contents[-1]):
                    contents[-1].parts.append(text_part)
                else:
                    contents.append(gtypes.Content(role="user", parts=[text_part]))
        flush_tools()

        g_tools = None
        tool_config = None
        if tools:
            decls = [
                gtypes.FunctionDeclaration(
                    name=t.name,
                    description=t.description,
                    parameters_json_schema=t.parameters,
                )
                for t in tools
            ]
            g_tools = [gtypes.Tool(function_declarations=decls)]
            if tool_choice is not None:
                if tool_choice == "required":
                    mode = gtypes.FunctionCallingConfigMode.ANY
                    allowed = None
                elif tool_choice == "none":
                    mode = gtypes.FunctionCallingConfigMode.NONE
                    allowed = None
                elif tool_choice == "auto":
                    mode = gtypes.FunctionCallingConfigMode.AUTO
                    allowed = None
                else:
                    mode = gtypes.FunctionCallingConfigMode.ANY
                    allowed = [tool_choice]
                tool_config = gtypes.ToolConfig(
                    function_calling_config=gtypes.FunctionCallingConfig(
                        mode=mode,
                        allowed_function_names=allowed,
                    )
                )

        cfg_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_parts:
            cfg_kwargs["system_instruction"] = "\n\n".join(system_parts)
        if g_tools is not None:
            cfg_kwargs["tools"] = g_tools
        if tool_config is not None:
            cfg_kwargs["tool_config"] = tool_config
        if self._thinking_level is not None:
            cfg_kwargs["thinking_config"] = gtypes.ThinkingConfig(thinking_level=self._thinking_level.upper())
        elif self._thinking_budget is not None:
            cfg_kwargs["thinking_config"] = gtypes.ThinkingConfig(thinking_budget=self._thinking_budget)

        return contents, gtypes.GenerateContentConfig(**cfg_kwargs)

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 1.0,
        max_tokens: int = 16384,
        tool_choice: str | None = None,
        agent_id: str | None = None,
        turn: int = 0,
    ) -> LLMResponse:
        del agent_id, turn
        contents, cfg = self._build_contents_and_config(
            messages,
            tools,
            temperature=temperature,
            max_tokens=max_tokens,
            tool_choice=tool_choice,
        )
        t0 = time.monotonic()
        resp = await _with_retry(
            lambda: self._client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=cfg,
            ),
            self._retry,
            self._sem,
        )
        latency_s = time.monotonic() - t0

        if not getattr(resp, "candidates", None):
            block_reason = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
            raise RuntimeError(
                f"Gemini model {self._model!r} returned no candidates (block_reason={block_reason!r})."
            )
        cand = resp.candidates[0]
        raw_content = cand.content
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for idx, part in enumerate(getattr(raw_content, "parts", None) or ()):
            if getattr(part, "thought", False):
                continue
            if getattr(part, "text", None):
                text_parts.append(part.text)
            fc = getattr(part, "function_call", None)
            if fc is not None:
                args, raw_s, err = _safe_parse_json_args(dict(fc.args or {}))
                calls.append(
                    ToolCall(
                        id=getattr(fc, "id", None) or f"gemini_call_{idx}",
                        name=fc.name,
                        arguments=args,
                        raw_arguments=raw_s,
                        parse_error=err,
                    )
                )

        u = getattr(resp, "usage_metadata", None)
        in_tok = int(getattr(u, "prompt_token_count", 0) or 0) if u else 0
        out_tok = int(getattr(u, "candidates_token_count", 0) or 0) if u else 0
        cached_tok = int(getattr(u, "cached_content_token_count", 0) or 0) if u else 0
        thought_tok = int(getattr(u, "thoughts_token_count", 0) or 0) if u else 0

        return LLMResponse(
            content="\n".join(text_parts),
            tool_calls=tuple(calls),
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                reasoning_tokens=thought_tok,
            ),
            finish_reason=str(getattr(cand, "finish_reason", None)),
            latency_s=latency_s,
            raw_provider_content=raw_content,
        )


MockPolicyFn = Callable[[str, int, Sequence[ChatMessage], Sequence[ToolSpec]], LLMResponse | Awaitable[LLMResponse]]


class MockClient:
    """Deterministic programmable ModelClient for zero-cost invariant & end-to-end tests."""

    def __init__(
        self,
        policy: MockPolicyFn,
        *,
        model_name: str = "mock-llm",
        delay_s: float = 0.0,
    ) -> None:
        self._policy = policy
        self._model_name = model_name
        self._delay_s = delay_s
        self.call_log: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "mock"

    async def complete(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[ToolSpec] = (),
        *,
        temperature: float = 1.0,
        max_tokens: int = 16384,
        tool_choice: str | None = None,
        agent_id: str | None = None,
        turn: int = 0,
    ) -> LLMResponse:
        del temperature, max_tokens
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        aid = agent_id or "agent_0"
        self.call_log.append(
            {
                "agent_id": aid,
                "turn": turn,
                "num_messages": len(messages),
                "tool_names": [t.name for t in tools],
                "tool_choice": tool_choice,
            }
        )
        res = self._policy(aid, turn, messages, tools)
        if asyncio.iscoroutine(res) or isinstance(res, Awaitable):
            return await res
        return res
