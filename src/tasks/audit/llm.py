"""Structured-output model calls for building the audit, with the cost of every call.

Claude is called through the Anthropic SDK (`messages.parse` with a Pydantic schema, adaptive
thinking, and an explicit effort), or through the Message Batches API at half price when latency
does not matter (`BatchClaudeJSON`, which sends the same request). A judge from another family can
wrap any `swarm.llm` ModelClient (OpenAI-compatible or Gemini), which returns text that we parse
as JSON.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, TypeAdapter, ValidationError

# USD per million tokens: input, output, cache read, cache write (5-minute TTL, the only one we use).
PRICES: dict[str, tuple[float, float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}

# The Message Batches API bills every token category at half these prices, cache reads and writes included.
BATCH_DISCOUNT = 0.5

# USD per million input and output tokens of the Gemini models called as text, thinking billed as output. Both are
# third-party listings, unverified. A model missing here (gemini-4-hydrogen, whose price is unknown) is costed at
# zero, and its tokens are still recorded; models served by our own vLLM endpoints cost nothing per token.
TEXT_PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
}


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.cost_usd += other.cost_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cost_usd": round(self.cost_usd, 6),
        }


@dataclass
class Ledger(Usage):
    """Usage in all and by model: `add(usage, model)` counts a call in both, so that spend can be split by provider."""

    by_model: dict[str, Usage] = field(default_factory=dict)

    def add(self, other: Usage, model: str | None = None) -> None:
        super().add(other)
        if model is not None:
            self.by_model.setdefault(model, Usage()).add(other)

    def by_model_dict(self) -> dict[str, dict[str, Any]]:
        return {m: u.to_dict() for m, u in sorted(self.by_model.items())}


def cost_of(model: str, inp: int, out: int, cache_read: int = 0, cache_write: int = 0) -> float:
    p_in, p_out, p_read, p_write = PRICES.get(model, (0.0, 0.0, 0.0, 0.0))
    return (inp * p_in + out * p_out + cache_read * p_read + cache_write * p_write) / 1e6


def usage_of(model: str, u: Any, *, discount: float = 1.0) -> Usage:
    """The token counts of a response's `usage` and their cost, every price scaled by `discount`.

    `input_tokens` counts only the input read neither from nor into the cache, so the four counts
    add up to the whole prompt and output, each at its own price.
    """
    inp = int(getattr(u, "input_tokens", 0) or 0)
    out = int(getattr(u, "output_tokens", 0) or 0)
    c_read = int(getattr(u, "cache_read_input_tokens", 0) or 0)
    c_write = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
    return Usage(inp, out, c_read, c_write, discount * cost_of(model, inp, out, c_read, c_write))


@dataclass
class Answer:
    parsed: Any | None
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    error: str | None = None
    raw: str = ""


class JSONModel(Protocol):
    name: str
    family: str

    async def ask(self, system: str, user: str, schema: type[BaseModel]) -> Answer: ...


class CachedPrefix(str):
    """A user prompt whose first `cache_prefix` characters later calls send again unchanged, for Claude to cache.

    It is the same text as a plain string, and a model that does not cache reads it as one. Claude gets
    it as two text blocks, the first marked for the cache (5-minute TTL), and the two count the same
    tokens as the whole string does. A prefix shorter than the model's minimum (512 tokens for Claude
    Opus 5.5 and Haiku 5.5, 1,024 for Sonnet 5) is not cached, and costs nothing extra.
    """

    cache_prefix: int

    def __new__(cls, text: str, cache_prefix: int) -> CachedPrefix:
        if not 0 < cache_prefix <= len(text):
            raise ValueError(f"cache_prefix {cache_prefix} is not a non-empty prefix of a text of {len(text)} characters")
        obj = super().__new__(cls, text)
        obj.cache_prefix = cache_prefix
        return obj


def _user_content(user: str) -> str | list[dict[str, Any]]:
    """The user turn as Claude gets it: the text itself, or a cached prefix and the rest as two text blocks."""
    if not isinstance(user, CachedPrefix):
        return user
    text, n = str(user), user.cache_prefix
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text[:n], "cache_control": {"type": "ephemeral"}}]
    if n < len(text):
        blocks.append({"type": "text", "text": text[n:]})
    return blocks


def load_env_file(path: Path | str = ".env") -> None:
    """Set variables from a KEY=VALUE file without overriding the environment; values are never printed."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class ClaudeJSON:
    """One Claude model at one effort, returning a validated Pydantic object per call."""

    family = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        effort: str = "medium",
        max_tokens: int = 16000,
        max_concurrency: int = 8,
        client: Any = None,
    ) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(max_retries=4)
        self.client = client
        self.name = model
        self.effort = effort
        self.max_tokens = max_tokens
        self._sem = asyncio.Semaphore(max_concurrency)

    async def ask(self, system: str, user: str, schema: type[BaseModel]) -> Answer:
        import anthropic

        async with self._sem:
            try:
                resp = await self.client.messages.parse(
                    model=self.name,
                    max_tokens=self.max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": _user_content(user)}],
                    output_format=schema,
                    output_config={"effort": self.effort},
                )
            except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
                return Answer(None, model=self.name, error=f"{type(exc).__name__}: {exc}")
            except (ValidationError, ValueError) as exc:
                return Answer(None, model=self.name, error=f"unparseable output: {exc}")
        served = str(getattr(resp, "model", self.name) or self.name)
        return _answer(resp, usage_of(self.name, resp.usage), served, getattr(resp, "parsed_output", None))


def _text_of(resp: Any) -> str:
    return "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")


def _answer(resp: Any, usage: Usage, served: str, parsed: Any) -> Answer:
    """The answer for a response and what was parsed from it, unless the response stopped early."""
    text = _text_of(resp)
    if resp.stop_reason == "refusal":
        return Answer(None, usage, served, "refusal", text)
    if resp.stop_reason == "max_tokens":
        return Answer(None, usage, served, "max_tokens", text)
    if parsed is None:
        return Answer(None, usage, served, "no parsed output", text)
    return Answer(parsed, usage, served, None, text)


_FORMATS: dict[type[BaseModel], dict[str, Any]] = {}


def json_output_format(schema: type[BaseModel]) -> dict[str, Any]:
    """The `output_config.format` that `messages.parse(output_format=schema)` sends for `schema` (read-only)."""
    if schema not in _FORMATS:
        from anthropic import transform_schema

        _FORMATS[schema] = {"type": "json_schema", "schema": transform_schema(TypeAdapter(schema).json_schema())}
    return _FORMATS[schema]


def parse_output(resp: Any, schema: type[BaseModel]) -> Any:
    """What `messages.parse` makes of a response: every text block validated against `schema`, the first kept.

    Raises ValidationError or ValueError, as `messages.parse` does, when a text block does not match.
    """
    adapter = TypeAdapter(schema)
    parsed = None
    for block in resp.content:
        if getattr(block, "type", "") == "text":
            value = adapter.validate_json(block.text)
            if parsed is None and value:
                parsed = value
    return parsed


# Batch results that failed for a passing reason; such a request is sent again in a later batch.
_RETRYABLE = frozenset({"api_error", "overloaded_error", "rate_limit_error", "timeout_error"})


class MessageBatcher:
    """Sends the Messages requests of concurrent callers through the Message Batches API.

    The first request to arrive opens a collection window of `window_seconds`, and every request
    queued by its end goes into one batch, which is sent at once if it reaches `max_requests` or
    `max_bytes`. Each batch is polled every `poll_seconds` until it ends, and each caller gets the
    result of its own request. Callers of a batch that cannot be sent or read get the exception as
    their result. A batch whose task is cancelled, as when the run is interrupted, is cancelled too,
    since the requests it has not yet processed are then not billed.
    """

    def __init__(
        self,
        client: Any = None,
        *,
        window_seconds: float = 10.0,
        poll_seconds: float = 30.0,
        max_requests: int = 10_000,
        max_bytes: int = 200_000_000,
        log: Callable[[str], None] | None = None,
    ) -> None:
        if client is None:
            from anthropic import AsyncAnthropic

            client = AsyncAnthropic(max_retries=4)
        self.client = client
        self.window_seconds = window_seconds
        self.poll_seconds = poll_seconds
        self.max_requests = max_requests
        self.max_bytes = max_bytes
        self.log = log or (lambda _msg: None)
        self.batch_ids: list[str] = []
        self._queue: list[tuple[str, dict[str, Any], asyncio.Future[Any]]] = []
        self._bytes = 0
        self._timer: asyncio.TimerHandle | None = None
        self._tasks: set[asyncio.Task[None]] = set()
        self._seq = 0

    async def submit(self, params: dict[str, Any]) -> Any:
        """Queue one request, given as the parameters of `messages.create`, and wait for its result.

        The result is the SDK's result for the request (`succeeded` with its message, `errored`,
        `canceled`, or `expired`), or the exception that kept its batch from running.
        """
        loop = asyncio.get_running_loop()
        size = len(json.dumps(params))
        if self._queue and self._bytes + size > self.max_bytes:
            self._flush()
        self._seq += 1
        fut: asyncio.Future[Any] = loop.create_future()
        self._queue.append((f"req-{self._seq}", params, fut))
        self._bytes += size
        if len(self._queue) >= self.max_requests:
            self._flush()
        elif self._timer is None:
            self._timer = loop.call_later(self.window_seconds, self._flush)
        return await fut

    def _flush(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        items, self._queue, self._bytes = self._queue, [], 0
        if items:
            task = asyncio.get_running_loop().create_task(self._run(items))
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _run(self, items: list[tuple[str, dict[str, Any], asyncio.Future[Any]]]) -> None:
        import anthropic

        transient = (anthropic.APIConnectionError, anthropic.InternalServerError, anthropic.RateLimitError)
        futures = {cid: fut for cid, _, fut in items}
        batch_id: str | None = None
        try:
            batch = await self.client.messages.batches.create(
                requests=[{"custom_id": cid, "params": params} for cid, params, _ in items]
            )
            batch_id = batch.id
            self.batch_ids.append(batch.id)
            t0 = time.monotonic()
            self.log(f"batch {batch.id}: {len(items)} requests sent")
            while batch.processing_status != "ended":
                await asyncio.sleep(self.poll_seconds)
                try:
                    batch = await self.client.messages.batches.retrieve(batch.id)
                except transient as exc:  # the batch runs on; ask again at the next poll
                    self.log(f"batch {batch.id}: could not poll ({type(exc).__name__}), trying again")
            for attempt in range(3):
                try:
                    results = {r.custom_id: r.result async for r in await self.client.messages.batches.results(batch.id)}
                    break
                except transient:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(self.poll_seconds)
            kinds: dict[str, int] = {}
            for r in results.values():
                kinds[r.type] = kinds.get(r.type, 0) + 1
            self.log(f"batch {batch.id}: ended after {time.monotonic() - t0:.0f}s, {kinds}")
            for cid, fut in futures.items():
                if not fut.done():
                    fut.set_result(results.get(cid) or RuntimeError("the batch returned no result for this request"))
        except asyncio.CancelledError:
            if batch_id is not None:
                try:
                    await self.client.messages.batches.cancel(batch_id)
                    self.log(f"batch {batch_id}: cancelled")
                except Exception as exc:  # best effort while the run is being torn down
                    self.log(f"batch {batch_id}: could not cancel ({type(exc).__name__})")
            for fut in futures.values():
                fut.cancel()
            raise
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            for fut in futures.values():
                if not fut.done():
                    fut.set_result(exc)
        except BaseException as exc:
            for fut in futures.values():
                if not fut.done():
                    fut.set_exception(exc)
            raise


class BatchClaudeJSON:
    """`ClaudeJSON` through the Message Batches API: the same request and answer, at half the price.

    Requests from every model sharing a `MessageBatcher` go into the same batches. A request that
    fails for a passing reason (server error, overload, rate limit, timeout) is sent again up to
    `retries` times, as the synchronous client retries; any other failure becomes the answer's error.
    """

    family = "anthropic"

    def __init__(
        self, model: str, *, batcher: MessageBatcher, effort: str = "medium", max_tokens: int = 16000, retries: int = 1
    ) -> None:
        self.name = model
        self.batcher = batcher
        self.effort = effort
        self.max_tokens = max_tokens
        self.retries = retries

    def params(self, system: str, user: str, schema: type[BaseModel]) -> dict[str, Any]:
        """The request body that `ClaudeJSON.ask` posts through `messages.parse`."""
        return {
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": _user_content(user)}],
            "model": self.name,
            "output_config": {"effort": self.effort, "format": json_output_format(schema)},
            "system": system,
        }

    async def ask(self, system: str, user: str, schema: type[BaseModel]) -> Answer:
        params = self.params(system, user, schema)
        for attempt in range(self.retries + 1):
            result = await self.batcher.submit(params)
            if isinstance(result, BaseException):
                return Answer(None, model=self.name, error=f"{type(result).__name__}: {result}")
            if result.type == "succeeded":
                break
            err = getattr(getattr(result, "error", None), "error", None)  # an errored result's ErrorResponse
            if err is not None and err.type in _RETRYABLE and attempt < self.retries:
                continue
            detail = f": {err.type}: {err.message}" if err is not None else ""
            return Answer(None, model=self.name, error=f"batch request {result.type}{detail}")
        msg = result.message
        usage = usage_of(self.name, msg.usage, discount=BATCH_DISCOUNT)
        served = str(getattr(msg, "model", self.name) or self.name)
        try:
            parsed = parse_output(msg, schema)
        except (ValidationError, ValueError) as exc:
            return Answer(None, usage, served, f"unparseable output: {exc}", _text_of(msg))
        return _answer(msg, usage, served, parsed)


class TextJSONModel:
    """A judge from another model family: any `swarm.llm` ModelClient, asked for JSON in text.

    `prices` are USD per million input and output tokens. Gemini reports its thinking apart from its
    output tokens, whereas OpenAI counts reasoning inside them, so for Gemini the thinking is added to
    the output, since it is billed as output.
    """

    def __init__(self, client: Any, *, family: str, prices: tuple[float, float] = (0.0, 0.0), max_tokens: int = 32768) -> None:
        self.client = client
        self.name = str(client.model_name)
        self.family = family
        self.prices = prices
        self.max_tokens = max_tokens
        self.thinking_apart = getattr(client, "provider_name", "") == "gemini"

    async def ask(self, system: str, user: str, schema: type[BaseModel]) -> Answer:
        from scalemas.types import ChatMessage

        instruction = (
            "\n\nReply with a single JSON object and nothing else, matching this JSON schema:\n"
            + json.dumps(schema.model_json_schema())
        )
        try:
            resp = await self.client.complete(
                [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user + instruction)],
                tools=(),
                max_tokens=self.max_tokens,
            )
        except Exception as exc:  # provider errors vary by family; record and move on
            return Answer(None, model=self.name, error=f"{type(exc).__name__}: {exc}")
        out = resp.usage.output_tokens + (resp.usage.reasoning_tokens if self.thinking_apart else 0)
        usage = Usage(
            resp.usage.input_tokens,
            out,
            cost_usd=(resp.usage.input_tokens * self.prices[0] + out * self.prices[1]) / 1e6,
        )
        text = resp.content or ""
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return Answer(None, usage, self.name, "no JSON object in reply", text)
        try:
            return Answer(schema.model_validate_json(m.group(0)), usage, self.name, None, text)
        except ValidationError as exc:
            return Answer(None, usage, self.name, f"invalid JSON: {exc}", text)
