"""Unit tests for LLM client payload conversion, retry policy, and token/error handling."""

from __future__ import annotations

import pytest

from swarm.llm import (
    AnthropicClient,
    GeminiClient,
    OpenAICompatibleClient,
    RetryPolicy,
    _is_retryable_exception,
    _safe_parse_json_args,
    _with_retry,
)
from scalemas.types import ChatMessage, ToolCall, ToolSpec


def test_safe_parse_json_args() -> None:
    args, _raw, err = _safe_parse_json_args('{"query": "test"}')
    assert args == {"query": "test"} and err is None

    args2, _raw2, err2 = _safe_parse_json_args("{invalid json")
    assert args2 == {} and err2 is not None and "Malformed JSON" in err2

    args3, _raw3, err3 = _safe_parse_json_args("[1, 2, 3]")
    assert args3 == {} and err3 is not None and "Expected JSON object" in err3


def test_openai_payload_and_max_completion_tokens_detection() -> None:
    c_oai = OpenAICompatibleClient(model="gpt-5-mini", api_key="test-key")
    assert c_oai._use_max_completion_tokens is True
    assert c_oai.provider_name == "openai"

    c_vllm = OpenAICompatibleClient(model="Qwen/Qwen3.5-9B", base_url="http://localhost:8000/v1")
    assert c_vllm._use_max_completion_tokens is False
    assert c_vllm.provider_name == "openai_compatible"

    msgs = [
        ChatMessage(role="system", content="sys"),
        ChatMessage(role="user", content="hi"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=(ToolCall(id="c1", name="search_datastore", arguments={"query": "abc"}),),
        ),
        ChatMessage(role="tool", content='{"results": []}', tool_call_id="c1", tool_name="search_datastore"),
    ]
    converted = OpenAICompatibleClient._to_openai_messages(msgs)
    assert converted[2]["role"] == "assistant" and converted[2]["tool_calls"][0]["function"]["name"] == "search_datastore"
    assert converted[3]["role"] == "tool" and converted[3]["tool_call_id"] == "c1"


def test_anthropic_payload_caching_and_tool_grouping() -> None:
    client = AnthropicClient(model="claude-sonnet-4-5", api_key="test-key", enable_prompt_caching=True)
    msgs = [
        ChatMessage(role="system", content="System prompt"),
        ChatMessage(role="user", content="Task instructions"),
        ChatMessage(
            role="assistant",
            content="Searching...",
            tool_calls=(
                ToolCall(id="tu_1", name="search_datastore", arguments={"query": "x"}),
                ToolCall(id="tu_2", name="visit_messages", arguments={"message_ids": ["Message0"]}),
            ),
        ),
        ChatMessage(role="tool", content="res1", tool_call_id="tu_1", tool_name="search_datastore"),
        ChatMessage(role="tool", content="res2", tool_call_id="tu_2", tool_name="visit_messages"),
    ]
    tools = [
        ToolSpec(name="search_datastore", description="s", parameters={"type": "object", "properties": {}}),
    ]
    sys_blocks, convo, anth_tools = client._to_anthropic_payload(msgs, tools)
    assert sys_blocks[-1]["cache_control"] == {"type": "ephemeral"}
    assert anth_tools[-1]["cache_control"] == {"type": "ephemeral"}
    # Both tool results must be grouped into a single trailing user message with cache_control
    assert len(convo) == 3
    assert convo[2]["role"] == "user" and len(convo[2]["content"]) == 2
    assert convo[2]["content"][0]["type"] == "tool_result"
    assert convo[2]["content"][1]["cache_control"] == {"type": "ephemeral"}


class _GenaiClientStub:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


def test_gemini_falls_back_to_vertex_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    monkeypatch.setattr(genai, "Client", _GenaiClientStub)
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_LOCATION"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-from-env")

    client = GeminiClient(model="gemini-x")
    assert client.backend == "vertex"
    assert client._client.kwargs == {"vertexai": True, "project": "proj-from-env", "location": "global"}

    client = GeminiClient(model="gemini-x", vertex_project="proj-arg", vertex_location="us-central1")
    assert client._client.kwargs == {"vertexai": True, "project": "proj-arg", "location": "us-central1"}

    monkeypatch.setenv("GEMINI_API_KEY", "k")  # a key still wins over Vertex
    client = GeminiClient(model="gemini-x")
    assert client.backend == "gemini_api"
    assert client._client.kwargs == {"api_key": "k"}


def test_gemini_without_key_or_project_says_what_to_set(monkeypatch: pytest.MonkeyPatch) -> None:
    from google import genai

    def no_project(**kwargs: object) -> None:
        raise ValueError("Could not resolve project using application default credentials.")

    monkeypatch.setattr(genai, "Client", no_project)
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValueError, match="GOOGLE_CLOUD_PROJECT"):
        GeminiClient(model="gemini-x")


def test_gemini_payload_conversion() -> None:
    client = GeminiClient(model="gemini-2.5-flash", api_key="test-key")
    msgs = [
        ChatMessage(role="system", content="System instructions"),
        ChatMessage(role="user", content="Solve task"),
        ChatMessage(role="user", content="Summary of earlier work"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=(ToolCall(id="g1", name="search_datastore", arguments={"query": "hello"}),),
        ),
        ChatMessage(role="tool", content='{"results": []}', tool_call_id="g1", tool_name="search_datastore"),
        ChatMessage(role="user", content="Forced final submission prompt"),
    ]
    tools = [
        ToolSpec(
            name="search_datastore",
            description="Search datastore",
            parameters={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        )
    ]
    contents, cfg = client._build_contents_and_config(
        msgs, tools, temperature=0.7, max_tokens=1024, tool_choice="search_datastore"
    )
    assert cfg.system_instruction == "System instructions"
    # Consecutive user texts merge, but the function responses and the text after them are two user turns: Gemini
    # counts a turn of function responses as part of the model's, and rejects text inside it ("ending with a model turn").
    assert [c.role for c in contents] == ["user", "model", "user", "user"]
    assert len(contents[0].parts) == 2
    assert [p.function_response is not None for p in contents[2].parts] == [True]
    assert [p.text for p in contents[3].parts] == ["Forced final submission prompt"]


async def test_retry_policy_transient_vs_fatal() -> None:
    class Fake429(Exception):
        status_code = 429

    class Fake400(Exception):
        status_code = 400

    assert _is_retryable_exception(Fake429()) is True
    assert _is_retryable_exception(Fake400()) is False

    attempts = {"n": 0}

    async def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise Fake429("rate limit")
        return "ok"

    res = await _with_retry(flaky, RetryPolicy(max_retries=4, base_delay_s=0.01, max_delay_s=0.02))
    assert res == "ok" and attempts["n"] == 3

    fatal_attempts = {"n": 0}

    async def fatal() -> str:
        fatal_attempts["n"] += 1
        raise Fake400("bad request")

    with pytest.raises(Fake400):
        await _with_retry(fatal, RetryPolicy(max_retries=4, base_delay_s=0.01))
    assert fatal_attempts["n"] == 1


def test_anthropic_request_has_no_sampling_parameters_no_forced_tool_and_sets_effort() -> None:
    """API version 2026-10-21: temperature is rejected, current models reject a forced tool, effort replaces budgets."""
    client = AnthropicClient(model="claude-haiku-5-5", api_key="test-key", effort="low")
    msgs = [ChatMessage(role="system", content="sys"), ChatMessage(role="user", content="Finish now.")]
    tools = [ToolSpec(name="submit_answer", description="s", parameters={"type": "object", "properties": {}})]
    kwargs = client.request_kwargs(msgs, tools, max_tokens=1024, tool_choice="submit_answer")
    assert not {"temperature", "top_p", "top_k", "thinking"} & set(kwargs)
    assert kwargs["tool_choice"] == {"type": "auto"}
    assert kwargs["output_config"] == {"effort": "low"}
    assert client.settings == {"effort": "low", "prompt_caching": True}
    assert "output_config" not in AnthropicClient(model="claude-opus-5-5", api_key="k").request_kwargs(msgs, tools, max_tokens=8)
    with pytest.raises(ValueError):
        AnthropicClient(model="claude-opus-5-5", api_key="k", effort="extreme")


async def test_anthropic_rejects_a_non_default_temperature_before_calling() -> None:
    client = AnthropicClient(model="claude-haiku-5-5", api_key="test-key")
    with pytest.raises(ValueError, match="temperature"):
        await client.complete([ChatMessage(role="user", content="hi")], temperature=0.2)


def test_anthropic_sends_back_thinking_blocks_unchanged() -> None:
    client = AnthropicClient(model="claude-opus-5-5", api_key="test-key")
    raw = [
        {"type": "thinking", "thinking": "", "signature": "sig-1"},
        {"type": "text", "text": "Searching."},
        {"type": "tool_use", "id": "tu_1", "name": "search_datastore", "input": {"query": "x"}},
    ]
    msgs = [
        ChatMessage(role="user", content="Task"),
        ChatMessage(role="assistant", content="Searching.", tool_calls=(ToolCall(id="tu_1", name="search_datastore", arguments={"query": "x"}),), raw_provider_content=raw),
        ChatMessage(role="tool", content="[]", tool_call_id="tu_1", tool_name="search_datastore"),
    ]
    _, convo, _ = client._to_anthropic_payload(msgs, ())
    assert convo[1] == {"role": "assistant", "content": raw}


async def test_model_agent_strips_thinking_from_turns_kept_after_a_summary() -> None:
    """Keep-tail summaries would invalidate the kept turns' thinking blocks (preserved thinking), so they are removed."""
    import asyncio

    from scalemas.types import LLMResponse, RunConfig
    from swarm.agents import ModelAgent
    from swarm.llm import MockClient

    def policy(agent_id, turn, messages, tools):
        if not tools:
            return LLMResponse(content="summary of earlier turns")
        raw = [{"type": "thinking", "thinking": "", "signature": f"sig{turn}"}, {"type": "text", "text": f"turn {turn}"}]
        return LLMResponse(content=f"turn {turn}", raw_provider_content=raw)

    cfg = RunConfig(summarize_trigger_turns=3, summarize_keep_recent=2)
    tools = (ToolSpec(name="search_datastore", description="s", parameters={"type": "object", "properties": {}}),)
    agent = ModelAgent(0, client=MockClient(policy), config=cfg, system_prompt="s", user_prompt="u", tools=tools, semaphore=asyncio.Semaphore(1))
    for step in range(3):
        await agent.act(step, final=False)
        agent.end_step(step)
    assert all(m.raw_provider_content[0]["type"] == "thinking" for t in agent.turns for m in t if m.role == "assistant")
    plan = await agent.act(3, final=False)  # three turns: summarize the oldest, keep two
    assert [o["call"] for o in plan.outputs] == ["summary", "turn"] and agent.summary == "summary of earlier turns"
    kept = [m for t in agent.turns for m in t if m.role == "assistant"]
    assert len(kept) == 2 and all(b["type"] != "thinking" for m in kept for b in m.raw_provider_content)
    agent.end_step(3)
    assert agent.turns[-1][0].raw_provider_content[0] == {"type": "thinking", "thinking": "", "signature": "sig3"}
