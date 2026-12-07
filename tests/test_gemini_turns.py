"""Gemini requests: text after function responses gets a user turn of its own, since Gemini counts a turn of function
responses as part of the model's turn and rejects a request whose text sits inside it ("ending with a model turn")."""

from __future__ import annotations

import pytest

from scalemas.types import ChatMessage, ToolCall, ToolSpec

gtypes = pytest.importorskip("google.genai.types")


def test_forced_final_prompt_after_tool_results_is_its_own_user_turn() -> None:
    from swarm.llm import GeminiClient

    client = GeminiClient("gemini-test", api_key="unused")
    call = gtypes.Content(role="model", parts=[gtypes.Part.from_function_call(name="fetch_snippet", args={"index": 3})])
    messages = [
        ChatMessage(role="system", content="You are an agent."),
        ChatMessage(role="user", content="Fetch snippet 3."),
        ChatMessage(role="assistant", content="", tool_calls=(ToolCall(id="c0", name="fetch_snippet", arguments={"index": 3}),), raw_provider_content=call),
        ChatMessage(role="tool", content="Snippet 3 says 30 seconds.", tool_call_id="c0", tool_name="fetch_snippet"),
        ChatMessage(role="user", content="You MUST now call `submit_answer`."),
    ]
    tools = (ToolSpec(name="submit_answer", description="Submit.", parameters={"type": "object", "properties": {}}),)
    contents, _ = client._build_contents_and_config(messages, tools, temperature=1.0, max_tokens=64, tool_choice="submit_answer")
    assert [c.role for c in contents] == ["user", "model", "user", "user"]
    assert all(p.function_response is not None for p in contents[2].parts)
    assert [p.text for p in contents[3].parts] == ["You MUST now call `submit_answer`."]
