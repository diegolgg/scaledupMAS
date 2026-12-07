"""Admission's Claude calls through the Message Batches API, against a fake batch client (no network)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest
from anthropic.types.messages import MessageBatchIndividualResponse

from audit_fixtures import claude_message, mock_claude_client, toy_record, toy_snippets, write_toy_projects
from tasks.audit.admit import AUDIT_SYSTEM, FlagsOut, ReportsOut, admit_pair, admit_records, pair_prompt
from tasks.audit.llm import BATCH_DISCOUNT, BatchClaudeJSON, ClaudeJSON, MessageBatcher, cost_of

EDITED = "The pool keeps at most twenty idle connections per engine by default."


def _respond(guessers: tuple[str, ...] = ()) -> Any:
    """A model per request body: `guessers` flag the edited sentence; every model reports the edited pair."""

    def respond(params: dict[str, Any]) -> dict[str, Any]:
        user, model = params["messages"][0]["content"], params["model"]
        if params["output_config"]["format"]["schema"]["title"] == "FlagsOut":
            quote = EDITED if model in guessers and "twenty idle" in user else "Example"
            body: dict[str, Any] = {"flags": [{"quote": quote, "reason": "r"}]}
        else:
            idx = [int(x) for x in re.findall(r'<snippet index="(\d+)"', user)]
            hit = "twenty idle connections" in user
            body = {"reports": [{"snippet_a": idx[0], "snippet_b": idx[1], "quote_a": "q", "quote_b": "q", "reason": "r"}] if hit else []}
        return {"type": "succeeded", "message": claude_message(json.dumps(body), model)}

    return respond


class _FakeBatches:
    """Stands in for `client.messages.batches`: a batch ends after `polls` retrievals, its results in reverse order."""

    def __init__(self, respond: Any, *, polls: int = 1, fail_create: Exception | None = None) -> None:
        self.respond = respond
        self.polls = polls
        self.fail_create = fail_create
        self.created: list[list[dict[str, Any]]] = []
        self.cancelled: list[str] = []
        self._polled: dict[str, int] = {}

    async def create(self, *, requests: Any) -> SimpleNamespace:
        if self.fail_create is not None:
            raise self.fail_create
        self.created.append(list(requests))
        bid = f"msgbatch_{len(self.created)}"
        self._polled[bid] = 0
        return SimpleNamespace(id=bid, processing_status="in_progress")

    async def retrieve(self, batch_id: str) -> SimpleNamespace:
        self._polled[batch_id] += 1
        return SimpleNamespace(id=batch_id, processing_status="ended" if self._polled[batch_id] >= self.polls else "in_progress")

    async def results(self, batch_id: str) -> Any:
        reqs = self.created[int(batch_id.split("_")[1]) - 1]
        rows = [
            MessageBatchIndividualResponse.model_validate({"custom_id": r["custom_id"], "result": self.respond(r["params"])})
            for r in reqs
        ]

        async def gen() -> Any:
            for row in reversed(rows):
                yield row

        return gen()

    async def cancel(self, batch_id: str) -> None:
        self.cancelled.append(batch_id)


def _batcher(respond: Any, **kw: Any) -> tuple[MessageBatcher, _FakeBatches]:
    batches = _FakeBatches(respond, **{k: kw.pop(k) for k in ("polls", "fail_create") if k in kw})
    client = SimpleNamespace(messages=SimpleNamespace(batches=batches))
    return MessageBatcher(client, **{"window_seconds": 0.01, "poll_seconds": 0, **kw}), batches


def _sync_client(respond: Any, bodies: list[dict[str, Any]] | None = None) -> Any:
    """A real SDK client whose transport answers each `messages.parse` body with the message `respond` gives."""
    return mock_claude_client(lambda body: respond(body)["message"], bodies)


def test_batch_request_is_the_body_that_messages_parse_posts() -> None:
    snippets = toy_snippets()
    a, b = snippets[:2]
    bodies: list[dict[str, Any]] = []
    user = pair_prompt("toy", [(3, a, a.text), (7, b, b.text)])
    sync = ClaudeJSON("claude-haiku-5-5", effort="medium", client=_sync_client(_respond(), bodies))
    asyncio.run(sync.ask(AUDIT_SYSTEM, user, ReportsOut))
    batched = BatchClaudeJSON("claude-haiku-5-5", effort="medium", batcher=MessageBatcher(SimpleNamespace()))
    assert json.loads(json.dumps(batched.params(AUDIT_SYSTEM, user, ReportsOut))) == bodies[0]


@pytest.mark.parametrize("guessers", [(), ("claude-opus-5-5",)])
def test_admission_in_batches_runs_the_same_trials_as_synchronous_calls(guessers: tuple[str, ...]) -> None:
    snippets = toy_snippets()
    rec = toy_record(snippets)
    by_id = {s.id: s for s in snippets}
    respond = _respond(guessers)

    def admit(make: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        return asyncio.run(
            admit_pair(
                rec,
                by_id[rec["partner_source"]],
                by_id[rec["edited_source"]],
                solver=make("claude-haiku-5-5"),
                guessers=[make("claude-opus-5-5"), make("claude-haiku-5-5")],
                controls=[make("claude-opus-5-5")],
                gate="all",
                trials=5,
            )
        )

    client = _sync_client(respond)
    sync_summary, sync_log = admit(lambda m: ClaudeJSON(m, client=client))

    async def batched() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        batcher, batches = _batcher(respond)
        out = await admit_pair(
            rec,
            by_id[rec["partner_source"]],
            by_id[rec["edited_source"]],
            solver=BatchClaudeJSON("claude-haiku-5-5", batcher=batcher),
            guessers=[BatchClaudeJSON("claude-opus-5-5", batcher=batcher), BatchClaudeJSON("claude-haiku-5-5", batcher=batcher)],
            controls=[BatchClaudeJSON("claude-opus-5-5", batcher=batcher)],
            gate="all",
            trials=5,
        )
        assert len(batches.created) >= 2  # one batch per phase, phases in turn
        return out

    batch_summary, batch_log = asyncio.run(batched())
    strip = lambda log: [{k: v for k, v in r.items() if k != "usage"} for r in log]  # noqa: E731
    assert strip(batch_log) == strip(sync_log)  # same trials, same snippet indices, same outcomes
    assert batch_summary["admitted"] is sync_summary["admitted"] is (not guessers)
    assert batch_summary["reasons"] == sync_summary["reasons"]
    assert batch_summary["usage"]["cost_usd"] == pytest.approx(BATCH_DISCOUNT * sync_summary["usage"]["cost_usd"])


def test_one_batch_carries_the_trials_of_many_pairs(tmp_path: Path) -> None:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    records = [toy_record(snippets, f"toy-00{k}") for k in range(3)]

    async def run() -> tuple[dict[str, Any], _FakeBatches]:
        batcher, batches = _batcher(_respond(), window_seconds=0.05)
        results = await admit_records(
            records,
            projects_root=projects,
            out_dir=tmp_path / "admission",
            solver=BatchClaudeJSON("claude-haiku-5-5", batcher=batcher),
            guessers=[BatchClaudeJSON("claude-opus-5-5", batcher=batcher)],
            gate="all",
            trials=5,
            concurrency=len(records),
        )
        return results, batches

    results, batches = asyncio.run(run())
    assert sorted(results) == ["toy-000", "toy-001", "toy-002"] and all(r["admitted"] for r in results.values())
    # The pairs move through their phases together: guessing, unedited pair, edited pair (two trials, then the rest).
    assert [len(b) for b in batches.created] == [15, 6, 9, 6, 9]


def test_batch_cost_is_half_of_every_token_price() -> None:
    usage = {"input_tokens": 10**6, "output_tokens": 10**6, "cache_read_input_tokens": 10**6, "cache_creation_input_tokens": 10**6}
    respond = lambda p: {"type": "succeeded", "message": claude_message('{"flags": []}', p["model"], usage)}  # noqa: E731

    async def run() -> Any:
        batcher, _ = _batcher(respond)
        return await BatchClaudeJSON("claude-opus-5-5", batcher=batcher).ask("s", "u", FlagsOut)

    ans = asyncio.run(run())
    assert ans.error is None and ans.parsed == FlagsOut(flags=[])
    assert (ans.usage.input_tokens, ans.usage.cache_read_tokens, ans.usage.cache_write_tokens) == (10**6, 10**6, 10**6)
    assert ans.usage.cost_usd == pytest.approx(0.5 * (4.00 + 20.00 + 0.20 + 5.00))
    assert ans.usage.cost_usd == pytest.approx(BATCH_DISCOUNT * cost_of("claude-opus-5-5", 10**6, 10**6, 10**6, 10**6))


def _errored(kind: str) -> dict[str, Any]:
    return {"type": "errored", "error": {"type": "error", "error": {"type": kind, "message": "it failed"}}}


@pytest.mark.parametrize(
    ("result", "error"),
    [
        (_errored("invalid_request_error"), "batch request errored: invalid_request_error: it failed"),
        ({"type": "expired"}, "batch request expired"),
        ({"type": "canceled"}, "batch request canceled"),
        (_errored("overloaded_error"), "batch request errored: overloaded_error: it failed"),
    ],
)
def test_failed_batch_requests_are_errors_like_failed_calls(result: dict[str, Any], error: str) -> None:
    async def run() -> tuple[Any, _FakeBatches]:
        batcher, batches = _batcher(lambda p: result)
        return await BatchClaudeJSON("claude-haiku-5-5", batcher=batcher).ask("s", "u", FlagsOut), batches

    ans, batches = asyncio.run(run())
    assert (ans.parsed, ans.error, ans.usage.cost_usd) == (None, error, 0.0)  # failed requests are not billed
    # A request that failed for a passing reason was sent once more before giving up.
    assert len(batches.created) == (2 if "overloaded" in error else 1)


def test_a_passing_failure_is_retried_in_a_later_batch() -> None:
    calls: list[int] = []

    def respond(params: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        return _errored("api_error") if len(calls) == 1 else {"type": "succeeded", "message": claude_message('{"flags": []}', params["model"])}

    async def run() -> Any:
        batcher, _ = _batcher(respond)
        return await BatchClaudeJSON("claude-haiku-5-5", batcher=batcher).ask("s", "u", FlagsOut)

    ans = asyncio.run(run())
    assert ans.error is None and ans.parsed == FlagsOut(flags=[]) and len(calls) == 2


def test_unparseable_and_truncated_outputs_are_errors_with_their_cost() -> None:
    def respond(params: dict[str, Any]) -> dict[str, Any]:
        msg = claude_message('{"flags": [', params["model"])
        if params["messages"][0]["content"] == "truncated":
            msg["content"], msg["stop_reason"] = [], "max_tokens"
        return {"type": "succeeded", "message": msg}

    async def run() -> list[Any]:
        batcher, _ = _batcher(respond)
        model = BatchClaudeJSON("claude-haiku-5-5", batcher=batcher)
        return list(await asyncio.gather(model.ask("s", "bad json", FlagsOut), model.ask("s", "truncated", FlagsOut)))

    bad, cut = asyncio.run(run())
    assert bad.parsed is None and bad.error.startswith("unparseable output") and bad.usage.cost_usd > 0
    assert cut.parsed is None and cut.error == "max_tokens" and cut.usage.cost_usd > 0


def test_a_full_batch_is_sent_without_waiting_for_the_window() -> None:
    async def run() -> tuple[list[Any], _FakeBatches]:
        batcher, batches = _batcher(_respond(), window_seconds=60, max_requests=2)
        model = BatchClaudeJSON("claude-haiku-5-5", batcher=batcher)
        asks = asyncio.gather(*(model.ask("s", f"u{k}", FlagsOut) for k in range(2)))
        return list(await asyncio.wait_for(asks, timeout=5)), batches

    answers, batches = asyncio.run(run())
    assert all(a.error is None for a in answers) and [len(b) for b in batches.created] == [2]


def test_a_batch_that_cannot_be_sent_fails_each_of_its_requests() -> None:
    down = anthropic.APIConnectionError(request=httpx2.Request("POST", "http://test/v1/messages/batches"))

    async def run() -> list[Any]:
        batcher, _ = _batcher(_respond(), fail_create=down)
        model = BatchClaudeJSON("claude-haiku-5-5", batcher=batcher)
        return list(await asyncio.gather(*(model.ask("s", f"u{k}", FlagsOut) for k in range(3))))

    answers = asyncio.run(run())
    assert all(a.parsed is None and a.error.startswith("APIConnectionError") for a in answers)


def test_an_interrupted_run_cancels_its_batch() -> None:
    batcher, batches = _batcher(_respond(), polls=10**9, poll_seconds=0.01)

    async def run() -> None:
        asyncio.get_running_loop().create_task(BatchClaudeJSON("claude-haiku-5-5", batcher=batcher).ask("s", "u", FlagsOut))
        while not batches.created:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)  # returning leaves the ask pending, and asyncio.run cancels it

    asyncio.run(run())
    assert batches.cancelled == ["msgbatch_1"]


class _Gemini:
    """Stands in for swarm.llm.GeminiClient, which stays synchronous in batch mode."""

    calls = 0
    provider_name = "gemini"

    def __init__(self, model: str, **kwargs: object) -> None:
        self.model_name = model

    async def complete(self, messages: list, tools: tuple = (), **kwargs: object) -> SimpleNamespace:
        type(self).calls += 1
        usage = SimpleNamespace(input_tokens=100, output_tokens=10, reasoning_tokens=5)
        return SimpleNamespace(content='{"flags": []}', usage=usage)


def test_admit_step_with_batch_sends_claude_through_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import swarm.llm
    import tasks.audit.llm
    from swarm.cli import main as cli_main

    made: list[_FakeBatches] = []

    def batcher(**kw: Any) -> MessageBatcher:
        b, batches = _batcher(_respond())
        made.append(batches)
        return b

    monkeypatch.setattr(tasks.audit.llm, "MessageBatcher", batcher)
    monkeypatch.setattr(swarm.llm, "GeminiClient", _Gemini)
    monkeypatch.setattr(_Gemini, "calls", 0)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.chdir(tmp_path)  # so that no real .env is loaded
    data = tmp_path / "data"
    snippets = write_toy_projects(data / "projects")
    plant = data / "plant" / "r"
    plant.mkdir(parents=True)
    (plant / "accepted.jsonl").write_text("".join(json.dumps(toy_record(snippets, f"toy-00{k}")) + "\n" for k in range(2)))
    argv = ["audit", "admit", "--run", "r", "--data-dir", str(data), "--batch", "--trials", "5"]
    argv += ["--solver", "claude-haiku-5-5", "--guessers", "claude-opus-5-5,gemini:g", "--controls", "claude-opus-5-5", "--projects", ""]

    assert cli_main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["pairs"] == 2 and out["admitted"] == 2
    assert _Gemini.calls == 2 * 5  # Gemini was called directly, five trials a pair
    sent = [r["params"]["model"] for b in made[0].created for r in b]
    assert set(sent) == {"claude-opus-5-5", "claude-haiku-5-5"} and len(made[0].created[0]) == 2 * 5
