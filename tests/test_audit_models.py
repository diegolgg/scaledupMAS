"""Any model in any role: Claude, Gemini and vLLM specs, admission's order by model and reuse of earlier rates, and the
rule that halves consecutive in the corpus are never a pair (no network, no model)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from anthropic.types.messages import MessageBatchIndividualResponse

from audit_fixtures import TOY, claude_message, toy_record, toy_snippets, write_toy_projects
from tasks.audit import cli
from tasks.audit.admit import Flag, FlagsOut, Report, ReportsOut, admit_pair
from tasks.audit.cut import Snippet
from tasks.audit.freeze import adjacent_in_corpus
from tasks.audit.llm import Answer, BatchClaudeJSON, ClaudeJSON, MessageBatcher, TextJSONModel, Usage
from tasks.audit.plant import PlantConfig, Planter
from tasks.audit.propose import propose_candidates, write_candidates

EDITED = "The pool keeps at most twenty idle connections per engine by default."


def _answer(user: str) -> dict[str, Any]:
    """What an audit prompt asks for, answered by a model that sees the planted conflict and guesses nothing."""
    title = json.loads(user.rsplit("matching this JSON schema:\n", 1)[1])["title"]
    if title == "FlagsOut":
        return {"flags": []}
    if title == "ReportsOut":
        idx = [int(x) for x in re.findall(r'<snippet index="(\d+)"', user)]
        flat = " ".join(user.split())
        hit = "twenty idle connections" in flat or " never" in flat  # admission's planted pair, or a stub edit in plant
        return {"reports": [{"snippet_a": idx[0], "snippet_b": idx[1], "quote_a": "q", "quote_b": "q", "reason": "r"}] if hit else []}
    if title == "ScreenOut":
        return {"subject": "s", "shared": True}
    if title == "SubjectOut":
        a, b = (re.search(rf'<snippet id="{x}">\n(.*?)\n</snippet>', user, re.S).group(1) for x in "AB")
        return {"subjects": [{"subject": "s", "evidence_a": " ".join(a.split()[:3]), "evidence_b": " ".join(b.split()[:3])}]}
    if title == "EditOut":
        a = re.search(r'<snippet id="A" file="[^"]+">\n(.*?)\n</snippet>', user, re.S).group(1)
        sentence = next(m.group(0) for m in re.finditer(r"[A-Z][^.\n]{20,}\.", a))
        new = sentence.replace(" is ", " is never ", 1) if " is " in sentence else sentence[:-1] + " never."
        return {"edit_snippet": "A", "subject": "s", "replacements": [{"old": sentence, "new": new}], "conflict": "c", "partner_quote": ""}
    if title == "JudgeOut":
        return {"reads_naturally": True, "not_from_memory": True, "self_consistent": True, "true_conflict": True, "notes": ""}
    raise AssertionError(title)


class _Client:
    """Stands in for swarm.llm's GeminiClient and OpenAICompatibleClient, keeping how it was built and what it read."""

    made: list[_Client] = []

    def __init__(self, model: str, **kwargs: Any) -> None:
        self.model_name = model
        self.kwargs = kwargs
        self.provider_name = kwargs.get("provider_label", "gemini")
        self.users: list[Any] = []
        type(self).made.append(self)

    async def complete(self, messages: list, tools: tuple = (), **kwargs: Any) -> SimpleNamespace:
        user = messages[-1].content
        self.users.append(user)
        usage = SimpleNamespace(input_tokens=1000, output_tokens=100, reasoning_tokens=50)
        return SimpleNamespace(content=json.dumps(_answer(user)), usage=usage)


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> type[_Client]:
    import swarm.llm

    monkeypatch.setattr(_Client, "made", [])
    monkeypatch.setattr(swarm.llm, "GeminiClient", _Client)
    monkeypatch.setattr(swarm.llm, "OpenAICompatibleClient", _Client)
    return _Client


# -- specs -------------------------------------------------------------------------------------


def test_model_specs_name_claude_gemini_and_vllm(clients: type[_Client], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    qwen = cli._model("vllm:qwen3.5-9b", effort="medium")
    assert isinstance(qwen, TextJSONModel) and (qwen.name, qwen.family, qwen.prices) == ("qwen3.5-9b", "qwen", (0.0, 0.0))
    assert clients.made[-1].kwargs == {"base_url": "http://localhost:8104/v1", "provider_label": "vllm"}
    oss = cli._model("vllm:gpt-oss-120b", effort="medium")
    assert oss.family == "openai" and clients.made[-1].kwargs["base_url"] == "http://localhost:8105/v1"
    other = cli._model("vllm:my-model@http://gpu:9000/v1", effort="medium")
    assert (other.name, other.family, clients.made[-1].kwargs["base_url"]) == ("my-model", "vllm", "http://gpu:9000/v1")
    with pytest.raises(SystemExit, match="base-url"):
        cli._model("vllm:unknown-model", effort="medium")

    flash = cli._model("gemini:gemini-3.8-flash", effort="high")
    assert (flash.name, flash.family, flash.prices) == ("gemini-3.8-flash", "gemini", (0.75, 3.75))
    assert clients.made[-1].kwargs == {}  # its default thinking, as the runs use it
    assert flash.max_tokens == cli.GEMINI_MAX_TOKENS == 65536  # room to finish thinking before it answers
    low = cli._model("gemini:gemini-3.8-flash:low", effort="high")
    assert low.name == "gemini-3.8-flash:low" and clients.made[-1].kwargs == {"thinking_level": "low"} and low.prices == (0.75, 3.75)
    assert cli._model("gemini:gemini-4-hydrogen", effort="medium").prices == (0.0, 0.0)  # price unknown; tokens still counted
    assert cli._model("gemini:gemini-3.8-flash", effort="medium", gemini_prices=(1.0, 2.0)).prices == (1.0, 2.0)
    with pytest.raises(SystemExit, match="thinking level"):
        cli._model("gemini:gemini-3.8-flash:loud", effort="medium")

    haiku = cli._model("claude-haiku-5-5", effort="low")
    assert isinstance(haiku, ClaudeJSON) and (haiku.name, haiku.effort) == ("claude-haiku-5-5", "low")
    batcher = MessageBatcher(SimpleNamespace())
    assert isinstance(cli._model("claude-haiku-5-5", effort="low", batcher=batcher), BatchClaudeJSON)
    # Batches are Claude's alone: the other models are called directly even when a batcher is given.
    assert isinstance(cli._model("vllm:qwen3.5-9b", effort="low", batcher=batcher), TextJSONModel)
    assert isinstance(cli._model("gemini:gemini-3.8-flash", effort="low", batcher=batcher), TextJSONModel)
    assert [cli.is_claude(s) for s in ("claude-sonnet-5", "gemini:x", "vllm:y")] == [True, False, False]


def _plant_argv(data: Path, **roles: str) -> list[str]:
    argv = ["audit", "plant", "--run", "r", "--data-dir", str(data), "--no-require-novelty", "--no-novelty"]
    for flag, value in roles.items():
        argv += [f"--{flag.replace('_', '-')}", value]
    return argv


def test_plant_command_takes_any_spec_in_every_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clients: type[_Client], capsys: pytest.CaptureFixture[str]
) -> None:
    import tasks.audit.plant
    from swarm.cli import main as cli_main

    made: dict[str, Any] = {}

    class _Planter:
        def __init__(self, cfg: PlantConfig, **models: Any) -> None:
            made.update(models)

        async def run(self, sources: Any) -> dict[str, Any]:
            return {"spent_usd": 0.0, "projects": {}}

    monkeypatch.setattr(tasks.audit.plant, "Planter", _Planter)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # so that no real .env is loaded
    roles = {
        "screen_model": "vllm:qwen3.5-9b",
        "subject_model": "gemini:gemini-3.8-flash:low",
        "edit_model": "gemini:gemini-3.8-flash",
        "judge_model": "gemini:gemini-3.8-flash",
        "judges": "2",
        "other_judges": "vllm:gpt-oss-120b",
        "adversaries": "gemini:gemini-4-hydrogen,vllm:gpt-oss-120b",
        "solver_check": "vllm:qwen3.5-9b",
    }
    assert cli_main(_plant_argv(tmp_path / "data", **roles)) == 0  # no Claude model, so no Anthropic key is needed
    names = {k: [m.name for m in v] if isinstance(v, list) else v.name for k, v in made.items()}
    assert names == {
        "screen_model": "qwen3.5-9b",
        "subject_model": "gemini-3.8-flash:low",
        "edit_model": "gemini-3.8-flash",
        "judges": ["gemini-3.8-flash", "gemini-3.8-flash", "gpt-oss-120b"],
        "adversaries": ["gemini-4-hydrogen", "gpt-oss-120b"],
        "solver": "qwen3.5-9b",
    }
    assert all(isinstance(m, TextJSONModel) for v in made.values() for m in (v if isinstance(v, list) else [v]))
    # A Claude model in any role needs the key.
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
        cli_main(_plant_argv(tmp_path / "data", **{**roles, "judge_model": "claude-sonnet-5"}))


def test_planter_with_text_models_skips_the_cache_and_records_spend_by_model(tmp_path: Path, clients: type[_Client]) -> None:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    write_candidates(projects / "toy" / "candidates.jsonl", propose_candidates(snippets, max_df=8, min_shared=1))
    flash = TextJSONModel(_Client("gemini-3.8-flash"), family="gemini", prices=(3.0, 15.0))
    hydrogen = TextJSONModel(_Client("gemini-4-hydrogen"), family="gemini")
    qwen = TextJSONModel(_Client("qwen3.5-9b", provider_label="vllm"), family="qwen")
    cfg = PlantConfig(run_dir=tmp_path / "plant", projects_root=projects, min_prose_chars=40, quota_within=1, quota_cross=1)
    planter = Planter(cfg, subject_model=flash, edit_model=flash, judges=[flash], adversaries=[hydrogen], solver=qwen, screen_model=qwen)
    asyncio.run(planter.run([TOY]))
    read = lambda p: [json.loads(x) for x in p.read_text().splitlines() if x.strip()]  # noqa: E731
    attempts, accepted = read(cfg.run_dir / "attempts.jsonl"), read(cfg.run_dir / "accepted.jsonl")
    assert accepted and attempts
    # The edit prompt, which Claude caches, reaches a text model as plain text.
    edits = [u for u in flash.client.users if '"title": "EditOut"' in u]
    assert edits and all(type(u) is str for u in edits)
    flash_call = (1000 * 3.0 + (100 + 50) * 15.0) / 1e6  # Gemini's thinking is billed as output
    for a in attempts:
        by_model = a["usage_by_model"]
        assert set(by_model) <= {"gemini-3.8-flash", "gemini-4-hydrogen", "qwen3.5-9b"} and a["source"] == "lexical"
        assert sum(u["cost_usd"] for u in by_model.values()) == pytest.approx(a["usage"]["cost_usd"])
        assert by_model["qwen3.5-9b"]["cost_usd"] == 0.0 and by_model["qwen3.5-9b"]["input_tokens"] > 0
        if "gemini-4-hydrogen" in by_model:  # unknown price: no cost, but its tokens are kept
            assert by_model["gemini-4-hydrogen"]["cost_usd"] == 0.0 and by_model["gemini-4-hydrogen"]["output_tokens"] > 0
        assert by_model["gemini-3.8-flash"]["cost_usd"] == pytest.approx(flash_call * round(by_model["gemini-3.8-flash"]["cost_usd"] / flash_call))
    assert all(r["candidate"]["source"] == "lexical" and r["candidate"]["similarity"] is None for r in accepted)


# -- admission ---------------------------------------------------------------------------------


def _batch_respond(params: dict[str, Any]) -> dict[str, Any]:
    user = params["messages"][0]["content"]
    title = params["output_config"]["format"]["schema"]["title"]
    body = _answer(user + "\n\nReply with a single JSON object and nothing else, matching this JSON schema:\n" + json.dumps({"title": title}))
    return {"type": "succeeded", "message": claude_message(json.dumps(body), params["model"])}


class _Batches:
    """A batch client whose batches end at once."""

    def __init__(self) -> None:
        self.created: list[list[dict[str, Any]]] = []

    async def create(self, *, requests: Any) -> SimpleNamespace:
        self.created.append(list(requests))
        return SimpleNamespace(id=f"msgbatch_{len(self.created)}", processing_status="ended")

    async def results(self, batch_id: str) -> Any:
        reqs = self.created[int(batch_id.split("_")[1]) - 1]

        async def gen() -> Any:
            for r in reqs:
                yield MessageBatchIndividualResponse.model_validate({"custom_id": r["custom_id"], "result": _batch_respond(r["params"])})

        return gen()


def test_admit_command_mixes_vllm_gemini_and_batched_claude(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clients: type[_Client], capsys: pytest.CaptureFixture[str]
) -> None:
    import tasks.audit.llm
    from swarm.cli import main as cli_main

    batches = _Batches()
    monkeypatch.setattr(
        tasks.audit.llm, "MessageBatcher", lambda **kw: MessageBatcher(SimpleNamespace(messages=SimpleNamespace(batches=batches)), window_seconds=0.01, poll_seconds=0)
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data"
    snippets = write_toy_projects(data / "projects")
    plant = data / "plant" / "r"
    plant.mkdir(parents=True)
    (plant / "accepted.jsonl").write_text("".join(json.dumps(toy_record(snippets, f"toy-00{k}")) + "\n" for k in range(2)))
    argv = ["audit", "admit", "--run", "r", "--data-dir", str(data), "--batch", "--by-model", "--trials", "5", "--projects", ""]
    argv += ["--solver", "vllm:qwen3.5-9b", "--guessers", "vllm:qwen3.5-9b,claude-haiku-5-5,gemini:gemini-3.8-flash"]
    argv += ["--controls", "claude-haiku-5-5,gemini:gemini-3.8-flash", "--admission-file", "admission_v2.json"]

    assert cli_main(argv) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["admission_file"], out["pairs"], out["admitted"]) == ("admission_v2.json", 2, 2)
    adm = plant / "admission"
    assert sorted(p.name for p in adm.iterdir() if not p.name.startswith(".")) == ["admission_v2.json", "trials_v2.jsonl"]
    # Claude went through batches, and only Claude; the others were called directly.
    assert {r["params"]["model"] for b in batches.created for r in b} == {"claude-haiku-5-5"}
    called: dict[str, int] = {}
    for c in clients.made:  # one client per role, so the solver and the guesser of one model are two
        called[c.model_name] = called.get(c.model_name, 0) + len(c.users)
    assert called == {"qwen3.5-9b": 2 * 15, "gemini-3.8-flash": 2 * 10}  # guess, unedited and edited pair; guess and unedited pair
    rows = [json.loads(x) for x in (adm / "trials_v2.jsonl").read_text().splitlines()]
    order = [(r["model"], r["condition"]) for r in rows if r["pair_id"] == "toy-000"]
    phases = list(dict.fromkeys(order))
    assert phases == [
        ("qwen3.5-9b", "edited_only"),
        ("qwen3.5-9b", "original"),
        ("qwen3.5-9b", "both"),
        ("claude-haiku-5-5", "edited_only"),
        ("claude-haiku-5-5", "original"),
        ("gemini-3.8-flash", "edited_only"),
        ("gemini-3.8-flash", "original"),
    ]
    summary = json.loads((adm / "admission_v2.json").read_text())["toy-000"]
    assert summary["models"]["gate"] == ["qwen3.5-9b", "claude-haiku-5-5", "gemini-3.8-flash"]
    assert set(summary["original_by_model"]) == {"qwen3.5-9b", "claude-haiku-5-5", "gemini-3.8-flash"}


class _Model:
    """Sees the planted conflict unless `blind`. Of its guesses on the edited snippet the first `errors` fail and the
    next `guesses` flag the edit; on the unedited snippet it flags the original sentence if `flags_original`."""

    family = "stub"

    def __init__(self, name: str, *, guesses: int = 0, blind: bool = False, flags_original: bool = False, errors: int = 0) -> None:
        self.name = name
        self.guesses = guesses
        self.blind = blind
        self.flags_original = flags_original
        self.errors = errors
        self.calls: list[str] = []
        self.edited_seen = 0

    async def ask(self, system: str, user: str, schema: type) -> Answer:
        self.calls.append(schema.__name__)
        if schema is FlagsOut:
            quote = "Example"
            if "twenty idle" in user:
                self.edited_seen += 1
                if self.edited_seen <= self.errors:
                    return Answer(None, Usage(), self.name, "overloaded")
                if self.edited_seen <= self.errors + self.guesses:
                    quote = EDITED
            elif self.flags_original:
                quote = EDITED.replace("twenty", "ten")
            return Answer(FlagsOut(flags=[Flag(quote=quote, reason="r")]), Usage(cost_usd=0.01), self.name)
        idx = [int(x) for x in re.findall(r'<snippet index="(\d+)"', user)]
        hit = "twenty idle connections" in " ".join(user.split()) and not self.blind
        reports = [Report(snippet_a=idx[0], snippet_b=idx[1], quote_a="q", quote_b="q", reason="r")] if hit else []
        return Answer(ReportsOut(reports=reports), Usage(cost_usd=0.01), self.name)


def _admit(solver: _Model, guessers: list[_Model], controls: list[_Model], **kw: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    snippets = toy_snippets()
    rec = toy_record(snippets)
    by_id = {s.id: s for s in snippets}
    return asyncio.run(
        admit_pair(rec, by_id[rec["partner_source"]], by_id[rec["edited_source"]], solver=solver, guessers=guessers,
                   controls=controls, gate="all", trials=5, **kw)
    )


def test_by_model_order_settles_a_rejection_before_the_dear_model_is_called() -> None:
    cheap, dear = _Model("cheap", blind=True), _Model("dear")
    summary, log = _admit(cheap, [cheap, dear], [dear], by_model=True)
    assert not summary["admitted"] and summary["reasons"][0].startswith("solvable in 0.0")
    assert dear.calls == []  # the cheap model's own conditions came first and settled the pair
    assert list(dict.fromkeys((r["model"], r["condition"]) for r in log)) == [("cheap", "edited_only"), ("cheap", "original"), ("cheap", "both")]
    # By default every guesser goes first, so the dear one is called before the pair fails.
    dear2 = _Model("dear")
    _admit(_Model("cheap", blind=True), [_Model("cheap", blind=True), dear2], [dear2])
    assert dear2.calls


def test_prior_rates_are_reused_and_not_measured_again() -> None:
    cheap, dear = _Model("cheap"), _Model("dear")
    reused = {"hits": 0, "valid": 5, "rate": 0.0, "from": "v1 admission"}
    summary, log = _admit(cheap, [cheap, dear], [dear], by_model=True, prior={("edited_only", "dear"): reused, ("original", "dear"): {**reused}})
    assert summary["admitted"], summary["reasons"]
    assert all(c != "FlagsOut" for c in dear.calls) and dear.calls.count("ReportsOut") == 0
    assert summary["edited_only"]["dear"] == reused and summary["original_by_model"]["dear"] == reused
    assert {r["model"] for r in log} == {"cheap"}
    # A prior failure rejects the pair without measuring what comes after it.
    bad = {"hits": 4, "valid": 5, "rate": 0.8, "original_rate": 0.0, "excess": 0.8}
    cheap2 = _Model("cheap")
    summary, log = _admit(cheap2, [_Model("dear"), cheap2], [], prior={("edited_only", "dear"): bad})
    assert not summary["admitted"] and summary["reasons"][0].startswith("guessed by dear in 0.8") and log == [] and cheap2.calls == []
    # Skipped (unmeasured) rates are measured as if absent.
    cheap3 = _Model("cheap")
    summary, _ = _admit(cheap3, [cheap3], [], prior={("edited_only", "cheap"): {"hits": 0, "valid": 0, "rate": None, "skipped": True}})
    assert summary["admitted"] and cheap3.calls.count("FlagsOut") == 5


def test_a_guess_rate_over_the_bar_with_failed_trials_is_checked_on_the_unedited_snippet() -> None:
    # One trial of five fails and one of the other four flags the edit: 25% is over the bar, though a single hit
    # is not, so the unedited snippet is checked as well, and the guesser flags its sentence too.
    g = _Model("g", guesses=1, flags_original=True, errors=1)
    summary, _ = _admit(_Model("s"), [g], [])
    rates = summary["edited_only"]["g"]
    assert (rates["hits"], rates["valid"], rates["original_rate"]) == (1, 4, 1.0) and summary["admitted"], summary["reasons"]


# -- freeze ------------------------------------------------------------------------------------


def _freeze_run(data: Path, records: list[dict[str, Any]], admitted: list[str]) -> None:
    plant = data / "plant" / "r"
    (plant / "admission").mkdir(parents=True)
    (plant / "accepted.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    passed = {"admitted": True, "reasons": [], "models": {"solver": "qwen3.5-9b"}, "usage": {"cost_usd": 0.0}}
    (plant / "admission" / "admission_v2.json").write_text(json.dumps({pid: passed for pid in admitted}))


def test_freeze_reads_a_named_admission_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from swarm.cli import main as cli_main

    monkeypatch.setattr(cli, "select_sources", lambda names: (TOY,))
    data = tmp_path / "data"
    snippets = write_toy_projects(data / "projects")
    _freeze_run(data, [toy_record(snippets, "toy-000")], ["toy-000"])
    argv = ["audit", "freeze", "--run", "r", "--name", "inst", "--data-dir", str(data)]
    assert cli_main([*argv, "--admission-file", "admission_v2.json"]) == 0
    manifest = json.loads((data / "frozen" / "inst" / "manifest.json").read_text())
    assert manifest["counts"]["pairs"] == 1 and manifest["excluded"] == {}
    assert manifest["admission"]["file"] == "admission_v2.json" and manifest["admission"]["done"]
    # The default file, which this run lacks, leaves the pair unadmitted.
    assert cli_main([*argv[:-2], "--name", "inst0", "--data-dir", str(data), "--allow-unadmitted"]) == 0
    capsys.readouterr()
    assert json.loads((data / "frozen" / "inst0" / "manifest.json").read_text())["admission"]["done"] is False


# -- adjacency ---------------------------------------------------------------------------------


def _snip(sid: str, text: str, path: str) -> Snippet:
    return Snippet(id=sid, project="toy", path=f"docs/{path}", doc_path=f"toy/{path}", file_index=0, chunk=0, n_chunks=1,
                   tokens=20, text=text, prose=[(0, len(text))])


def test_halves_consecutive_across_files_are_never_proposed() -> None:
    text = "The scheduler drains the frobnicator queue before the quiescence window closes."
    snippets = [_snip("toy/0", text, "a.rst"), _snip("toy/1", text.replace("drains", "empties"), "b.rst"),
                _snip("toy/2", "Unrelated.", "c.rst"), _snip("toy/3", text.replace("closes", "ends"), "d.rst")]
    pairs = {(c.a, c.b) for c in propose_candidates(snippets, min_shared=2)}
    assert ("toy/0", "toy/1") not in pairs and ("toy/1", "toy/3") in pairs and ("toy/0", "toy/3") in pairs

    ids = [s.id for s in snippets]
    assert adjacent_in_corpus(ids, "toy/1", "toy/0") and not adjacent_in_corpus(ids, "toy/1", "toy/3")


def test_freeze_drops_halves_consecutive_in_the_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from swarm.cli import main as cli_main

    monkeypatch.setattr(cli, "select_sources", lambda names: (TOY,))
    data = tmp_path / "data"
    snippets = write_toy_projects(data / "projects")
    rec = toy_record(snippets, "toy-000")
    k = [s.id for s in snippets].index(rec["edited_source"])
    assert snippets[k - 1].path != snippets[k].path  # the last snippet of the file before
    _freeze_run(data, [rec, {**rec, "pair_id": "toy-001", "partner_source": snippets[k - 1].id}], ["toy-000", "toy-001"])
    assert cli_main(["audit", "freeze", "--run", "r", "--name", "inst", "--data-dir", str(data), "--admission-file", "admission_v2.json"]) == 0
    capsys.readouterr()
    manifest = json.loads((data / "frozen" / "inst" / "manifest.json").read_text())
    assert manifest["counts"]["pairs"] == 1 and manifest["counts"]["adjacent_pairs"] == 0
    assert manifest["excluded"] == {"toy-001": "halves adjacent in corpus order"}


def test_a_stop_file_ends_a_plant_run_before_its_next_attempt(tmp_path: Path, clients: type[_Client]) -> None:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    write_candidates(projects / "toy" / "candidates.jsonl", propose_candidates(snippets, max_df=8, min_shared=1))
    flash = TextJSONModel(_Client("gemini-3.8-flash"), family="gemini", prices=(3.0, 15.0))
    cfg = PlantConfig(run_dir=tmp_path / "plant", projects_root=projects, min_prose_chars=40, quota_within=1, quota_cross=1)
    cfg.run_dir.mkdir()
    (cfg.run_dir / "STOP").touch()
    summary = asyncio.run(Planter(cfg, subject_model=flash, edit_model=flash, judges=[flash]).run([TOY]))
    assert summary["projects"]["toy"]["attempts"] == 0 and not flash.client.users
    (cfg.run_dir / "STOP").unlink()
    summary = asyncio.run(Planter(cfg, subject_model=flash, edit_model=flash, judges=[flash]).run([TOY]))
    assert summary["projects"]["toy"]["attempts"] > 0


class _SometimesBlind(_Client):
    """A reader of both snippets that misses the conflict in every third reading."""

    def __init__(self, model: str, **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        self.readings = 0

    async def complete(self, messages: list, tools: tuple = (), **kwargs: Any) -> SimpleNamespace:
        resp = await super().complete(messages, tools, **kwargs)
        if '"title": "ReportsOut"' in messages[-1].content:
            self.readings += 1
            if self.readings % 3 == 0:
                resp.content = json.dumps({"reports": []})
        return resp


@pytest.mark.parametrize(("trials", "accepted"), [(1, True), (3, False)])
def test_more_solver_readings_turn_away_edits_it_sees_only_sometimes(tmp_path: Path, clients: type[_Client], trials: int, accepted: bool) -> None:
    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    write_candidates(projects / "toy" / "candidates.jsonl", propose_candidates(snippets, max_df=8, min_shared=1))
    flash = TextJSONModel(_Client("gemini-3.8-flash"), family="gemini", prices=(3.0, 15.0))
    qwen = TextJSONModel(_SometimesBlind("qwen3.5-9b", provider_label="vllm"), family="qwen")
    cfg = PlantConfig(
        run_dir=tmp_path / "plant", projects_root=projects, min_prose_chars=40, quota_within=1, quota_cross=1,
        max_attempts_per_project=1, edit_attempts=1, solver_trials=trials,
    )
    asyncio.run(Planter(cfg, subject_model=flash, edit_model=flash, judges=[flash], solver=qwen).run([TOY]))
    attempt = json.loads((cfg.run_dir / "attempts.jsonl").read_text().splitlines()[0])
    log = attempt["edit_attempts"][0]["model_checks"]["solver"]
    assert qwen.client.readings == trials and attempt["accepted"] is accepted
    if trials > 1:
        assert (log["trials"], log["valid"], log["hits"]) == (3, 3, 2) and "in 1 of 3 readings" in attempt["reason"]


def test_two_admissions_into_one_file_keep_each_others_results(tmp_path: Path) -> None:
    from tasks.audit.admit import admit_records

    projects = tmp_path / "projects"
    snippets = write_toy_projects(projects)
    records = [toy_record(snippets, f"toy-00{k}") for k in range(4)]

    async def both() -> None:
        kw: dict[str, Any] = {"projects_root": projects, "out_dir": tmp_path / "adm", "gate": "all", "trials": 5, "results_name": "admission_v2.json"}
        await asyncio.gather(
            admit_records(records[:2], solver=_Model("a"), guessers=[_Model("a")], **kw),
            admit_records(records[2:], solver=_Model("b"), guessers=[_Model("b")], **kw),
        )

    asyncio.run(both())
    saved = json.loads((tmp_path / "adm" / "admission_v2.json").read_text())
    assert sorted(saved) == ["toy-000", "toy-001", "toy-002", "toy-003"]
