"""Minimal deterministic TaskAdapter for Stage 1 end-to-end verification and template reference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from collections.abc import Sequence

from scalemas.types import AgentSubmission, Message, ToolSpec


@dataclass(frozen=True)
class MockDocument:
    doc_id: str
    cluster: str
    text: str
    is_gold: bool = False


class MockInvestigationTask:
    """Toy multi-doc investigation task exercising tools, resource refs, tagging, and exact scoring."""

    def __init__(
        self,
        *,
        task_id: str = "mock_investigation_0",
        documents: Sequence[MockDocument] | None = None,
        gold_answer: str = "ANSWER_ALPHA",
        require_verbatim_quote: bool = False,
    ) -> None:
        self._task_id = task_id
        self._gold_answer = gold_answer
        self._require_verbatim_quote = require_verbatim_quote
        docs = (
            list(documents)
            if documents is not None
            else [
                MockDocument("Doc0", "cluster_A", "Project Apollo uses protocol ALPHA in module core.", is_gold=True),
                MockDocument("Doc1", "cluster_A", "Protocol ALPHA requires verification token 42.", is_gold=True),
                MockDocument("Doc2", "cluster_B", "Legacy subsystem BETA was deprecated in 2021.", is_gold=False),
                MockDocument("Doc3", "cluster_B", "Distractor note mentioning routine maintenance.", is_gold=False),
            ]
        )
        self._docs: dict[str, MockDocument] = {d.doc_id: d for d in docs}

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def benchmark_name(self) -> str:
        return "mock_investigation"

    def metadata(self) -> dict[str, Any]:
        return {
            "num_documents": len(self._docs),
            "gold_docs": sorted(d.doc_id for d in self._docs.values() if d.is_gold),
            "clusters": sorted({d.cluster for d in self._docs.values()}),
        }

    def agent_instructions(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> str:
        del agent_id, seed
        return (
            f"Find the hidden target answer across {len(self._docs)} documents (Doc0..Doc{len(self._docs)-1}). "
            f"You are one of {num_agents} agents; your suggested starting index is {agent_index % len(self._docs)}. "
            "Use `fetch_doc` to inspect documents, share digests via `publish_message`, and call `submit_answer`."
        )

    def agent_instructions_without_store(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> str:
        """The same task with nothing about publishing, for the reference condition, which has no store."""
        del agent_id, seed
        return (
            f"Find the hidden target answer across {len(self._docs)} documents (Doc0..Doc{len(self._docs)-1}). "
            f"Your suggested starting index is {agent_index % len(self._docs)}. "
            "Use `fetch_doc` to inspect documents, and call `submit_answer`."
        )

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="fetch_doc",
                description="Fetch a document by doc_id (e.g. 'Doc0').",
                parameters={
                    "type": "object",
                    "properties": {"doc_id": {"type": "string"}},
                    "required": ["doc_id"],
                },
            ),
        )

    async def call_tool(
        self,
        agent_id: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, tuple[str, ...]]:
        del agent_id
        if tool_name != "fetch_doc":
            raise ValueError(f"Unknown task tool: {tool_name}")
        doc_id = str(arguments.get("doc_id", "")).strip()
        if doc_id not in self._docs:
            return json.dumps({"error": f"Document '{doc_id}' not found."}), ()
        doc = self._docs[doc_id]
        return json.dumps({"doc_id": doc.doc_id, "text": doc.text}), (doc.doc_id,)

    def initial_seen_resources(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> set[str]:
        del agent_id, agent_index, num_agents, seed
        return set()

    def validate_resource_ref(
        self,
        agent_id: str,
        ref: str,
        seen_resources: set[str],
        enforce_seen: bool,
    ) -> str | None:
        del agent_id
        if ref not in self._docs:
            return f"Document '{ref}' does not exist."
        if enforce_seen and ref not in seen_resources:
            return f"Document '{ref}' has not been fetched by you yet."
        return None

    def validate_publish(
        self,
        agent_id: str,
        sub_task: str,
        artifact: str,
        rationale: str,
        refs: tuple[str, ...],
    ) -> str | None:
        del agent_id, sub_task, artifact
        if not self._require_verbatim_quote:
            return None
        for r in refs:
            if r in self._docs and self._docs[r].text not in rationale:
                return f"Rationale must quote verbatim text of '{r}'."
        return None

    def tag_message(self, msg: Message) -> dict[str, Any]:
        cited_docs = [r for r in msg.resource_refs if r in self._docs]
        cites_gold = any(self._docs[r].is_gold for r in cited_docs)
        clusters = sorted({self._docs[r].cluster for r in cited_docs})
        return {
            "cited_docs": cited_docs,
            "cites_gold": cites_gold,
            "clusters": clusters,
        }

    def evaluate(
        self,
        submissions: dict[str, AgentSubmission],
        messages: Sequence[Message],
    ) -> dict[str, Any]:
        del messages
        per_agent: dict[str, bool] = {}
        for aid, sub in submissions.items():
            per_agent[aid] = self._gold_answer.lower() in sub.answer.lower()
        n_sub = len(per_agent)
        pass_at_n = any(per_agent.values())
        mean_acc = (sum(per_agent.values()) / n_sub) if n_sub > 0 else 0.0
        return {
            "pass_at_n": float(pass_at_n),
            "mean_accuracy": mean_acc,
            "num_submissions": n_sub,
            "per_agent_correct": per_agent,
            "gold_answer": self._gold_answer,
        }
