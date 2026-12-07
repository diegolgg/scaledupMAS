"""Exact ScaleMAS system prompt (Appendix C.4) and summarization prompt (Appendix C.2)."""

from __future__ import annotations

from scalemas.types import ToolSpec


# Verbatim datastore instructions from Appendix C.4 of Qi et al. (2026), ScaleMAS.
SCALEMAS_SUBSTRATE_PROMPT = """You are working on a multi-step task across many sessions.

## The datastore: your record of the work

The datastore is a pile of messages holding everything already done on the input task.
Every message in it is an earlier work. You resume from them rather than start over.
- `publish_message(sub_task, artifact, rationale, refs)` is the ONLY way anything you do leaves a trace. Work you finish but never write down is lost.
- Every message records work ALREADY DONE, in three parts:
  - **sub_task** -- the piece of work you did, in the PRESENT PERFECT (e.g. "I've processed Resource8", "I've ruled out the second candidate"), stated in the words you would later search for to find it again;
  - **artifact** -- what the work produced: the result that can be picked up and built on without redoing it;
  - **rationale** -- BRIEFLY, how you got there, NAMING each of your refs and what it contributed (e.g. "Message12 gave the bound").
  Plus refs (pointers to other messages or to the resources your tools expose), and an id. Messages are never edited or deleted -- you only add new ones.
- Messages carry sequential names -- e.g. Message0, Message23 -- usable in refs.
- Any unit of work can be a message -- a digest of something you read, a verification of an earlier message, a consolidation of several, a piece of the deliverable. So can *raising* something: the `sub_task` is "Asked an open question", and the artifact is the question itself.
- MOST of what you write should be INTERMEDIATE work: a partial result, a lead worth taking, a dead end, something you ruled out, a step that turned out to be wrong, etc. Write these as messages AS YOU GO rather than saving up a finished answer.

## How to work

1. READ BEFORE YOU WRITE. BEFORE starting a piece of work, search for it -- the wording of the sub-task you are about to do, and the name of anything you would work on. If a message already declares that work, it is DONE: build on it and move to uncovered ground instead of repeating it.
   TWO READ PATHS:
   1) `search_datastore(<query>)` finds messages by their WORDING -- use it when you do not yet know which messages matter.
   2) `visit_messages(<message ids>)` fetches messages whose names you ALREADY know: from a message's refs, from a search hit that cited something, from anywhere an id was put in front of you.
2. GROUND EVERYTHING, AND SAY HOW. Refs declare what a message builds on -- e.g. `"refs": ["Message23"]` is a message building on message 23. A Message ref merges your work into an existing trail instead of starting a new one; a resource ref records what the message draws on so the source can be checked. Only reference names you have actually seen.
   IF YOU USED A MESSAGE, REFERENCE IT. If an earlier message's result saved you a step, sent you down a route, or you checked, corrected, extended, or contradicted it, put it in your refs. Two rules make a citation checkable, and BREAKING EITHER ONE REJECTS THE WHOLE MESSAGE -- it is not written, and you are told exactly which ref was at fault:
   - **IT MUST EXIST.** A ref names something you have ACTUALLY SEEN.
   - **YOUR RATIONALE MUST NAME IT, with what it contributed** -- e.g. "Message23 ruled out the direct route, so this takes the inductive one", "Input7 supplied the figure this checks".
3. WRITE TO BE FOUND. Your message is retrieved by its THREE FIELDS, nothing else, and messages containing a query's **exact wording** score far above messages merely sharing some of its words: use the exact, specific words (and names) that would be searched for later. This matters most in `sub_task`: it is what stops the same work being done twice. Keep `rationale` short -- it is the audit trail, not the payload.
"""

NO_SUBSTRATE_SYSTEM_PROMPT = (
    "You are a careful, thorough tool-using assistant working to solve the input task. "
    "Use the available tools to gather evidence and verify your conclusions, then call "
    "`submit_answer` when ready."
)

SUMMARIZATION_SYSTEM_PROMPT = (
    "You are summarizing an agent's earlier working trajectory so the agent can continue "
    "without losing verified facts, exact identifiers (Message IDs, document/snippet IDs, "
    "entity names), dead ends ruled out, or open leads. Keep the summary concise, structured, "
    "and strictly factual. Do not invent any IDs or facts."
)

FORCED_SUBMISSION_PROMPT = (
    "You have reached the action or step limit for this run. "
    "You MUST now call `submit_answer` with the best answer you can produce from the work already done, "
    "citing any relevant message or resource refs you have seen and briefly explaining your rationale."
)


def substrate_tool_specs(search_k: int = 8, visit_k: int = 8, max_refs: int = 32) -> tuple[ToolSpec, ...]:
    """Tool schemas for the three ScaleMAS datastore operations."""
    return (
        ToolSpec(
            name="publish_message",
            description=(
                "Publish a new immutable message to the shared datastore. "
                "Every ref in `refs` must be an existing Message ID or task resource you have seen, "
                "and `rationale` must explicitly name every ref and state what it contributed."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "sub_task": {
                        "type": "string",
                        "description": "What work you completed, in present perfect, written to be found by search.",
                    },
                    "artifact": {
                        "type": "string",
                        "description": "The concrete result/digest/finding produced by the work.",
                    },
                    "rationale": {
                        "type": "string",
                        "description": "Brief audit trail naming EVERY ref in `refs` and what it contributed.",
                    },
                    "refs": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": max_refs,
                        "description": "List of Message IDs (e.g. 'Message0') and/or task resource IDs built upon.",
                    },
                },
                "required": ["sub_task", "artifact", "rationale", "refs"],
            },
        ),
        ToolSpec(
            name="search_datastore",
            description=(
                f"Search the datastore by free-text wording; returns up to {search_k} matching messages "
                "ranked by relevance and citation weight."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Free-text search query using exact keywords/names you are looking for.",
                    },
                },
                "required": ["query"],
            },
        ),
        ToolSpec(
            name="visit_messages",
            description=(
                f"Fetch up to {visit_k} specific messages by address (e.g. ['Message0', 'Message12']), "
                "including their references and recent messages that cite them."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "message_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": visit_k,
                        "description": "List of message addresses to fetch (e.g. ['Message0', 'Message5']).",
                    },
                },
                "required": ["message_ids"],
            },
        ),
    )


def submit_answer_tool_spec(require_refs: bool = True, max_refs: int = 32) -> ToolSpec:
    """Tool schema for finalizing and submitting an agent's answer."""
    req = ["answer", "rationale", "refs"] if require_refs else ["answer", "rationale"]
    return ToolSpec(
        name="submit_answer",
        description=(
            "Submit your final answer for the task and stop working. "
            "Include supporting message/resource refs and a brief rationale naming each ref."
        ),
        parameters={
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "Your final answer to the task.",
                },
                "rationale": {
                    "type": "string",
                    "description": "Brief rationale explaining the final answer and naming each ref used.",
                },
                "refs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": max_refs,
                    "description": "Supporting Message IDs and/or task resource IDs.",
                },
            },
            "required": req,
        },
    )
