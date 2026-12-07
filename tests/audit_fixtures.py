"""A toy documentation corpus and a mock Claude client for the contradiction-audit tests (no network, no model)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tasks.audit.cut import Snippet, cut_file
from tasks.audit.edits import Replacement, check_edit, normalize_for_match
from tasks.audit.sources import ProjectSource

TOY = ProjectSource(
    name="toy",
    repo="https://example.org/toy.git",
    ref="v1",
    commit="0" * 40,
    doc_root="docs",
    license="MIT",
)

FILES: dict[str, str] = {
    "pool.rst": """Connection Pooling
==================

The pool keeps at most ten idle connections per engine by default. Connections
beyond that limit are closed when they are returned, so that the database does
not hold sockets that nobody uses.

A connection that has been idle for more than thirty minutes is recycled on its
next checkout. This protects applications against servers that drop idle
sockets silently.

Example::

    engine = create_engine("toy://", pool_size=10)
""",
    "engine.rst": """Engines
=======

An engine owns exactly one pool. Disposing of the engine closes every pooled
connection, after which the engine opens fresh connections on demand.

The pool keeps at most ten idle connections per engine unless ``pool_size`` is
given, in which case that number is used instead.

- ``echo`` logs every statement.
- ``future`` is accepted and ignored.
""",
    "sessions.md": """---
title: Sessions
---

# Sessions

A session begins a transaction on its first query and keeps it open until the
application commits or rolls back. Sessions are not safe to share between
threads.

```python
with Session(engine) as session:
    session.add(obj)
```

Closing a session releases its connection back to the pool. A closed session can
be used again, and it begins a new transaction on its next query.
""",
    "types.rst": """Types
=====

The ``Interval`` type stores durations as native intervals on PostgreSQL and as
floating point seconds on SQLite. On other backends it is stored as a number of
microseconds.

The ``Uuid`` type renders as a native UUID column on PostgreSQL and as a
thirty-two character string elsewhere.
""",
    "faq.rst": """FAQ
===

Why does my connection close after thirty minutes? Idle connections are
recycled after thirty minutes so that servers which drop idle sockets do not
break the application.

Why are only ten connections kept? The default pool keeps ten idle connections;
pass ``pool_size`` to change it.
""",
}


def claude_message(text: str, model: str, usage: dict[str, int] | None = None) -> dict[str, Any]:
    """A Messages API response with one text block, as JSON."""
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": usage or {"input_tokens": 1000, "output_tokens": 100, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    }


def mock_claude_client(respond: Callable[[dict[str, Any]], dict[str, Any]], bodies: list[dict[str, Any]] | None = None) -> Any:
    """A real Anthropic SDK client whose transport answers each request body with `respond(body)`, a message's JSON."""
    import anthropic
    import httpx2

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        if bodies is not None:
            bodies.append(body)
        return httpx2.Response(200, json=respond(body))

    http = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
    return anthropic.AsyncAnthropic(api_key="test", base_url="http://test", http_client=http, max_retries=0)


def toy_snippets(target: int = 60) -> list[Snippet]:
    """Cut the toy files with a small target, so that the longer files span several snippets."""
    out: list[Snippet] = []
    for file_index, (rel, text) in enumerate(sorted(FILES.items())):
        pieces, skip = cut_file(text, fmt="md" if rel.endswith(".md") else "rst", target=target)
        assert skip is None, (rel, skip)
        for chunk, (body, prose, tokens) in enumerate(pieces):
            out.append(
                Snippet(
                    id=f"toy/{len(out):05d}",
                    project="toy",
                    path=f"docs/{rel}",
                    doc_path=f"toy/{rel}",
                    file_index=file_index,
                    chunk=chunk,
                    n_chunks=len(pieces),
                    tokens=tokens,
                    text=body,
                    prose=prose,
                )
            )
    return out


def write_toy_projects(root: Path, snippets: list[Snippet] | None = None) -> list[Snippet]:
    snippets = snippets if snippets is not None else toy_snippets()
    d = root / "toy"
    d.mkdir(parents=True, exist_ok=True)
    with (d / "snippets.jsonl").open("w", encoding="utf-8") as fh:
        for s in snippets:
            fh.write(json.dumps(s.to_dict()) + "\n")
    return snippets


def find(snippets: list[Snippet], needle: str) -> Snippet:
    return next(s for s in snippets if needle in " ".join(s.text.split()))


def toy_record(snippets: list[Snippet], pair_id: str = "toy-000") -> dict[str, Any]:
    """A planted pair: the pool page now says twenty idle connections, against the engine page's ten."""
    edited = find(snippets, "The pool keeps at most ten idle connections per engine by default.")
    partner = find(snippets, "The pool keeps at most ten idle connections per engine unless")
    others = [normalize_for_match(s.text) for s in snippets if s.id != edited.id]
    res = check_edit(
        edited.text,
        [
            Replacement(
                "The pool keeps at most ten idle connections per engine by default.",
                "The pool keeps at most twenty idle connections per engine by default.",
            )
        ],
        edited.prose,
        others,
    )
    assert res.ok, res.error
    return {
        "pair_id": pair_id,
        "project": "toy",
        "kind": "cross",
        "edited_source": edited.id,
        "partner_source": partner.id,
        "original_text": edited.text,
        "edited_text": res.text,
        "subject": "idle connections kept by the pool",
        "conflict": "Twenty idle connections in one, ten in the other.",
        "partner_quote": "The pool keeps at most ten idle connections per engine unless",
        "replacements": [{"old": "ten", "new": "twenty"}],
        "sentences": res.sentences,
        "markers": res.markers,
        "changed_fraction": res.changed_fraction,
        "places": res.places,
        "judges": [{"model": "stub", "family": "stub", "accept": True, "verdict": None, "error": None}],
    }
