"""Paragraphs, and which lines of reStructuredText or Markdown are natural-language prose.

Planting may edit only prose (never code, tables, list entries, or headings), so every line of
a file gets a label. The classifier is line-based and conservative: anything it cannot place
is labelled non-prose, which costs a few editable sentences and never permits an edit inside
code or markup.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

PROSE = "prose"

_ADMONITIONS = frozenset(
    {
        "note", "warning", "tip", "important", "caution", "attention", "hint", "danger",
        "error", "seealso", "admonition", "sidebar", "topic", "dropdown", "margin",
    }
)
_CODE_DIRECTIVES = frozenset(
    {
        "code", "code-block", "sourcecode", "literalinclude", "doctest", "testcode", "testoutput",
        "testsetup", "testcleanup", "ipython", "plot", "math", "raw", "highlight", "parsed-literal",
        "productionlist", "graphviz", "mermaid", "jupyter-execute", "code-cell", "prompt",
    }
)

# reStructuredText
_RST_ADORNMENT = re.compile(r"""^([=\-~^"'`#*+<>_:.!$%&,/;?@\\|])\1{2,}\s*$""")
_RST_DIRECTIVE = re.compile(r"^\.\.\s+([A-Za-z0-9_:+.-]+)::(\s|$)")
_RST_EXPLICIT = re.compile(r"^\.\.(\s|$)")
_RST_GRID_BORDER = re.compile(r"^\+[-=+:]+\+\s*$")
_RST_SIMPLE_BORDER = re.compile(r"^=+( +=+)+\s*$")
_LIST_ITEM = re.compile(r"^([-*+•]|\d+[.)]|#[.)]|[A-Za-z][.)]|\(\d+\)|\([A-Za-z]\))\s+\S")
_RST_FIELD = re.compile(r"^:[^:\s][^:]*:(\s|$)")
_RST_OPTION = re.compile(r"^-{1,2}[A-Za-z0-9][\w-]*([= ][^ ]+)?(,\s+-{1,2}\S+)*\s{2,}\S")
_DOCTEST = re.compile(r"^>>>(\s|$)")

# Markdown (CommonMark, MyST, Hugo)
_MD_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,}|:{3,})(.*)$")
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}(\s|$)")
_MD_SETEXT = re.compile(r"^\s{0,3}(=+|-+)\s*$")
_MD_LIST = re.compile(r"^\s*([-*+]|\d+[.)])\s+")
_MD_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
_MD_HTML = re.compile(r"^\s*</?[A-Za-z][A-Za-z0-9-]*(\s[^>]*)?/?>?")
_MD_SHORTCODE = re.compile(r"^\s*(\{\{[<%]|\[\[autodoc\]\])")  # Hugo shortcodes; Transformers' doc-builder directive
_MD_LINKDEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s")
_MD_TARGET = re.compile(r"^\s*\([^)]+\)=\s*$")
_MD_MYST_OPTION = re.compile(r"^\s*:[A-Za-z][\w-]*:(\s|$)")


def file_format(path: str) -> str:
    return "md" if path.lower().endswith(".md") else "rst"


def _indent(line: str) -> int:
    expanded = line.expandtabs(8)
    return len(expanded) - len(expanded.lstrip(" "))


def split_paragraphs(lines: Sequence[str]) -> list[tuple[int, int]]:
    """Runs of non-blank lines, as half-open (start, end) line ranges."""
    out: list[tuple[int, int]] = []
    start: int | None = None
    for i, line in enumerate(lines):
        if line.strip():
            if start is None:
                start = i
        elif start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(lines)))
    return out


def _table_paragraph_lines(lines: Sequence[str], fmt: str) -> set[int]:
    out: set[int] = set()
    for start, end in split_paragraphs(lines):
        block = [lines[i].strip() for i in range(start, end)]
        if fmt == "rst":
            is_table = any(_RST_GRID_BORDER.match(s) or _RST_SIMPLE_BORDER.match(s) for s in block)
        else:
            piped = sum(1 for s in block if s.startswith("|"))
            is_table = any(_MD_TABLE_SEP.match(s) for s in block) or (len(block) >= 2 and piped == len(block))
        if is_table:
            out.update(range(start, end))
    return out


def _classify_rst(lines: Sequence[str]) -> list[str]:
    n = len(lines)
    labels = ["blank"] * n
    tables = _table_paragraph_lines(lines, "rst")

    headings: set[int] = set()
    for i in range(n):
        s = lines[i].rstrip()
        if not s or s[0] == " " or not _RST_ADORNMENT.match(s):
            continue
        prev_text = i > 0 and lines[i - 1].strip() and not _RST_ADORNMENT.match(lines[i - 1].strip())
        if prev_text:
            headings.update({i - 1, i})
            if i >= 2 and _RST_ADORNMENT.match(lines[i - 2].strip()):
                headings.add(i - 2)
        else:
            headings.add(i)  # overline or transition

    # Containers: (kind, indent of the opening line). Kinds "code", "directive", "comment" are
    # opaque (everything inside takes the kind); "prose", "list", "field" are transparent.
    stack: list[tuple[str, int]] = []
    literal_after: int | None = None  # indent of a paragraph that ended with '::'
    in_doctest = False
    for i, raw in enumerate(lines):
        if not raw.strip():
            in_doctest = False
            continue
        ind = _indent(raw)
        while stack and ind <= stack[-1][1]:
            stack.pop()
        if literal_after is not None:
            if ind > literal_after:
                stack.append(("code", literal_after))
            literal_after = None
        if stack and stack[-1][0] in ("code", "directive", "comment"):
            labels[i] = stack[-1][0]
            continue
        text_label = stack[-1][0] if stack else PROSE
        s = raw.strip()
        next_blank = i + 1 >= n or not lines[i + 1].strip()

        if i in headings:
            labels[i] = "heading"
        elif i in tables:
            labels[i] = "table"
        elif _RST_DIRECTIVE.match(s):
            name = _RST_DIRECTIVE.match(s).group(1).lower()
            labels[i] = "directive"
            if name in _ADMONITIONS:
                stack.append((PROSE, ind))
            elif name in _CODE_DIRECTIVES:
                stack.append(("code", ind))
            else:
                stack.append(("directive", ind))
        elif _RST_EXPLICIT.match(s):
            labels[i] = "comment"  # comments, targets, footnotes, substitution definitions
            stack.append(("comment", ind))
        elif _DOCTEST.match(s) or in_doctest:
            labels[i] = "code"
            in_doctest = True
        elif s == "::":
            labels[i] = "directive"
            if next_blank:
                literal_after = ind
        elif _LIST_ITEM.match(s) or _RST_OPTION.match(s):
            labels[i] = "list"
            stack.append(("list", ind))
            if s.endswith("::") and next_blank:
                literal_after = ind
        elif _RST_FIELD.match(s):
            labels[i] = "field"
            stack.append(("field", ind))
        elif s.startswith("| ") or s == "|":
            labels[i] = "quote"  # line block
        else:
            labels[i] = text_label
            if s.endswith("::") and next_blank:
                literal_after = ind
    return labels


def _classify_md(lines: Sequence[str]) -> list[str]:
    n = len(lines)
    labels = ["blank"] * n
    tables = _table_paragraph_lines(lines, "md")
    start = 0
    if n and lines[0].strip() in ("---", "+++"):
        fence = lines[0].strip()
        j = 1
        while j < n and lines[j].strip() != fence:
            j += 1
        if j < n:
            for k in range(j + 1):
                labels[k] = "meta"
            start = j + 1

    code_fence: tuple[str, int] | None = None  # (char, length) of an open opaque fence
    open_fences: list[tuple[str, int]] = []  # transparent (admonition) fences
    in_html_comment = False
    in_math = False
    list_indent: int | None = None
    para_is_list = False
    prev_blank = True
    for i in range(start, n):
        raw = lines[i]
        s = raw.strip()
        if code_fence is not None:
            m = _MD_FENCE.match(raw)
            if m and m.group(2)[0] == code_fence[0] and len(m.group(2)) >= code_fence[1] and not m.group(3).strip():
                code_fence = None
            labels[i] = "code"
            prev_blank = False
            continue
        if not s:
            prev_blank = True
            para_is_list = False
            continue
        ind = _indent(raw)
        starts_para = prev_blank
        prev_blank = False
        if in_html_comment:
            labels[i] = "html"
            if "-->" in s:
                in_html_comment = False
            continue
        if s.startswith("<!--"):
            labels[i] = "html"
            if "-->" not in s[4:]:
                in_html_comment = True
            continue
        if in_math or s.startswith("$$"):
            labels[i] = "code"
            if s.startswith("$$") and not (len(s) > 2 and s.endswith("$$")):
                in_math = not in_math
            elif s.endswith("$$") and in_math:
                in_math = False
            continue
        m = _MD_FENCE.match(raw)
        if m:
            char, length, info = m.group(2)[0], len(m.group(2)), m.group(3).strip()
            labels[i] = "directive"
            if open_fences and not info and open_fences[-1][0] == char and length >= open_fences[-1][1]:
                open_fences.pop()
            elif info.startswith("{") and info[1:].split("}")[0].strip().lower() in _ADMONITIONS:
                open_fences.append((char, length))
            elif char == ":" and info.split(" ")[0].lower().strip("{}") in _ADMONITIONS:
                open_fences.append((char, length))
            else:
                code_fence = (char, length)
                labels[i] = "code"
            continue
        if starts_para:
            para_is_list = bool(_MD_LIST.match(raw))
            if list_indent is not None and ind <= list_indent and not para_is_list:
                list_indent = None
        if _MD_SHORTCODE.match(raw):
            labels[i] = "directive"
        elif _MD_HEADING.match(raw):
            labels[i] = "heading"
        elif i + 1 < n and starts_para and _MD_SETEXT.match(lines[i + 1]) and (i + 2 >= n or not lines[i + 2].strip()):
            labels[i] = "heading"
        elif _MD_SETEXT.match(raw) and i > 0 and labels[i - 1] == "heading":
            labels[i] = "heading"
        elif i in tables:
            labels[i] = "table"
        elif _MD_LINKDEF.match(raw) or _MD_TARGET.match(raw):
            labels[i] = "meta"
        elif open_fences and _MD_MYST_OPTION.match(raw):
            labels[i] = "field"
        elif s.startswith(">"):
            labels[i] = "quote"
        elif _MD_HTML.match(raw) and s.startswith("<"):
            labels[i] = "html"
        elif _MD_LIST.match(raw):
            labels[i] = "list"
            list_indent = ind
            para_is_list = True
        elif para_is_list or (list_indent is not None and ind > list_indent):
            labels[i] = "list"
        elif starts_para and ind >= 4:
            labels[i] = "code"  # indented code block
        elif i > start and labels[i - 1] == "code" and ind >= 4:
            labels[i] = "code"
        else:
            labels[i] = PROSE
    return labels


def classify_lines(lines: Sequence[str], fmt: str) -> list[str]:
    """One label per line: 'prose', 'blank', or the kind of markup ('code', 'table', 'list', ...)."""
    if fmt == "md":
        return _classify_md(lines)
    return _classify_rst(lines)


def prose_spans(text: str, line_labels: Sequence[str]) -> list[tuple[int, int]]:
    """Character spans of `text` covered by prose lines, merging consecutive prose lines."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for line, label in zip(text.split("\n"), line_labels):
        end = pos + len(line)
        if label == PROSE and line.strip():
            if spans and spans[-1][1] == pos - 1:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((pos, end))
        pos = end + 1
    return spans


def within_spans(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    """True if [start, end) lies inside a single prose span."""
    return any(s <= start and end <= e for s, e in spans)
