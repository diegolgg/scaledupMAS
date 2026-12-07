"""PhantomWikiTask: the TaskAdapter for a PhantomWiki instance, questions over a fictional wiki (Gong et al., 2025, MIT).

PhantomWiki generates a wiki of fictional people, one article each listing family, friends and attributes, and
questions that chain those relations ("Who is the nephew of the friend of X?"), each with the set of right answers.
Since everything is fictional, a model can answer only from the articles, and a question takes several of them.

Every agent gets the same questions and the two tools of PhantomWiki's ReAct harness, `retrieve_article(name)` and
`search_articles(text)`, with the same matching rules, and a seeded starting question, so that work spreads without
being assigned. Agents cite an article as `Article<i>`, its index in articles.json, only after retrieving it, as the
audit's agents cite a snippet only after fetching it. A final answer maps question ids to lists of answers, scored per
question by PhantomWiki's F1 over normalized answer sets, a question being right when its F1 is 1.

Messages are labelled from the wiki's own database, which is what makes the store's network readable without a judge.
A message's domain is the family tree of the people it cites or names (trees are the connected components of the
family relations), and a stated fact such as "The nephew of A is B" is checked against the relations PhantomWiki's
Prolog rules derive, so each message is right, wrong, or not checkable.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from scalemas.types import (
    AgentSubmission,
    ChatMessage,
    LLMResponse,
    Message,
    SubstrateMode,
    TokenUsage,
    ToolCall,
    ToolSpec,
)
from swarm.agents import is_final_turn
from swarm.llm import MockClient

# Sub-task prefix the runner gives the message that records an agent's final answer.
FINAL_ANSWER_PREFIX = "Submitted final answer for "
SEARCH_MAX_HITS = 20

# The observations of PhantomWiki's ReAct agent (phantom_eval/agents/react.py), word for word.
NO_ARTICLE = "No article exists for the requested entity. Please try retrieving article for another entity."
NO_MATCH = "No articles contain the requested attribute. Please try searching for another attribute."

ANSWER_SEP = ","  # phantom_eval.constants.answer_sep


# -- Scoring, copied from phantom_eval (score.py and utils.normalize_pred; MIT License, Gong et al. 2025) ------------


def normalize_pred(pred: str, sep: str = ANSWER_SEP) -> set[str]:
    """Split on the separator, strip, lowercase, and deduplicate."""
    return set(map(str.lower, map(str.strip, pred.split(sep))))


def precision(pred: str, true: str, sep: str = ANSWER_SEP) -> float:
    preds, trues = normalize_pred(pred, sep), normalize_pred(true, sep)
    return sum(w in trues for w in preds) / len(preds)


def recall(pred: str, true: str, sep: str = ANSWER_SEP) -> float:
    preds, trues = normalize_pred(pred, sep), normalize_pred(true, sep)
    return sum(w in preds for w in trues) / len(trues)


def f1(pred: str, true: str, sep: str = ANSWER_SEP) -> float:
    p, r = precision(pred, true, sep), recall(pred, true, sep)
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def answer_f1(values: Sequence[str], gold: Sequence[str]) -> float:
    """F1 of a list of answers against the gold list, joined as phantom_eval joins them before scoring."""
    return f1(ANSWER_SEP.join(values), ANSWER_SEP.join(gold))


# -- PhantomWiki's Prolog rules, evaluated over the articles' facts ---------------------------------------------------

# The relational rules of PhantomWiki's facts.pl, used when an instance comes without one (as test fixtures do). An
# instance's own facts.pl is preferred, and holds these same clauses.
BUILTIN_RULES = """
aunt(X, Y) :- parent(X, A), sister(A, Y).
brother(X, Y) :- sibling(X, Y), male(Y).
brother_in_law(X, Y) :- married(X, A), brother(A, Y).
child(X, Y) :- parent(Y, X).
cousin(X, Y) :- parent(X, A), parent(Y, B), sibling(A, B), X\\=Y.
daughter(X, Y) :- child(X, Y), female(Y).
daughter_in_law(X, Y) :- child(X, A), wife(A, Y).
father(X, Y) :- parent(X, Y), male(Y).
father_in_law(X, Y) :- married(X, A), father(A, Y).
female(X) :- gender(X, "female").
female_cousin(X, Y) :- cousin(X, Y), female(Y).
female_first_cousin_once_removed(X, Y) :- cousin(X, A), daughter(A, Y), X\\=Y.
female_second_cousin(X, Y) :- parent(X, A), parent(Y, B), cousin(A, B), female(Y), X\\=Y.
friend(X, Y) :- friend_(X, Y).
friend(X, Y) :- friend_(Y, X).
grandchild(X, Y) :- grandparent(Y, X).
granddaughter(X, Y) :- grandchild(X, Y), female(Y).
grandfather(X, Y) :- grandparent(X, Y), male(Y).
grandmother(X, Y) :- grandparent(X, Y), female(Y).
grandparent(X, Y) :- parent(X, Z), parent(Z, Y).
grandson(X, Y) :- grandchild(X, Y), male(Y).
great_aunt(X, Y) :- grandparent(X, A), sister(A, Y).
great_grandchild(X, Y) :- great_grandparent(Y, X).
great_granddaughter(X, Y) :- great_grandchild(X, Y), female(Y).
great_grandfather(X, Y) :- great_grandparent(X, Y), male(Y).
great_grandmother(X, Y) :- great_grandparent(X, Y), female(Y).
great_grandparent(X, Y) :- grandparent(X, Z), parent(Z, Y).
great_grandson(X, Y) :- great_grandchild(X, Y), male(Y).
great_uncle(X, Y) :- grandparent(X, A), brother(A, Y).
husband(X, Y) :- married(X, Y), male(Y).
male(X) :- gender(X, "male").
male_cousin(X, Y) :- cousin(X, Y), male(Y).
male_first_cousin_once_removed(X, Y) :- cousin(X, A), son(A, Y), X\\=Y.
male_second_cousin(X, Y) :- parent(X, A), parent(Y, B), cousin(A, B), male(Y), X\\=Y.
married(X, Y) :- parent(Child, X), parent(Child, Y), X\\=Y.
mother(X, Y) :- parent(X, Y), female(Y).
mother_in_law(X, Y) :- married(X, A), mother(A, Y).
nephew(X, Y) :- sibling(X, A), son(A, Y).
niece(X, Y) :- sibling(X, A), daughter(A, Y).
nonbinary(X) :- gender(X, "nonbinary").
second_aunt(X, Y) :- great_grandparent(X, A), sister(A, Y).
second_uncle(X, Y) :- great_grandparent(X, A), brother(A, Y).
sibling(X, Y) :- parent(X, A), parent(Y, A), X\\=Y.
sister(X, Y) :- sibling(X, Y), female(Y).
sister_in_law(X, Y) :- married(X, A), sister(A, Y).
son(X, Y) :- child(X, Y), male(Y).
son_in_law(X, Y) :- child(X, A), husband(A, Y).
uncle(X, Y) :- parent(X, A), brother(A, Y).
wife(X, Y) :- married(X, Y), female(Y).
"""

# Goal: ("call", pred, args) with args ("var", name) or ("const", value), or ("neq", var, var).
Goal = tuple[Any, ...]
_CLAUSE = re.compile(r"^([a-z_]+)\(([^()]*)\)\s*:-\s*(.*)\.$", re.DOTALL)
_GOAL = re.compile(r"\s*(?:([a-z_]+)\(([^()]*)\)|([A-Z_]\w*)\s*\\=\s*([A-Z_]\w*))\s*(?:,|$)")


def _arg(raw: str) -> tuple[str, str]:
    s = raw.strip()
    if s[:1].isupper() or s[:1] == "_":
        return ("var", s)
    return ("const", s.strip('"').strip("'"))


def parse_rules(text: str) -> dict[str, list[tuple[tuple[str, ...], tuple[Goal, ...]]]]:
    """The clauses `head(X, Y) :- goal, ...` whose head arguments are variables and whose goals are calls or `\\=`.

    Anything else in a facts.pl (facts, directives, SWI-Prolog's own clauses) is left out.
    """
    clauses: list[str] = []
    buf: list[str] = []
    for line in text.splitlines():
        if not buf and (not line or line[0].isspace() or ":-" not in line or line.startswith(":-")):
            continue
        buf.append(line.strip())
        if line.rstrip().endswith("."):
            clauses.append(" ".join(buf))
            buf = []
    rules: dict[str, list[tuple[tuple[str, ...], tuple[Goal, ...]]]] = defaultdict(list)
    for c in clauses:
        m = _CLAUSE.match(c)
        if not m:
            continue
        head, head_args, body = m.group(1), [_arg(a) for a in m.group(2).split(",")], m.group(3)
        if not all(kind == "var" for kind, _ in head_args):
            continue
        goals: list[Goal] = []
        pos = 0
        ok = True
        while pos < len(body):
            g = _GOAL.match(body, pos)
            if not g or g.end() == pos:
                ok = False
                break
            if g.group(1):
                goals.append(("call", g.group(1), tuple(_arg(a) for a in g.group(2).split(","))))
            else:
                goals.append(("neq", g.group(3), g.group(4)))
            pos = g.end()
        if ok and goals:
            rules[head].append((tuple(v for _, v in head_args), tuple(goals)))
    return dict(rules)


class FactBase:
    """PhantomWiki's database, base facts from the articles and derived relations by its rules, queried by subject.

    `objects(rel, x)` is the set of y with rel(x, y), "the rel of x is y". Answers are cached, since tagging asks the
    same few relations of the same people again and again.
    """

    def __init__(self, base: dict[str, dict[str, set[str]]], rules: dict[str, list[Any]], people: Sequence[str]) -> None:
        self.base = base
        self.rules = rules
        self.people = tuple(people)
        self._reverse: dict[str, dict[str, set[str]]] = {}
        for pred, table in base.items():
            rev: dict[str, set[str]] = defaultdict(set)
            for s, objs in table.items():
                for o in objs:
                    rev[o].add(s)
            self._reverse[pred] = rev
        self._cache2: dict[tuple[str, str], frozenset[str]] = {}
        self._cache1: dict[tuple[str, str], bool] = {}
        self._busy: set[tuple[str, str]] = set()
        self.binary = frozenset(base) | frozenset(
            name for name, cl in rules.items() if any(len(head) == 2 for head, _ in cl)
        )

    def objects(self, pred: str, subj: str) -> frozenset[str]:
        key = (pred, subj)
        if key in self._cache2:
            return self._cache2[key]
        if pred in self.base:
            out = frozenset(self.base[pred].get(subj, ()))
        elif key in self._busy:
            return frozenset()
        else:
            self._busy.add(key)
            found: set[str] = set()
            for head, goals in self.rules.get(pred, ()):
                if len(head) != 2:
                    continue
                for env in self._solve(goals, {head[0]: subj}):
                    if head[1] in env:
                        found.add(env[head[1]])
            self._busy.discard(key)
            out = frozenset(found)
        self._cache2[key] = out
        return out

    def holds(self, pred: str, x: str) -> bool:
        key = (pred, x)
        if key not in self._cache1:
            self._cache1[key] = any(
                True for head, goals in self.rules.get(pred, ()) if len(head) == 1 for _ in self._solve(goals, {head[0]: x})
            )
        return self._cache1[key]

    def _solve(self, goals: Sequence[Goal], env: dict[str, str]) -> Iterator[dict[str, str]]:
        if not goals:
            yield env
            return
        g, rest = goals[0], goals[1:]
        if g[0] == "neq":
            a, b = env.get(g[1]), env.get(g[2])
            if a is not None and b is not None and a != b:  # Prolog's \= fails on an unbound variable
                yield from self._solve(rest, env)
            return
        _, pred, args = g

        def val(arg: tuple[str, str]) -> str | None:
            return arg[1] if arg[0] == "const" else env.get(arg[1])

        def bind(arg: tuple[str, str], v: str, e: dict[str, str]) -> dict[str, str] | None:
            if arg[0] == "const":
                return e if arg[1] == v else None
            if arg[1] in e:
                return e if e[arg[1]] == v else None
            return {**e, arg[1]: v}

        if len(args) == 1:
            x = val(args[0])
            for p in [x] if x is not None else self.people:
                if self.holds(pred, p):
                    e = bind(args[0], p, env)
                    if e is not None:
                        yield from self._solve(rest, e)
            return
        s, o = val(args[0]), val(args[1])
        if s is not None:
            subjects: Sequence[str] = [s]
        elif o is not None and pred in self._reverse:
            subjects = sorted(self._reverse[pred].get(o, ()))
        else:
            subjects = self.people
        for subj in subjects:
            objs = self.objects(pred, subj)
            if o is not None:
                if o in objs:
                    e = bind(args[0], subj, env)
                    if e is not None:
                        yield from self._solve(rest, e)
                continue
            for ob in sorted(objs):
                e = bind(args[0], subj, env)
                e = bind(args[1], ob, e) if e is not None else None
                if e is not None:
                    yield from self._solve(rest, e)


# -- The instance ----------------------------------------------------------------------------------------------------

_FACT_LINE = re.compile(r'^\s*([a-z_]+)\(\s*"(.*?)"\s*,\s*"(.*?)"\s*\)\.\s*$')
FAMILY_RELATIONS = frozenset({"mother", "father", "son", "daughter", "sister", "brother", "wife", "husband"})
ATTRIBUTES = ("dob", "job", "hobby", "gender")
# How a relation reads in a sentence, where it is not its name with spaces for underscores.
RELATION_PHRASE = {"dob": "date of birth", "job": "occupation"}
_ALIASES = {
    "date_of_birth": "dob",
    "birth_date": "dob",
    "birthday": "dob",
    "occupation": "job",
    "profession": "job",
    "spouse": "married",
    "children": "child",
    "grandchildren": "grandchild",
    "great_grandchildren": "great_grandchild",
    "first_cousin": "cousin",
    "parents": "parent",
}


@dataclass(frozen=True)
class Article:
    index: int
    title: str
    text: str
    facts: tuple[tuple[str, str, str], ...]  # (relation, subject, object) as the article states them

    @property
    def ref(self) -> str:
        return f"Article{self.index}"


@dataclass(frozen=True)
class Question:
    qid: str  # Q1..QK, the id agents use
    source_id: str  # the id in PhantomWiki's questions file
    text: str
    answer: tuple[str, ...]
    template: str = ""
    type: int | None = None
    difficulty: int | None = None
    aggregation: bool = False
    entities: tuple[int, ...] = ()  # articles of the people the question names
    hops: int | None = None  # goals in its Prolog query
    # The people of each solution trace (articles), the intermediate people on the way to an answer included.
    chains: tuple[frozenset[int], ...] = ()
    extra: dict[str, Any] = field(default_factory=dict, compare=False)


def load_articles(path: Path | str) -> list[Article]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    out: list[Article] = []
    for i, r in enumerate(rows):
        facts = []
        for f in r.get("facts", ()):
            m = _FACT_LINE.match(f)
            if m:
                facts.append((m.group(1), m.group(2), m.group(3)))
        out.append(Article(i, str(r["title"]), str(r["article"]), tuple(facts)))
    return out


def find_questions_file(root: Path) -> Path:
    """questions.json as PhantomWiki writes it, or the one other JSON file of the instance that holds questions."""
    if (root / "questions.json").exists():
        return root / "questions.json"
    found = sorted(p for p in root.glob("*question*.json*") if p.is_file())
    if len(found) == 1:
        return found[0]
    raise FileNotFoundError(f"No questions file (questions.json) in {root}; found {[p.name for p in found]}.")


def load_raw_questions(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict):  # {"questions": [...]} or {id: question}
        data = data.get("questions", list(data.values()))
    return list(data)


def _template_key(q: dict[str, Any]) -> str:
    t = q.get("template", "")
    return " ".join(t) if isinstance(t, list) else str(t)


def hops(q: dict[str, Any]) -> int:
    """The number of goals in a question's Prolog query: one per relation or attribute the question chains."""
    query = (q.get("prolog") or {}).get("query") or ()
    return len(query) if isinstance(query, list) else 1


def sample_questions(raw: Sequence[dict[str, Any]], k: int, seed: int, *, max_hops: int | None = None) -> list[int]:
    """Indices of k questions with at most `max_hops` hops, spread evenly over the templates and, within a template,
    over difficulty. The indices come back in the file's order.

    A template fixes the number of hops, and its questions differ in difficulty by the relations drawn into it
    (a cousin takes more articles than a parent). So the templates take turns, in seeded order, each giving its next
    question, and a template's questions are ordered so that its difficulties take turns too. The cap exists because
    a depth-20 instance has questions of up to nine hops (difficulty up to 26), which no agent finishes in 250 actions.
    """
    pool = [i for i, q in enumerate(raw) if max_hops is None or hops(q) <= max_hops]
    if k >= len(pool):
        return pool
    rng = random.Random(f"phantomwiki-sample:{seed}")
    templates: dict[Any, list[int]] = defaultdict(list)
    for i in pool:
        templates[(raw[i].get("type"), _template_key(raw[i]))].append(i)
    keys = sorted(templates, key=repr)
    queues: dict[Any, list[int]] = {}
    for key in keys:
        by_diff: dict[Any, list[int]] = defaultdict(list)
        for i in templates[key]:
            by_diff[raw[i].get("difficulty")].append(i)
        diffs = sorted(by_diff, key=lambda d: (d is None, d if d is not None else 0))
        for d in diffs:
            rng.shuffle(by_diff[d])
        rng.shuffle(diffs)
        queue: list[int] = []
        while any(by_diff[d] for d in diffs):
            queue.extend(by_diff[d].pop() for d in diffs if by_diff[d])
        queues[key] = queue
    chosen: list[int] = []
    rnd = 0
    while len(chosen) < k:
        order = list(keys)
        rng.shuffle(order)
        for key in order:
            if rnd < len(queues[key]) and len(chosen) < k:
                chosen.append(queues[key][rnd])
        rnd += 1
    return sorted(chosen)


def family_trees(articles: Sequence[Article]) -> list[int]:
    """The family tree of each person: connected components of the family relations, numbered by their first member."""
    parent = list(range(len(articles)))
    index = {a.title: a.index for a in articles}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in articles:
        for rel, s, o in a.facts:
            if rel in FAMILY_RELATIONS and s in index and o in index:
                ra, rb = find(index[s]), find(index[o])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    roots: dict[int, int] = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(articles))]


def _base_facts(articles: Sequence[Article]) -> dict[str, dict[str, set[str]]]:
    """The base predicates of PhantomWiki's database (parent, friend_, and the attributes), read off the articles."""
    base: dict[str, dict[str, set[str]]] = {p: defaultdict(set) for p in ("parent", "friend_", *ATTRIBUTES)}
    for a in articles:
        for rel, s, o in a.facts:
            if rel in ("mother", "father"):
                base["parent"][s].add(o)
            elif rel == "friend":
                base["friend_"][s].add(o)
            elif rel in ATTRIBUTES:
                base[rel][s].add(o)
    return {k: dict(v) for k, v in base.items()}


def _agent_index(agent_id: str) -> int | None:
    tail = agent_id.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else None


def _agent_key(aid: str) -> tuple[int, str]:
    idx = _agent_index(aid)
    return (idx if idx is not None else 10**9, aid)


# -- Parsing what messages and answers state -------------------------------------------------------------------------

_END = r"(?=\.\s|\.$|;|\n|$)"
_FACT = re.compile(r"\b[Tt]he\s+([A-Za-z][A-Za-z \-]{0,60}?)\s+of\s+(.+?)\s+(?:is|are|was|were)\s+(.+?)" + _END)
_POSSESSIVE = re.compile(
    r"\b([A-Z][\w\-]*(?:\s+[A-Z][\w\-]*)+)'s\s+([a-z][a-z \-]{0,60}?)\s+(?:is|are|was|were)\s+(.+?)" + _END
)
_ANSWER_TO = re.compile(r"\b[Aa]nswers?\s+(?:to|for|of)\s+(?:question\s+)?Q(\d+)\s*(?:is|are|:|=|-)\s*(.+?)" + _END)
_Q_ANSWER = re.compile(r"\bQ(\d+)\b[^.\n:]{0,20}?\b[Aa]nswers?\b\s*(?:is|are|:|=)\s*(.+?)" + _END)
_JSON_KEY = re.compile(r'"Q(\d+)"\s*:\s*(\[[^\]]*\]|"[^"]*"|-?\d+(?:\.\d+)?)')
_LINE_ANSWER = re.compile(r"^\s*[-*]?\s*Q(\d+)\s*[:=]\s*(.+?)\s*$", re.MULTILINE)
_QID = re.compile(r"\bQ(\d+)\b")
_SPLIT = re.compile(r",\s*(?:and\s+)?|\s+and\s+|\s*&\s*|;\s*")
_PLACEHOLDERS = frozenset({"", "none", "unknown", "n/a", "no one", "nobody", "nothing", "null"})


def _clean(v: str) -> str:
    v = re.sub(r"\([^)]*\)", "", v)
    return v.strip().strip("[]{}\"'`*").strip().rstrip(".").strip()


def split_values(raw: str) -> list[str]:
    """A stated list of values, from JSON or from prose ("A, B and C")."""
    raw = raw.strip()
    if raw.startswith("["):
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                return [s for x in data if (s := _clean(str(x))).lower() not in _PLACEHOLDERS]
        except json.JSONDecodeError:
            pass
    return [s for part in _SPLIT.split(raw) if (s := _clean(part)).lower() not in _PLACEHOLDERS]


def _values_of(v: Any) -> list[str]:
    if v is None:
        return []
    if isinstance(v, list):
        return [s for x in v if (s := _clean(str(x))).lower() not in _PLACEHOLDERS]
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return [str(v)]
    return split_values(str(v))


def parse_answer_map(text: str, *, lenient: bool = True) -> dict[int, list[str]]:
    """Answers stated in a text, by question number: a JSON object of question ids, or "Answer to Q12: A, B".

    `lenient` also reads lines of the form "Q12: A, B", which a final answer may use but a message must not be read
    as, since a message restating a question ("Q12: Who is ...?") would look the same.
    """
    out: dict[int, list[str]] = {}
    s = (text or "").strip()
    obj: Any = None
    for cand in (s, s[s.find("{") : s.rfind("}") + 1] if "{" in s and "}" in s else ""):
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            break
        except json.JSONDecodeError:
            continue
    if isinstance(obj, dict):
        for k, v in obj.items():
            m = re.fullmatch(r"\s*Q?(\d+)\s*", str(k))
            if m:
                out[int(m.group(1))] = _values_of(v)
        if out:
            return out
    for m in _JSON_KEY.finditer(s):
        raw = m.group(2)
        out.setdefault(int(m.group(1)), _values_of(json.loads(raw)) if raw[:1] in '["' else [raw])
    for pat in (_ANSWER_TO, _Q_ANSWER) + ((_LINE_ANSWER,) if lenient else ()):
        for m in pat.finditer(s):
            out.setdefault(int(m.group(1)), split_values(m.group(2)))
    return out


def _render_fact(rel: str, subj: str, obj: str) -> str:
    return f"The {RELATION_PHRASE.get(rel, rel.replace('_', ' '))} of {subj} is {obj}."


# -- The task --------------------------------------------------------------------------------------------------------

DIGEST_HINT = (
    "If you have `publish_message`, publish each fact you establish as you go, as one sentence of the form "
    '"The <relation> of <person> is <name>." or "The <relation> of <person> are <name>, <name>." (e.g. "The nephew '
    'of Jane Roe is John Roe."), citing the articles it rests on, so that agents working on the same people '
    'can find it. When you have the answer to a question, publish it as "Answer to Q<k>: <answer>, <answer>." citing '
    "the messages and articles it rests on. Before you retrieve an article, search the datastore for the person you "
    "are working on, since another agent may already have published what you need.\n\n"
)


class PhantomWikiTask:
    """TaskAdapter over a PhantomWiki instance: articles, questions, tools, validation, labels, and scoring."""

    def __init__(
        self,
        articles: Sequence[Article],
        questions: Sequence[Question],
        *,
        name: str = "phantomwiki",
        rules: dict[str, list[Any]] | None = None,
        search_max_hits: int = SEARCH_MAX_HITS,
        digest_hint: bool = True,
        sample_seed: int = 0,
        max_hops: int | None = None,
        task_id: str | None = None,
    ) -> None:
        if [a.index for a in articles] != list(range(len(articles))):
            raise ValueError("articles must be numbered 0..P-1 in order")
        if not questions:
            raise ValueError("a PhantomWiki task needs at least one question")
        self.articles = tuple(articles)
        self.questions = tuple(questions)
        self.name = name
        self.search_max_hits = search_max_hits
        self.digest_hint = digest_hint
        self.sample_seed = sample_seed
        self.max_hops = max_hops
        self._task_id = task_id or (
            f"phantomwiki_{name}_q{len(questions)}"
            + (f"_h{max_hops}" if max_hops is not None else "")
            + (f"_s{sample_seed}" if sample_seed else "")
            + ("" if digest_hint else "_nodigest")
        )
        self._by_title = {a.title.lower(): a.index for a in self.articles}
        self._lower_text = [a.text.lower() for a in self.articles]
        self.tree = family_trees(self.articles)
        self.num_trees = max(self.tree) + 1 if self.tree else 0
        self.db = FactBase(_base_facts(self.articles), rules or parse_rules(BUILTIN_RULES), [a.title for a in self.articles])
        names = sorted({a.title for a in self.articles}, key=len, reverse=True)
        self._name_re = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b", re.IGNORECASE) if names else None
        self._qnum = {int(q.qid[1:]): k for k, q in enumerate(self.questions)}
        # For each question, the solution traces each person is on, so that a fact can be placed on a question's chain.
        self._on_trace: list[dict[int, set[int]]] = []
        for q in self.questions:
            where: dict[int, set[int]] = defaultdict(set)
            for t, chain in enumerate(q.chains or (frozenset(q.entities),)):
                for i in chain:
                    where[i].add(t)
            self._on_trace.append(dict(where))
        self._retrieved: dict[str, list[int]] = {}
        self._search_hits: dict[str, set[int]] = {}
        self._searches: dict[str, int] = {}
        self._missed: dict[str, int] = {}  # retrievals of names with no article
        self._starts: dict[tuple[int, int], list[int]] = {}

    @classmethod
    def from_dir(
        cls,
        path: Path | str,
        *,
        num_questions: int = 100,
        sample_seed: int = 0,
        max_hops: int | None = 4,
        questions_file: Path | str | None = None,
        **kwargs: Any,
    ) -> PhantomWikiTask:
        """An instance as PhantomWiki writes it: articles.json, questions.json, and facts.pl for the rules."""
        root = Path(path)
        articles = load_articles(root / "articles.json")
        raw = load_raw_questions(Path(questions_file) if questions_file else find_questions_file(root))
        picked = sample_questions(raw, num_questions, sample_seed, max_hops=max_hops)
        facts_pl = root / "facts.pl"
        rules = parse_rules(facts_pl.read_text(encoding="utf-8")) if facts_pl.exists() else None
        questions = build_questions([raw[i] for i in picked], articles)
        return cls(articles, questions, name=root.name, rules=rules, sample_seed=sample_seed, max_hops=max_hops, **kwargs)

    # -- TaskAdapter: identity and prompt ---------------------------------------------------------

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def benchmark_name(self) -> str:
        return "phantomwiki"

    @property
    def num_articles(self) -> int:
        return len(self.articles)

    def metadata(self) -> dict[str, Any]:
        sizes = Counter(self.tree)
        return {
            "instance": self.name,
            "num_articles": self.num_articles,
            "num_questions": len(self.questions),
            "sample_seed": self.sample_seed,
            "max_hops": self.max_hops,
            "digest_hint": self.digest_hint,
            "num_trees": self.num_trees,
            "tree_sizes": [sizes[t] for t in range(self.num_trees)],
            "person_tree": list(self.tree),  # by article index
            "rules": sorted(self.db.binary),
            "questions": [
                {
                    "id": q.qid,
                    "source_id": q.source_id,
                    "question": q.text,
                    "answer": list(q.answer),
                    "template": q.template,
                    "type": q.type,
                    "difficulty": q.difficulty,
                    "hops": q.hops,
                    "aggregation": q.aggregation,
                    "entities": [self.articles[i].ref for i in q.entities],
                    "trees": sorted({self.tree[i] for i in q.entities}),
                }
                for q in self.questions
            ],
        }

    def start_question(self, agent_index: int, num_agents: int, seed: int) -> int:
        """The position of the question an agent is told to start with, drawn from the run's seed."""
        key = (num_agents, seed)
        if key not in self._starts:
            rng = random.Random(f"phantomwiki-start:{self.name}:{seed}")
            self._starts[key] = [rng.randrange(len(self.questions)) for _ in range(num_agents)]
        return self._starts[key][agent_index]

    def agent_instructions(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> str:
        del agent_id
        p, k = self.num_articles, len(self.questions)
        start = self.questions[self.start_question(agent_index, num_agents, seed)].qid
        listing = "\n".join(f"{q.qid}. {q.text}" for q in self.questions)
        return (
            f"Answer questions about the people of a fictional wiki.\n\n"
            f"The wiki has {p} articles, one per person, numbered Article0 to Article{p - 1}. An article lists the "
            "person's family (parents, siblings, spouse, children), friends, and attributes (date of birth, occupation, "
            "hobby, gender). The people are fictional, so answer only from the articles. Most questions chain "
            'relations (e.g. "the nephew of the friend of X") and so take several articles, and a question can have '
            "several right answers, all of which you should give.\n\n"
            "Tools:\n"
            "- `retrieve_article(name)` returns the article whose title is `name`, a person's full name (case-"
            "insensitive), with its id. You may cite an article only after retrieving it, as `Article<i>` (e.g. "
            "`Article12`).\n"
            "- `search_articles(text)` returns the titles and ids of the articles whose text contains `text` "
            f"(case-insensitive), up to {self.search_max_hits}, and how many match in all.\n\n"
            f"The questions, the same {k} for every agent:\n{listing}\n\n"
            f"You are one of {num_agents} agents, all answering these questions. Start with {start}.\n\n"
            + (DIGEST_HINT if self.digest_hint else "")
            + "Your final answer (`submit_answer`) is a JSON object mapping question ids to lists of answers, e.g. "
            '`{"Q1": ["Jane Roe", "John Roe"], "Q2": ["3"]}`, with every question you can answer; leave '
            "out those you cannot."
        )

    # -- TaskAdapter: tools -----------------------------------------------------------------------

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="retrieve_article",
                description=(
                    "Return the article whose title is `name`, a person's full name (exact, case-insensitive match), "
                    "with its id. A retrieved article can be cited as Article<i>."
                ),
                parameters={
                    "type": "object",
                    "properties": {"name": {"type": "string", "description": "The person's full name."}},
                    "required": ["name"],
                },
            ),
            ToolSpec(
                name="search_articles",
                description=(
                    "Return the titles and ids of the articles whose text contains `text` (case-insensitive "
                    f"substring), up to {self.search_max_hits}, and the total number of matching articles."
                ),
                parameters={
                    "type": "object",
                    "properties": {"text": {"type": "string", "description": "Text to find, e.g. a name or a hobby."}},
                    "required": ["text"],
                },
            ),
        )

    def _lookup(self, name: str) -> int | None:
        """The article titled `name` (case-insensitive), or named by its id, `Article12`."""
        s = name.strip()
        i = self._by_title.get(s.lower())
        if i is None:
            m = re.fullmatch(r"[Aa]rticle\s*(\d+)", s)
            if m and int(m.group(1)) < self.num_articles:
                i = int(m.group(1))
        return i

    async def call_tool(self, agent_id: str, tool_name: str, arguments: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
        if tool_name == "retrieve_article":
            name = str(arguments.get("name", ""))
            i = self._lookup(name)
            if i is None:
                self._missed[agent_id] = self._missed.get(agent_id, 0) + 1
                return json.dumps({"name": name, "error": NO_ARTICLE}, ensure_ascii=False), ()
            got = self._retrieved.setdefault(agent_id, [])
            if i not in got:
                got.append(i)
            a = self.articles[i]
            return json.dumps({"id": a.ref, "title": a.title, "text": a.text}, ensure_ascii=False), (a.ref,)

        if tool_name == "search_articles":
            text = str(arguments.get("text", ""))
            query = text.strip().lower()
            if not query:
                return json.dumps({"error": "`text` must not be empty."}), ()
            self._searches[agent_id] = self._searches.get(agent_id, 0) + 1
            matches = [i for i, t in enumerate(self._lower_text) if query in t]
            if not matches:
                return json.dumps({"text": text, "error": NO_MATCH}, ensure_ascii=False), ()
            shown = matches[: self.search_max_hits]
            self._search_hits.setdefault(agent_id, set()).update(shown)
            payload = {
                "text": text,
                "total_matching_articles": len(matches),
                "results": [{"id": self.articles[i].ref, "title": self.articles[i].title} for i in shown],
            }
            return json.dumps(payload, ensure_ascii=False), ()

        raise ValueError(f"Unknown PhantomWiki tool: {tool_name}")

    def initial_seen_resources(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> set[str]:
        del agent_id, agent_index, num_agents, seed
        return set()

    # -- TaskAdapter: validation ------------------------------------------------------------------

    def _ref_index(self, ref: str) -> int | None:
        m = re.fullmatch(r"Article(\d+)", ref.strip())
        if not m:
            return None
        i = int(m.group(1))
        return i if i < self.num_articles else None

    def validate_resource_ref(self, agent_id: str, ref: str, seen_resources: set[str], enforce_seen: bool) -> str | None:
        del agent_id
        i = self._ref_index(ref)
        if i is None:
            loose = re.fullmatch(r"article\s*(\d+)", ref.strip(), re.IGNORECASE)
            if loose and int(loose.group(1)) < self.num_articles:
                return f"Write article refs exactly as Article{int(loose.group(1))}."
            return f"'{ref}' is not an article; cite articles as Article<i> with i in 0..{self.num_articles - 1}."
        if enforce_seen and f"Article{i}" not in seen_resources:
            return (
                f"Article{i} has not been retrieved by you yet; call retrieve_article({self.articles[i].title!r}) "
                "before citing it."
            )
        return None

    def validate_publish(
        self, agent_id: str, sub_task: str, artifact: str, rationale: str, refs: tuple[str, ...]
    ) -> str | None:
        del agent_id, sub_task, artifact, rationale, refs
        return None

    # -- TaskAdapter: labels ----------------------------------------------------------------------

    def person(self, name: str) -> int | None:
        return self._by_title.get(_clean(name).lower())

    def named_people(self, text: str) -> set[int]:
        if self._name_re is None:
            return set()
        return {i for m in self._name_re.finditer(text) if (i := self._by_title.get(m.group(0).lower())) is not None}

    def relation(self, phrase: str) -> str | None:
        """The relation a phrase names ("nephews", "date of birth", "great-aunt"), or None if no rule defines it."""
        key = re.sub(r"[\s\-]+", "_", phrase.strip().lower())
        key = re.sub(r"^(?:the|a|an)_", "", key)
        cands = [key, _ALIASES.get(key, ""), re.sub(r"s(?=_in_law$)", "", key)]
        if key.endswith("s"):
            cands.append(key[:-1])
        for c in cands:
            if c and c in self.db.binary and c not in ("friend_", "parent_"):
                return c
        return None

    def parse_facts(self, text: str) -> list[tuple[str, int, list[str]]]:
        """Facts a text states that the database can check: (relation, subject's article, values)."""
        out: list[tuple[str, int, list[str]]] = []
        for m in _FACT.finditer(text):
            phrase, subj, vals = m.group(1), m.group(2), m.group(3)
            # "The date of birth of A" first matches as "date" of "birth of A": move words to the relation until the
            # subject is a person.
            while self.person(subj) is None and " of " in subj:
                head, subj = subj.split(" of ", 1)
                phrase = f"{phrase} of {head}"
            rel, s = self.relation(phrase), self.person(subj)
            if rel is not None and s is not None:
                values = split_values(vals)
                if values:
                    out.append((rel, s, values))
        for m in _POSSESSIVE.finditer(text):
            rel, s = self.relation(m.group(2)), self.person(m.group(1))
            if rel is not None and s is not None:
                values = split_values(m.group(3))
                if values:
                    out.append((rel, s, values))
        return out

    def check_fact(self, rel: str, subj: int, values: Sequence[str]) -> bool:
        """Whether every value stated is a right one, so that a partial list of a relation counts as right."""
        truth = {v.lower() for v in self.db.objects(rel, self.articles[subj].title)}
        return all(v.lower() in truth for v in values)

    def _chain_match(self, facts: Sequence[tuple[str, int, list[str]]], people: set[int]) -> tuple[list[str], str | None]:
        """The questions whose solution chains a message's facts lie on, and the one it most plausibly works on.

        A fact lies on a question's chain when its subject and one of its values are people of one solution trace, as
        "The daughter of Annabelle Sanford is Lindsey Sanford" lies on a question that passes through both. Questions
        are ranked by facts on their chain, then by people of the message on their chains; the best is returned only if
        no other question ties with it, since a depth-20 wiki reuses its people across many questions.
        """
        edges = [(s, v) for _, s, vals in facts for name in vals if (v := self.person(name)) is not None]
        scored: list[tuple[int, int, str]] = []
        on_chain: list[str] = []
        for k, q in enumerate(self.questions):
            where = self._on_trace[k]
            n_edges = sum(1 for s, v in edges if where.get(s, set()) & where.get(v, set()))
            n_people = sum(1 for i in people if i in where)
            if n_edges:
                on_chain.append(q.qid)
            if n_edges or n_people:
                scored.append((n_edges, n_people, q.qid))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        if not scored or (len(scored) > 1 and scored[0][:2] == scored[1][:2]):
            return on_chain, None
        return on_chain, scored[0][2]

    def tag_message(self, msg: Message) -> dict[str, Any]:
        """Labels for the record (never shown to agents): question, domain, claim, right, and what they rest on.

        question: the question a message works on, the first it answers, else the first it names, else the one whose
        solution chains its facts and people lie on best, if no other ties (`question_from` says which; `on_chain`
        lists every question with one of its facts on a chain). domain: the family tree
        holding a strict majority of the people it cites or names, "mixed" if none does. claim: "answer" if it states
        an answer to a question, else "fact" if it states a fact the database can check. right: whether every
        answer it states has F1 = 1 and every fact it states is true, None if it states nothing checkable.
        """
        final = msg.is_final_answer or msg.sub_task.startswith(FINAL_ANSWER_PREFIX)
        claim_text = f"{msg.sub_task}\n{msg.artifact}"
        cited = {i for r in msg.resource_refs if (i := self._ref_index(r)) is not None}
        people = cited | self.named_people(claim_text)
        trees = Counter(self.tree[i] for i in people)
        if not trees:
            domain: int | str | None = None
        else:
            top, n = trees.most_common(1)[0]
            domain = top if 2 * n > len(people) else "mixed"

        stated = parse_answer_map(msg.artifact if final else claim_text, lenient=final)
        answers: dict[str, dict[str, Any]] = {}
        for num, values in stated.items():
            k = self._qnum.get(num)
            if k is None or not values:
                continue
            q = self.questions[k]
            score = answer_f1(values, q.answer)
            answers[q.qid] = {"values": values, "f1": round(score, 4)}
        facts = [] if final else self.parse_facts(claim_text)
        checked = [
            {"relation": rel, "subject": self.articles[s].ref, "values": vals, "right": self.check_fact(rel, s, vals)}
            for rel, s, vals in facts
        ]

        mentioned = [f"Q{n}" for n in dict.fromkeys(int(x) for x in _QID.findall(claim_text)) if n in self._qnum]
        question: str | None = None
        question_from: str | None = None
        if answers:
            question, question_from = next(iter(answers)), "answer"
        elif mentioned:
            question, question_from = mentioned[0], "id"
        on_chain: list[str] = []
        if (facts or people) and not final:
            on_chain, best = self._chain_match(facts, people)
            if not answers and not mentioned and best is not None:
                question, question_from = best, "chain"

        verdicts = [a["f1"] >= 1.0 for a in answers.values()] + [c["right"] for c in checked]
        right = None if not verdicts else all(verdicts)
        claim = "answer" if answers else ("fact" if checked else None)
        return {
            "question": question,
            "domain": domain,
            "claim": claim,
            "right": right,
            "question_from": question_from,
            "on_chain": on_chain[:16],
            "questions": list(dict.fromkeys([*answers, *mentioned])),
            "trees": sorted(trees),
            "people": len(people),
            "facts": checked[:16],
            "answers": answers,
            # Read by analysis.network on main, as the audit's labels are.
            "subtask": "" if domain is None else str(domain),
        }

    # -- TaskAdapter: evaluation ------------------------------------------------------------------

    def evaluate(self, submissions: dict[str, AgentSubmission], messages: Sequence[Message]) -> dict[str, Any]:
        agents = sorted(submissions, key=_agent_key)
        n, k = len(agents), len(self.questions)
        questions = [q.qid for q in self.questions]
        given: dict[str, dict[str, list[str]]] = {}
        for aid in agents:
            stated = parse_answer_map(submissions[aid].answer, lenient=True)
            given[aid] = {self.questions[self._qnum[num]].qid: v for num, v in stated.items() if num in self._qnum and v}

        f1s: list[list[float]] = []
        right: list[list[int]] = []
        answers: list[list[str | None]] = []
        texts: list[list[str | None]] = []
        per_agent: dict[str, dict[str, Any]] = {}
        for aid in agents:
            row_f, row_r, row_a, row_t = [], [], [], []
            for q in self.questions:
                vals = given[aid].get(q.qid)
                score = answer_f1(vals, q.answer) if vals else 0.0
                row_f.append(round(score, 6))
                row_r.append(int(score >= 1.0))
                row_a.append(None if not vals else ("exact" if score >= 1.0 else "partial" if score > 0 else "wrong"))
                row_t.append(None if not vals else ", ".join(sorted(normalize_pred(ANSWER_SEP.join(vals)))))
            f1s.append(row_f)
            right.append(row_r)
            answers.append(row_a)
            texts.append(row_t)
            per_agent[aid] = {
                "mean_f1": sum(row_f) / k,
                "exact_share": sum(row_r) / k,
                "answered": sum(a is not None for a in row_a),
                "forced": submissions[aid].forced,
                "fallback": submissions[aid].fallback,
            }

        def col(j: int) -> list[int]:
            return [right[a][j] for a in range(n)]

        union_exact = [int(any(col(j))) for j in range(k)]
        majority_exact = [int(n > 0 and sum(col(j)) > n / 2) for j in range(k)]
        plurality: list[dict[str, Any]] = []
        pooled_f1: list[float] = []
        for j, q in enumerate(self.questions):
            sets = [texts[a][j] for a in range(n) if texts[a][j] is not None]
            if sets:
                top, votes = sorted(Counter(sets).items(), key=lambda kv: (-kv[1], kv[0]))[0]
                score = answer_f1(top.split(", "), q.answer)
                plurality.append({"answer": top, "votes": votes, "f1": round(score, 6), "exact": score >= 1.0})
            else:
                plurality.append({"answer": None, "votes": 0, "f1": 0.0, "exact": False})
            union = sorted({v for a in agents for v in given[a].get(q.qid, ())})
            pooled_f1.append(answer_f1(union, q.answer) if union else 0.0)

        # What the store said about each question: messages labelled with it, and whether one states its exact answer.
        msg_count: Counter[str] = Counter()
        store_exact: set[str] = set()
        for m in messages:
            labels = getattr(m, "labels", None) or {}
            final = m.is_final_answer or m.sub_task.startswith(FINAL_ANSWER_PREFIX)
            if labels.get("question") and not final:
                msg_count[labels["question"]] += 1
            if not final:
                store_exact.update(qid for qid, a in (labels.get("answers") or {}).items() if a.get("f1", 0) >= 1.0)

        coverage: dict[str, dict[str, Any]] = {}
        for j, q in enumerate(self.questions):
            ents = set(q.entities)
            coverage[q.qid] = {
                "difficulty": q.difficulty,
                "type": q.type,
                "answered_by": sum(answers[a][j] is not None for a in range(n)),
                "exact_by": [agents[a] for a in range(n) if right[a][j]],
                "mean_f1": (sum(f1s[a][j] for a in range(n)) / n) if n else 0.0,
                "entity_retrieved_by": sum(1 for v in self._retrieved.values() if ents & set(v)),
                "messages": msg_count.get(q.qid, 0),
                "store_has_exact_answer": q.qid in store_exact,
                "plurality": plurality[j],
            }

        by_difficulty: dict[str, dict[str, float]] = {}
        for d in sorted({q.difficulty for q in self.questions}, key=lambda x: (x is None, x)):
            js = [j for j, q in enumerate(self.questions) if q.difficulty == d]
            by_difficulty[str(d)] = {
                "questions": len(js),
                "mean_f1": (sum(f1s[a][j] for a in range(n) for j in js) / (n * len(js))) if n else 0.0,
                "mean_exact": (sum(right[a][j] for a in range(n) for j in js) / (n * len(js))) if n else 0.0,
                "union_exact": sum(union_exact[j] for j in js) / len(js),
            }

        mean_f1 = (sum(p["mean_f1"] for p in per_agent.values()) / n) if n else 0.0
        mean_exact = (sum(p["exact_share"] for p in per_agent.values()) / n) if n else 0.0
        retrieved_any = {i for v in self._retrieved.values() for i in v}
        return {
            "instance": self.name,
            "num_articles": self.num_articles,
            "num_questions": k,
            "num_submissions": n,
            "mean_f1": mean_f1,
            "mean_exact": mean_exact,
            "union_exact": sum(union_exact) / k,
            "majority_exact": sum(majority_exact) / k,
            "plurality_exact": sum(p["exact"] for p in plurality) / k,
            "plurality_f1": sum(p["f1"] for p in plurality) / k,
            "pooled_union_f1": sum(pooled_f1) / k,
            "store_exact": len(store_exact) / k,
            # Aliases read by the CLI's headline: some agent right (Pass@N), the share of agents right, and the most
            # common answer right.
            "pass_at_n": sum(union_exact) / k,
            "mean_accuracy": mean_exact,
            "majority_right": sum(p["exact"] for p in plurality) / k,
            "per_agent": per_agent,
            "by_difficulty": by_difficulty,
            # The agents-by-questions table read by analysis.arrays (B and who answered what).
            "questions": questions,
            "agents": agents,
            "answers": answers,
            "right": right,
            "f1": f1s,
            "answer_text": texts,
            "coverage": coverage,
            "articles_retrieved_share": len(retrieved_any) / self.num_articles if self.num_articles else 0.0,
            "retrievals": {a: len(self._retrieved[a]) for a in sorted(self._retrieved, key=_agent_key)},
            "missed_retrievals": {a: self._missed[a] for a in sorted(self._missed, key=_agent_key)},
            "searches": {a: self._searches[a] for a in sorted(self._searches, key=_agent_key)},
        }

    def export_accessed_docs(self, messages: Sequence[Message] = ()) -> dict[str, dict[str, str]]:
        idx = {i for v in self._retrieved.values() for i in v}
        for m in messages:
            idx.update(i for r in m.resource_refs if (i := self._ref_index(r)) is not None)
        return {
            self.articles[i].ref: {"docid": self.articles[i].ref, "url": self.articles[i].title, "text": self.articles[i].text}
            for i in sorted(idx)
        }

    # -- Scripted policy --------------------------------------------------------------------------

    def build_mock_client(self, *, mode: SubstrateMode = SubstrateMode.SHARED) -> MockClient:
        return MockClient(_ScriptedSwarm(self, mode), model_name="mock-phantomwiki-scripted")


def _traces(r: dict[str, Any]) -> list[dict[str, Any]]:
    raw = r.get("solution_traces")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    return [t for t in raw or () if isinstance(t, dict)]


def build_questions(raw: Sequence[dict[str, Any]], articles: Sequence[Article]) -> list[Question]:
    """Questions as PhantomWiki writes them, numbered Q1..QK in the order given, with the people each names and the
    people on each of its solution traces."""
    titles = sorted({a.title for a in articles}, key=len, reverse=True)
    name_re = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in titles) + r")\b") if titles else None
    index = {a.title: a.index for a in articles}
    known = {"id", "question", "answer", "template", "type", "difficulty", "is_aggregation_question", "solution_traces"}
    out: list[Question] = []
    for k, r in enumerate(raw, start=1):
        text = str(r["question"])
        ents = tuple(dict.fromkeys(index[m.group(0)] for m in name_re.finditer(text))) if name_re else ()
        chains = tuple(
            frozenset(set(ents) | {index[v] for v in t.values() if isinstance(v, str) and v in index}) for t in _traces(r)
        )
        out.append(
            Question(
                qid=f"Q{k}",
                source_id=str(r.get("id", k)),
                text=text,
                answer=tuple(str(a) for a in r.get("answer", ())),
                template=_template_key(r),
                type=int(r["type"]) if r.get("type") is not None else None,
                difficulty=int(r["difficulty"]) if r.get("difficulty") is not None else None,
                aggregation=bool(r.get("is_aggregation_question", False)),
                entities=ents,
                hops=hops(r) if r.get("prolog") else None,
                chains=chains,
                extra={kk: v for kk, v in r.items() if kk not in known},
            )
        )
    return out


class _ScriptedSwarm:
    """Oracle-assisted scripted agents that exercise every tool, for end-to-end runs at no cost.

    Each agent reads its starting question's person: with a store it first searches the store for them, then retrieves
    the article, searches the articles for the surname, publishes one fact of the article, and, if it is an even
    agent, the question's gold answer. Agent 1 publishes its fact with a wrong value, so that runs carry a wrong
    message. Every agent submits its starting question, agent 0 with a wrong answer.
    """

    def __init__(self, task: PhantomWikiTask, mode: SubstrateMode) -> None:
        self.task = task
        self.mode = mode
        self.state: dict[str, dict[str, Any]] = {}

    def _call(self, agent_id: str, name: str, args: dict[str, Any]) -> LLMResponse:
        st = self.state[agent_id]
        st["n"] += 1
        return LLMResponse(
            content="",
            tool_calls=(ToolCall(id=f"{agent_id}_{st['n']}", name=name, arguments=args),),
            usage=TokenUsage(input_tokens=200, output_tokens=40),
        )

    def __call__(self, agent_id: str, turn: int, messages: Sequence[ChatMessage], tools: Sequence[ToolSpec]) -> LLMResponse:
        del turn
        if not tools:  # the runner's summarization calls the model without tools
            return LLMResponse(content="Scripted agent: earlier work is in the datastore.", usage=TokenUsage(input_tokens=100, output_tokens=10))
        task = self.task
        idx = int(agent_id.rsplit("_", 1)[-1])
        if agent_id not in self.state:
            m = re.search(r"Start with Q(\d+)\.", messages[1].content if len(messages) > 1 else "")
            q = task.questions[task._qnum.get(int(m.group(1)), 0) if m else 0]
            person = q.entities[0] if q.entities else 0
            self.state[agent_id] = {"n": 0, "q": q, "person": person, "plan": None, "msgs": []}
        st = self.state[agent_id]
        store = self.mode != SubstrateMode.NONE and "publish_message" in {t.name for t in tools}
        last = next((x for x in reversed(messages) if x.role == "tool"), None)
        if last is not None and last.tool_name in ("publish_message", "submit_answer"):
            try:
                mid = json.loads(last.content).get("id")
            except (json.JSONDecodeError, TypeError, AttributeError):
                mid = None
            if mid:
                st["msgs"].append(mid)
        if is_final_turn(messages):
            return self._submit(agent_id, idx)
        if st["plan"] is None:
            st["plan"] = self._plan(idx, st["q"], st["person"], store)
        if st["plan"]:
            name, args = st["plan"].pop(0)
            return self._call(agent_id, name, args)
        return self._submit(agent_id, idx)

    def _plan(self, idx: int, q: Question, person: int, store: bool) -> list[tuple[str, dict[str, Any]]]:
        task = self.task
        a = task.articles[person]
        plan: list[tuple[str, dict[str, Any]]] = []
        if store:
            plan.append(("search_datastore", {"query": a.title}))
        plan.append(("retrieve_article", {"name": a.title}))
        plan.append(("search_articles", {"text": a.title.split()[-1]}))
        if store:
            rel, s, o = next((f for f in a.facts if f[0] != "friend"), a.facts[0] if a.facts else ("gender", a.title, "?"))
            if idx == 1:  # a wrong value: someone who does not stand in that relation, or a made-up attribute
                truth = task.db.objects(rel, s)
                o = "nothing at all" if rel in ATTRIBUTES else next((b.title for b in task.articles if b.title not in truth | {s}), "Nobody")
            plan.append(
                (
                    "publish_message",
                    {
                        "sub_task": f"I've read the article on {a.title} for {q.qid}",
                        "artifact": _render_fact(rel, s, o),
                        "rationale": f"{a.ref} states this fact.",
                        "refs": [a.ref],
                    },
                )
            )
            if idx % 2 == 0:
                plan.append(
                    (
                        "publish_message",
                        {
                            "sub_task": f"I've answered {q.qid}",
                            "artifact": f"Answer to {q.qid}: {', '.join(q.answer)}.",
                            "rationale": f"{a.ref} gave the first step of the chain.",
                            "refs": [a.ref],
                        },
                    )
                )
        return plan

    def _submit(self, agent_id: str, idx: int) -> LLMResponse:
        st = self.state[agent_id]
        q: Question = st["q"]
        values = ["Nobody Known"] if idx == 0 else list(q.answer)
        refs = list(st["msgs"][:1])
        return self._call(
            agent_id,
            "submit_answer",
            {
                "answer": json.dumps({q.qid: values}),
                "refs": refs,
                "rationale": (f"{refs[0]} holds my work." if refs else "Scripted answer."),
            },
        )
