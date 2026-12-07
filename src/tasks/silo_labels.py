"""Labels for Silo-Bench messages: the question each answers, its domain, the claim it makes, and whether it is right.

The STAT 236 analyses read these four labels on every message (`analysis.arrays.from_record`), and without them the
report fills in only the measures that need no labels. Silo-Bench messages state values that can be checked, such as a
shard's maximum, its vote counts, a prefix-sum segment, or the final answer, so this module reads the value a message
states and checks it against the true value, computed from the shards in the run's manifest and the expected answers in
its evaluation. It needs no judge and no rerun: `label_run` labels a finished run, and `scripts/data/label_silo_runs.py`
writes the labels beside the run as `labels.jsonl`, which `scalemas.record.load` merges into the messages.

1. Final answers are labelled in every case, against the evaluation's expected answer for their author.
2. Other messages are labelled in the six cases that the sweeps run at several seeds (I-01, I-03, II-11, II-17, III-21,
   III-23), each by a reader below that knows what that case's agents publish.
3. A question names a fact of the instance, such as `max:3` (the maximum of shard 3) or `answer`. Its domain is `local`
   when one shard settles it and `combined` when it needs other agents' data, so that division of labor can tell
   the agents that report from those that combine.
4. A message that asserts nothing checkable, such as a request for data or a running count over an unknown part of the
   graph, keeps `right` unset, so the analyses leave it out instead of counting it wrong. Requests, plans, and ledgers
   of three or more agents' values are dropped sentence by sentence, and what the rest of the message states is judged.
5. A message that states a true fact is labelled with that fact even when its wording names another, which errs toward
   right; one that matches no fact is labelled with the fact its wording names, as wrong.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

from tasks.silo_bench import extract_silo_value_fallback, normalize_silo_value

__all__ = ["LABELER", "LABELS_FILE", "Fact", "Instance", "facts_of", "label_message", "label_run", "labelled_cases"]

LABELS_FILE = "labels.jsonl"
LABELER = "silo_labels/12"
LOCAL, COMBINED = "local", "combined"


@dataclass(frozen=True)
class Fact:
    """A checkable fact of an instance: its true value, its domain, and how a claimed value is compared with it."""

    truth: Any
    domain: str
    compare: str = "exact"  # exact, multiset (the same values in any order), edges (the same undirected edges), counts


@dataclass(frozen=True)
class Instance:
    case_id: str
    num_agents: int
    segmented: bool
    shards: tuple[Any, ...]  # by agent index
    expected: tuple[Any, ...]  # each agent's expected answer, as the evaluation normalized it

    @classmethod
    def from_record(cls, manifest: dict[str, Any], evaluation: dict[str, Any]) -> Instance:
        meta = manifest["task"]["metadata"]
        n = int(meta["num_agents"])
        per_agent = evaluation["per_agent"]
        return cls(
            case_id=str(meta["case_id"]),
            num_agents=n,
            segmented=bool(meta.get("is_segmented")),
            shards=tuple(meta["agent_shards"][f"agent_{k}"] for k in range(n)),
            expected=tuple(per_agent[f"agent_{k}"]["expected"] for k in range(n)),
        )


# ----- the facts of each case -----


def _final_facts(inst: Instance) -> dict[str, Fact]:
    if inst.segmented:
        return {f"segment:{k}": Fact(e, COMBINED) for k, e in enumerate(inst.expected)}
    return {"answer": Fact(inst.expected[0], COMBINED)}


def _global_max(inst: Instance) -> dict[str, Fact]:
    return {f"max:{k}": Fact(max(s), LOCAL) for k, s in enumerate(inst.shards)}


def _vote(inst: Instance) -> dict[str, Fact]:
    counts = [Counter(s) for s in inst.shards]
    facts = {f"counts:{k}": Fact(dict(c), LOCAL, "counts") for k, c in enumerate(counts)}
    facts["totals"] = Fact(dict(sum(counts, Counter())), COMBINED, "counts")
    return facts


def _prefix_sum(inst: Instance) -> dict[str, Fact]:
    facts: dict[str, Fact] = {}
    for k, s in enumerate(inst.shards):
        facts[f"local_prefix:{k}"] = Fact(list(accumulate(s)), LOCAL)
        facts[f"data:{k}"] = Fact(list(s), LOCAL)
        facts[f"sum:{k}"] = Fact(sum(s), LOCAL)
        facts[f"cum:{k}"] = Fact(inst.expected[k][-1], COMBINED if k else LOCAL)
    return facts


def _diff_array(inst: Instance) -> dict[str, Fact]:
    facts: dict[str, Fact] = {}
    for k, s in enumerate(inst.shards):
        internal = [b - a for a, b in zip(s, s[1:])]
        facts[f"internal:{k}"] = Fact(internal, LOCAL)
        facts[f"data:{k}"] = Fact(list(s), LOCAL)
        facts[f"last:{k}"] = Fact(s[-1], LOCAL)
        facts[f"first:{k}"] = Fact(s[0], LOCAL)
        if k:
            boundary = s[0] - inst.shards[k - 1][-1]
            facts[f"boundary:{k}"] = Fact(boundary, COMBINED)
            facts[f"diffs:{k}"] = Fact([boundary, *internal], COMBINED)  # this agent's part of the answer
        facts[f"lead:{k}"] = Fact([s[0], *internal], LOCAL)  # the segment's differences led by its first element
    return facts


def _sort(inst: Instance) -> dict[str, Fact]:
    facts: dict[str, Fact] = {}
    for k, s in enumerate(inst.shards):
        facts[f"data:{k}"] = Fact(list(s), LOCAL, "multiset")
        facts[f"minmax:{k}"] = Fact([min(s), max(s)], LOCAL)
        facts[f"lmin:{k}"] = Fact(min(s), LOCAL)
        facts[f"lmax:{k}"] = Fact(max(s), LOCAL)
        seg = inst.expected[k]
        if seg:
            facts[f"bounds:{k}"] = Fact([min(seg), max(seg)], COMBINED)
            facts[f"own:{k}"] = Fact(sorted(x for x in s if min(seg) <= x <= max(seg)), COMBINED, "multiset")
    return facts


def _components(inst: Instance) -> dict[str, Fact]:
    return {f"edges:{k}": Fact(s, LOCAL, "edges") for k, s in enumerate(inst.shards)}


_FACTS: dict[str, Callable[[Instance], dict[str, Fact]]] = {
    "I-01": _global_max,
    "I-03": _vote,
    "II-11": _prefix_sum,
    "II-17": _diff_array,
    "III-21": _sort,
    "III-23": _components,
}


def labelled_cases() -> tuple[str, ...]:
    """The cases whose messages other than final answers are labelled."""
    return tuple(_FACTS)


def facts_of(inst: Instance) -> dict[str, Fact]:
    facts = dict(_FACTS[inst.case_id](inst)) if inst.case_id in _FACTS else {}
    facts.update(_final_facts(inst))
    return facts


# ----- reading what a message states -----

_IDS = re.compile(r"\bsilo_\S+|\b(?:agent|shard|message|msg|position|pos|node)[ _#-]?\d+\b|\bm\d+\b", re.I)
_MENTION = re.compile(r"\b(?:agent|shard|position)[ _#-]?(\d+)\b", re.I)
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
_LIST = re.compile(r"\[([-\d\s,.]*)\]")
_RANGE = re.compile(r"\d\s*-\s*\d")
_RUN = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){4,}")  # five or more numbers
_PAIR = re.compile(r"[(\[]\s*(-?\d+)\s*,\s*(-?\d+)\s*[)\]]")
_REQUEST = re.compile(
    r"\?|\bplease\b|\brequest|\basks?\b|\basking\b|\bquer(?:y|ies|ying)\b|\bawait|\bwaiting\b|^\W*need\b|\bneeds? (?:the|your|a|value|previous|last|data|total)\b"
    r"|\bcould you\b|\bcan you\b",
    re.I,
)


_PLAN = re.compile(r"\btarget\b|should (?:theoretically )?(?:hold|own)|will (?:hold|own)|plan to|intend", re.I)
# A parenthesised list of shard, agent, or message numbers names who, not what: "from shards (1,2,3,4,5,7)".
_WHO_LIST = re.compile(r"\b(?:shards?|agents?|positions?|messages?|indices|ids)\s*[(\[]\s*[\d,\s\-–]+\s*[)\]]", re.I)
_LEDGER_ITEM = re.compile(r"\b(?:A|Agent\s?)\d+\s*[=:]\s*-?\d")


def _asserts(sentence: str, ledger: bool = False) -> bool:
    """Whether a sentence states something this message can be judged on: not a request, a plan, or part of a ledger
    of three or more agents' values (each entry is another agent's claim). With `ledger`, the message as a whole is
    one, so every sentence holding an entry is dropped, however the ledger is split into sentences."""
    entries = len(_LEDGER_ITEM.findall(sentence))
    return not (_REQUEST.search(sentence) or _PLAN.search(sentence) or entries >= 3 or (ledger and entries))


def _num(s: str) -> int | float:
    v = float(s)
    return int(v) if v.is_integer() else v


def _numbers(text: str) -> list[int | float]:
    return [_num(x) for x in _NUM.findall(_IDS.sub(" ", text))]


def _lists(text: str, *, empty: bool = False) -> list[list[int | float]]:
    """The lists of numbers a text states, in order: bracketed ones of any length (an empty one only with `empty`),
    not ranges such as [1-14], or else unbracketed runs of five or more numbers."""
    clean = _WHO_LIST.sub(" ", _IDS.sub(" ", text))
    found = []
    for body in _LIST.findall(clean):
        if "," not in body and _RANGE.search(body):
            continue
        nums = [_num(x) for x in _NUM.findall(body)]
        if nums or (empty and not body.strip()):
            found.append(nums)
    if not found:
        found = [[_num(x) for x in _NUM.findall(run)] for run in _RUN.findall(clean)]
    return found


def _after(text: str, keyword: str) -> int | float | None:
    """The first number after the last mention of a keyword, as in "local maximum is 939"."""
    clean = _IDS.sub(" ", text)
    hits = list(re.finditer(keyword, clean, re.I))
    if not hits:
        return None
    m = _NUM.search(clean, hits[-1].end())
    return _num(m.group()) if m else None


def _indices(m: dict[str, Any], inst: Instance) -> list[int]:
    """The agents a message names, in order (its sub-task first), then its author: whose fact it may be stating."""
    seen: list[int] = []
    for text in (str(m.get("sub_task", "")), str(m.get("artifact", ""))):
        for g in _MENTION.findall(text):
            i = int(g)
            if 0 <= i < inst.num_agents and i not in seen:
                seen.append(i)
    author = int(m["author"])
    if author not in seen:
        seen.append(author)
    return seen


def _norm(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _norm(x) for k, x in v.items()}
    if isinstance(v, str):
        return v.strip()
    return v


def _edges(v: Any) -> set[tuple[int, int]] | None:
    try:
        return {tuple(sorted((int(a), int(b)))) for a, b in v}
    except (TypeError, ValueError):
        return None


def _nonzero(v: Any) -> dict[str, int] | None:
    if not isinstance(v, dict):
        return None
    return {str(k): int(x) for k, x in v.items() if int(x)}


def _canonical(claim: Any, fact: Fact) -> Any:
    if fact.compare == "multiset" and isinstance(claim, list):
        return sorted(_norm(claim))
    if fact.compare == "edges":
        e = _edges(claim)
        return sorted(e) if e is not None else _norm(claim)
    if fact.compare == "counts":
        return _nonzero(claim)
    return _norm(claim)


def _same(claim: Any, fact: Fact) -> bool:
    a, b = _canonical(claim, fact), _canonical(fact.truth, fact)
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    return a == b


def _claim_text(claim: Any, fact: Fact) -> str:
    """The claim as one string, equal for equal claims, so that repeats of a claim can be found."""
    return json.dumps(_canonical(claim, fact), sort_keys=True, separators=(",", ":"))


# ----- one reader per case: the candidates for (question, claim), in order of preference -----

Candidates = list[tuple[str, Any]]


def _resolve(cands: Candidates, default: tuple[str, Any] | None, facts: dict[str, Fact]) -> tuple[str, Any, bool] | None:
    """The first candidate whose claim is the fact's true value, as right; otherwise the default, as wrong."""
    for q, claim in cands:
        if q in facts and claim is not None and _same(claim, facts[q]):
            return q, claim, True
    if default is not None and default[0] in facts and default[1] is not None:
        return default[0], default[1], False
    return None


_DUMP = re.compile(r"\[[^\[\]]*\]")  # a bracketed list, such as an agent's dump of its own shard


def _value_after(clean: str, phrase: str) -> int | float | None:
    """The value a phrase states: the number after the first "is", "=" or ":" that follows it within a sentence's
    reach, or else a number right after it, so that "global maximum across all 100 agents = 1000" reads 1000."""
    m = re.search(phrase, clean, re.I)
    if m is None:
        return None
    tail = clean[m.end(): m.end() + 90]
    v = re.search(r"(?:\bis\b|=|:)\s*(-?\d+(?:\.\d+)?)", tail) or re.match(r"\W{0,3}(-?\d+(?:\.\d+)?)", tail)
    return _num(v.group(1)) if v else None


def _read_global_max(m: dict[str, Any], inst: Instance, facts: dict[str, Fact], text: str, art: str) -> Any:
    """A stated global maximum is the message's claim even when it also gives the author's own; otherwise the value
    stated after "max", or the only number, with any dump of a shard removed first."""
    clean_art = _DUMP.sub(" ", _IDS.sub(" ", art))
    nums = [_num(x) for x in _NUM.findall(clean_art)]
    glob_phrase = r"(?:global|overall)\s+max(?:imum)?"
    claim = _value_after(clean_art, glob_phrase)
    if claim is None and re.search(r"global|overall|across all|all agents|final", m.get("sub_task", ""), re.I):
        claim = _value_after(_DUMP.sub(" ", _IDS.sub(" ", str(m.get("sub_task", "")))), glob_phrase)
        if claim is None and len(nums) == 1 and not re.search(r"\blocal\b", clean_art, re.I):
            claim = nums[0]  # "I've determined the global maximum" over an artifact of one number
    if claim is not None:
        return _resolve([("answer", claim)], ("answer", claim), facts)
    claim = _value_after(clean_art, r"max(?:imum)?")
    if claim is None and len(nums) == 1:
        claim = nums[0]
    if claim is None:
        return None
    idx = _indices(m, inst)
    cands = [(f"max:{i}", claim) for i in idx] + [("answer", claim)]
    return _resolve(cands, (f"max:{idx[0]}", claim), facts)


def _read_vote(m: dict[str, Any], inst: Instance, facts: dict[str, Fact], text: str, art: str) -> Any:
    names = sorted({str(v) for s in inst.shards for v in s}, key=len, reverse=True)
    alt = "|".join(map(re.escape, names))
    winner = re.search(rf"(?:winner|wins|won|most votes|leads|leading|leader)\W*(?:\w+\W+){{0,3}}?({alt})", art, re.I) or re.search(
        rf"({alt})\W*(?:is|as)?\s*(?:the\s+)?(?:\w+\s+)?(?:winner|wins|won|has the most|leads|leading)", art, re.I
    )
    if winner:
        claim = winner.group(1)
        return _resolve([("answer", claim)], ("answer", claim), facts)
    counts: dict[str, int] = {}
    for name, n in re.findall(rf"({alt})(?:_total)?[\"']?\s*[:=]?\s*(\d+)", art):
        counts[name] = int(n)
    if len(counts) < 2:  # names shortened to their last part, as in "A=5, B=3"
        short = {n.rsplit("_", 1)[-1]: n for n in names if "_" in n}
        if short:
            for key, n in re.findall(rf"\b({'|'.join(map(re.escape, short))})\s*[:=]\s*(\d+)", art):
                counts[short[key]] = int(n)
    if len(counts) < 2:
        if len(counts) == 0 and re.fullmatch(rf"\W*({alt})\W*", art):
            return _resolve([("answer", art.strip(" \"'"))], ("answer", art.strip(" \"'")), facts)
        return None
    idx = _indices(m, inst)
    combined = re.search(r"\btotals\b|total votes|tall(?:y|ied)|global|overall|aggregat|combined|updated|running|all agents|across", text, re.I) and not re.search(
        r"\blocal\b|\bshard\s*\d", text, re.I
    )
    cands = [(f"counts:{i}", counts) for i in idx] + [("totals", counts)]
    if combined:
        partial = re.search(r"from \d+ agents|so far|partial|subset|of \d+ agents|\(\s*\d+(?:\s*,\s*\d+)+\s*\)", text, re.I)
        return _resolve(cands, None if partial else ("totals", counts), facts)
    return _resolve(cands, (f"counts:{idx[0]}", counts), facts)


def _read_prefix_sum(m: dict[str, Any], inst: Instance, facts: dict[str, Fact], text: str, art: str) -> Any:
    """A prefix-sum list if the message gives one beyond its own data; otherwise its own sum or the running total it
    names, each read from the phrase that states it. A ledger of many agents' sums asserts too much to judge as one."""
    idx = _indices(m, inst)
    author = int(m["author"])
    clean = _IDS.sub(" ", art)
    lists = _lists(art)
    shards = [sorted(sh) for sh in inst.shards]  # a list that is some agent's raw data only relays it
    results = [lst for lst in lists if sorted(lst) not in shards]
    if results:
        variants = []
        for lst in reversed(results):  # a list may lead with 0 or with the carry it was offset by
            variants += [lst, lst[1:]] if len(lst) > 1 else [lst]
        cands = [(f"{kind}:{i}", lst) for lst in variants for kind in ("segment", "local_prefix") for i in idx]
        last, k = results[-1], idx[0]
        local = last[:1] == list(inst.shards[k][:1]) or (len(last) > 1 and last[0] == 0 and last[1:2] == list(inst.shards[k][:1]))
        return _resolve(cands, (f"{'local_prefix' if local else 'segment'}:{k}", last), facts)
    own = _value_after(_DUMP.sub(" ", clean), r"(?:local|segment|shard|my|its|own)\s+(?:sum|total)|(?:sum|total)\s+of\s+(?:my|its|the|this)\s+(?:segment|shard|data)")
    if own is not None:
        return _resolve([(f"sum:{i}", own) for i in idx], (f"sum:{author}", own), facts)
    through = re.search(r"(?:agents?|shards?|positions?)\s*0\s*(?:-|–|to|through)\s*(?:agent\s*)?(\d+)|(?:through|up to|after)\s+agent\s*(\d+)", text, re.I)
    running = _value_after(_DUMP.sub(" ", clean), r"cumulative(?:\s+(?:sum|total))?|running\s+total|offset|carry|total\s+(?:sum\s+)?(?:of|through|up\s+to)\b[^=:]{0,30}")
    if running is not None:
        k = int(through.group(1) or through.group(2)) if through else None
        if k is not None and 0 <= k < inst.num_agents:
            return _resolve([(f"cum:{k}", running)], (f"cum:{k}", running), facts)
        return _resolve([(f"cum:{i}", running) for i in range(inst.num_agents)], None, facts)  # right if it is some agent's total
    nums = _numbers(_DUMP.sub(" ", art))
    bare = not re.search(r"[A-Za-z]{3,}", _IDS.sub(" ", art))  # the artifact is nothing but the number
    said = r"\bsum\b|\btotal\b"
    if len(nums) == 1 and (re.search(said, art, re.I) or (bare and re.search(said, m.get("sub_task", ""), re.I))):
        return _resolve([(f"sum:{i}", nums[0]) for i in idx] + [(f"cum:{i}", nums[0]) for i in idx], (f"sum:{author}", nums[0]), facts)
    return None


def _read_diff_array(m: dict[str, Any], inst: Instance, facts: dict[str, Fact], text: str, art: str) -> Any:
    idx = _indices(m, inst)
    lists = _lists(art)
    if lists:
        kinds = ("diffs", "internal", "lead", "data", "answer")
        cands = [(k if k == "answer" else f"{k}:{i}", lst) for lst in reversed(lists) for k in kinds for i in idx]
        last, k = lists[-1], idx[0]
        whole = len(facts["answer"].truth)
        if abs(len(last) - whole) <= 2 and whole > len(inst.shards[k]) + 2:
            default = "answer"
        elif re.search(r"\braw\b|original|data segment|segment data|my data|its data|elements?:", text, re.I) and len(last) == len(inst.shards[k]):
            default = f"data:{k}"
        elif len(last) == len(inst.shards[k]):
            default = f"diffs:{k}" if k else "lead:0"
        elif len(last) == len(inst.shards[k]) - 1:
            default = f"internal:{k}"
        else:
            default = None  # a part of the array this reader cannot place
        return _resolve(cands, (default, last) if default else None, facts)
    nums = _numbers(art)
    if len(nums) == 1:
        kind = "last" if re.search(r"\blast\b", text, re.I) else "first" if re.search(r"\bfirst element\b", text, re.I) else "boundary" if re.search(r"boundary", text, re.I) else None
        if kind is None:
            return None
        cands = [(f"{k}:{i}", nums[0]) for k in (kind, "last", "first", "boundary") for i in idx]
        return _resolve(cands, (f"{kind}:{idx[0]}", nums[0]), facts)
    return None


def _read_sort(m: dict[str, Any], inst: Instance, facts: dict[str, Fact], text: str, art: str) -> Any:
    idx = _indices(m, inst)
    mm = re.search(r"min\w*\D{0,6}?(-?\d+).{0,40}?max\w*\D{0,6}?(-?\d+)", _IDS.sub(" ", art), re.I | re.S)
    if mm and not _lists(art):
        claim = [int(mm.group(1)), int(mm.group(2))]
        cands = [(f"minmax:{i}", claim) for i in idx] + [(f"bounds:{i}", claim) for i in idx]
        return _resolve(cands, (f"minmax:{idx[0]}", claim), facts)
    lists = _lists(art, empty=True)
    if not lists:
        nums = _numbers(art)
        where = art if re.search(r"[A-Za-z]{3,}", _IDS.sub(" ", art)) else text  # a bare number takes its sub-task's word
        kind = "lmax" if re.search(r"\bmax", where, re.I) else "lmin" if re.search(r"\bmin", where, re.I) else None
        if kind and len(nums) == 1:
            return _resolve([(f"{kind}:{i}", nums[0]) for i in idx], (f"{kind}:{idx[0]}", nums[0]), facts)
        return None
    if len(lists) >= 3:
        return None
    long_lists = [lst for lst in lists if len(lst) >= 3]
    last = max(long_lists, key=len) if long_lists and re.search(r"segment", text, re.I) else lists[-1]
    if re.search(r"values (?:for|in|within|belonging to) (?:its|my|their) (?:final |target )?range", text, re.I):
        return _resolve([(f"{k}:{i}", lst) for lst in reversed(lists) for k in ("own", "segment", "bounds") for i in idx], None, facts)
    if len(last) == 2 and re.search(r"range|bound|interval|min|max", text, re.I):
        order = ["bounds", "minmax"]
    elif re.search(r"final (?:sorted )?(?:segment|range)|my range|its range|my segment|its segment", text, re.I):
        order = ["segment", "bounds"]
    elif re.search(r"\braw\b|local data|local values|its data|my data|original|sorted its|sorted my|own data", text, re.I):
        order = ["data"]
    elif len(last) <= 1 and not re.search(r"segment|range|final|sorted", text, re.I):
        return None
    else:
        order = ["segment", "data", "bounds"]
    kinds = order + [k for k in ("segment", "data", "bounds", "minmax") if k not in order]
    cands = [(f"{k}:{i}", lst) for lst in reversed(lists) for k in kinds for i in idx]
    q = f"{order[0]}:{idx[0]}"
    sized = order[0] != "segment" or re.search(r"final (?:sorted )?(?:segment|range)", text, re.I) or (
        q in facts and abs(len(last) - len(facts[q].truth)) <= len(facts[q].truth) // 2
    )
    return _resolve(cands, (q, last) if sized and q in facts and order[0] in ("segment", "data") or order[0] in ("bounds", "minmax") else None, facts)


def _read_components(m: dict[str, Any], inst: Instance, facts: dict[str, Fact], text: str, art: str) -> Any:
    idx = _indices(m, inst)
    pairs = [(int(a), int(b)) for a, b in _PAIR.findall(art)]
    groups = re.search(r"[\[({]\s*-?\d+\s*,\s*-?\d+\s*,\s*-?\d+", art)  # three or more together are a component, not an edge
    about_components = re.search(r"component|union|parent|mapping|group|represent", art, re.I)  # what it lists, not why
    if pairs and not groups and not about_components and re.search(r"edge", text, re.I) and len(pairs) >= len(inst.shards[idx[0]]) // 2:
        cands = [(f"edges:{i}", pairs) for i in idx]
        return _resolve(cands, (f"edges:{idx[0]}", pairs), facts)
    if re.search(
        r"\blocal\b|after\b|so far|partial|remains|current|running|from .{0,25}edges|own edges|assum|based on|\bonly\b|my edges|reduc|would"
        r"|\bif\b|estimat|initial|pending|tentative|shard\s*\d|\bits (?:own )?edges|among the|endpoints",
        text,
        re.I,
    ):
        return None  # a count over an unknown part of the graph, or one its author doubts
    clean = _DUMP.sub(" ", re.sub(r"\{[^{}]*\}", " ", _IDS.sub(" ", art)))  # drop listed components and node sets
    claim = (
        _value_after(clean, r"(?:true|final|correct|global)\s+(?:answer|result|count)|(?:answer|result)(?=\s*(?:is|=|:))")
        or _value_after(clean, r"(?:connected[- ])?components?\s+(?:count|number|total|result)")
        or _value_after(clean, r"number\s+of\s+(?:connected\s+)?components")
    )
    if claim is None:
        before = re.search(r"(\d+)\s+(?:connected\s+)?components\b", clean, re.I)
        claim = _num(before.group(1)) if before else None
    if claim is None or not re.search(r"final|total|global|overall|answer|whole|entire|all agents|graph|result|correct", text, re.I):
        return None
    return _resolve([("answer", claim)], ("answer", claim), facts)


_READERS = {
    "I-01": _read_global_max,
    "I-03": _read_vote,
    "II-11": _read_prefix_sum,
    "II-17": _read_diff_array,
    "III-21": _read_sort,
    "III-23": _read_components,
}


# ----- labelling -----

UNSET = {"question": None, "domain": None, "claim": None, "right": None}


def label_message(m: dict[str, Any], inst: Instance, facts: dict[str, Fact]) -> dict[str, Any]:
    """The four labels of one message (a line of messages.jsonl), each None where the message asserts nothing checkable."""
    author = int(m["author"])
    art = str(m.get("artifact", ""))
    if m.get("is_final_answer"):
        q = f"segment:{author}" if inst.segmented else "answer"
        fact = facts[q]
        claim = normalize_silo_value(art)
        right = _same(claim, fact) or _same(extract_silo_value_fallback(art, fact.truth), fact)
        return {"question": q, "domain": fact.domain, "claim": _claim_text(claim, fact), "right": bool(right)}
    reader = _READERS.get(inst.case_id)
    if reader is None:
        return dict(UNSET)
    # Requests ("Waiting for Agent 7's total", "please publish ...") assert nothing, but agents often add one to a
    # message that states a value, so only the request sentences are dropped and the rest is read.
    ledger = len(_LEDGER_ITEM.findall(art)) >= 3
    kept = " ".join(x for x in re.split(r"(?<=[.!;])\s+|(?<=\?)\s+(?=[A-Z])", art) if x.strip() and _asserts(x, ledger))
    if not kept.strip():
        return dict(UNSET)
    m = {**m, "artifact": kept}
    got = reader(m, inst, facts, f"{m.get('sub_task', '')} {kept}", kept)
    if got is None:
        return dict(UNSET)
    q, claim, right = got
    fact = facts[q]
    return {"question": q, "domain": fact.domain, "claim": _claim_text(claim, fact), "right": right}


def label_run(manifest: dict[str, Any], messages: Sequence[dict[str, Any]], evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    """One line per message for labels.jsonl: its msg_id, the four labels, and the labeler's version."""
    inst = Instance.from_record(manifest, evaluation)
    facts = facts_of(inst)
    return [{"msg_id": int(m["msg_id"]), **label_message(m, inst, facts), "labeler": LABELER} for m in messages]
