"""Silo-Bench TaskAdapter: distributed information-silo benchmark mapped onto ScaleMAS.

Supports:
1. Official pre-generated JSON instances from `jwyjohn/acl26-silo-bench`
   (`benchmarks/{case_id}_n{N}.json`, N in {2, 5, 10, 20, 50, 100}) with local caching.
2. Deterministic offline programmatic generators for representative tasks across
   all three coordination paradigms (Levels I, II, III) at arbitrary N >= 2 and seed.
3. Exact upstream evaluation metrics (S, P, unanimous success, consensus failure,
   P - S integration gap) plus STAT 236 topology-alignment diagnostics.
"""

from __future__ import annotations

import json
import math
import random
import re
import urllib.request
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from collections.abc import Sequence

from scalemas.io_utils import write_text_atomic
from scalemas.types import AgentSubmission, Message, ToolSpec


SILO_BENCH_RAW_URL = (
    "https://raw.githubusercontent.com/jwyjohn/acl26-silo-bench/master/benchmarks/{case_id}_n{num_agents}.json"
)
OFFICIAL_N_VALUES: tuple[int, ...] = (2, 5, 10, 20, 50, 100)

# All 30 official cases in jwyjohn/acl26-silo-bench, named as in their JSON files (`case_name`)
OFFICIAL_CASES: dict[str, tuple[str, str]] = {
    "I-01": ("Global Max", "I"),
    "I-02": ("Word Frequency", "I"),
    "I-03": ("Distributed Vote", "I"),
    "I-04": ("Any Match", "I"),
    "I-05": ("Range Count", "I"),
    "I-06": ("Checksum", "I"),
    "I-07": ("Average Value", "I"),
    "I-08": ("Set Union Size", "I"),
    "I-09": ("Top-K Select", "I"),
    "I-10": ("Standard Deviation", "I"),
    "II-11": ("Prefix Sum", "II"),
    "II-12": ("Moving Average", "II"),
    "II-13": ("Longest Palindrome", "II"),
    "II-14": ("1D Life Game", "II"),
    "II-15": ("Pattern Search", "II"),
    "II-16": ("Trapping Rain", "II"),
    "II-17": ("Diff Array", "II"),
    "II-18": ("List Ranking", "II"),
    "II-19": ("Merge Neighbors", "II"),
    "II-20": ("Pipeline Hash", "II"),
    "III-21": ("Distributed Sort", "III"),
    "III-22": ("Median of Medians", "III"),
    "III-23": ("Graph Components", "III"),
    "III-24": ("BFS Distance", "III"),
    "III-25": ("K-Means Iteration", "III"),
    "III-26": ("Global Distinct", "III"),
    "III-27": ("Collaborative Filtering", "III"),
    "III-28": ("PageRank Step", "III"),
    "III-29": ("Load Balance", "III"),
    "III-30": ("Matrix Multiply", "III"),
}

GENERATED_CASES: tuple[str, ...] = (
    "I-01",
    "I-03",
    "I-04",
    "I-05",
    "II-11",
    "II-17",
    "III-21",
    "III-23",
)

_SHARD_REF_RE = re.compile(r"^Shard(\d+)$")
_AGENT_IDX_RE = re.compile(r"^agent_(\d+)$")


def _parse_paradigm(raw: str) -> str:
    s = str(raw).strip().upper()
    if s in ("I", "II", "III"):
        return s
    for level in ("III", "II", "I"):
        if s.endswith(f" {level}") or s.startswith(f"{level}-"):
            return level
    return "I"


def _agent_index(agent_id: str) -> int | None:
    m = _AGENT_IDX_RE.match(agent_id.strip())
    return int(m.group(1)) if m else None


def normalize_silo_value(val: Any) -> Any:
    """Exact normalization matching `jwyjohn/acl26-silo-bench/src/utils/metrics.py`."""
    if isinstance(val, str):
        stripped = val.strip()
        # Strip optional markdown code fences (```json ... ```) without altering core content
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 2 and lines[-1].strip() == "```":
                stripped = "\n".join(lines[1:-1]).strip()
        try:
            return int(stripped)
        except (ValueError, TypeError):
            pass
        try:
            number = float(stripped)
            if math.isfinite(number):  # "nan" and "inf" stay text, which JSON can hold and no expected value equals
                return number
        except (ValueError, TypeError):
            pass
        if stripped.startswith(("[", "{")):
            try:
                parsed = json.loads(stripped)
                return normalize_silo_value(parsed)
            except (json.JSONDecodeError, ValueError):
                pass
        return stripped
    if isinstance(val, list):
        return [normalize_silo_value(v) for v in val]
    if isinstance(val, dict):
        return {k: normalize_silo_value(v) for k, v in val.items()}
    return val


def extract_silo_value_fallback(val: Any, expected_sample: Any) -> Any:
    """Best-effort structured extractor when an LLM wraps its answer in prose.

    Used ONLY for secondary diagnostic reporting (`extracted_success_rate`); primary
    `success_rate` and `partial_correctness` always use exact `normalize_silo_value`.
    """
    strict = normalize_silo_value(val)
    if not isinstance(strict, str):
        return strict
    if isinstance(expected_sample, list):
        # Extract last bracketed JSON array from prose
        matches = re.findall(r"\[[^\[\]]*\]", strict)
        for m in reversed(matches):
            try:
                parsed = json.loads(m)
                if isinstance(parsed, list):
                    return normalize_silo_value(parsed)
            except (json.JSONDecodeError, ValueError):
                continue
    elif isinstance(expected_sample, (int, float)):
        nums = re.findall(r"-?\d+(?:\.\d+)?", strict)
        if nums:
            return normalize_silo_value(nums[-1])
    return strict


def _hashable(v: Any) -> Any:
    return json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v


def _lis_length(seq: Sequence[int]) -> int:
    if not seq:
        return 0
    tails: list[int] = []
    for x in seq:
        pos = bisect_left(tails, x)
        if pos == len(tails):
            tails.append(x)
        else:
            tails[pos] = x
    return len(tails)


def compute_silo_metrics(
    submissions_by_idx: dict[int, Any],
    expected_per_agent: Sequence[Any],
    paradigm: str,
    *,
    is_segmented: bool,
    tolerance: float = 0.01,
    use_fallback_extraction: bool = False,
) -> dict[str, Any]:
    """Compute exact Silo-Bench metrics (S, P, unanimous success, consensus failure)."""
    n = len(expected_per_agent)
    if n == 0:
        return {
            "success_rate": 0.0,
            "partial_correctness": 0.0,
            "unanimous_success": False,
            "pass_at_n": 0.0,
            "gap_p_minus_s": 0.0,
            "consensus_failure": False,
            "consensus_rate": 0.0,
            "per_agent": {},
        }

    exact_count = 0
    quality_sum = 0.0
    per_agent: dict[str, dict[str, Any]] = {}
    normalized_submitted: list[Any] = []

    for aid in range(n):
        exp_norm = normalize_silo_value(expected_per_agent[aid])
        if aid not in submissions_by_idx:
            per_agent[f"agent_{aid}"] = {
                "submitted": False,
                "correct": False,
                "partial_score": 0.0,
                "expected": exp_norm,
                "actual": None,
            }
            continue

        raw_ans = submissions_by_idx[aid]
        act_norm = (
            extract_silo_value_fallback(raw_ans, exp_norm)
            if use_fallback_extraction
            else normalize_silo_value(raw_ans)
        )
        normalized_submitted.append(act_norm)
        is_exact = act_norm == exp_norm
        if is_exact:
            exact_count += 1

        if paradigm == "I":
            if isinstance(exp_norm, (int, float)) and isinstance(act_norm, (int, float)):
                if exp_norm == 0:
                    q = 1.0 if act_norm == 0 else 0.0
                elif abs(act_norm - exp_norm) <= tolerance * abs(exp_norm):
                    q = 1.0
                else:
                    q = 0.0
            else:
                q = 1.0 if is_exact else 0.0
        elif paradigm == "II":
            if isinstance(exp_norm, list) and isinstance(act_norm, list):
                if len(exp_norm) == 0:
                    q = 1.0 if len(act_norm) == 0 else 0.0
                else:
                    matches = sum(1 for e, a in zip(exp_norm, act_norm) if e == a)
                    q = matches / len(exp_norm)
            else:
                q = 1.0 if is_exact else 0.0
        elif paradigm == "III":
            if isinstance(exp_norm, list) and isinstance(act_norm, list):
                if len(exp_norm) == 0:
                    q = 1.0 if len(act_norm) == 0 else 0.0
                else:
                    # Match upstream metrics.py LIS partial correctness (handles duplicates safely)
                    # Values may be lists themselves (K-Means centroids, rating vectors), so each is keyed by its JSON.
                    expected_pos = {_hashable(v): i for i, v in enumerate(exp_norm)}
                    positions = [expected_pos[_hashable(a)] for a in act_norm if _hashable(a) in expected_pos]
                    q = _lis_length(positions) / len(exp_norm)
            else:
                q = 1.0 if is_exact else 0.0
        else:
            q = 1.0 if is_exact else 0.0

        quality_sum += q
        per_agent[f"agent_{aid}"] = {
            "submitted": True,
            "correct": is_exact,
            "partial_score": round(q, 6),
            "expected": exp_norm,
            "actual": act_norm,
        }

    s_score = exact_count / n
    p_score = quality_sum / n

    consensus_failure = False
    consensus_rate = 0.0
    if not is_segmented and normalized_submitted:
        serialized = [json.dumps(v, sort_keys=True) for v in normalized_submitted]
        counts = Counter(serialized)
        top_count = counts.most_common(1)[0][1]
        consensus_rate = top_count / n
        consensus_failure = len(counts) > 1

    return {
        "success_rate": s_score,
        "partial_correctness": p_score,
        "unanimous_success": exact_count == n,
        "pass_at_n": 1.0 if exact_count > 0 else 0.0,
        "gap_p_minus_s": p_score - s_score,
        "consensus_failure": consensus_failure,
        "consensus_rate": consensus_rate,
        "per_agent": per_agent,
    }


@dataclass(frozen=True)
class SiloBenchCase:
    """Normalized Silo-Bench instance (either official JSON or offline generated)."""

    case_id: str
    case_name: str
    paradigm: str  # "I", "II", or "III"
    num_agents: int
    optimal_topology: str
    is_segmented: bool
    output_type: str
    task_description: str
    agent_configs: tuple[dict[str, Any], ...]
    expected_per_agent: tuple[Any, ...]
    source: str = "official"  # "official" | "generated"
    seed: int | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "official", seed: int | None = None) -> SiloBenchCase:
        meta = data.get("metadata", {})
        exp = data["expected_output"]
        per_agent_vals = tuple(exp["per_agent_values"])
        num_agents = int(meta.get("num_agents", len(per_agent_vals)))
        paradigm = _parse_paradigm(data.get("paradigm") or data.get("case_id", "I"))
        is_segmented = bool(exp.get("is_segmented", meta.get("is_segmented", False)))
        agent_cfgs = tuple(sorted(data["agent_configs"], key=lambda c: int(c["agent_id"])))
        return cls(
            case_id=str(data["case_id"]),
            case_name=str(data.get("case_name", OFFICIAL_CASES.get(str(data["case_id"]), ("Unknown", paradigm))[0])),
            paradigm=paradigm,
            num_agents=num_agents,
            optimal_topology=str(meta.get("optimal_topology", "")),
            is_segmented=is_segmented,
            output_type=str(meta.get("output_type", exp.get("type", "distributed"))),
            task_description=str(data.get("task_description", "")),
            agent_configs=agent_cfgs,
            expected_per_agent=per_agent_vals,
            source=source,
            seed=seed,
            extra_metadata={
                "theoretical_complexity": meta.get("theoretical_complexity"),
                "optimal_message_count": meta.get("optimal_message_count"),
                "verification_logic_hint": exp.get("verification_logic_hint"),
                "format_description": exp.get("format_description"),
            },
        )

    @classmethod
    def from_json_file(cls, path: Path | str, *, source: str = "official") -> SiloBenchCase:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data, source=source)


def download_silo_bench_case(
    case_id: str,
    num_agents: int,
    *,
    cache_dir: Path | str = Path("data/silo_bench"),
    force: bool = False,
    timeout_s: float = 30.0,
) -> Path:
    """Download and cache an official Silo-Bench JSON from GitHub (`jwyjohn/acl26-silo-bench`)."""
    if num_agents not in OFFICIAL_N_VALUES:
        raise ValueError(
            f"Official Silo-Bench only provides N in {OFFICIAL_N_VALUES}, got {num_agents}. "
            "Use `generate_silo_bench_case` for custom N."
        )
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    out_file = cache_path / f"{case_id}_n{num_agents}.json"
    if out_file.exists() and not force:
        return out_file

    url = SILO_BENCH_RAW_URL.format(case_id=case_id, num_agents=num_agents)
    req = urllib.request.Request(url, headers={"User-Agent": "scalemas-stat236/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    # Validate JSON before persisting atomically
    parsed = json.loads(raw)
    if "expected_output" not in parsed or "agent_configs" not in parsed:
        raise ValueError(f"Unexpected Silo-Bench JSON structure from {url}")
    write_text_atomic(out_file, raw)
    return out_file


def generate_silo_bench_case(
    case_id: str,
    num_agents: int,
    *,
    seed: int = 0,
    shard_size: int = 8,
) -> SiloBenchCase:
    """Generate a deterministic offline Silo-Bench instance for any N >= 2 and seed."""
    if num_agents < 2:
        raise ValueError(f"Silo-Bench requires num_agents >= 2, got {num_agents}")
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")

    rng = random.Random(f"silo:{case_id}:{num_agents}:{seed}:{shard_size}")
    cid = case_id.upper()

    if cid == "I-01":
        shards = [[rng.randint(1, 999) for _ in range(shard_size)] for _ in range(num_agents)]
        global_max = max(max(s) for s in shards)
        expected = [global_max] * num_agents
        desc = (
            "**Task: Global Maximum**\n"
            "Find the single maximum integer across all agents' private data shards.\n"
            "All agents must converge on and submit the same global maximum integer."
        )
        return _build_generated_case(
            case_id="I-01",
            case_name="Global Max",
            paradigm="I",
            num_agents=num_agents,
            optimal_topology="Star / Reduction Tree",
            is_segmented=False,
            task_description=desc,
            shards=shards,
            expected=expected,
            seed=seed,
        )

    if cid == "I-04":
        shards = [[rng.randint(1, 100) for _ in range(shard_size)] for _ in range(num_agents)]
        global_sum = sum(sum(s) for s in shards)
        expected = [global_sum] * num_agents
        desc = (
            "**Task: Global Sum**\n"
            "Compute the exact sum of all integers across all agents' private data shards.\n"
            "All agents must converge on and submit the same global sum integer."
        )
        return _build_generated_case(
            case_id="I-04",
            case_name="Global Sum",
            paradigm="I",
            num_agents=num_agents,
            optimal_topology="Star / Reduction Tree",
            is_segmented=False,
            task_description=desc,
            shards=shards,
            expected=expected,
            seed=seed,
        )

    if cid == "I-03":
        # Guarantee a unique majority/plurality winner across candidate IDs 1..5
        winner = rng.randint(1, 5)
        shards: list[list[int]] = []
        counts: Counter[int] = Counter()
        for _ in range(num_agents):
            s = [winner if rng.random() < 0.35 else rng.randint(1, 5) for _ in range(shard_size)]
            shards.append(s)
            counts.update(s)
        top2 = counts.most_common(2)
        if len(top2) == 2 and top2[0][1] == top2[1][1]:
            shards[0][0] = top2[0][0]
            counts[top2[0][0]] += 1
        actual_winner = counts.most_common(1)[0][0]
        expected = [actual_winner] * num_agents
        desc = (
            "**Task: Distributed Vote (Global Mode)**\n"
            "Each agent holds a list of integer candidate votes (values in 1..5).\n"
            "Find the unique candidate ID with the strictly highest total vote count across all agents.\n"
            "All agents must submit that single winning candidate integer."
        )
        return _build_generated_case(
            case_id="I-03",
            case_name="Distributed Vote",
            paradigm="I",
            num_agents=num_agents,
            optimal_topology="Star / Reduction Tree",
            is_segmented=False,
            task_description=desc,
            shards=shards,
            expected=expected,
            seed=seed,
        )

    if cid == "I-05":
        low, high = 250, 650
        shards = [[rng.randint(0, 999) for _ in range(shard_size)] for _ in range(num_agents)]
        total_in_range = sum(1 for s in shards for x in s if low <= x <= high)
        expected = [total_in_range] * num_agents
        desc = (
            f"**Task: Range Count**\n"
            f"Count the total number of elements x satisfying {low} <= x <= {high} across all agents' shards.\n"
            "All agents must converge on and submit that single integer count."
        )
        return _build_generated_case(
            case_id="I-05",
            case_name="Range Count",
            paradigm="I",
            num_agents=num_agents,
            optimal_topology="Star / Reduction Tree",
            is_segmented=False,
            task_description=desc,
            shards=shards,
            expected=expected,
            seed=seed,
            extra_metadata={"range": [low, high]},
        )

    if cid == "II-11":
        shards = [[rng.randint(1, 50) for _ in range(shard_size)] for _ in range(num_agents)]
        running = 0
        expected_segments: list[list[int]] = []
        for s in shards:
            seg = []
            for x in s:
                running += x
                seg.append(running)
            expected_segments.append(seg)
        desc = (
            "**Task: Prefix Sum (Cumulative Sum)**\n"
            f"Agents are ordered sequentially: Agent 0 -> Agent 1 -> ... -> Agent {num_agents - 1}.\n"
            "Compute the global prefix sum of the concatenated array.\n"
            "You need the cumulative sum of all earlier agents (0 .. your_id - 1) to offset your local prefix sum.\n"
            "Each agent submits ONLY its own portion of the prefix sum as a JSON integer list."
        )
        return _build_generated_case(
            case_id="II-11",
            case_name="Prefix Sum",
            paradigm="II",
            num_agents=num_agents,
            optimal_topology=f"Chain (Agent 0 -> 1 -> ... -> {num_agents - 1})",
            is_segmented=True,
            task_description=desc,
            shards=shards,
            expected=expected_segments,
            seed=seed,
        )

    if cid == "II-17":
        shards = [[rng.randint(1, 100) for _ in range(shard_size)] for _ in range(num_agents)]
        expected_segments = []
        prev_last: int | None = None
        for idx, s in enumerate(shards):
            seg = []
            for j, x in enumerate(s):
                if j == 0:
                    seg.append(x if idx == 0 else x - int(prev_last or 0))
                else:
                    seg.append(x - s[j - 1])
            prev_last = s[-1]
            expected_segments.append(seg)
        desc = (
            "**Task: Difference Array**\n"
            f"Agents are ordered sequentially: Agent 0 -> Agent 1 -> ... -> Agent {num_agents - 1}.\n"
            "For the concatenated global array A, define D[0] = A[0] and D[k] = A[k] - A[k-1] for k >= 1.\n"
            "Agent i > 0 needs only the LAST element of Agent (i-1)'s shard to compute its first entry.\n"
            "Each agent submits ONLY its own segment of D as a JSON integer list."
        )
        return _build_generated_case(
            case_id="II-17",
            case_name="Difference Array",
            paradigm="II",
            num_agents=num_agents,
            optimal_topology="1D Neighbor Chain (Agent i-1 -> Agent i)",
            is_segmented=True,
            task_description=desc,
            shards=shards,
            expected=expected_segments,
            seed=seed,
        )

    if cid == "III-21":
        # Distinct values so LIS position map is completely unambiguous
        total_items = num_agents * shard_size
        pool = rng.sample(range(1, max(1000, total_items * 10)), total_items)
        shards = [pool[i * shard_size : (i + 1) * shard_size] for i in range(num_agents)]
        global_sorted = sorted(pool)
        expected_segments = [
            global_sorted[i * shard_size : (i + 1) * shard_size] for i in range(num_agents)
        ]
        desc = (
            "**Task: Distributed Sort**\n"
            f"Globally sort all {total_items} integers across the {num_agents} agents in ascending order.\n"
            f"Agent 0 holds the smallest {shard_size} values, Agent 1 holds the next {shard_size}, ..., "
            f"Agent {num_agents - 1} holds the largest {shard_size} values.\n"
            "Each agent submits ONLY its own sorted slice of length "
            f"{shard_size} as a JSON integer list."
        )
        return _build_generated_case(
            case_id="III-21",
            case_name="Distributed Sort",
            paradigm="III",
            num_agents=num_agents,
            optimal_topology="All-to-All Shuffle",
            is_segmented=True,
            task_description=desc,
            shards=shards,
            expected=expected_segments,
            seed=seed,
        )

    if cid == "III-23":
        num_vertices = max(6, num_agents * 3)
        edges: set[tuple[int, int]] = set()
        target_edges = num_agents * max(2, shard_size // 2)
        for _ in range(target_edges * 3):
            if len(edges) >= target_edges:
                break
            u = rng.randrange(num_vertices)
            v = rng.randrange(num_vertices)
            if u != v:
                edges.add((min(u, v), max(u, v)))
        edge_list = sorted(edges)
        rng.shuffle(edge_list)
        shards_edges: list[list[list[int]]] = [[] for _ in range(num_agents)]
        for idx, (u, v) in enumerate(edge_list):
            shards_edges[idx % num_agents].append([u, v])

        # Exact connected components via Union-Find
        parent = list(range(num_vertices))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for u, v in edge_list:
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
        num_components = len({find(v) for v in range(num_vertices)})
        expected = [num_components] * num_agents
        desc = (
            "**Task: Distributed Graph Connected Components**\n"
            f"An undirected graph has {num_vertices} vertices labeled 0 .. {num_vertices - 1}.\n"
            "The edge list is partitioned across agents (each agent holds a private list of [u, v] edges).\n"
            "Coordinate to determine the exact total number of connected components in the global graph.\n"
            "All agents must converge on and submit that single integer."
        )
        return _build_generated_case(
            case_id="III-23",
            case_name="Graph Components",
            paradigm="III",
            num_agents=num_agents,
            optimal_topology="All-to-All / Global Graph Merge",
            is_segmented=False,
            task_description=desc,
            shards=shards_edges,
            expected=expected,
            seed=seed,
            extra_metadata={"num_vertices": num_vertices, "num_edges": len(edge_list)},
        )

    raise ValueError(
        f"Offline generator not implemented for case '{case_id}'. "
        f"Supported generated cases: {GENERATED_CASES}. "
        f"For any of the 30 official cases {tuple(OFFICIAL_CASES.keys())}, load an official JSON via `SiloBenchTask.from_official(...)`."
    )


def _build_generated_case(
    *,
    case_id: str,
    case_name: str,
    paradigm: str,
    num_agents: int,
    optimal_topology: str,
    is_segmented: bool,
    task_description: str,
    shards: Sequence[Any],
    expected: Sequence[Any],
    seed: int,
    extra_metadata: dict[str, Any] | None = None,
) -> SiloBenchCase:
    agent_configs = []
    for i in range(num_agents):
        agent_configs.append(
            {
                "agent_id": i,
                "input_shard": shards[i],
                "expected_output": expected[i],
                "user_prompt": (
                    f"{task_description}\n\n"
                    f"**Your Agent Position:** Agent {i} (of {num_agents} agents, indexed 0..{num_agents - 1})\n"
                    f"**Your Private Data (Resource ref `Shard{i}`):**\n{json.dumps(shards[i])}"
                ),
            }
        )
    return SiloBenchCase(
        case_id=case_id,
        case_name=case_name,
        paradigm=paradigm,
        num_agents=num_agents,
        optimal_topology=optimal_topology,
        is_segmented=is_segmented,
        output_type="distributed",
        task_description=task_description,
        agent_configs=tuple(agent_configs),
        expected_per_agent=tuple(expected),
        source="generated",
        seed=seed,
        extra_metadata=dict(extra_metadata or {}),
    )


def _whole_answer_format(sample: Any) -> str | None:
    """The submission line for an answer that is one list or one mapping for the whole input, else None.

    Six official cases answer with the whole of a list (II-17's difference array among them) and four with a
    mapping; a scalar line told their agents to submit one number, and they did (a sum in place of II-17's array).
    """
    if isinstance(sample, list):
        return "Submit the complete result for the whole input as one compact JSON array (e.g., `[1, 2, 3]`) in the `answer` field of `submit_answer`."
    if isinstance(sample, dict):
        return 'Submit the complete result for the whole input as one compact JSON object (e.g., `{"a": 1}`) in the `answer` field of `submit_answer`.'
    return None


def _adapt_silo_prompt_for_scalemas(
    raw_prompt: str,
    *,
    agent_index: int,
    num_agents: int,
    is_segmented: bool,
    shard_ref: str,
    store: bool = True,
    answer_sample: Any = None,
) -> str:
    """Adapt official Silo-Bench user_prompt wording from submit_result/P2P to ScaleMAS tools.

    `answer_sample` is one agent's expected answer, whose type sets the submission line: an agent of a
    non-segmented case whose answer is a list or a mapping is asked for the whole of it, not for a scalar.

    Without a store (`store=False`) the prompt keeps the task and the submission format and drops every sentence
    about publishing, citing, or reading other agents' messages, since there is nothing to publish to or read from,
    and the official `Topology:` line, which tells agents how to communicate, since they cannot; the section's
    submission line stays, under a `Submission` heading.
    """
    cleaned = raw_prompt.replace("submit_result(", "submit_answer(")
    cleaned = cleaned.replace("submit_result", "submit_answer")
    format_hint = (
        "Submit ONLY your own segment as a compact JSON array (e.g., `[1, 2, 3]`) in the `answer` field of `submit_answer`."
        if is_segmented
        else _whole_answer_format(answer_sample)
        or "Submit ONLY the final scalar value (e.g., `42`) in the `answer` field of `submit_answer`."
    )
    if not store:
        cleaned = re.sub(r"(?m)^Topology:.*\n?", "", cleaned.replace("**Communication Protocol:**", "**Submission:**"))
        return (
            f"You are **Agent {agent_index}** (0-indexed out of {num_agents} agents: Agent 0 .. Agent {num_agents - 1}).\n"
            f"Your private input data below is registered as resource reference **`{shard_ref}`**.\n\n"
            f"{cleaned}\n\n"
            f"**Submission format:** {format_hint}"
        )
    return (
        f"You are **Agent {agent_index}** (0-indexed out of {num_agents} agents: Agent 0 .. Agent {num_agents - 1}).\n"
        f"Your private input data below is registered as resource reference **`{shard_ref}`**. "
        f"When publishing facts derived from your own private data via `publish_message`, cite `{shard_ref}` in `refs` "
        f"and name `{shard_ref}` in `rationale`. Other agents cannot read `{shard_ref}` directly; they can only see "
        "what you publish to the shared datastore (and vice versa). Always include your agent index (e.g. `Agent "
        f"{agent_index}`) in `sub_task` or `artifact` so peers know which position your data belongs to.\n\n"
        f"{cleaned}\n\n"
        f"**Submission format:** {format_hint} "
        "Wait until you have gathered the required information from other agents via `search_datastore` / `visit_messages` "
        "before calling `submit_answer`."
    )


def single_agent_case(case: SiloBenchCase) -> SiloBenchCase:
    """Silo-Bench's baseline for an instance: one agent that holds the complete input answers with no one to ask.

    The input is the shards in agent order, joined into one list or one string when every shard is one, and otherwise
    listed by position. The expected answer is the agents' common answer, or their segments joined in order when each
    agent answers for its own segment. The prompt is the task's description with the whole input in place of a shard,
    after a sentence saying that the agent is alone and holds all the data.
    """
    shards = [cfg["input_shard"] for cfg in case.agent_configs]
    full: Any
    if all(isinstance(s, list) for s in shards):
        full = [x for s in shards for x in s]
        shown = repr(full)
    elif all(isinstance(s, str) for s in shards):
        full = "".join(shards)
        shown = full
    else:
        full = shards
        shown = "\n" + "\n".join(f"Position {i}: {s!r}" for i, s in enumerate(shards))
    expected: Any
    if case.is_segmented:
        expected = [x for segment in case.expected_per_agent for x in segment]
    else:
        if len({json.dumps(v, sort_keys=True) for v in case.expected_per_agent}) != 1:
            raise ValueError(f"{case.case_id} at N={case.num_agents}: the agents' expected answers differ")
        expected = case.expected_per_agent[0]
    template = case.task_description
    if "{input_shard}" not in template:  # generated cases give each agent its data in its own prompt instead
        template += "\n\n**Your Data (the complete input):** {input_shard}"
    description = (
        template.replace("{input_shard}", shown)
        .replace("{agent_id}", "0")
        .replace("{max_id}", "0")
        .replace("{num_agents}", "1")
        .replace("submit_result", "submit_answer")
    )
    fmt = (
        "Submit the result for the whole input as one compact JSON array in the `answer` field of `submit_answer`."
        if case.is_segmented
        else _whole_answer_format(expected) or "Submit ONLY the final value (e.g., `42`) in the `answer` field of `submit_answer`."
    )
    prompt = (
        "You are the only agent on this task, and you hold its complete input, which is the data of all "
        f"{case.num_agents} positions joined in order. There is no one to coordinate with or wait for, so compute "
        f"the answer for the whole input yourself.\n\n{description}\n\n**Submission format:** {fmt}"
    )
    return replace(
        case,
        num_agents=1,
        optimal_topology="single agent",
        agent_configs=({"agent_id": 0, "input_shard": full, "user_prompt": prompt, "expected_output": expected},),
        expected_per_agent=(expected,),
        extra_metadata={**case.extra_metadata, "single_agent_of": case.num_agents},
    )


class SiloBenchTask:
    """ScaleMAS TaskAdapter wrapping a Silo-Bench distributed coordination problem."""

    def __init__(self, case: SiloBenchCase, *, task_id: str | None = None) -> None:
        self.case = case
        suffix = f"_s{case.seed}" if case.source == "generated" and case.seed is not None else ""
        self._task_id = task_id or f"silo_{case.case_id}_n{case.num_agents}{suffix}"
        self._shards_by_idx: dict[int, Any] = {
            int(cfg["agent_id"]): cfg["input_shard"] for cfg in case.agent_configs
        }
        self._prompts_by_idx: dict[int, str] = {
            int(cfg["agent_id"]): str(cfg.get("user_prompt", "")) for cfg in case.agent_configs
        }

    @classmethod
    def from_official(
        cls,
        case_id: str,
        num_agents: int,
        *,
        cache_dir: Path | str = Path("data/silo_bench"),
        download: bool = True,
    ) -> SiloBenchTask:
        cache_path = Path(cache_dir) / f"{case_id}_n{num_agents}.json"
        if not cache_path.exists():
            if not download:
                raise FileNotFoundError(f"Cached Silo-Bench file not found: {cache_path}")
            cache_path = download_silo_bench_case(case_id, num_agents, cache_dir=cache_dir)
        case = SiloBenchCase.from_json_file(cache_path, source="official")
        return cls(case)

    @classmethod
    def from_generated(
        cls,
        case_id: str,
        num_agents: int,
        *,
        seed: int = 0,
        shard_size: int = 8,
    ) -> SiloBenchTask:
        case = generate_silo_bench_case(case_id, num_agents, seed=seed, shard_size=shard_size)
        return cls(case)

    @classmethod
    def single_agent(cls, task: SiloBenchTask) -> SiloBenchTask:
        """The paper's single-agent baseline of an instance (`single_agent_case`), run with no store."""
        return cls(single_agent_case(task.case), task_id=f"{task.task_id}_single")

    @property
    def task_id(self) -> str:
        return self._task_id

    @property
    def benchmark_name(self) -> str:
        return "silo_bench"

    def metadata(self) -> dict[str, Any]:
        return {
            "case_id": self.case.case_id,
            "case_name": self.case.case_name,
            "paradigm": self.case.paradigm,
            "num_agents": self.case.num_agents,
            "optimal_topology": self.case.optimal_topology,
            "is_segmented": self.case.is_segmented,
            "output_type": self.case.output_type,
            "source": self.case.source,
            "seed": self.case.seed,
            "task_description": self.case.task_description,
            "agent_shards": {f"agent_{idx}": shard for idx, shard in sorted(self._shards_by_idx.items())},
            **self.case.extra_metadata,
        }

    def agent_instructions(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> str:
        del agent_id, seed
        return self._instructions(agent_index, num_agents, store=True)

    def agent_instructions_without_store(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> str:
        """The prompt of the reference condition, which says nothing about a store the agents do not have."""
        del agent_id, seed
        return self._instructions(agent_index, num_agents, store=False)

    def _instructions(self, agent_index: int, num_agents: int, *, store: bool) -> str:
        if num_agents != self.case.num_agents:
            raise ValueError(
                f"SiloBenchTask '{self._task_id}' expects num_agents={self.case.num_agents}, "
                f"but RunConfig requested num_agents={num_agents}."
            )
        raw_prompt = self._prompts_by_idx[agent_index]
        if "single_agent_of" in self.case.extra_metadata:
            return raw_prompt  # complete already, and with no peers or store to describe
        return _adapt_silo_prompt_for_scalemas(
            raw_prompt,
            agent_index=agent_index,
            num_agents=num_agents,
            is_segmented=self.case.is_segmented,
            shard_ref=f"Shard{agent_index}",
            store=store,
            answer_sample=self.case.expected_per_agent[agent_index],
        )

    def tool_specs(self) -> Sequence[ToolSpec]:
        return (
            ToolSpec(
                name="inspect_my_shard",
                description=(
                    "Re-read your own private input data shard and agent position index "
                    "(useful after context summarization). You cannot read other agents' shards."
                ),
                parameters={"type": "object", "properties": {}, "required": []},
            ),
        )

    async def call_tool(
        self,
        agent_id: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, tuple[str, ...]]:
        del arguments
        if tool_name != "inspect_my_shard":
            raise ValueError(f"Unknown Silo-Bench tool: {tool_name}")
        idx = _agent_index(agent_id)
        if idx is None or idx not in self._shards_by_idx:
            return json.dumps({"error": f"No shard registered for '{agent_id}'."}), ()
        shard_ref = f"Shard{idx}"
        payload = {
            "agent_index": idx,
            "num_agents": self.case.num_agents,
            "resource_ref": shard_ref,
            "input_shard": self._shards_by_idx[idx],
        }
        return json.dumps(payload, ensure_ascii=False), (shard_ref,)

    def initial_seen_resources(self, agent_id: str, agent_index: int, num_agents: int, seed: int) -> set[str]:
        del agent_id, num_agents, seed
        if agent_index in self._shards_by_idx:
            return {f"Shard{agent_index}"}
        return set()

    def validate_resource_ref(
        self,
        agent_id: str,
        ref: str,
        seen_resources: set[str],
        enforce_seen: bool,
    ) -> str | None:
        m = _SHARD_REF_RE.match(ref.strip())
        if m is None:
            return (
                f"Unknown resource '{ref}'. Valid external resources are your own private shard "
                "(e.g. 'Shard0') or published datastore messages ('Message0', ...)."
            )
        shard_idx = int(m.group(1))
        if shard_idx < 0 or shard_idx >= self.case.num_agents:
            return f"Shard '{ref}' is out of range (valid: Shard0..Shard{self.case.num_agents - 1})."
        own_idx = _agent_index(agent_id)
        if enforce_seen and (ref not in seen_resources or (own_idx is not None and shard_idx != own_idx)):
            return (
                f"'{ref}' is another agent's private shard and cannot be cited directly; "
                "cite the `Message<k>` published by that agent instead."
            )
        return None

    def validate_publish(
        self,
        agent_id: str,
        sub_task: str,
        artifact: str,
        rationale: str,
        refs: tuple[str, ...],
    ) -> str | None:
        del agent_id, sub_task, artifact, rationale, refs
        return None

    def tag_message(self, msg: Message) -> dict[str, Any]:
        author_idx = _agent_index(msg.author)
        cited_shards = [r for r in msg.resource_refs if _SHARD_REF_RE.match(r)]
        return {
            "case_id": self.case.case_id,
            "paradigm": self.case.paradigm,
            "author_index": author_idx,
            "cited_shards": cited_shards,
            "is_segmented": self.case.is_segmented,
        }

    def evaluate(
        self,
        submissions: dict[str, AgentSubmission],
        messages: Sequence[Message],
    ) -> dict[str, Any]:
        subs_by_idx: dict[int, Any] = {}
        for aid, sub in submissions.items():
            idx = _agent_index(aid)
            if idx is not None:
                subs_by_idx[idx] = sub.answer

        strict = compute_silo_metrics(
            subs_by_idx,
            self.case.expected_per_agent,
            self.case.paradigm,
            is_segmented=self.case.is_segmented,
            use_fallback_extraction=False,
        )
        extracted = compute_silo_metrics(
            subs_by_idx,
            self.case.expected_per_agent,
            self.case.paradigm,
            is_segmented=self.case.is_segmented,
            use_fallback_extraction=True,
        )

        # STAT 236 citation-topology alignment metrics (does the citation DAG mirror Silo-Bench's optimal topology?)
        msg_by_id = {m.msg_id: m for m in messages}
        cross_edges = 0
        chain_forward_edges = 0  # Agent i citing Agent i-1 (exact Prefix Sum / Diff Array chain direction)
        neighbor_edges = 0  # |i - j| == 1
        for m in messages:
            ai = _agent_index(m.author)
            if ai is None:
                continue
            for ref_id in m.msg_refs:
                cited = msg_by_id.get(ref_id)
                if cited is None:
                    continue
                aj = _agent_index(cited.author)
                if aj is None or aj == ai:
                    continue
                cross_edges += 1
                if ai - aj == 1:
                    chain_forward_edges += 1
                if abs(ai - aj) == 1:
                    neighbor_edges += 1

        n = self.case.num_agents
        max_directed_pairs = n * (n - 1) if n > 1 else 1
        return {
            "case_id": self.case.case_id,
            "paradigm": self.case.paradigm,
            "num_agents": n,
            "num_submissions": len(subs_by_idx),
            "success_rate": strict["success_rate"],
            "partial_correctness": strict["partial_correctness"],
            "unanimous_success": strict["unanimous_success"],
            "pass_at_n": strict["pass_at_n"],
            "gap_p_minus_s": strict["gap_p_minus_s"],
            "consensus_failure": strict["consensus_failure"],
            "consensus_rate": strict["consensus_rate"],
            "extracted_success_rate": extracted["success_rate"],
            "extracted_partial_correctness": extracted["partial_correctness"],
            "cross_agent_citation_edges": cross_edges,
            "citation_communication_density": cross_edges / max_directed_pairs,
            "chain_forward_edge_fraction": (chain_forward_edges / cross_edges) if cross_edges > 0 else 0.0,
            "neighbor_edge_fraction": (neighbor_edges / cross_edges) if cross_edges > 0 else 0.0,
            "per_agent": strict["per_agent"],
        }
