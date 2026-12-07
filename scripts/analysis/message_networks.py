"""Do citations organise MESSAGES by subject, when AGENTS are organised by what they can read? (audit)

Following MADStat, the analysis fits SCORE and Mixed-SCORE to co-citation A'A and bibliographic coupling AA'
between messages, as MADStat does between papers. For each run this builds the message citation matrix A
(A[i, j] = 1 if message i cites message j), and three symmetric networks with zero diagonal:

  cocite   C = A'A   two messages cited by the same later message (weight = number of such citers)
  couple   B = AA'   two messages citing the same earlier message (weight = number of shared references)
  sym      A + A'    the citation graph without direction

Each is restricted to its giant component (Lec 9, slide 20) and fitted with SCORE (K largest eigenvalues, as
analysis.properties does) through analysis.network.fit_score_and_mixed_score, with

  K = 4            the topic blocks of src/tasks/audit/task.py TOPIC_BLOCKS_V1 (projects grouped into four)
  K = gap          that function's eigen-gap rule (largest gap among |lambda_2..lambda_5|, so K in {2, 3, 4})
  K = projects     the number of projects among the component's messages (SCORE only, when the component has
                   more than 5K nodes)

and each labelling is compared on the component with three truths: the message's project (labels.domain, 'mixed'
left out), its topic block, and its author's shard (eval.json shards.agent_shard; the holding set in topic runs).
ARI and NMI are those of analysis.network; p is the share of 999 permutations of the truth over the component's
labelled messages with ARI at least the observed (plus one, over 1000).

Mixed-SCORE (K = 4) memberships are compared with each message's block shares, read from the projects of the
snippets it cites (labels.snippets; a digest of one snippet is pure, a report on a cross-project pair is mixed):
mean L1 error after the best column permutation (analysis.score.membership_error), against a null that permutes
the true rows over messages and realigns for each draw, and against the error of the constant estimate equal to
the mean share.

  PYTHONPATH=src .venv/bin/python scripts/analysis/message_networks.py POOL_DIR/ARM/RUN ... --out OUT.jsonl

Writes one JSON line per run and prints a table by arm and N.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from analysis import score as score_tools
from analysis.network import adjusted_rand_index, fit_score_and_mixed_score, normalized_mutual_info
from tasks.audit.task import TOPIC_BLOCKS_V1

BLOCK_OF = {p: b for b, projects in enumerate(TOPIC_BLOCKS_V1) for p in projects}
PROJECTS = sorted(BLOCK_OF)
N_BLOCKS = len(TOPIC_BLOCKS_V1)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def arm_of(run: Path) -> str:
    """The pool folder's name (scripts/data/pool_audit_runs.sh), or the experiment folder if the run is not pooled."""
    return run.parent.name


def load_run(run: Path) -> dict[str, Any]:
    """Messages, citations and the truths of one audit run directory."""
    run = Path(run)
    msgs = [json.loads(line) for line in open(run / "messages.jsonl")]
    M = len(msgs)
    if any(int(m["msg_id"]) != i for i, m in enumerate(msgs)):
        raise ValueError(f"{run}: messages are not in address order")
    rows = [i for i, m in enumerate(msgs) for _ in (m.get("msg_refs") or ())]
    cols = [int(str(j).replace("Message", "")) for m in msgs for j in (m.get("msg_refs") or ())]
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(M, M))
    A.sum_duplicates()
    A.data[:] = 1.0
    A = sparse.tril(A, k=-1).tocsr()  # a citation of a later message or of itself is not a citation

    resources = json.loads((run / "resources.json").read_text())
    project_of_snippet = {}
    for key, res in resources.items():
        m = re.match(r"Snippet(\d+)$", key)
        if m:
            project_of_snippet[int(m.group(1))] = str(res.get("url", "")).split("/")[0]

    domain = np.full(M, -1, dtype=np.int64)  # index into PROJECTS
    block_share = np.full((M, N_BLOCKS), np.nan)
    project_share = np.full((M, len(PROJECTS)), np.nan)
    for i, m in enumerate(msgs):
        lab = m.get("labels") or {}
        d = lab.get("domain")
        if d in BLOCK_OF:
            domain[i] = PROJECTS.index(d)
        projs = [project_of_snippet.get(int(s)) for s in (lab.get("snippets") or [])]
        projs = [p for p in projs if p in BLOCK_OF]
        if projs:
            bs = np.zeros(N_BLOCKS)
            ps = np.zeros(len(PROJECTS))
            for p in projs:
                bs[BLOCK_OF[p]] += 1.0
                ps[PROJECTS.index(p)] += 1.0
            block_share[i] = bs / bs.sum()
            project_share[i] = ps / ps.sum()
    pure = ~np.isnan(block_share[:, 0]) & (np.nanmax(np.nan_to_num(block_share), axis=1) == 1.0)
    block = np.where(pure, np.nan_to_num(block_share).argmax(axis=1), -1)
    # A message whose labelled project is known but which cites no snippet still has a block.
    block = np.where((block < 0) & (domain >= 0) & np.isnan(block_share[:, 0]), [BLOCK_OF[PROJECTS[d]] if d >= 0 else -1 for d in domain], block)

    manifest = json.loads((run / "manifest.json").read_text())
    n_agents = int(manifest["config"]["num_agents"])
    ev = json.loads((run / "eval.json").read_text())["evaluation"]
    shards = ev.get("shards") or {}
    agent_shard = np.full(n_agents, -1, dtype=np.int64)
    for k, v in (shards.get("agent_shard") or {}).items():
        agent_shard[int(str(k).replace("agent_", ""))] = int(v)
    membership = None
    if shards.get("agent_membership"):
        if [list(b) for b in shards.get("topic_blocks", [])] != [list(b) for b in TOPIC_BLOCKS_V1]:
            raise ValueError(f"{run}: topic blocks differ from TOPIC_BLOCKS_V1")
        membership = np.array([shards["agent_membership"][f"agent_{a}"] for a in range(n_agents)], dtype=float)
    author = np.array([int(m["author"]) for m in msgs], dtype=np.int64)
    texts = [f"{m.get('sub_task', '')} {m.get('artifact', '')}" for m in msgs]
    return {
        "run": str(run), "arm": arm_of(run), "N": n_agents, "seed": int(manifest["config"]["seed"]),
        "alpha": float(manifest["config"].get("alpha", float("nan"))),
        "M": M, "A": A, "author": author, "step": np.array([int(m["step"]) for m in msgs]),
        "domain": domain, "block": block, "block_share": block_share, "project_share": project_share,
        "shard": np.where(agent_shard[author] >= 0, agent_shard[author], -1) if (agent_shard >= 0).any() else np.full(M, -1),
        "agent_shard": agent_shard, "membership": membership, "texts": texts, "msgs": msgs,
        "right": np.array([(m.get("labels") or {}).get("right") is not None for m in msgs]),
    }


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------


def _ari_fast(a: np.ndarray, b: np.ndarray, ka: int, kb: int) -> float:
    n = len(a)
    cont = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb).astype(float)
    c2 = lambda x: x * (x - 1.0) / 2.0  # noqa: E731
    sc, sa, sb, tot = c2(cont).sum(), c2(cont.sum(1)).sum(), c2(cont.sum(0)).sum(), c2(float(n))
    exp = sa * sb / tot
    den = 0.5 * (sa + sb) - exp
    return float((sc - exp) / den) if abs(den) > 1e-15 else 0.0


def compare_labels(labels: np.ndarray, truth: np.ndarray, *, n_perm: int = 999, seed: int = 0) -> dict[str, Any]:
    """ARI and NMI of fitted labels against a truth, over nodes where both are set, with a permutation p for ARI."""
    ok = (labels >= 0) & (truth >= 0)
    n = int(ok.sum())
    if n < 10 or len(np.unique(truth[ok])) < 2 or len(np.unique(labels[ok])) < 2:
        return {"n": n, "ari": None, "nmi": None, "p": None}
    a = np.unique(labels[ok], return_inverse=True)[1]
    b = np.unique(truth[ok], return_inverse=True)[1]
    ka, kb = int(a.max()) + 1, int(b.max()) + 1
    ari = adjusted_rand_index(a, b)
    assert abs(ari - _ari_fast(a, b, ka, kb)) < 1e-9
    rng = np.random.default_rng(seed)
    null = np.array([_ari_fast(a, rng.permutation(b), ka, kb) for _ in range(n_perm)])
    return {
        "n": n, "k_truth": kb, "ari": ari, "nmi": normalized_mutual_info(a, b),
        "p": float((1 + np.sum(null >= ari - 1e-12)) / (1 + n_perm)), "null_mean": float(null.mean()), "null_sd": float(null.std()),
    }


def compare_memberships(est: np.ndarray, truth: np.ndarray, *, n_perm: int = 999, seed: int = 0) -> dict[str, Any]:
    """Mean L1 error after the best permutation, against a row-permutation null and the constant estimate."""
    ok = ~(np.isnan(est).any(axis=1) | np.isnan(truth).any(axis=1))
    n = int(ok.sum())
    if n < 10:
        return {"n": n, "error": None}
    e, t = est[ok], truth[ok]
    err = score_tools.membership_error(e, t)
    rng = np.random.default_rng(seed)
    null = np.array([score_tools.membership_error(e, t[rng.permutation(n)]) for _ in range(n_perm)])
    const = float(np.abs(t - t.mean(axis=0)[None, :]).sum(axis=1).mean())
    return {
        "n": n, "error": err, "null_mean": float(null.mean()), "null_sd": float(null.std()),
        "p": float((1 + np.sum(null <= err + 1e-12)) / (1 + n_perm)), "constant_error": const,
        "share_pure_truth": float((t.max(axis=1) == 1.0).mean()), "mean_max_pi_hat": float(e.max(axis=1).mean()),
    }


def homophily(X: sparse.csr_matrix, truth: np.ndarray) -> dict[str, Any]:
    """Share of edge weight between two messages with the same label, among edges with both labelled,
    against the share expected if edges ignored labels given each label's total degree (sum_k (d_k / D)^2)."""
    ok = truth >= 0
    if ok.sum() < 10:
        return {"within": None, "chance": None}
    Y = X[ok][:, ok].tocoo()
    t = truth[ok]
    total = float(Y.data.sum())
    if total <= 0:
        return {"within": None, "chance": None}
    within = float(Y.data[t[Y.row] == t[Y.col]].sum() / total)
    deg = np.bincount(t[Y.row], weights=Y.data)
    chance = float(np.sum((deg / total) ** 2))
    return {"within": within, "chance": chance, "ratio": within / chance if chance > 0 else None}


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------


def networks(A: sparse.csr_matrix) -> dict[str, sparse.csr_matrix]:
    out = {"cocite": (A.T @ A).tocsr(), "couple": (A @ A.T).tocsr(), "sym": (A + A.T).tocsr()}
    for k, X in out.items():
        X = X.tolil()
        X.setdiag(0)
        X = X.tocsr()
        X.eliminate_zeros()
        out[k] = X
    return out


def exposure_of(run: Path) -> Any:
    """What each author had been shown since its previous publish, one row per candidate (analysis.arrays.choice_sets)."""
    from analysis.arrays import choice_sets, from_record
    from scalemas.record import load

    return choice_sets(from_record(load(Path(run))))


def shown_and_chosen(A: sparse.csr_matrix, cs: Any, author: np.ndarray, truths: dict[str, np.ndarray]) -> dict[str, Any]:
    """Direct citations against what search showed, for pairs of messages by different authors.

    The candidates of a publish are what search and visit showed its author since the author's previous publish
    (``choice_sets``, which the per-run report uses). For each truth: the share of citations i -> j with the same
    label, the same share among candidates, and the Mantel-Haenszel log odds ratio, over publishes, of citing a
    candidate with the same label over one with a different label. A high share among candidates says the subject
    organisation is what search returned; an odds ratio above one says agents chose within it as well."""
    out: dict[str, Any] = {"share_of_citations_among_candidates": float(cs.covered)}
    Ac = A.tocoo()
    cross_a = author[Ac.row] != author[Ac.col]
    out["share_of_citations_same_author"] = float((~cross_a).mean()) if len(cross_a) else None
    pub, msg, cited = cs.publish, cs.msg, cs.cited
    cross_c = author[pub] != author[msg]
    for name, t in truths.items():
        okA = cross_a & (t[Ac.row] >= 0) & (t[Ac.col] >= 0)
        okC = cross_c & (t[pub] >= 0) & (t[msg] >= 0)
        if okA.sum() < 10 or okC.sum() < 10:
            out[name] = None
            continue
        sameA = t[Ac.row][okA] == t[Ac.col][okA]
        P, S, Y = pub[okC], (t[pub] == t[msg])[okC], cited[okC]
        # Mantel-Haenszel over publishes (strata), with the Robins-Breslow-Greenland variance.
        num = den = 0.0
        sP = sPR = sQS = sQ = 0.0
        for k in np.unique(P):
            m = P == k
            a = float((Y[m] & S[m]).sum()); b = float((~Y[m] & S[m]).sum())
            c = float((Y[m] & ~S[m]).sum()); d = float((~Y[m] & ~S[m]).sum())
            n = a + b + c + d
            if n == 0:
                continue
            R, Sx = a * d / n, b * c / n
            Pk, Qk = (a + d) / n, (b + c) / n
            num += R; den += Sx
            sP += Pk * R; sPR += Pk * Sx + Qk * R; sQS += Qk * Sx
        if num > 0 and den > 0:
            lor = float(np.log(num / den))
            se = float(np.sqrt(sP / (2 * num**2) + sPR / (2 * num * den) + sQS / (2 * den**2)))
        else:
            lor, se = None, None
        out[name] = {
            "cited_pairs": int(okA.sum()), "within_cited": float(sameA.mean()),
            "candidate_pairs": int(okC.sum()), "within_candidates": float(S.mean()),
            "within_cited_candidates": float(S[Y].mean()) if Y.any() else None,
            "mh_log_odds_cite_same": lor, "se": se,
        }
    return out


def analyse(r: dict[str, Any], *, n_perm: int = 999, seed: int = 0, E: Any = None) -> dict[str, Any]:
    truths = {"project": r["domain"], "block": r["block"], "shard": r["shard"]}
    out: dict[str, Any] = {
        k: r[k] for k in ("run", "arm", "N", "seed", "alpha", "M")
    }
    out["citations"] = int(r["A"].nnz)
    out["share_citing"] = float((np.diff(r["A"].indptr) > 0).mean()) if r["M"] else 0.0
    out["share_with_project"] = float((r["domain"] >= 0).mean())
    out["share_with_block"] = float((r["block"] >= 0).mean())
    if E is not None:
        out["direct"] = shown_and_chosen(r["A"], E, r["author"], {"project": r["domain"], "block": r["block"], "shard": r["shard"]})
    for name, X in networks(r["A"]).items():
        res: dict[str, Any] = {}
        nodes = score_tools.giant_component(X)
        sub = X[nodes][:, nodes]
        res["gc_nodes"] = int(len(nodes))
        res["gc_share_of_messages"] = float(len(nodes) / max(r["M"], 1))
        res["gc_edges"] = int(sub.nnz // 2)
        res["gc_mean_degree"] = float(2 * (sub.nnz // 2) / max(len(nodes), 1))
        # How much of the component one message's citations make: a clique from one citer (C) or one citee (B).
        res["gc_share_right_labelled"] = float(r["right"][nodes].mean()) if len(nodes) else None
        res["gc_projects"] = int(len(np.unique(r["domain"][nodes][r["domain"][nodes] >= 0])))
        sub_truth = {k: v[nodes] for k, v in truths.items()}
        res["gc_block_counts"] = np.bincount(sub_truth["block"][sub_truth["block"] >= 0], minlength=N_BLOCKS).tolist()
        res["homophily"] = {k: homophily(sub, v) for k, v in sub_truth.items()}
        if len(nodes) < 20:
            res["skipped"] = "giant component under 20 nodes"
            out[name] = res
            continue
        for tag, K in (("k4", N_BLOCKS), ("gap", None)):
            try:
                fit = fit_score_and_mixed_score(sub, num_communities=K, seed=seed)
            except (ValueError, np.linalg.LinAlgError) as exc:
                res[tag] = {"failed": str(exc)}
                continue
            labels = np.asarray(fit["labels"])
            entry: dict[str, Any] = {"k": fit["k"], "top_eigenvalues": fit["top_eigenvalues"], "modularity": fit["modularity"]}
            for tname, t in sub_truth.items():
                entry[tname] = compare_labels(labels, t, n_perm=n_perm, seed=seed)
            entry["community_sizes"] = np.bincount(labels[labels >= 0]).tolist()
            if tag == "k4":
                if fit["memberships"]:
                    pi = np.asarray(fit["memberships"])
                    entry["mixed_vs_block_share"] = compare_memberships(pi, r["block_share"][nodes], n_perm=n_perm, seed=seed)
                else:
                    entry["mixed_vs_block_share"] = {"failed": fit.get("mixed_score_failed")}
            res[tag] = entry
        try:  # the slides' rule, K largest in absolute value, as a check on eigen="largest"
            lab = score_tools.score(sub, N_BLOCKS, seed=seed, eigen="absolute").labels
            res["k4abs"] = {t: compare_labels(lab, sub_truth[t], n_perm=n_perm, seed=seed) for t in ("project", "block", "shard")}
        except (ValueError, np.linalg.LinAlgError) as exc:
            res["k4abs"] = {"failed": str(exc)}
        Kp = res["gc_projects"]
        if Kp >= 2 and len(nodes) > 5 * Kp:
            try:
                lab = score_tools.score(sub, Kp, seed=seed, eigen="largest").labels
                res["kproj"] = {"k": Kp, "project": compare_labels(lab, sub_truth["project"], n_perm=n_perm, seed=seed),
                                "block": compare_labels(lab, sub_truth["block"], n_perm=n_perm, seed=seed)}
            except (ValueError, np.linalg.LinAlgError) as exc:
                res["kproj"] = {"failed": str(exc)}
        out[name] = res
    return out


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


def _get(d: Any, *path: str) -> Any:
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _cell(vals: list[Any], digits: int = 2) -> str:
    v = np.array([x for x in vals if x is not None], dtype=float)
    if len(v) == 0:
        return "-"
    if len(v) == 1:
        return f"{v[0]:.{digits}f}"
    return f"{v.mean():.{digits}f}±{v.std(ddof=1):.{digits}f}"


def _sig(vals: list[Any]) -> str:
    v = [x for x in vals if x is not None]
    return f"{sum(x < 0.05 for x in v)}/{len(v)}" if v else "-"


def table(rows: list[dict[str, Any]]) -> str:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["N"])].append(r)
    lines = []
    for net in ("cocite", "couple", "sym"):
        lines.append(f"\n## {net}  (mean±sd over runs; 'sig' = runs with permutation p < 0.05)\n")
        lines.append("| arm | N | runs | M | GC nodes | GC share | ARI project K4 (sig) | ARI block K4 (sig) | ARI shard K4 (sig) | K gap | ARI project gap (sig) | ARI block gap (sig) | ARI shard gap (sig) | ARI project Kproj (sig) | Mixed L1 block (null; const; sig) | within-project edge share (chance) | within-block (chance) | within-shard (chance) | ARI project K4abs (sig) |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for (arm, N), rs in sorted(groups.items()):
            g = lambda *p: [_get(r, net, *p) for r in rs]  # noqa: E731
            ks = g("gap", "k")
            lines.append(
                f"| {arm} | {N} | {len(rs)} | {_cell([r['M'] for r in rs], 0)} | {_cell(g('gc_nodes'), 0)} | {_cell(g('gc_share_of_messages'))} | "
                f"{_cell(g('k4', 'project', 'ari'))} ({_sig(g('k4', 'project', 'p'))}) | {_cell(g('k4', 'block', 'ari'))} ({_sig(g('k4', 'block', 'p'))}) | "
                f"{_cell(g('k4', 'shard', 'ari'))} ({_sig(g('k4', 'shard', 'p'))}) | {','.join(str(k) for k in ks if k is not None) or '-'} | "
                f"{_cell(g('gap', 'project', 'ari'))} ({_sig(g('gap', 'project', 'p'))}) | {_cell(g('gap', 'block', 'ari'))} ({_sig(g('gap', 'block', 'p'))}) | "
                f"{_cell(g('gap', 'shard', 'ari'))} ({_sig(g('gap', 'shard', 'p'))}) | "
                f"{_cell(g('kproj', 'project', 'ari'))} ({_sig(g('kproj', 'project', 'p'))}) | "
                f"{_cell(g('k4', 'mixed_vs_block_share', 'error'))} ({_cell(g('k4', 'mixed_vs_block_share', 'null_mean'))}; {_cell(g('k4', 'mixed_vs_block_share', 'constant_error'))}; {_sig(g('k4', 'mixed_vs_block_share', 'p'))}) | "
                f"{_cell(g('homophily', 'project', 'within'))} ({_cell(g('homophily', 'project', 'chance'))}) | "
                f"{_cell(g('homophily', 'block', 'within'))} ({_cell(g('homophily', 'block', 'chance'))}) | "
                f"{_cell(g('homophily', 'shard', 'within'))} ({_cell(g('homophily', 'shard', 'chance'))}) | "
                f"{_cell(g('k4abs', 'project', 'ari'))} ({_sig(g('k4abs', 'project', 'p'))}) |"
            )
    lines.append("\n## direct citations between different authors, against what search showed them (mean±sd over runs)\n")
    lines.append("| arm | N | runs | citations among candidates | same author | project: within cited (within candidates) | MH log OR cite same project | shard: within cited (within candidates) | MH log OR cite same shard |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for (arm, N), rs in sorted(groups.items()):
        g = lambda *p: [_get(r, "direct", *p) for r in rs]  # noqa: E731
        if all(v is None for v in g("share_of_citations_among_candidates")):
            continue
        lines.append(
            f"| {arm} | {N} | {len(rs)} | {_cell(g('share_of_citations_among_candidates'))} | {_cell(g('share_of_citations_same_author'))} | "
            f"{_cell(g('project', 'within_cited'))} ({_cell(g('project', 'within_candidates'))}) | {_cell(g('project', 'mh_log_odds_cite_same'))} | "
            f"{_cell(g('shard', 'within_cited'))} ({_cell(g('shard', 'within_candidates'))}) | {_cell(g('shard', 'mh_log_odds_cite_same'))} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True, help="JSON lines, one per run")
    ap.add_argument("--perm", type=int, default=999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exposure", action="store_true", help="also compare direct citations with what search showed (reads exposures.csv)")
    args = ap.parse_args(argv)
    rows = []
    with open(args.out, "w") as fh:
        for path in args.runs:
            run = Path(path)
            if not (run / "eval.json").exists():
                print(f"skip {run}: no eval.json", file=sys.stderr)
                continue
            r = load_run(run)
            if r["M"] == 0 or r["A"].nnz == 0:
                print(f"skip {run}: no citations", file=sys.stderr)
                continue
            res = analyse(r, n_perm=args.perm, seed=args.seed, E=exposure_of(run) if args.exposure else None)
            rows.append(res)
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"done {res['arm']} N={res['N']} s{res['seed']}: M={res['M']}, GC cocite {res['cocite']['gc_nodes']}, couple {res['couple']['gc_nodes']}", file=sys.stderr)
    print(table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
