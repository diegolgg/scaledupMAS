"""Does what agents write line up with whom they cite, and does a strong citation weight make them write alike? (audit)

Following MADStat, the analysis fits Topic-SCORE to the message texts and compares the topic vectors with
the citation communities, and uses DELVE to ask whether strong citation weights collapse text diversity. Per run:

1. Topic-SCORE (analysis.topic_score, Lec 13) with K = 4 on the messages' sub_task + artifact, counted with
   analysis.network._text_counts (stopwords out, words in at least two messages, the 1,500 most frequent). Checked
   at the message level against the topic block of each message (scripts/analysis/message_networks.py): ARI of the largest
   topic, and the L1 error of w_i against the message's block shares, each with a permutation null.
2. Each agent's text vector, the mean of w_i over its fitted messages (``text_mean``), and, as who_does_what does,
   Topic-SCORE on each agent's pooled messages (``text_pooled``). Each agent's citation membership, Mixed-SCORE with
   K = 4 on W + W' (W[a, b] = citations from a's messages to b's; analysis.arrays.agent_matrix and symmetrize; the K
   largest eigenvalues as analysis.properties does). Compared pairwise, and with each agent's block shares (the
   mean block shares of its messages) and, in topic runs, its known membership (eval.json shards.agent_membership):
   mean L1 after the best column permutation (analysis.score.membership_error), against a null that permutes the
   agents' rows of the second and realigns for each draw.
3. DELVE (analysis.delve, Lec 15) with agents as groups: the value in the run's analysis.json (independence.writing,
   within question, as analysis.report computes it), recomputed here with the same words within question, within
   project, and within snippet (messages citing exactly one snippet, so different agents' digests of one passage).
   psi grows with the number of documents and strata; omega2 is the size-free between-agent variability.

  PYTHONPATH=src .venv/bin/python scripts/analysis/text_vs_citation.py RUN ... --out OUT.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from message_networks import N_BLOCKS, _cell, _get, compare_labels, compare_memberships, load_run  # noqa: E402

from analysis import score as score_tools  # noqa: E402
from analysis.arrays import agent_matrix, from_record, symmetrize  # noqa: E402
from analysis.delve import delve_stratified  # noqa: E402
from analysis.network import _text_counts  # noqa: E402
from analysis.topic_score import topic_score  # noqa: E402


def pair_error(est: np.ndarray, ref: np.ndarray, *, n_perm: int = 999, seed: int = 0) -> dict[str, Any]:
    """L1 between two N x K membership matrices after the best permutation, with an agent-permutation null."""
    return compare_memberships(est, ref, n_perm=n_perm, seed=seed)


def analyse(run: Path, *, n_perm: int = 999, seed: int = 0) -> dict[str, Any]:
    r = load_run(run)
    N, M, author = r["N"], r["M"], r["author"]
    out: dict[str, Any] = {k: r[k] for k in ("run", "arm", "N", "seed", "alpha", "M")}

    # 1. Topic-SCORE on messages.
    _, counts = _text_counts(r["texts"], max_vocab=1500, min_df=2)
    lengths = counts.sum(axis=1)
    out["mean_words_per_message"] = float(lengths.mean())
    out["median_words_per_message"] = float(np.median(lengths))
    W_msg = np.full((M, N_BLOCKS), np.nan)
    try:
        fit = topic_score(counts, N_BLOCKS, seed=seed)
        W_msg = fit.weights
        out["topic_fit"] = {"docs": int(len(fit.docs)), "words": int(len(fit.words)), "coverage": fit.coverage,
                            "singular_values": fit.singular_values.tolist()}
        hard = np.where(np.isnan(W_msg[:, 0]), -1, np.nan_to_num(W_msg).argmax(axis=1))
        out["msg_text_vs_block"] = compare_labels(hard, r["block"], n_perm=n_perm, seed=seed)
        out["msg_text_vs_project"] = compare_labels(hard, r["domain"], n_perm=n_perm, seed=seed)
        out["msg_text_vs_shard"] = compare_labels(hard, r["shard"], n_perm=n_perm, seed=seed)
        out["msg_text_vs_block_share"] = compare_memberships(W_msg, r["block_share"], n_perm=n_perm, seed=seed)
    except (ValueError, np.linalg.LinAlgError) as exc:
        out["topic_fit"] = {"failed": str(exc)}

    # 2. Agents: text vectors, citation memberships, shares, known memberships.
    text_mean = np.full((N, N_BLOCKS), np.nan)
    shares = np.full((N, N_BLOCKS), np.nan)
    for a in range(N):
        mine = author == a
        w = W_msg[mine]
        w = w[~np.isnan(w[:, 0])]
        if len(w):
            text_mean[a] = w.mean(axis=0)
        s = r["block_share"][mine]
        s = s[~np.isnan(s[:, 0])]
        if len(s):
            shares[a] = s.mean(axis=0)
    text_pooled = np.full((N, N_BLOCKS), np.nan)
    docs = sparse.csr_matrix((np.ones(M), (author, np.arange(M))), shape=(N, M)) @ sparse.csr_matrix(counts)
    try:
        text_pooled = topic_score(docs, N_BLOCKS, seed=seed).weights
    except (ValueError, np.linalg.LinAlgError) as exc:
        out["text_pooled_failed"] = str(exc)
    W_bar = symmetrize(agent_matrix(r["A"], author, N), how="sum")
    cit = np.full((N, N_BLOCKS), np.nan)
    try:
        mfit = score_tools.mixed_score(W_bar, N_BLOCKS, vertex_method="auto", seed=seed, eigen="largest")
        cit = mfit.memberships
        out["citation_fit"] = {"agents_fitted": int(len(mfit.nodes)), "eigenvalues": mfit.eigenvalues.tolist(),
                               "mean_max_pi": float(np.nanmean(np.nanmax(cit, axis=1)))}
    except (ValueError, np.linalg.LinAlgError) as exc:
        out["citation_fit"] = {"failed": str(exc)}
    est = {"text_mean": text_mean, "text_pooled": text_pooled, "citation": cit}
    refs: dict[str, np.ndarray] = {"shares": shares}
    if r["membership"] is not None:
        refs["known"] = r["membership"]
    agents: dict[str, Any] = {}
    for e1 in ("text_mean", "text_pooled"):
        agents[f"{e1}~citation"] = pair_error(est[e1], cit, n_perm=n_perm, seed=seed)
    for name, X in est.items():
        for rname, R in refs.items():
            agents[f"{name}~{rname}"] = pair_error(X, R, n_perm=n_perm, seed=seed)
    if "known" in refs:
        agents["shares~known"] = pair_error(shares, refs["known"], n_perm=n_perm, seed=seed)
    out["agents"] = agents

    # 3. DELVE.
    analysis = json.loads((Path(run) / "analysis.json").read_text()) if (Path(run) / "analysis.json").exists() else {}
    out["delve_report"] = _get(analysis, "independence", "writing")
    from scalemas.record import load

    ra = from_record(load(Path(run)))
    words = ra.words
    dv: dict[str, Any] = {}
    strata = {"question": ra.question, "project": r["domain"]}
    snip = np.full(M, -1, dtype=np.int64)
    for i, m in enumerate(r["msgs"]):
        sn = (m.get("labels") or {}).get("snippets") or []
        if len(sn) == 1:
            snip[i] = int(sn[0])
    strata["snippet"] = snip
    for name, lab in strata.items():
        if lab is None:
            dv[name] = None
            continue
        keep = np.flatnonzero(lab >= 0)
        res = delve_stratified(words[keep], ra.author[keep], lab[keep])
        dv[name] = {k: float(v) for k, v in res.items()}
    out["delve"] = dv
    return out


def table(rows: list[dict[str, Any]]) -> str:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["N"])].append(r)
    L = ["## Topic-SCORE on messages (K = 4) against the message's topic block\n",
         "| arm | N | runs | words/msg (median) | docs fitted | ARI largest topic vs block (sig) | ARI vs project (sig) | ARI vs shard (sig) | L1 w vs block share (null; const) |",
         "|---|---|---|---|---|---|---|---|---|"]
    sig = lambda v: f"{sum(x < 0.05 for x in v if x is not None)}/{sum(x is not None for x in v)}"  # noqa: E731
    for (arm, N), rs in sorted(groups.items()):
        g = lambda *p: [_get(r, *p) for r in rs]  # noqa: E731
        L.append(f"| {arm} | {N} | {len(rs)} | {_cell(g('median_words_per_message'), 0)} | {_cell(g('topic_fit', 'docs'), 0)} | "
                 f"{_cell(g('msg_text_vs_block', 'ari'))} ({sig(g('msg_text_vs_block', 'p'))}) | {_cell(g('msg_text_vs_project', 'ari'))} ({sig(g('msg_text_vs_project', 'p'))}) | "
                 f"{_cell(g('msg_text_vs_shard', 'ari'))} ({sig(g('msg_text_vs_shard', 'p'))}) | "
                 f"{_cell(g('msg_text_vs_block_share', 'error'))} ({_cell(g('msg_text_vs_block_share', 'null_mean'))}; {_cell(g('msg_text_vs_block_share', 'constant_error'))}) |")
    L += ["\n## Agents: mean L1 between memberships after alignment (permutation-null mean; runs with p < 0.05)\n",
          "| arm | N | runs | agents in citation fit | text_mean~citation | text_pooled~citation | text_mean~shares | text_pooled~shares | citation~shares | text_mean~known | text_pooled~known | citation~known | shares~known |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (arm, N), rs in sorted(groups.items()):
        g = lambda *p: [_get(r, *p) for r in rs]  # noqa: E731
        c = lambda k: f"{_cell(g('agents', k, 'error'))} ({_cell(g('agents', k, 'null_mean'))}; {sig(g('agents', k, 'p'))})"  # noqa: E731
        L.append(f"| {arm} | {N} | {len(rs)} | {_cell(g('citation_fit', 'agents_fitted'), 0)} | {c('text_mean~citation')} | {c('text_pooled~citation')} | "
                 f"{c('text_mean~shares')} | {c('text_pooled~shares')} | {c('citation~shares')} | {c('text_mean~known')} | {c('text_pooled~known')} | {c('citation~known')} | {c('shares~known')} |")
    L += ["\n## DELVE, agents as groups (mean±sd over runs)\n",
          "| arm | N | runs | report psi (within question) | report omega2 | docs | psi within project | omega2 within project | docs | psi within snippet | omega2 within snippet | strata | docs |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (arm, N), rs in sorted(groups.items()):
        g = lambda *p: [_get(r, *p) for r in rs]  # noqa: E731
        L.append(f"| {arm} | {N} | {len(rs)} | {_cell(g('delve_report', 'psi'), 1)} | {_cell(g('delve_report', 'omega2'), 3)} | {_cell(g('delve_report', 'n_docs'), 0)} | "
                 f"{_cell(g('delve', 'project', 'psi'), 1)} | {_cell(g('delve', 'project', 'omega2'), 3)} | {_cell(g('delve', 'project', 'n_docs'), 0)} | "
                 f"{_cell(g('delve', 'snippet', 'psi'), 1)} | {_cell(g('delve', 'snippet', 'omega2'), 3)} | {_cell(g('delve', 'snippet', 'n_strata'), 0)} | {_cell(g('delve', 'snippet', 'n_docs'), 0)} |")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--perm", type=int, default=999)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rows = []
    with open(args.out, "w") as fh:
        for path in args.runs:
            run = Path(path)
            if not (run / "eval.json").exists():
                print(f"skip {run}: no eval.json", file=sys.stderr)
                continue
            if sum(1 for _ in open(run / "messages.jsonl")) == 0:
                print(f"skip {run}: no messages", file=sys.stderr)
                continue
            res = analyse(run, n_perm=args.perm, seed=args.seed)
            rows.append(res)
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"done {res['arm']} N={res['N']} s{res['seed']}", file=sys.stderr)
    print(table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
