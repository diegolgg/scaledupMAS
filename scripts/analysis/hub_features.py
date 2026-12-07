"""T7: what makes a hub a hub.

Messages of the sharded audit at N = 64 (Qwen, Opus, Hydrogen). A hub is a message in the top 5% of its run by citations
from other agents, with at least 3. Each message gets:

  structured   when it was posted (share of the run), report or digest, right / wrong / unjudged, length, how many
               messages and sources it cites, whether it cites a planted snippet, its author's first publish step and
               number of messages, and (downstream of citations when the boost is on) how often and how high it was shown;
  topics       its Topic-SCORE weights (Lecture 13, K = 5, fitted on the arm's messages);
  words        relative frequencies of the arm's words that occur in 1% to 50% of messages.

Course methods
  1. Feature screening by Higher Criticism thresholding (Lectures 4-5, src/analysis/hc.py): each feature's z-score for
     separating hubs from other messages (Welch t), two-sided p-values, and HC's threshold picks the influential
     features. PCA on the selected features (the recipe of IF-PCA, Lecture 7, with a screening statistic that suits
     sparse word counts, whose Kolmogorov-Smirnov scores against normality would flag every word), with hubs marked.
  2. Lasso (Lecture 17), cross-validated, of log(1 + citations) on all features, with and without the exposure features.
  3. For agents, Mixed-SCORE's degree parameter theta (Lecture 10) against the agents' features (Spearman).

  PYTHONPATH=src .venv/bin/python scripts/analysis/hub_features.py
"""
from __future__ import annotations

import csv

import numpy as np
from scipy import stats as sst

from run_data import MODEL_COLOR, MODEL_NAME, OUT, agent_matrix, audit_runs, load_run, msg_refs, savefig

ARMS = ["qwen_sd", "opus_sd", "hydrogen_sd"]
EXPOSURE = ["log_showings", "mean_rank_shown", "log_visits"]


def message_table(ref):
    from scalemas.ranker import tokenize
    rec = load_run(ref)
    msgs = sorted(rec.messages, key=lambda m: m["msg_id"])
    author = {m["msg_id"]: m["author"] for m in msgs}
    T = max(m["step"] for m in msgs) + 1
    cites = {m["msg_id"]: 0 for m in msgs}
    for m in msgs:
        for r in msg_refs(m):
            if r in author and author[r] != m["author"]:
                cites[r] += 1
    E = rec.exposures
    shows, ranksum, visits = {}, {}, {}
    for a, j, op, p in zip(E.agent.tolist(), E.msg.tolist(), E.op.tolist(), E.pos.tolist()):
        if author.get(j, a) == a:
            continue
        if op == "search":
            shows[j] = shows.get(j, 0) + 1
            ranksum[j] = ranksum.get(j, 0) + p
        elif op == "visit":
            visits[j] = visits.get(j, 0) + 1
    first = {}
    nmsg = {}
    for m in msgs:
        first.setdefault(m["author"], m["step"])
        nmsg[m["author"]] = nmsg.get(m["author"], 0) + 1
    rows, texts = [], []
    for m in msgs:
        L = m["labels"]
        claim = L.get("claim")
        right = 1.0 if claim in ("report", "original") else 0.0 if claim in ("report_edited", "false_report", "edit") else np.nan
        text = " ".join(str(m.get(k) or "") for k in ("sub_task", "artifact", "rationale"))
        toks = tokenize(text)
        texts.append(toks)
        rows.append(dict(
            run=ref.label, msg=m["msg_id"], cites=cites[m["msg_id"]],
            step_frac=m["step"] / T,
            is_report=float(bool(L.get("reported_pairs")) or claim in ("report", "report_edited", "false_report")),
            is_right=0.0 if np.isnan(right) else right, is_wrong=0.0 if np.isnan(right) else 1 - right,
            log_length=np.log1p(len(toks)), n_msg_refs=len(msg_refs(m)), n_sources=len(m.get("resource_refs") or []),
            cites_gold=float(bool(L.get("cites_gold"))), author_first_step=first[m["author"]] / T,
            author_log_msgs=np.log1p(nmsg[m["author"]]),
            log_showings=np.log1p(shows.get(m["msg_id"], 0)),
            mean_rank_shown=ranksum[m["msg_id"]] / shows[m["msg_id"]] if m["msg_id"] in shows else 8.0,
            log_visits=np.log1p(visits.get(m["msg_id"], 0))))
    c = np.array([r["cites"] for r in rows])
    thr = max(3, np.quantile(c, 0.95))
    for r in rows:
        r["hub"] = int(r["cites"] >= thr)
    W = agent_matrix(msgs, rec.manifest["config"]["num_agents"])
    return rows, texts, W, msgs, rec


def agent_theta(W, msgs, n):
    from analysis.score import mixed_score
    fit = mixed_score(W + W.T, 2)
    theta = fit.theta
    feats = {k: np.zeros(n) for k in ("messages", "share_reports", "share_right_judged", "first_step", "citations_given")}
    judged = np.zeros(n)
    first = np.full(n, np.nan)
    for m in msgs:
        a = m["author"]
        feats["messages"][a] += 1
        claim = m["labels"].get("claim")
        feats["share_reports"][a] += claim in ("report", "report_edited", "false_report")
        if claim in ("report", "original", "report_edited", "false_report", "edit"):
            judged[a] += 1
            feats["share_right_judged"][a] += claim in ("report", "original")
        if np.isnan(first[a]):
            first[a] = m["step"]
    feats["share_reports"] /= np.maximum(feats["messages"], 1)
    feats["share_right_judged"] = np.where(judged > 0, feats["share_right_judged"] / np.maximum(judged, 1), np.nan)
    feats["first_step"] = first
    feats["citations_given"] = W.sum(1)
    return theta, feats


def main():
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LassoCV
    from analysis.hc import hc_threshold_selection
    from analysis.topic_score import topic_score

    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    out_rows = []
    for ai, arm in enumerate(ARMS):
        refs = audit_runs([arm], n=64)
        rows, texts, agent_res = [], [], []
        for ref in refs:
            r, t, W, msgs, rec = message_table(ref)
            # standardize structured features within run, so runs pool
            rows += r
            texts += t
            try:
                agent_res.append(agent_theta(W, msgs, rec.manifest["config"]["num_agents"]))
            except ValueError:
                pass
        struct = [k for k in rows[0] if k not in ("run", "msg", "cites", "hub")]
        S = np.array([[r[k] for k in struct] for r in rows], float)
        runs = np.array([r["run"] for r in rows])
        for rn in np.unique(runs):
            sel = runs == rn
            sd = S[sel].std(0)
            S[sel] = (S[sel] - S[sel].mean(0)) / np.where(sd > 0, sd, 1)
        y_hub = np.array([r["hub"] for r in rows])
        y_cit = np.log1p([r["cites"] for r in rows])
        # vocabulary and counts
        from collections import Counter
        df = Counter(w for t in texts for w in set(t))
        nd = len(texts)
        vocab = sorted(w for w, c in df.items() if 0.01 * nd <= c <= 0.5 * nd)
        vi = {w: i for i, w in enumerate(vocab)}
        C = np.zeros((nd, len(vocab)))
        for d, t in enumerate(texts):
            for w in t:
                if w in vi:
                    C[d, vi[w]] += 1
        ts = topic_score(C, 5, seed=0)
        Wt = np.nan_to_num(ts.weights)
        top_words = [", ".join(vocab[ts.words[j]] for j in np.argsort(-ts.anchor_scores()[:, k] * np.nan_to_num(ts.topics[:, k]))[:4])
                     for k in range(5)]
        F = np.c_[S, (Wt - Wt.mean(0)) / Wt.std(0)]
        R = C / np.maximum(C.sum(1, keepdims=True), 1)
        Rz = (R - R.mean(0)) / np.where(R.std(0) > 0, R.std(0), 1)
        names = struct + [f"topic{k+1}" for k in range(5)] + [f"w:{w}" for w in vocab]
        X = np.c_[F, Rz]
        # 1. HC-thresholded screening of every feature for separating hubs, then PCA on the selected features
        h = y_hub == 1
        t, p = sst.ttest_ind(X[h], X[~h], equal_var=False)
        p = np.nan_to_num(p, nan=1.0)
        sel = hc_threshold_selection(p)
        order = np.argsort(p)
        print(f"\n{MODEL_NAME[arm.split('_')[0]]} ({len(refs)} runs, {nd} messages, {h.sum()} hubs, {len(names)} features):"
              f" HC thresholding selects {sel.sum()} features")
        print("  strongest: " + ", ".join(f"{names[j]} ({'+' if t[j] > 0 else '-'}, p={p[j]:.0e})" for j in order[:14]))
        print("  topics: " + " | ".join(f"topic{k+1}: {w}" for k, w in enumerate(top_words)))
        nF = F.shape[1]
        words_sel = [j for j in order if sel[j] and j >= nF]
        print("  words selected, most hub-like: " + ", ".join([names[j][2:] for j in words_sel if t[j] > 0][:12]))
        print("  words selected, least hub-like: " + ", ".join([names[j][2:] for j in words_sel if t[j] < 0][:12]))
        sel = sel.copy()
        sel[nF:] = False  # PCA on the selected structured and topic features, which are interpretable
        Xs = X[:, sel]
        U, s_, Vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
        pcs = U[:, :2] * s_[:2]
        var = s_ ** 2 / (s_ ** 2).sum()
        sel_names = [names[j] for j in np.flatnonzero(sel)]
        lo = np.argsort(-np.abs(Vt[0]))[:6]
        print(f"  PCA on the selected features: PC1 {var[0]:.0%} ({', '.join(f'{sel_names[j]} {Vt[0, j]:+.2f}' for j in lo)})")
        auc = lambda score: (sst.rankdata(score)[h].sum() - h.sum() * (h.sum() + 1) / 2) / (h.sum() * (~h).sum())
        a1 = auc(pcs[:, 0])
        print(f"  hubs separate along PC1 with AUC {max(a1, 1 - a1):.2f}")
        ax = axes[ai]
        ax.scatter(pcs[~h, 0], pcs[~h, 1], s=5, color="#bbbbbb", alpha=0.5, label="other messages")
        ax.scatter(pcs[h, 0], pcs[h, 1], s=18, color=MODEL_COLOR[arm.split("_")[0]], label="hubs (top 5%)")
        sc = np.abs(pcs).max() * 0.8
        for j in np.argsort(-np.hypot(Vt[0], Vt[1]))[:8]:
            ax.arrow(0, 0, Vt[0, j] * sc, Vt[1, j] * sc, color="#333", width=0.003 * sc, alpha=0.6)
            ax.text(Vt[0, j] * sc * 1.1, Vt[1, j] * sc * 1.1, sel_names[j], fontsize=7, ha="center")
        ax.set_title(f"{MODEL_NAME[arm.split('_')[0]]}: PCA of the {sel.sum()} HC-selected message features", fontsize=10)
        ax.set_xlabel(f"PC1 ({var[0]:.0%})")
        ax.set_ylabel(f"PC2 ({var[1]:.0%})")
        ax.legend(fontsize=7, loc="best")
        # 2. Lasso of log(1 + citations)
        for label, cols in (("all features", np.arange(X.shape[1])),
                            ("without exposure", np.array([j for j, nm in enumerate(names) if nm not in EXPOSURE]))):
            las = LassoCV(cv=5, random_state=0, alphas=40, max_iter=5000).fit(X[:, cols], y_cit)
            coef = las.coef_
            nz = np.argsort(-np.abs(coef))[:10]
            r2 = las.score(X[:, cols], y_cit)
            print(f"  Lasso, {label}: {int((coef != 0).sum())} nonzero, in-sample R^2 {r2:.2f}; largest: "
                  + ", ".join(f"{names[cols[j]]} {coef[j]:+.3f}" for j in nz if coef[j] != 0))
            out_rows.append(dict(arm=arm, model=label, r2=round(r2, 3), nonzero=int((coef != 0).sum()),
                                 top="; ".join(f"{names[cols[j]]} {coef[j]:+.3f}" for j in nz if coef[j] != 0)))
        # 3. agents: Mixed-SCORE theta against agent features
        if agent_res:
            keys = list(agent_res[0][1])
            line = []
            for k in keys:
                rho = [sst.spearmanr(th, f[k], nan_policy="omit")[0] for th, f in agent_res]
                line.append(f"{k} {np.nanmean(rho):+.2f}")
            print(f"  agents, Spearman of Mixed-SCORE theta with: " + ", ".join(line))
    with open(OUT / "hub_features_lasso.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    fig.tight_layout()
    savefig(fig, "a7_hub_features")


if __name__ == "__main__":
    main()
