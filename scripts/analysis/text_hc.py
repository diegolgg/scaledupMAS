"""Do wrong messages read differently? HC word-count selection and the HC classifier of Lecture 5 (T32).

T18 found that signing citations by their wording changes nothing, and T9 that wording rarely marks a correction. Here
we ask the question of Lecture 5 ("Detecting AI text", slides 11 to 14) about right and wrong messages instead of human
and AI text: is there a sparse set of words whose use differs between them?

  For each word j: z_j = (Xbar_j - Ybar_j) / sqrt(s_Xj^2 / n_X + s_Yj^2 / n_Y),  pi_j = 2 (1 - Phi(|z_j|)),
  HC (Lec 2, slide 20; src/analysis/hc.py) picks the threshold; S = words with pi_j at or below it,
  L(d) = sum_{j in S, z_j > 0} u_j - sum_{j in S, z_j < 0} u_j, with u_j the centred use of word j in document d.

Comparisons:
  audit      right report vs false report;  true digest vs planted digest (the planted snippet differs from the
             original in a few words, the analogue of Lecture 5's AI-edited text);
  Silo-Bench right vs wrong combined claim.

Lecture 5's two cautions (slide 8) are followed:
  shortcut signals   only alphabetic words are used (no numbers, so no claimed values), as frequencies per word of the
                     message (so length is not a feature), centred within stratum (arm on the audit, model x case on
                     Silo-Bench) so that words naming a case or model cannot stand in for wrongness;
  domain leakage     the classifier is trained and tested on different runs (in-domain, 5-fold by run), and on
                     different models or cases (cross-domain, leave one out); AUCs are computed within strata.

The HC test of "no word differs" is calibrated by permuting labels within stratum (200 draws), because words are
dependent.

  PYTHONIOENCODING=utf-8 PYTHONPATH=src .venv/bin/python scripts/analysis/text_hc.py
"""
from __future__ import annotations

import csv
import re
import warnings
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.stats import norm

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as FUNCTION

from analysis.hc import higher_criticism
from run_data import HUB, OUT, audit_runs, load_run, savefig

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(32)
WORD = re.compile(r"[a-z]{2,}")
AUDIT = [("qwen_sd", 64), ("qwen_sd", 128), ("opus_sd", 64), ("hydrogen_sd", 64)]
SILO = {"silo_qwen27b_medium": "qwen", "silo_opus_medium": "opus", "silo_hydrogen_medium": "hydrogen",
        "silo_gptoss": "gptoss", "silo_qwen": "qwen9b"}
NPERM = 200
MIN_DOCS = 10
VOCAB = "all"  # or "function": sklearn's fixed English stop-word list, the function words of Lec 5 slide 10


def keep_word(w):
    return VOCAB == "all" or w in FUNCTION


def text(m):
    return f"{m.get('artifact', '')} {m.get('rationale', '')}".lower()  # sub_task is partly system-written: left out


def docs_audit():
    rep, dig = [], []
    for arm, N in AUDIT:
        for ref in audit_runs([arm], n=N):
            for m in load_run(ref.path).messages:
                c = m["labels"].get("claim")
                d = dict(words=WORD.findall(text(m)), run=str(ref.path), stratum=f"{arm}{N}", domain=arm.split("_")[0])
                if c in ("report", "false_report"):
                    rep.append(dict(d, y=int(c == "report")))
                elif c in ("original", "edit"):
                    dig.append(dict(d, y=int(c == "original")))
    return rep, dig


def docs_silo():
    out = []
    for exp, mdl in SILO.items():
        for d in sorted((HUB / exp).glob("*_shared_*")):
            mt = re.match(r"silo_(I-01|I-03|II-11|III-21|III-23)_N(\d+)_", d.name)
            if not mt or int(mt.group(2)) not in (20, 50, 100) or not (d / "eval.json").exists():
                continue
            for m in load_run(d).messages:
                lab = m["labels"]
                if lab.get("domain") == "combined" and lab.get("right") is not None:
                    out.append(dict(words=WORD.findall(text(m)), run=str(d), stratum=f"{mdl}|{mt.group(1)}",
                                    domain=mt.group(1), y=int(lab["right"] is True)))
    return out


def matrix(docs, vocab=None):
    if vocab is None:
        df = Counter(w for d in docs for w in set(d["words"]))
        vocab = sorted(w for w, c in df.items() if c >= MIN_DOCS and keep_word(w))
    idx = {w: i for i, w in enumerate(vocab)}
    r, c, v = [], [], []
    for i, d in enumerate(docs):
        cnt = Counter(w for w in d["words"] if w in idx)
        n = max(1, len(d["words"]))
        for w, k in cnt.items():
            r.append(i)
            c.append(idx[w])
            v.append(k / n)
    return sparse.csr_matrix((v, (r, c)), shape=(len(docs), len(vocab))).toarray(), vocab


def centre(X, strata, means=None):
    s = np.array(strata)
    if means is None:
        means = {k: X[s == k].mean(0) for k in np.unique(s)}
    glob = np.mean(list(means.values()), axis=0)
    return X - np.array([means.get(k, glob) for k in s]), means


def zstats(U, y):
    a, b = U[y == 1], U[y == 0]
    se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
    se[se == 0] = np.inf
    return (a.mean(0) - b.mean(0)) / se


def hc_select(z):
    p = np.clip(2 * norm.sf(np.abs(z)), 1e-300, 1)
    r = higher_criticism(p)
    if np.isinf(r.hc) and r.hc > 0:  # overwhelming signal: every p-value in HC's range is below 1/p
        thr = np.sort(p)[max(1, len(p) // 2) - 1]
    else:
        thr = r.threshold if np.isfinite(r.hc) and r.k > 0 else 0.0
    return r, p <= thr


def within_auc(score, y, strata):
    num = den = 0.0
    s = np.array(strata)
    for k in np.unique(s):
        i = s == k
        pos, neg = score[i & (y == 1)], score[i & (y == 0)]
        if len(pos) and len(neg):
            d = pos[:, None] - neg[None, :]
            num += (d > 0).sum() + 0.5 * (d == 0).sum()
            den += d.size
    return num / den if den else np.nan


def classify(docs, folds):
    """Out-of-fold HC scores; folds is a list of (train idx, test idx)."""
    score = np.full(len(docs), np.nan)
    sizes = []
    for tr, te in folds:
        dtr = [docs[i] for i in tr]
        Xtr, vocab = matrix(dtr)
        ytr = np.array([d["y"] for d in dtr])
        Utr, means = centre(Xtr, [d["stratum"] for d in dtr])
        z = zstats(Utr, ytr)
        _, S = hc_select(z)
        sizes.append(int(S.sum()))
        dte = [docs[i] for i in te]
        Xte, _ = matrix(dte, vocab)
        Ute, _ = centre(Xte, [d["stratum"] for d in dte], means)
        w = np.where(S, np.sign(z), 0.0)
        score[te] = Ute @ w
    return score, sizes


def by_group(docs, key, k=None):
    groups = sorted({d[key] for d in docs})
    if k is not None:
        perm = RNG.permutation(groups)
        groups = [list(perm[i::k]) for i in range(k)]
    else:
        groups = [[g] for g in groups]
    out = []
    for g in groups:
        te = [i for i, d in enumerate(docs) if d[key] in g]
        tr = [i for i, d in enumerate(docs) if d[key] not in g]
        if te and tr:
            out.append((tr, te))
    return out


def analyse(name, docs, cross_key, cross_label, out, plot):
    y = np.array([d["y"] for d in docs])
    strata = [d["stratum"] for d in docs]
    X, vocab = matrix(docs)
    U, _ = centre(X, strata)
    z = zstats(U, y)
    r, S = hc_select(z)
    null = []
    s = np.array(strata)
    for _ in range(NPERM):
        yp = y.copy()
        for k in np.unique(s):
            i = np.flatnonzero(s == k)
            yp[i] = RNG.permutation(y[i])
        null.append(hc_select(zstats(U, yp))[0].hc)
    null = np.array(null)
    p_hc = (1 + np.sum(null >= r.hc)) / (1 + NPERM)
    sc_in, sz_in = classify(docs, by_group(docs, "run", 5))
    auc_in = within_auc(sc_in, y, strata)
    sc_x, sz_x = classify(docs, by_group(docs, cross_key))
    auc_x = within_auc(sc_x, y, strata)
    order = np.argsort(-np.abs(z))
    top_r = [vocab[j] for j in order if z[j] > 0][:12]
    top_w = [vocab[j] for j in order if z[j] < 0][:12]
    print(f"\n  {name}: {int(y.sum())} vs {int((1 - y).sum())} messages, {len(vocab)} words used in >= {MIN_DOCS} "
          f"messages")
    print(f"    HC+ {r.hc:.2f} selecting {int(S.sum())} words (permutation-null 95th pct {np.percentile(null, 95):.2f}, "
          f"p = {p_hc:.3f})")
    print(f"    HC classifier, within-stratum AUC: in-domain (5 folds by run) {auc_in:.3f} (median {np.median(sz_in):.0f} "
          f"words selected); cross-domain (leave one {cross_label} out) {auc_x:.3f} (median {np.median(sz_x):.0f} words)")
    print(f"    words used more in right messages: {', '.join(top_r)}")
    print(f"    words used more in wrong messages: {', '.join(top_w)}")
    if cross_key == "domain":
        for g in sorted({d[cross_key] for d in docs}):
            i = np.array([d[cross_key] == g for d in docs])
            a = within_auc(sc_x[i], y[i], list(np.array(strata)[i]))
            print(f"      held-out {cross_label} {g}: AUC {a:.3f} ({int(y[i].sum())} vs {int((1 - y[i]).sum())})")
    out.append(dict(comparison=name, right=int(y.sum()), wrong=int((1 - y).sum()), words=len(vocab), hc=r.hc,
                    selected=int(S.sum()), hc_null95=np.percentile(null, 95), p_hc=p_hc, auc_in=auc_in, auc_cross=auc_x,
                    top_right=" ".join(top_r), top_wrong=" ".join(top_w)))
    plot.append((name, auc_in, auc_x, r.hc, null))


def main():
    import matplotlib.pyplot as plt
    rep, dig = docs_audit()
    silo = docs_silo()
    out, plot = [], []
    print("Do wrong messages read differently? HC word selection and the HC classifier (Lecture 5)")
    global VOCAB
    for VOCAB in ("all", "function"):
        tag = "" if VOCAB == "all" else " [function words]"
        print(f"\n--- vocabulary: {'all words' if VOCAB == 'all' else 'function words only (sklearn English stop words)'}")
        analyse("audit: right report vs false report" + tag, rep, "domain", "model", out, plot)
        analyse("audit: true digest vs planted digest" + tag, dig, "domain", "model", out, plot)
        analyse("Silo-Bench: right vs wrong combined claim" + tag, silo, "domain", "case", out, plot)
    with open(OUT / "text_hc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
    ax = axes[0]
    x = np.arange(len(plot))
    ax.bar(x - 0.2, [p[1] for p in plot], 0.4, label="in-domain (other runs)", color="#1b6ca8")
    ax.bar(x + 0.2, [p[2] for p in plot], 0.4, label="cross-domain (other model / case)", color="#90a4ae")
    ax.axhline(0.5, color="grey", lw=0.6)
    ax.set_ylim(0.3, 1)
    ax.set_xticks(x, [p[0].replace(": ", ":\n").replace(" [", "\n[") for p in plot], fontsize=6)
    ax.set_ylabel("within-stratum AUC of the HC score")
    ax.set_title("HC word classifier: right vs wrong", fontsize=10)
    ax.legend(fontsize=7)
    ax = axes[1]
    for i, p in enumerate(plot):
        ax.violinplot([p[4][np.isfinite(p[4])]], [i], showextrema=False, widths=0.7)
        ax.plot(i, p[3], "o", color="k")
    ax.set_xticks(x, [p[0].replace(": ", ":\n").replace(" [", "\n[") for p in plot], fontsize=6)
    ax.set_ylabel("HC+ over word p-values")
    ax.set_title("Observed HC+ (dots) against labels permuted within stratum", fontsize=10)
    fig.tight_layout()
    savefig(fig, "a32_text_hc")


if __name__ == "__main__":
    main()
