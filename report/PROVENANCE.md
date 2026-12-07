# Report Numerical Provenance

Every number, table entry, and figure in `report/main.pdf` is reproduced deterministically from the archived run logs under `hub/runs/` with no API or LLM calls. Run all commands from the repository root after setting up the Python environment (`numpy`, `scipy`, `matplotlib`, `sklearn`, `pandas`; set `PY=.venv/bin/python`) and downloading the runs to `hub/`.

Every run's exact model identifier, sampling temperature (default `1.0`), reasoning effort, and store configuration is recorded in its `manifest.json` under `hub/runs/`.

## 1. Setup and Pooling

Pool the audit runs into one folder per experimental arm (72 shared-store runs plus 4 store-off runs = 76 total audit runs) and build the cross-task summary tables used by `boost_quality.py` and `vote_budget.py`:

```bash
mkdir -p out/report
bash scripts/data/pool_audit_runs.sh hub/runs out/pool
PYTHONPATH=src $PY scripts/analysis/crosstask.py \
  --pool out/pool \
  --silo hub/runs/silo_qwen27b_medium hub/runs/silo_qwen27b_medium_alpha0 hub/runs/silo_gptoss hub/runs/silo_qwen hub/runs/silo_opus_medium hub/runs/silo_hydrogen_medium \
  --pw hub/runs/pw_on_qwen27 hub/runs/pw_on_opus \
  --out out/report/crosstask
```

## 2. Core Audit, Lock-In, Boost Crowding, and Silo-Bench Baselines

| Paper location | What it covers | Command | Output |
|---|---|---|---|
| Sec. 1, 2.2, 2.3, App. A.2 | ScaleMAS reference figures (`85%` vs. `29%` evidence-chain correlation) and audit rebuild admission checks (`38/40` single-snippet check, `8/9` consecutive pairs, `3/80` original pairs passing, `67` admitted pairs across `1,072` snippets of `14` projects, post-`2026-07-01` cutoff, `55/67` Qwen3.8-27B vs. `23/67` gpt-oss-120b vs. `9/67` Qwen3.5-9B) | Qi et al. (2026, arXiv:2610.16120) and the audit build (`docs/data.md`, Contradiction audit; the frozen instance's manifest on the dataset) | `docs/data.md` |
| Sec. 2.1, 2.2, 3.1, App. Table 2, Table 4 | Audit arm counts (`76` runs: `72` shared, `4` store-off), unsharded vs. store-off scores (`0.13, 0.19, 0.33, 0.39` vs. `0.10, 0.25, 0.31, 0.36`), pooled audit curation | `PYTHONPATH=src $PY scripts/analysis/findings.py out/pool/* --within claim_kind --out out/report/audit_findings > out/report/audit_findings.log 2>&1` | `out/report/audit_findings/` |
| Sec. 2.1, 3.2, 3.3, Fig. 2b, App. C.1 | Exact weight replay (`2,448,403` audit weights, `0.00e+00` max error), top-5 slot share (`1.1%, 7.9%, 13.7%, 20.1%`), and matched unsigned-correction DiD pairs (`correction_pairs.csv`) | `PYTHONPATH=src $PY scripts/analysis/lock_in.py out/pool/* --out out/report/lock_in > out/report/lock_in.log 2>&1` | `out/report/lock_in/` |
| Sec. 3.2, Fig. 1b | Audit boost and decay dose--response (effective pairs `41.2, 26.6, 12.0, 8.7`, Spearman `-0.888`, $p = 0.0001$; already-found share `0.222` to `0.572`, Spearman `+0.824`, $p = 0.0007$; score `0.158` to `0.112`, $p = 0.078$; $N = 128$ `11.8` vs. `44.5`, $p = 0.048$; placebo `7.7x`) and matched Silo-Bench boost pairs (`2.0%` vs. `8.6%` wrong slots, $p = 0.0078$; score `0.832` vs. `0.816`, $p = 0.625$) | `PYTHONPATH=src $PY scripts/analysis/boost_quality.py --pool out/pool --tables out/report/crosstask --out out/report/boost_quality > out/report/boost_quality.log 2>&1` | `out/report/boost_quality.log` |
| Sec. 3.2, 4, App. Table 4 | Median message audience (`2–3` agents across $N = 16$--$128$), never-cited share (`89%–93%`), and audit digest AUC (`0.465–0.496` Qwen, `0.461` Opus, `0.491` Hydrogen) | `PYTHONPATH=src $PY scripts/analysis/vote_budget.py --tables out/report/crosstask --out out/report/vote_budget > out/report/vote_budget.log 2>&1` | `out/report/vote_budget.log` |
| Sec. 2.2, 3.1, App. Table 4 | Silo-Bench per-case accuracy (Prefix Sum `II-11` Qwen shared `1.00, 1.00, 0.68, 0.66, 0.23, 0.15` vs. `0.00` single-agent at $N = 20$; Opus `0.95–0.99`) | `PYTHONPATH=src $PY scripts/analysis/findings.py hub/runs/silo_qwen27b_medium hub/runs/silo_opus_medium hub/runs/silo_gptoss hub/runs/silo_qwen --match '^silo_(I-01\|I-03\|II-11\|III-21\|III-23)_(N[0-9]+_(shared\|none)\|n[0-9]+_single)' --within domain --by-task --out out/report/silo_findings > out/report/silo_findings.log 2>&1` | `out/report/silo_findings/` |

## 3. Spectral Structure, SgnQ Calibration, and Text Diversity

| Paper location | What it covers | Command | Output |
|---|---|---|---|
| Sec. 2.3 | Directed spectral comparison (D-SCORE mean ARI `0.176` vs. `0.102` for symmetrized SCORE on frontier runs) | `PYTHONPATH=src $PY scripts/analysis/directed_structure.py --pool out/pool --out out/report/directed_structure > out/report/directed_structure.log 2>&1` | `out/report/directed_structure.log` |
| Sec. 3.4 | Conditioned SgnQ on audit ($K = 1$ rejects `3/5` Qwen $N = 64$ runs, `0/3` Opus, `0/3` Hydrogen; smallest conditioned $p = 0.0864$) | `PYTHONPATH=src $PY scripts/analysis/residual_structure.py out/pool/qwen_sd/*N64* out/pool/opus_sd/*N64* out/pool/hydrogen_sd/*N64* --exposure --sim 300 > out/report/residual_c1.log 2>&1` | `out/report/residual_c1.log` |
| Sec. 3.4, Fig. 3a | SCORE shard ARI vs. fitted block-model $\mathrm{SNR}_K$ across `35` sharded runs (Spearman `0.794`, $p = 1.22 \times 10^{-8}$; `16/16` significant above `0.8`, `18/18` above `0.5`, `7/17` below `0.5`) | `PYTHONPATH=src $PY scripts/analysis/detectability.py out/pool/qwen_sd/* out/pool/qwen_sd4/* out/pool/qwen_sd16/* out/pool/qwen_sd32/* out/pool/opus_sd/* out/pool/hydrogen_sd/* out/pool/sonnet_sd/* out/pool/haiku_sd/* --perm 500 --out out/report/detectability.csv > out/report/detectability.log 2>&1` | `out/report/detectability.log` |
| Sec. 3.4, App. Table 4 | Mixed-SCORE on the 4-block topic design (`6` Qwen $N = 64$ runs: $\ell_1$ `0.632–0.970` vs. null `1.179–1.240`, $p = 0.001$ each; within-shared-block `88.3%–96.1%` vs. `55.1%`; purer for pure in `5/6`) | `PYTHONPATH=src $PY scripts/analysis/topic_memberships.py out/pool/qwen_topics/* --null 1000 > out/report/topic_memberships.log 2>&1` | `out/report/topic_memberships.log` |
| Sec. 3.4, App. C.1 | Eigenvalue selection on frontier runs ($\lambda_2 / \lambda_1 \in [-0.45, -0.32]$; absolute-value ordering isolates `21–27` core agents receiving `73.1%–87.5%` of citations and writing `41.3%–51.8%` of right reports with shard ARI `-0.012` to `0.020`, vs. `14.0%–44.4%` under algebraic-largest ordering) | `PYTHONPATH=src $PY scripts/analysis/agent_roles.py --pool out/pool --arms opus_sd hydrogen_sd qwen_sd --min-n 64 --out out/report/agent_roles > out/report/agent_roles.log 2>&1` | `out/report/agent_roles.log` |
| Sec. 2.3, 3.4, Fig. 4b, App. Table 4 | In/out-degree correlation (`[-0.01, +0.06]` Qwen, `-0.22` Hydrogen) and Silo-Bench Poisson vs. Bernoulli SgnQ calibration (dispersion `0.63–0.82`; size `0.000` vs. `0.04–0.05`; power `4%–9%` vs. `37%–45%`; real rejections `6/115` vs. `20/114`, `17/59` at $N \ge 50$; exposure-conditioned `I-01`/`I-03` `15/49 -> 9/49 -> 7/49`, one-sided binomial $p = 0.01$) | `PYTHONPATH=src $PY scripts/analysis/assumption_checks.py --pool out/pool --arms qwen_sd opus_sd hydrogen_sd --sim 300 --out out/report/assumptions_audit` and `PYTHONPATH=src $PY scripts/analysis/assumption_checks.py --silo hub/runs/silo_qwen27b_medium --exposure --sim 2000 --calibrate --out out/report/assumptions_silo` | `out/report/assumptions_audit/`, `out/report/assumptions_silo/` |
| Sec. 3.4, App. Table 4, C.2 | DELVE $\omega^2$ across contradiction pairs (`0.115` to `0.185` across $N = 16$--$128$; `0.158` at $\alpha = 0$) and within-snippet independence diagnostic (`-95` to `-21`) | `PYTHONPATH=src $PY scripts/analysis/text_vs_citation.py out/pool/qwen_sd/* out/pool/qwen_sd_alpha0/*N64* --out out/report/delve_d2.jsonl > out/report/delve_d2.log 2>&1` | `out/report/delve_d2.log` |

## 4. Main Verification Pass and Whole-Run Bootstrap Intervals

`report_verify.py` runs the consolidated verification suite for the paper's main tables and figures (with `III-21` excluded from all right-versus-wrong analyses, self-citations excluded in replay and cascades, and non-collinear model specifications), writing `out/report/report_verify.log` and `out/report/report_verify.json`:

```bash
PYTHONIOENCODING=utf-8 MPLCONFIGDIR=/tmp/mpl PYTHONPATH=src $PY scripts/analysis/report_verify.py > out/report/report_verify.log 2>&1
PYTHONIOENCODING=utf-8 PYTHONPATH=src $PY scripts/analysis/audit_curation_bootstrap.py 1000 > out/report/audit_curation_bootstrap.log 2>&1
PYTHONPATH=src $PY scripts/analysis/correction_did_bootstrap.py out/report/lock_in/correction_pairs.csv > out/report/correction_did_bootstrap.csv
```

These three runs produce:
- **Sec. 3.1, Fig. 1a:** Audit discovery funnel (`found`, `met`, `rep|met`, `rep|inf_met`, median steps to report).
- **Sec. 2.2, 3.2, Table 1, App. Table 3, Table 4:** Conditional-logit curation contrasts (with vs. without `III-21` in Table 3 using display-clustered SEs; main-text Table 1 Silo-Bench rows using `200`-draw whole-run bootstrap; main-text Table 1 audit rows and planted-digest contrasts using `1,000`-draw whole-run bootstrap from `scripts/analysis/audit_curation_bootstrap.py`).
- **Sec. 3.3, Table 1, Fig. 2a–b, App. Table 4:** Rank-8/rank-9 near-tie cutoffs and within-page slopes (`1,000`-draw whole-run bootstrap CIs), single-citation exposure replay (`0.06–0.37` feedback multiplier), four-clean-case Silo-Bench error origin and propagation, and `2,000`-draw whole-run bootstrap CIs for the unsigned-correction DiD (`scripts/analysis/correction_did_bootstrap.py`, reading `correction_pairs.csv` from `lock_in.py`).
- **Sec. 3.4, Fig. 3b, Fig. 4a, App. B.3, B.4, Table 4:** AngleMin $\kappa$ (`30%` revealed, `200` draws/run; also standalone in `scripts/analysis/shard_recovery.py`), SCORE with node attributes (algebraic-largest eigenvectors), five-fold dyad CV skill ladder (`latent-dist`, `latent-chain`, `DCBM-core`, Katz AUC), directed $p_1$ reciprocity with and without same-shard control, and four-clean-case Silo-Bench counterfactual signed-ranking replay.

## 5. Secondary Appendix Analyses

Each script below backs one of the secondary studies in Appendix B.2–B.5 or diagnostics in Appendix C.2:

| Paper location | What it covers | Command |
|---|---|---|
| App. B.2 | PhantomWiki unsharded cross-check (`3` runs at $N = 64$: start-family specialization, conditioned SgnQ, same-family reuse, final-answer curation) | `PYTHONPATH=src $PY scripts/analysis/pw_structure.py hub/runs/pw_on_qwen27 hub/runs/pw_on_opus --out out/report/pw_structure > out/report/pw_structure.log 2>&1` |
| App. B.3 | Lexical classification of Silo-Bench citations (`0.0%–0.9%` explicit corrections, `26%` precision, `2%` recall) and audit fixed-query signed replay (`-72.5%` to `-51.5%` oracle vs. `-4.3%` to `+5.9%` free-text) | `PYTHONIOENCODING=utf-8 PYTHONPATH=src $PY scripts/analysis/signed_citations.py` and `PYTHONIOENCODING=utf-8 PYTHONPATH=src $PY scripts/analysis/ranking_replay.py` |
| App. B.4 | Temporal network assembly (cumulative snapshots at `10%–100%` of steps) and DAG height vs. width across $N$ | `PYTHONIOENCODING=utf-8 PYTHONPATH=src $PY scripts/analysis/network_growth.py` and `PYTHONIOENCODING=utf-8 PYTHONPATH=src $PY scripts/analysis/reasoning_depth.py` |
| App. B.5 | Text Higher Criticism word selection on Silo-Bench combined claims ($\mathrm{HC}^+ = 55.7$, `61` hedging words, held-out ROC-AUC `0.64–0.65`) | `PYTHONIOENCODING=utf-8 PYTHONPATH=src $PY scripts/analysis/text_hc.py` |
| App. C.2 | Discrete per-agent Higher Criticism calibration (`Uniform(0,1)` false rejections vs. calibrated within-run permutation null) and post-hoc Benjamini--Hochberg / Benjamini--Yekutieli screen (`323` tests across `9` families) | `PYTHONIOENCODING=utf-8 PYTHONPATH=src $PY scripts/analysis/curation_hc.py` and `PYTHONIOENCODING=utf-8 PYTHONPATH=src $PY scripts/analysis/multiplicity.py` |
