# Data

How every run was made: the tasks, how messages are labelled, the setups, the models, and what's on the dataset.

## Runs

A run puts $N$ copies of one model on one task with a shared store. Time moves in steps: each step, every agent calls its model once, and the actions are applied in a random order set by the seed. The record keeps every store operation, every message with its labels, every message shown to every agent (with step and position), and every model output. That's enough to replay the store exactly and rebuild the networks without calling a model. The format is in [system.md](system.md), Section 3.

Each task labels a message when it's published: which question it's about, its domain, its claim, and whether the claim is right. These labels come from the sources the message cites, not from an LLM judge.

## Contradiction audit

Agents read software documentation and report pairs of passages that contradict each other. We plant the contradictions. The paper's version wasn't released, so we rebuilt it (`src/tasks/audit/`, run as `scalemas audit <step>`).

**Why rebuild it.** Built the paper's way, current models solve it from memory: Claude Opus 5.5 spotted the edited sentence from one passage alone in 75 of 77 pairs, and only 3 of 80 pairs passed our checks. So we changed four things:

1. Edits only go into documentation text written after the models' training data.
2. Every pair has to pass measured trials on every model we gate on, not just judges.
3. Judges come from two model families.
4. A pair only counts as found if the exact pair is reported, and false reports count against you.

**Corpus.** Documentation from the paper's 16 projects (CPython, Docker, Godot, JAX, Kubernetes, Linux, LLVM, NumPy, pandas, PyTorch, Ray, SciPy, scikit-learn, SQLAlchemy, SymPy, Transformers), pinned in early December 2026. We drop pages that disagree with the rest on purpose (changelogs, migration guides, deprecation notices, and so on) and pack paragraphs into ~1,024-token snippets. A sentence is "new" if the docs before 2026-07-01 have nothing close to it; edits only touch new sentences.

**Planting a pair.**

1. *Candidates:* two snippets that share at least two rare terms, where one has new text that the other doesn't repeat. Halves in the same file must be at least three snippets apart.
2. *Subject:* a model checks that both snippets discuss the same thing.
3. *Edit:* a model rewrites one new sentence so it contradicts the other snippet. It only touches prose (not code, tables or headings), and it swaps between equally plausible values or behaviors so the edit doesn't look wrong on its own.
4. *Mechanical checks:* the edit stays small and inside the new text, and doesn't reuse wording the other snippet has.
5. *Judges:* two Claude Opus 5.5 and two Gemini 3.8 Flash judges must all agree the edit reads naturally, can't be caught from memory, and really conflicts with the other snippet.

**Admission.** A pair is kept only if (1) the weakest model we gate on reports it in at least 8 of 10 trials when shown both snippets, (2) no gated model flags the edit from the edited snippet alone more than 20% above how often it flags the original sentence, and (3) the unedited pair isn't reported more than 20% of the time. The gated models are Haiku 5.5, Gemini 3.8 Flash, Sonnet 5 and Opus 5.5. As a separate check, shown both snippets, Qwen3.8-27B reports 55 of the 67 pairs, gpt-oss-120b 23, and Qwen3.5-9B 9, which is why Qwen3.8-27B is the open model here. Sonnet only reports 40 of 67, so we also score it on the pairs it can see.

**The instance.** 67 pairs (34 value swaps, 33 behavior changes; 41 across files, 26 within one) in 14 projects, padded to **1,072 snippets** (`audit-v1-x8`, one pair half per eight snippets). A placebo copy with nothing planted measures false reports. Both are on the dataset under `audit/frozen/`.

**How agents play.** Agents can fetch and search snippets, and can only cite a snippet after fetching it. A report gives a pair of snippets and must quote the conflicting text from both, word for word. Messages are capped at 256 tokens and runs last 250 steps, as in the paper. Every run also asks agents to publish a short digest of each snippet they read (`--audit-digest-hint`); the paper's examples show agents doing this, and without it the networks are too thin to analyse.

**Setups.** The setup decides what each agent can read. Runs are named `grid_<setup>_<model>`.

| Setup | What each agent can read |
|---|---|
| `sd` (main) | One of 8 slices. The two halves of every pair are in different slices, so pairs can only be found through the store. |
| `d` | The whole corpus |
| `off` | The whole corpus, no store (baseline) |
| `sd4`, `sd16`, `sd32` | 4, 16 or 32 slices |
| `topics` | One or two of four topic groups of projects, so each agent's mix is known |
| `sd512` | `sd` with 512-token messages |
| `sd_alpha0` | `sd` with the citation boost off |
| `sd_gamma09`, `sd_gamma10` | `sd` with weight decay 0.9 or none (default 0.98) |
| `sd_placebo` | `sd` on the placebo corpus |

Agent $a$ holds slice $a \bmod S$. Slices are dealt randomly per seed, so every slice has part of every project.

**Labels.** A message is about a pair if it cites either half, and its domain is the project. Its claim is a report (right, false, or citing an edited snippet) or a digest (carrying the planted edit or the true original). A report of the pair is right; a message that repeats the edit without reporting the pair is wrong. Scoring uses snippet indices only.

## Silo-Bench

From Zhang et al. Each agent holds one slice of the input, and the exact answer needs every slice. We use the official instances at $N$ = 2, 5, 10, 20, 50 and 100, with a shared store, with no store, and with one agent holding everything.

Six cases have every message labelled: I-01 Global Max, I-03 Distributed Vote, II-11 Prefix Sum, II-17 Diff Array, III-21 Distributed Sort and III-23 Graph Components. Each message is marked as a local fact (one slice) or a combined claim (several), and checked against the true values (`src/tasks/silo_labels.py`). Labels are stored next to each run as `labels.jsonl`.

Two cases are left out of right/wrong analyses. II-17's prompt asked for a single number when the answer is an array. III-21's task text says to split by value range while its grader wants equal-length slices by rank, so about 90% of Opus and Hydrogen agents follow the prompt and are marked wrong; pooling it would fake a curation effect (paper, Appendix A.3).

## PhantomWiki

From Gong et al. A generated wiki of 1,006 fictional people in 20 family trees, with 100 multi-hop questions (1–4 hops). Every agent gets the same questions and a different starting question. Messages are checked against the wiki's fact base. Three runs at 64 agents, used only in the cross-task results.

## Models

All models run at medium reasoning effort.

- **Qwen3.8-27B** (open weights, served with vLLM): every audit setup at $N$ = 16–128, and the full Silo-Bench sweep.
- **Frontier models** on the main audit setup: Opus 5.5 ($N$ = 32, 64), Sonnet 5 (32, 64), Haiku 5.5 (32), Gemini 4 Hydrogen (32, 64). On Silo-Bench with a shared store: Opus at $N$ = 20, 50, 100 and Hydrogen at 20, 50.
- **gpt-oss-120b and Qwen3.5-9B** on Silo-Bench as comparisons.

## The dataset

All runs are on [`scaledupmas-236/scaledupmas-runs`](https://huggingface.co/datasets/scaledupmas-236/scaledupmas-runs). `index.parquet` has one row per run; `runs/EXPERIMENT/RUN_ID/` holds each record; `audit/frozen/` holds the audit instance. Every run's exact settings are in its `manifest.json`.

**Audit** (76 runs: 72 with the store and 4 without; `scripts/data/pool_audit_runs.sh` groups runs by setup and model):

| Experiments | Model | Setups | $N$ |
|---|---|---|---|
| `grid_sd_qwen27`, `grid_d_qwen27`, `grid_off_qwen27` | Qwen3.8-27B | `sd`, `d`, `off` | 16, 32, 64, 128 |
| `loop4–7{d,sd}_qwen27`, `loop6off_qwen27`, `loop8sd_qwen27` | Qwen3.8-27B | `sd`, `d`, `off` | 64 (`loop8`: 32) |
| `grid_sd4_qwen27` … `grid_sd_placebo_qwen27` | Qwen3.8-27B | the other setups | 64 (some 128) |
| `grid_sd_opus`, `grid_sd_alpha0_opus` | Opus 5.5 | `sd`, `sd_alpha0` | 32, 64 |
| `grid_sd_sonnet`, `loop8sd_sonnet` | Sonnet 5 | `sd` | 32, 64 |
| `grid_sd_haiku` | Haiku 5.5 | `sd` | 32 |
| `grid_sd_hydrogen`, `loop9sd_hydrogen` | Gemini 4 Hydrogen | `sd` | 32, 64 |

The `loop*` runs are the first runs of these setups, kept under their original names. `loop9sd_hydrogen` was stopped once by its spending cap and resumed, so its model log has replayed calls before the new ones.

**Silo-Bench** (646 completed shared-store runs, plus no-store and single-agent baselines):

| Experiment | Model | Runs |
|---|---|---|
| `silo_qwen27b_medium` | Qwen3.8-27B | shared, none, single agent; $N$ = 2–100; up to 15 seeds |
| `silo_qwen27b_medium_alpha0` | Qwen3.8-27B, boost off | 12, matched to the main runs (I-01, I-03, II-11 at $N$ = 50, 100) |
| `silo_gptoss`, `silo_qwen` | gpt-oss-120b, Qwen3.5-9B | six cases at 3 seeds, the other 24 at 1 |
| `silo_opus_medium` | Opus 5.5 | 42, shared store |
| `silo_hydrogen_medium` | Gemini 4 Hydrogen | 14, shared store |

At $N$ = 100, Qwen3.8-27B only has I-01, I-03 and II-11 (its III-21 and III-23 runs take 5–10 hours even at $N$ = 20), and Hydrogen has no runs. Results that compare sizes or models say which cases they use.

**PhantomWiki:** `pw_on_qwen27` (store on, 2 seeds), `pw_off_qwen27` (store off, 2 seeds), `pw_on_opus` (store on, 1 seed), all at 64 agents.
