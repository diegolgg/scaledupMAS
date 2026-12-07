---
license: other
pretty_name: ScaleMAS swarm runs
tags:
- multi-agent
- llm-agents
- citation-networks
configs:
- config_name: default
  data_files: index.parquet
---

# ScaleMAS swarm runs

Complete records of the runs behind *ScaledupMAS: Statistical Evaluation of Citation-Based Coordination in Large-Scale Multi-Agent Systems*: swarms of 2 to 128 LLM agents working on one task through a shared, citation-ranked message store ([ScaleMAS](https://arxiv.org/abs/2610.16120)). Every message is labelled from the sources it cites (question, domain, claim, right or wrong), so the networks can be analysed without a judge.

Code and docs: https://github.com/diegolgg/scaledupMAS · Website: https://diegolgg.github.io/scaledupMAS

## Layout

1. `index.parquet`: one row per run, with `path`, `model`, `benchmark`, `task_id`, `case_id`, `num_agents`, `condition` (`shared` or `none`), `seed`, `steps`, the task's scores as `score_*`, tokens as `tokens_*`, and the `git_sha` of the code that ran it.
2. `runs/EXPERIMENT/RUN_ID/`: a run's record, namely `manifest.json` (configuration, model and settings), `eval.json` (the task's evaluation), and the gzipped `ops.jsonl` (every store operation in order), `messages.jsonl` (every message with its labels), `exposures.csv` (every message shown to every agent, with its step and position) and `outputs.jsonl` (every model call). Silo-Bench runs also have `labels.jsonl`, merged into the messages on load. The format is Section 3 of `docs/system.md` in the repository.
3. `audit/frozen/audit-v1-x8/`: the contradiction-audit instance every audit run reads, with its placebo copy and manifest.
4. `viewer/`: the files the website's run visualizer reads for each run, built by `scripts/data/build_site_runs.py`.

## Use

```bash
pip install -e .            # in a clone of the repository
hf download scaledupmas-236/scaledupmas-runs --repo-type dataset --local-dir hub \
  --include "index.parquet" --include "runs/grid_sd_*/*"
```

```python
import pandas as pd
from scalemas.record import load, replay

runs = pd.read_parquet("hub/index.parquet")
rec = load("hub/runs/silo_gptoss/silo_I-01_N20_shared_scalemas_s0")   # messages, exposures, operations, outputs, evaluation
assert replay(rec.path).exact                                         # every ranking and weight, recomputed from the record
```

## Experiments

Each experiment is described in `docs/data.md`, Section 6, of the repository, and the script that made it in `scripts/launch/`.

1. **Contradiction audit**: `grid_<design>_<model>` and the same designs under their original names `loop4*` to `loop9*`. Agents report planted contradictions in software documentation (67 pairs in 1,072 snippets of 14 projects), under designs that fix what each agent can read. Models: Qwen3.8-27B, Claude Opus 5.5, Sonnet 5 and Haiku 5.5, and Gemini 4 Hydrogen, at medium reasoning effort.
2. **Silo-Bench** (Zhang et al.): `silo_qwen27b_medium`, `silo_qwen27b_medium_alpha0`, `silo_gptoss`, `silo_qwen`, `silo_opus_medium` and `silo_hydrogen_medium`, at N = 2 to 100 with a shared store, no store, and one agent holding the whole instance. Six cases have every message labelled. Case II-17's prompt asks for a scalar where the answer is an array, so its success is an artifact, and III-21's task text and scoring disagree on how the output is split.
3. **PhantomWiki** (Gong et al., MIT): `pw_on_qwen27`, `pw_off_qwen27` and `pw_on_opus`, 64 agents on 100 multi-hop questions over a generated fictional wiki.

## Licenses

The run records are released under CC BY 4.0. The audit instance and the audit runs contain snippets of the documentation of open-source projects, some edited to plant contradictions, and each snippet stays under its project's documentation license: BSD-3-Clause (NumPy, pandas, PyTorch, SciPy, scikit-learn, SymPy), MIT (SQLAlchemy), Apache-2.0 (Docker, JAX, Ray, Transformers), Apache-2.0 WITH LLVM-exception (LLVM), PSF-2.0 (CPython), CC-BY-3.0 (Godot), CC-BY-4.0 (Kubernetes) and GPL-2.0-only (Linux). `audit/frozen/audit-v1-x8/manifest.json` records the commit of every project. Silo-Bench instances and PhantomWiki are under their own licenses.

## Citation

See `CITATION.cff` in the repository.
