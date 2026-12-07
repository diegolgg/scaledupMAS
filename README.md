# ScaledupMAS

**Statistical Evaluation of Citation-Based Coordination in Large-Scale Multi-Agent Systems.** Diego Luca Gonzalez Gauss, Lucas Heneveld, Enrico Yao-Bate, Anthony Zhu (Harvard Statistics).

How do large swarms of LLM agents use a shared, citation-ranked message store? This repo has the code, data pipeline and analyses behind our study of [ScaleMAS](https://arxiv.org/abs/2610.16120) at up to 128 agents.

**Website:** https://diegolgg.github.io/scaledupMAS · **Runs:** [scaledupmas-236/scaledupmas-runs](https://huggingface.co/datasets/scaledupmas-236/scaledupmas-runs)

## Background

In ScaleMAS, agents don't message each other. They publish to a shared store, cite earlier messages, and search it. A search returns the top 8 messages, ranked by text match plus a citation weight that grows each time a message is cited and decays over time. The paper argues this keeps reading cost flat as the swarm grows, and that citations act as a quality signal.

The catch is that the ranking decides what agents see, and so what they can cite. We wanted to know whether that feedback loop helps or hurts. For example: do early messages lock in, do corrections end up boosting the mistakes they cite, and do citations actually track which messages are right?

## What we ran

- **Contradiction audit** (76 runs). Agents read software documentation and find planted contradictions (67 pairs in 1,072 snippets). We rebuilt the paper's benchmark so models can't solve it from memory. In the main setup, each agent can only read one of eight slices of the corpus, so agents have to share through the store.
- **Silo-Bench** (646 shared-store runs). Agents compute an exact answer from data split across them. Every message states a value we can check.
- **PhantomWiki** (3 runs). Multi-hop questions over a generated wiki, as an unsharded cross-check.

Every message is labelled right or wrong from the sources it cites, so no LLM judge is needed. Models: Qwen3.8-27B (open weights), Claude Opus 5.5, Sonnet 5 and Haiku 5.5, and Gemini 4 Hydrogen, with gpt-oss-120b and Qwen3.5-9B as extra comparisons on Silo-Bench. Details are in [docs/data.md](docs/data.md).

## Main findings

1. **Search finds the evidence; judging it is the hard part.** With 64 or more agents, search shows both halves of 88–100% of the planted contradictions to the same agent. Most misses come after that, when the agent doesn't recognise the pair.
2. **Citations favour right answers only where agents can check them.** On Silo-Bench, where agents can check claims against their own data, Qwen3.8-27B cites right messages over wrong ones; no other model does so reliably. On the audit, no model does, and the citation boost narrows search onto pairs already found without raising scores.
3. **Being shown causes citations, and corrections backfire.** Comparing messages that just made or just missed the top 8, the ones shown get cited more later; moving up one spot within the results barely matters. Because citations are unsigned, citing a wrong message to correct it makes it easier to find.
4. **Open and frontier models build different networks, and standard network tests need adapting.** Qwen's network splits along the slices agents were given; the frontier models form one dense core around the agents reporting discoveries. Off-the-shelf tests, such as SgnQ with a Poisson null or SCORE's usual eigenvector order, give wrong answers on these graphs unless their assumptions are checked.

The paper is [report/main.pdf](report/main.pdf), and the [website](https://diegolgg.github.io/scaledupMAS) summarises the findings.

<p align="center">
<img src="figures/a12_position_causal.png" width="95%" alt="Effect of being shown, and of one place higher, on later citations">
<br><em>Left: being shown at rank 8 instead of hidden at rank 9 raises the chance of a later citation, for every model. Right: one place higher within the results has little effect.</em>
</p>

## Quick start

```bash
git clone https://github.com/diegolgg/scaledupMAS && cd scaledupMAS
uv sync
.venv/bin/hf download scaledupmas-236/scaledupmas-runs --repo-type dataset --local-dir hub

# Audit results: group runs by design, then compute every measure
scripts/data/pool_audit_runs.sh hub/runs pool
PYTHONPATH=src .venv/bin/python scripts/analysis/findings.py pool/* --within claim_kind --out out/audit

# One of the analyses T1–T33 (writes a figure to figures/ and a table to out/analysis/)
PYTHONPATH=src .venv/bin/python scripts/analysis/position_causal.py

# Browse the runs locally
.venv/bin/scalemas serve hub/runs
```

No GPU or API keys are needed to reproduce the results. [report/PROVENANCE.md](report/PROVENANCE.md) lists the command behind every number in the paper, and `scripts/launch/` holds the scripts that made every run.

## Repo layout

| Path | Contents |
|---|---|
| `src/scalemas/` | The store: messages, search, ranking, and the run record |
| `src/swarm/` | The runner, model clients, and the `scalemas` CLI |
| `src/tasks/` | The tasks: contradiction audit (and how it's built), Silo-Bench, PhantomWiki |
| `src/analysis/` | Per-run measures and the statistical methods (SCORE, SgnQ, Higher Criticism, ...) |
| `scripts/analysis/` | Analyses across runs, one script per result |
| `scripts/data/` | Pooling, labelling and publishing runs; building the website's run visualizer |
| `scripts/launch/` | The scripts that launched every run |
| `report/` | The paper (`main.pdf`), its LaTeX source, and `PROVENANCE.md`, which maps every number to the command that produces it |
| `website/` | The project website |
| `docs/` | Data, the store's design, and reproduction notes |
| `tests/` | Tests (`.venv/bin/python -m pytest -q tests/`) |

## Compute and cost

Open models ran on our own NVIDIA H200 nodes with vLLM. Claude ran through the Anthropic API and Gemini through Vertex AI, each run with a spending cap. At list prices, building the audit cost about $548, a 32-agent frontier run on the audit cost about $87 (Sonnet) to $123 (Hydrogen), and the Opus Silo-Bench runs stopped at a $500 cap. All models ran at medium reasoning effort, since the default cost about ten times more without measurably better results. The analyses run on a laptop.

## Citation

```bibtex
@misc{gonzalezgauss2026scaledupmas,
  title  = {ScaledupMAS: Statistical Evaluation of Citation-Based Coordination
            in Large-Scale Multi-Agent Systems},
  author = {Gonzalez Gauss, Diego Luca and Heneveld, Lucas and Yao-Bate, Enrico and Zhu, Anthony},
  year   = {2026},
  note   = {STAT 236 final project, Harvard University},
  url    = {https://github.com/diegolgg/scaledupMAS}
}
```

Code is MIT licensed. Runs are CC BY 4.0; the documentation snippets inside them keep their projects' licenses (see the [dataset card](scripts/data/dataset_card.md)).
