# The store and the runner: code architecture

How the store (`src/scalemas/`) and the runner (`src/swarm/`) work: what the store must do (Section 1), how one step runs (Section 2), the record a run writes (Section 3), and design notes (Section 4).

## 1. Contract

**A message** is $m = (u, a, r, R)$, namely sub-task, artifact, rationale, and references. It gets the next address `Message<i>` when it is accepted and is never edited or deleted. An agent sees its address, its four fields, and up to 8 of the latest messages that cite it, whereas its author, step, labels, and weight are recorded and never shown.

**Three operations,** applied one at a time in the order the clock sets.

1. `publish(u, a, r, R)` appends a message or rejects it naming the offending reference, and a rejection changes nothing. It accepts only if every reference exists, the rationale names each one, $u$ and $a$ together are at most 1,024 tokens, there are at most 32 references, and every cited message was shown to the author at an earlier step. The paper uses 256 tokens on BrowseComp-Plus and Contradiction Audit and 1,024 on FATE and SWE-bench (its Table 6, whose columns are BrowseComp-Plus, Contradiction Audit, FATE, and SWE-bench). Here 1,024 is the default and 256 is a flag (`--max-message-tokens 256`), which every audit and PhantomWiki run sets. Publishing shows a message to its author, so an agent may cite its own message from the next step on.
2. `search(q)` returns at most $k = 8$ messages with positive relevance to $q$, ranked by $s_m + \mathrm{Rel}(q, m) / \max_{m'} \mathrm{Rel}(q, m')$ with BM25 ($k_1 = 1.5$, $b = 0.75$) as $\mathrm{Rel}$, and ties go to the earlier message.
3. `visit(ids)` returns up to $k$ messages by address, and `Message12` is the only spelling of message 12.

**Ranking.** A message starts at $s = 0$, each message that cites it moves it by $s \leftarrow s + \alpha(1 - s)$, and every step ends with $s \leftarrow \gamma s$, with $\alpha = 0.3$ and $\gamma = 0.98$.

**What must hold.**

1. The log is append-only and every reference points to an earlier message, so the citations form a directed acyclic graph.
2. A rejected publish leaves the store unchanged.
3. A read returns at most $k$ messages whatever $N$ and the size of the store.
4. Nothing an agent reads contains an author, a weight, or a label.
5. The state of the store is a function of the ordered operations, so replaying them reproduces every ranking and weight exactly.
6. A search does no work for messages that share no word with the query.
7. Every message put in front of an agent is recorded with its step and position (the matrix $E$), which changes nothing the agents see.

The reference condition (`SubstrateMode.NONE`) gives agents no store operations at all. The private store (`SubstrateMode.PRIVATE`) is the paper's ablation in its Table 2: the store is partitioned by author, so each agent searches, visits, and cites only its own messages, ranked as in a store holding nothing else, under the same prompt. With one agent it is the shared store, as the paper notes.

## 2. One step, call by call

```text
ScaleMASRunner.run()
├── resume_point(run_dir)                         with --resume only
├── _init_agents()                                ModelAgent per agent, or make_agent(i, store, seed)
├── RecordWriter(run_dir, manifest)
├── _step(t) for t = 0 .. max_steps-1, then one final round
│   ├── dropout_draw(seed, t, i), step_order(seed, t, acting)   ──► writer.step()
│   ├── task.on_step_start(t)                                   ──► writer.event()
│   ├── plans = gather(agent.act(t, final) for every acting agent)        all decide at once
│   ├── writer.output(...) for every model call;  writer.flush()
│   ├── for each agent in the drawn order, for each call in its plan:      one at a time
│   │   ├── search_datastore  ──► store.search()   ──► writer.search()  ──► store.render()
│   │   ├── visit_messages    ──► store.visit()    ──► writer.visit()   ──► store.render()
│   │   ├── publish_message   ──► store.publish()  ──► writer.publish()
│   │   ├── submit_answer     ──► store.publish(), writer.publish() if answers are published ──► writer.submit()
│   │   ├── a task tool       ──► task.call_tool() ──► writer.tool()
│   │   ├── anything else     ──► writer.invalid()
│   │   └── agent.observe(call, outcome)
│   ├── store.end_step(t)                                       weights decay
│   └── writer.end(t);  writer.flush()                          ops.jsonl last
├── task.evaluate(submissions, messages)
└── writer.finish(eval)                                         eval.json, then the manifest
```

A search, for instance, goes as follows.

1. `Datastore.search` tokenizes the query, scores by BM25 only the messages that share a word with it, asks the ranker for the best $k + r$, marks the first $k$ as shown to the agent in `_seen`, and returns a `SearchResult`.
2. `RecordWriter.search` writes one line to `ops.jsonl` and one row per shown message to `exposures.csv`, both carrying the line's `seq`.
3. For a model agent the runner renders the shown messages at once, since their lists of recent citers change later, and `observe` adds them to the conversation that the model sees at the next step, whereas a scripted agent reads `Outcome.shown`.

## 3. The run record

A run writes the directory `runs/<experiment>/<run_id>/`. Everything is appended as it happens and flushed at the end of every step, so a crash loses at most the step in progress. In every file an agent is its index $a \in \{0, \dots, N - 1\}$ (the code calls it `agent_<a>`), a message is its integer address, and steps count from 0. A run of 1,024 scripted agents over 30 steps writes 14,860 messages and 37 MB (21 MB of operations, 7.6 MB of messages, 6.3 MB of exposures, and 7 MB in all if gzipped) in about 8 seconds, and replays in about 6. With `--gzip-record` the four line files are gzipped when a run completes, the manifest says `"compressed": true`, and `load` reads either form.

1. **`manifest.json`,** what was run, written at the start and rewritten at the end.

   ```text
   schema       "scalemas.v3"
   run_id, status ("running", "completed", or "failed"), git_sha, started_utc, finished_utc, duration_s
   config       every RunConfig field (N, seed, store or none, k, token limit, budgets, ...)
   ranker       the rule and its parameters, from which replay rebuilds it
   task         benchmark, task_id, and the task's metadata (the whole truth, for the scripted world)
   agents       kind ("model" or "scripted"), and model, provider, and settings (such as effort) when model-backed
   counts       lines in each file and steps run, written at the end
   resumes      the step from which each resume restarted, if any
   ```

2. **`ops.jsonl`,** every operation in the order applied, one JSON object per line. Every line has `seq` (its line number from 0), `step`, and `op`, and an `agent` when an agent acted.

   ```text
   {"seq":0, "step":0, "op":"step", "order":[5,0,3], "dropped":[]}                     agents in the order their actions are applied
   {"seq":1, "step":0, "op":"event", "event":{...}}                                       a world event of the task, such as a source released
   {"seq":2, "step":0, "agent":5, "op":"search", "query":"...", "shown":[12,4],
      "runners_up":[9], "w":[0.3,0.0,0.0], "rel":[1.0,0.82,0.41], "matches":3}
   {"seq":3, "step":0, "agent":5, "op":"visit", "ids":["Message4","Message99"],
      "shown":[4], "missing":["Message99"]}
   {"seq":4, "step":0, "agent":0, "op":"publish", "msg":17}
   {"seq":5, "step":0, "agent":0, "op":"publish", "error":"...", "ref":"Message9"}       rejected, so nothing was written
   {"seq":6, "step":0, "agent":3, "op":"tool", "name":"fetch_doc", "args":{...}, "sources":["Doc4"]}
   {"seq":7, "step":0, "agent":3, "op":"invalid", "name":"visit_messages", "error":"..."}
   {"seq":8, "step":0, "agent":3, "op":"submit", "answer":"...", "refs":[...], "rationale":"...", "msg":18, "forced":false}
   {"seq":9, "step":0, "op":"end"}                                                        weights decayed, step complete
   ```

   In a `search` line, `shown` lists the messages returned in rank order and `runners_up` the next $r$ ($r = 8$ by default), `w` and `rel` give the weight and the normalized relevance of the shown messages and then of the runners-up, so that under the paper's rule the score is their sum, and `matches` counts the messages with positive relevance. A `visit` line lists the addresses as requested, the messages returned, and the addresses that did not resolve, or an `error` if more than $k$ were requested. A final answer published as a message is a `publish` line followed by a `submit` line naming it, and a `submit` line carries `"fallback": true` when a final turn made no `submit_answer` call and its text became the answer. The final round after the last step is an ordinary step whose `step` line carries `"final": true`. The scripted world's event is `{"kind": "release", "flips": [{"question", "old_claim", "new_claim"}, ...]}` at its flip step.

3. **`messages.jsonl`,** every accepted message in address order.

   ```text
   {"msg_id":17, "author":0, "step":0, "seq":4, "sub_task":"...", "artifact":"...", "rationale":"...",
    "refs":["Message12","Doc4"], "msg_refs":[12], "resource_refs":["Doc4"], "is_final_answer":false,
    "labels":{"question":3, "domain":1, "claim":2, "right":true}}
   ```

   `refs` is as written (deduplicated, in order), `msg_refs` the messages cited, and `resource_refs` the task sources cited. A task with questions labels with the keys `question`, `domain`, `claim`, and `right` (whether the claim was right at the message's step) and may add its own, whereas another task attaches its own keys.

4. **`exposures.csv`,** every message shown to an agent, with the header `seq,step,agent,op,pos,msg`, where `seq` is the operation's line in `ops.jsonl`, `op` is `search`, `visit`, or `publish`, and `pos` counts from 0. Its rows repeat the `shown` lists of `ops.jsonl` one message per row, together with one `publish` row giving each author its own message, so that $E$ loads without parsing the operations. It is CSV because it is the largest table, with about 8 rows per search.

5. **`outputs.jsonl`,** every model call of a model-backed agent, in the order the runner used them.

   ```text
   {"agent":3, "step":5, "call":"turn", "content":"...", "tool_calls":[{"id":"...", "name":"search_datastore",
    "arguments":{...}, "raw_arguments":"...", "parse_error":null}], "raw":[...], "usage":{...},
    "finish":"tool_use", "latency_s":2.31}
   {"agent":4, "step":5, "call":"turn", "error":"...", "error_type":"RateLimitError"}
   ```

   `call` is `turn` for a step, `summary` for a summary of the agent's earlier turns, and `final` for the final turn, and `raw` holds the provider's own blocks (such as thinking signatures), which a later call must send back. A scripted agent writes nothing here, since its actions are a function of the seed.

6. **`eval.json`,** written at the end, namely `steps`, `num_messages`, `agents` (a list by agent of its status, its counts of turns, actions, publishes, rejections, searches, and visits, and its token usage), `submissions` and `evidence_chains` (lists by agent, null where there is none), the run's token usage, and the task's `evaluation`. A task with questions puts in its evaluation the list `questions` and two lists of lists indexed by agent and question, namely `answers` (the claim each agent gave, or null) and `right` (1 if that claim is right at the last step the run reached), which is $B$.

7. **`labels.jsonl`,** written after the run, if at all, by a labeler that reads the record, such as Silo-Bench's (`tasks/silo_labels.py`, run by `scripts/data/label_silo_runs.py`), whose tasks attach no labels while they run. Each line is a `msg_id` and the labels to add to that message's own, and `load` merges them, its values first, so that relabelling replaces earlier labels while the files the run wrote stay as written.

**The matrices the analysis uses.** $A_{ij} = 1$ if $j$ is in the `msg_refs` of message $i$. $E_{ij} = 1$ if `exposures.csv` has a row with agent $a(i)$, message $j$, and a step before $t(i)$. $X_i$ counts the words of `sub_task`, `artifact`, and `rationale` under `scalemas.ranker.tokenize`, which is also what search matches. The labels are in `messages.jsonl`, with any added later in `labels.jsonl`, $B$ is in `eval.json`, and the weight of every message after every step comes from replay.

## 4. Design notes

1. **A step clock with the order drawn from the seed.** All agents decide at once and their actions are then applied one agent at a time in an order drawn from the seed, which makes a run a function of the seed and the model outputs and gives no agent a standing head start. We dropped the asynchronous schedule, whose interleaving depended on the timing of model calls, and the fixed order by index, which gave agent 0 the first word in every step.
2. **Decide, then apply.** `Agent.act` returns a whole step before any of it is applied, which is how a model acts (one call per step), so a scripted agent follows the same discipline and the store can require that a citation rest on an exposure at an earlier step. We decided against applying calls as each agent makes them, which would let agents react within a step and make the order matter more.
3. **A store without I/O, whose results are data.** The store returns ids and scores and the runner writes them, so replay drives the same store without writing, and a scripted swarm never pays for text. We decided against letting the store write the record, which would tie replay to the writer.
4. **Rendering at the moment of the operation.** A model sees a message's recent citers as they were when it searched, so the runner renders right after the operation, and only for model agents, which keeps a swarm of 1,024 scripted agents from rendering text that nobody reads.
5. **An inverted index with unchanged scores.** A search touches only the messages that share a word with the query, in the same order of floating-point operations as the earlier loop, so scores match it bit for bit. We decided against a vector library, since exact replay needs one fixed order of operations, and against caching scores, since every publish changes the number of messages and their mean length.
6. **A bounded search record.** A search records what it showed, a fixed number of runners-up with their weights and relevance, and the number of matches, so the record grows with the number of searches and not with the size of the store. We dropped the earlier full list of candidates, which was most of the record at scale, and the BM25-only top $k$, which replay with `BM25OnlyRanker` recovers.
7. **One builder per kind of line.** The writer and replay build lines with the same functions, so replay compares text and a format change is made in one place. The lines are few and flat, so no schema library is used.
8. **Resume by re-execution.** A crashed run resumes by running again from step 0 with the recorded model outputs in place of the model, checking at the step where it crashed that the record it has rewritten matches the old one byte for byte, and calling the model only where the record ends. It refuses another configuration, rule, task, or model, and it keeps the old files in `.prev/` until it has caught up, so a resume that fails in turn loses nothing. We decided against snapshots of the store and of every conversation, which would be more code whose format changes with the code. It assumes that task tools give the same answer to the same call, which holds for every task we have (BM25 over a fixed corpus, or seeded randomness).
9. **Agents as indices in the record.** The record names agent $a$ by the integer $a$ and lists per-agent fields by index, which indexes $B$ and $W$ directly and does not sort `agent_10` before `agent_2`, whereas the code keeps the name `agent_<a>`, which task adapters parse.
10. **Labels at publish.** The task labels a message when it is published and the labels are written with it, so the analysis never needs the task's code to read a run.
11. **The scripted world beside the scripted agents.** The rule of a scripted agent reads the truth of the world, so the world and the rule live together in `swarm/scripted.py`, and `tasks/` keeps the benchmarks.
12. **The Claude API as it now is.** Version `2026-10-21` rejects sampling parameters, and Claude Opus 5.5 and Sonnet 5.5 reject a forced tool and thinking budgets, so `AnthropicClient` sends no temperature, asks for the final answer with `auto` and the prompt naming `submit_answer`, and takes `effort` in place of a budget. Thinking blocks are bound to what was sent before them, so they are sent back unchanged, every call of an agent offers the same tools, and turns kept after a summary lose their thinking blocks. We decided against the API's refusal fallbacks, since they would answer with another model and the model is a condition of the experiment.
13. **One replica per GPU for open models.** `serve_vllm.sh` runs one vLLM replica on each free GPU behind one endpoint (`--data-parallel-size`), with prefix caching for the prompt every agent shares and each agent's growing conversation, bound to the node's localhost and reached through an SSH tunnel, with vLLM pinned to the version that served the pilots. We decided against tensor parallelism for models that fit on one GPU, since splitting them adds communication and no throughput, and against exposing the port, since the nodes are shared.
14. **The private store as a partition of one store.** The private store keeps one log and an index for each author, so an agent's searches count words and lengths over its own messages only, its messages gain weight only from its own citations, and another agent's address is answered as one that does not exist. Addresses stay global, so the record, replay, and the analysis are those of the shared store, with `substrate_mode` in the manifest. We decided against a separate store for each agent, which would number each agent's messages from 0 and so need a second address in the record, when all it would hide from an agent is the gaps between its own addresses.
