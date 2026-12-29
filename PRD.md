# PRD: Single-Agent vs Multi-Agent Comparison on HotpotQA

**Project:** `single-agent-vs-multiple-agent`  
**Version:** 1.0  
**Status:** Draft  
**Last updated:** 2026-12-28

---

## 1. Executive Summary

This project benchmarks two LLM-based question-answering architectures on [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), a multi-hop QA dataset from Hugging Face. We compare a **single-agent** pipeline (one model handles retrieval, reasoning, and answering) against a **multi-agent** pipeline built as a **custom workflow of sub-agents**, coordinated by a **code-based supervisor** (not an LLM orchestrator).

The primary research question:

> For multi-hop QA, does splitting work across multiple agents — each seeing only task-relevant context — improve answer quality and reduce hallucination — and if so, at what cost in latency and tokens?

This repo tests **one** reason to use multiple agents: **Point 1, scoped context** (§2.1). The final report (`report/report.md`) may also name other reasons to use multi-agent (§2.6) and reasons to keep a single agent (§2.7). The numbers only speak to Point 1, and to delay and cost on this small task (§9.5).

See **§2 What We Want to Prove** for the full hypothesis, expected outcomes, and proof criteria.

We measure three dimensions on every run. Quality tests Point 1. **Delay and token cost are the trade-off**: more agents mean more round-trips and more tokens, so the final report must say whether that penalty is worth the quality gain (§2.3, §9.5).

| Dimension | Question |
|---|---|
| **Quality** | Which architecture produces more correct answers? |
| **Delay** | How much slower is multi-agent, and where does the time go? |
| **Token cost** | How much more does multi-agent spend, and what does each correct answer cost? |

---

## 2. What We Want to Prove

### 2.1 Core Hypothesis — Point 1: Scoped Context

This repo tries to prove **one** claim:

> **Point 1.** Irrelevant material that stays in the prompt becomes noise and interferes with the decision. Split the job so each stage sees only the context required for its own task. The coordinator then uses each stage's short result, not the raw inputs that stage read.

Why this shows up in a single agent: the model has no separate memory. Everything it has been shown — every paragraph, every earlier tool result — is still in the next call unless something outside the model removes it. Deciding what can be safely dropped, or summarizing the trace and keeping only the summary, is its own policy and spends extra tokens. A sub-agent can do the wide read and return a filtered result (for example, the ten places auth is checked, not fifty files of source). The lead reasons over that result only.

**What this benchmark actually runs** is a small, fixed version of that idea. It is not a 200-file sweep, not a context window filling up, and not a transcript that grows across dozens of tool calls. HotpotQA distractor gives every question **10 paragraphs** (2 gold, 8 distractors). The single agent is handed all 10 up front, in 1–3 turns. The multi-agent arm narrows context between stages:

| Architecture | Context exposure |
|---|---|
| **Single-agent** | All 10 paragraphs in every LLM call — retrieval, reasoning, and answering share the same noisy context |
| **Multi-agent** | Code supervisor runs a fixed workflow; retriever sees all 10 and returns top-k indices → reasoner sees those paragraphs only → verifier sees the answer + cited sentences only |

The retriever is the sub-agent that "reads everything and returns the hits." The supervisor drops the other paragraphs before the reasoner is called, so those distractors never enter the reasoner's prompt. That filter is the mechanism under test — not conversation compaction inside one agent.

We measure whether that noise reduction improves answer quality, hallucination, and citation, and what extra latency and tokens the split costs (§2.2–§2.4).

### 2.2 Expected Outcomes (if hypothesis holds)

| Claim | Rationale | How we measure it |
|---|---|---|
| **Less hallucination** | Focused context reduces inventing facts not grounded in provided paragraphs | Trace audit: flag answers citing sentences/entities absent from context; hallucination rate = flagged / total |
| **Fewer mis-citations** | Each agent cites only from its scoped context, reducing wrong-paragraph attribution | Supporting Facts EM/F1 vs gold `supporting_facts`; paragraph index accuracy in agent traces |
| **Higher accuracy** | Less noise → more reliable multi-hop reasoning, especially on bridge questions | Answer EM and F1 overall; breakdown by `type` (`bridge`, `comparison`) and `level` (`easy`, `medium`, `hard`) |

### 2.3 Trade-off We Will Evaluate: Delay and Cost

More agents means more LLM round-trips and more tokens. The split has to buy something. We **will evaluate delay and cost on every run**, for both architectures, on the same questions. The final report (`report/report.md`, §9.5) **must explain** those numbers in prose: what the penalty is, where it comes from, and whether the Point 1 gains pay for it. Per-run numbers are generated first as `results/{run_id}/comparison.md`.

| Trade-off | What we evaluate | What the final report must explain |
|---|---|---|
| **Delay** | End-to-end latency (mean, p50, p95); per-stage time (retrieve, reason, verify); orchestration overhead (wall-clock outside LLM calls) | How much slower multi-agent is, where the time goes, and the latency ratio (multi-agent p95 / single-agent p95). Expected direction: slower, because of extra LLM rounds (H4, about ≥2×). |
| **Cost** | Input and output tokens per question; LLM call count; estimated USD from `configs/pricing.yaml` | How much more multi-agent spends, which stage spends the tokens, cost per correct answer, and EM per 1k tokens. Expected direction: higher, because each stage sends its own prompt (H5, about ≥1.5× tokens). |

The explanation is required either way. If quality improves, the report says whether the gain is worth the extra delay and cost (§2.4). If it does not, the report says the split still costs more and runs slower, so prefer the single agent for this task (§2.5).

This evaluation is delay and token cost only. Supervisor time is included as orchestration overhead. Design effort, and new failure modes introduced by the split, are not scored.

### 2.4 Proof Criteria

We consider the core hypothesis **supported** if multi-agent shows meaningful improvement on **at least two of**:

1. **Answer EM / F1** — higher overall, or specifically on `hard` / `bridge` subsets
2. **Lower hallucination rate** — fewer unsupported claims in audited traces
3. **Fewer mis-citations** — higher Supporting Facts EM/F1 (enabled in v1.1)

And we publish a clear verdict on **whether the gain is worth it**, using:

- **Cost per correct answer** = total cost / number of EM-correct answers
- **Latency ratio** = multi-agent p95 / single-agent p95
- **Quality-per-1k-tokens** = EM / (total_tokens / 1000)

### 2.5 Null Hypothesis

> Multi-agent context splitting does **not** materially improve answer quality over a well-prompted single agent, but still costs more and runs slower.

If results match the null hypothesis, the conclusion is: **prefer single-agent** for this task unless other factors (debuggability, modularity) matter.

**Fair, good prompts.** The single-agent baseline must be well prompted: guided steps, constraints, and a strict output format. A weak single-agent prompt would make a multi-agent win meaningless. Both arms get good, task-fit prompts. The only planned prompt difference is context scope (Point 1, §2.1). If multi-agent still wins on quality after that, the result can be read as evidence for scoped context. If it does not, prefer the single agent (§2.5).

### 2.6 Other Reasons to Use Multi-Agent — Named, Not Tested

Point 1 is not the only reason a multi-agent system can be better. The final report may say so in a few sentences, then state that **this test repo only tries to prove Point 1**. The table below is that scope note. None of these rows are hypotheses, and none of them should be read off the HotpotQA numbers.

| # | Other situation where multi-agent can help | Why this repo does not prove it |
|---|---|---|
| 2 | Independent jobs run in parallel and cut wall-clock time | The workflow is sequential (retrieve → reason → verify). Each step needs the previous result. The expected latency result is slower, not faster (§2.3). |
| 3 | A reviewer with a fresh context catches blind spots the writer missed | The verifier does see a narrower payload, but any gain is confounded with the retriever filter. v1 does not ablate verifier-on vs verifier-off, so it is not a separate claim. |
| 4 | Different jobs can use different tools, permissions, or models | Every sub-agent uses the same base model, temperature, and output cap (§7.2.6). There are no tools and no permission boundaries. |
| 5 | A sub-agent can keep working in the background without blocking other jobs | The supervisor is a synchronous state machine. Latency is end-to-end per question. |
| 6 | A failed stage can be checked on its own. Each sub-agent has its own prompt and a narrow input and output, so a wrong answer can be traced to retrieve, reason, or verify instead of one shared transcript. | v1 logs per-stage traces (§7.2.5, §8.2). It does not unit-test the sub-agents, and it does not score how fast a failure is diagnosed. §2.5 names debuggability only as a reason someone might still keep the split when quality does not improve. |
| 7 | The next step is not known until runtime. One input needs one sub-agent, another input needs a different sub-agent, and some inputs need more than one. A fixed pipeline would still run the steps that input does not need. | Every HotpotQA question uses the same order: retrieve, then reason, then verify. v1 rejects an LLM router and an LLM supervisor (§7.2.1). The sub-agents are workflow stages the code calls. They are not tools a parent model chooses. |

**Note for the final report — three claimed benefits of a split.** Splitting one agent into smaller sub-agents is often said to help in three ways: a smaller context, easier debugging, and a parallel run. Section 9.5 may name all three. Only the smaller context is a result this repo measures.

| Claimed benefit | Status in this repo | What the report may say |
|---|---|---|
| **Smaller context** | Tested. This is Point 1 (§2.1). | Use the quality numbers, and the delay and cost of the split (§2.2–§2.4). |
| **Easier debug** | Named, not tested. Row 6. | Each stage has its own prompt and a logged input and output, so a bad answer can be traced to one stage. This repo does not score how fast a failure is diagnosed. |
| **Parallel run** | Named, not tested. Row 2. | The retriever, reasoner, and verifier run one after another, because each step needs the previous result. The latency numbers are not a parallel speedup. |

**Note for the final report — dynamic orchestrator.** Use a parent model as orchestrator when the steps depend on the input. The parent holds each sub-agent as a tool and chooses which one to call, including calling more than one for the same input. A billing sub-agent and a security sub-agent are an example: a refund ticket and a broken-token ticket should not both walk through the same three steps. That arrangement is still multi-agent. This repo does not use it. Every HotpotQA question follows the same three stages, so the coordinator is code and the path does not change per question (§7.2.1). The report may name this pattern as a reason to use an LLM orchestrator on some other task. The HotpotQA numbers do not test it (row 7).

### 2.7 When to Keep a Single Agent

These are reasons to stay with one agent. The final report names all four in a short note (§9.5). Only two of them are things this benchmark's numbers can speak to. They are not extra hypotheses beyond H4–H6 and §2.5.

| # | Keep a single agent when | What this repo does with it |
|---|---|---|
| 1 | **The steps are tightly linked.** Each step depends on the last (debugging, step-by-step refactoring, most coding). Handing work between agents loses the subtle context that matters. | **Name only.** Retrieve → reason → verify is tightly linked, and a short handoff can drop a fact the next stage needed. Debugging and refactoring are not this dataset. A HotpotQA win or loss does not prove this rule. |
| 2 | **The task is small.** If it fits easily in one context, splitting it only adds overhead. | **The numbers speak to this.** Ten paragraphs fit in one prompt. On `easy` questions, the report uses H6 plus the delay and cost verdict (§2.3): did the split only add overhead? If `hard` / `bridge` still improves, fitting in one context was not enough — the 8 distractors were still noise. |
| 3 | **Consistency matters.** Several agents editing the same files or making design choices separately will conflict and drift. | **Name only.** These agents do not edit shared files or make design choices in parallel. The supervisor is code, so routing does not drift. |
| 4 | **Coordination costs more than the work.** Each new agent starts from nothing and has to rebuild context you already have. Briefs lose information, and summaries can hide mistakes. | **The cost half, yes.** Each stage starts a new prompt and re-sends the question plus its slice. That extra delay and those extra tokens are §2.3. A brief that hid a mistake is not its own metric. It shows up only if the answer gets worse. |

The report's "prefer the single agent" sentence stays §2.5: quality did not move enough to pay for the extra delay and cost, especially on easy questions. That is the evidence for rows 2 and 4. Rows 1 and 3 are the wider rule, not results of this run.

---

## 3. Background & Motivation

HotpotQA requires finding and reasoning over **multiple supporting documents** to answer a question. Examples include bridge questions ("What government position was held by the woman who portrayed Corliss Archer in the film Kiss and Tell?") and comparison questions ("Were Scott Derrickson and Ed Wood of the same nationality?").

Multi-hop QA is a natural fit for agentic systems:

- A **single agent** can use a ReAct-style loop: read context → reason → answer.
- A **multi-agent** system uses a **custom workflow of sub-agents** (retriever, reasoner, verifier) coordinated by a **code-based supervisor** that filters context between steps.

Agent frameworks (Cursor, LangGraph, AutoGen, etc.) increasingly promote multi-agent patterns, but the trade-offs are rarely quantified on a standard benchmark. This repo provides a reproducible, metric-driven comparison.

---

## 4. Goals

### 4.1 Primary Goals

1. **Implement** a single-agent and a multi-agent HotpotQA solver using the same base LLM and prompt budget constraints.
2. **Prove or disprove** the context-isolation hypothesis in §2 (accuracy, hallucination, mis-citation) and **evaluate the delay and cost trade-off** on the same runs (§2.3).
3. **Evaluate** both architectures on a fixed HotpotQA subset with identical preprocessing.
4. **Explain in the final report** (`report/report.md`) the quality result and the delay and cost penalty: how much slower, how much more expensive, where the time and tokens go, and whether the split is worth it (§9.5).
5. **Publish** reproducible experiment configs, logs, and result artifacts.

### 4.2 Secondary Goals

- Break down results by question `type` (`bridge` vs `comparison`) and `level` (`easy`, `medium`, `hard`).
- Track per-stage latency in the multi-agent pipeline (retrieval vs reasoning vs synthesis).
- Support multiple LLM backends (first run: `gpt-6.1-terra`; later a cheaper model such as `gpt-6-luna`) with per-model cost tables.
- Export results in a format suitable for charts / notebooks.

### 4.3 Non-Goals (v1)

- Training or fine-tuning models on HotpotQA.
- Fullwiki setting with live Wikipedia retrieval (v1 uses **distractor** setting only; see §6.2).
- Supporting-facts prediction as a primary metric (optional stretch goal).
- Production deployment, UI, or real-time serving.
- Human evaluation beyond automated metrics.

---

## 5. Users & Stakeholders

| Stakeholder | Need |
|---|---|
| **ML / AI engineer** | Runnable benchmark scripts, clear configs, comparable logs |
| **Researcher** | Reproducible numbers, ablation-friendly design |
| **Product / platform team** | Evidence for when multi-agent is worth the overhead |
| **Future contributors** | PRD + README + typed experiment outputs |

---

## 6. Dataset

### 6.1 Source

```python
from datasets import load_dataset

ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
# splits: train (90,447), validation (7,405)
```

Hugging Face: [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa)

### 6.2 Configuration: Distractor (v1)

Use the **distractor** config for v1 because:

- Each example ships with **10 paragraphs** (2 gold + 8 distractors) — no external retrieval infra needed.
- Context is self-contained, making agent comparison fair and cheap to run.
- Official validation labels are available for scoring.

**Fullwiki** (retrieve from entire Wikipedia) is deferred to v2.

### 6.3 Schema (per example)

| Field | Type | Description |
|---|---|---|
| `id` | string | Unique example ID |
| `question` | string | Multi-hop question |
| `answer` | string | Gold short answer |
| `type` | string | `bridge` or `comparison` |
| `level` | string | `easy`, `medium`, or `hard` |
| `context` | list | 10 `{title, sentences[]}` paragraphs |
| `supporting_facts` | list | Gold supporting `(title, sent_id)` pairs |

### 6.4 Evaluation Subset

To control cost, this project does **not** run the full 7,405 validation questions.

| Phase | Split | Size | Purpose |
|---|---|---|---|
| **Dev / smoke** | `validation` | 50 | Fast iteration, CI |
| **Report run** | `validation` | 1,000 | Final comparison for `report/report.md` |

The full 7,405 validation split stays out of scope for v1. The report must say the numbers come from a fixed 1,000-question sample, not from the full validation set.

Subset selection must be **deterministic** (fixed seed, saved ID files) so both architectures run on identical questions. Shuffle the 7,405 validation IDs with seed 42. The 50 smoke IDs are the first 50 of the same shuffled 1,000.

### 6.5 Context Formatting

Convert each example's `context` into a single prompt block:

```
[0] Title A
Sentence 1. Sentence 2. ...

[1] Title B
...
```

Paragraph indices are stable within an example and referenced by agents during reasoning.

---

## 7. Architectures

Both architectures MUST use the **same base model**, **same temperature**, and **same max output tokens** unless running an explicit ablation.

**First-run model.** v1 starts with `gpt-6.1-terra` (`configs/experiment.yaml`). GPT-4o is scheduled to shut down on 2027-01-14. Current Claude Sonnet models reject `temperature`. Terra is a current capable model that still accepts `temperature: 0` when `reasoning_effort` is `none`. Shared call settings: `temperature: 0`, `reasoning_effort: none`, `max_output_tokens: 1024`. A later second-model run may use a cheaper model such as `gpt-6-luna` for H7 and the cost comparison (§11.2, §14).

### 7.1 Single-Agent Baseline

One LLM agent receives the question + all 10 context paragraphs and produces a final answer.

**Flow:**

```
Question + Context → [Single Agent: read → reason → answer] → Final Answer
```

**Design choices:**

- ReAct or chain-of-thought prompting encouraged.
- The single-agent prompt must be a strong baseline: role, guided steps (`read → reason → answer`), constraints, and `FINAL ANSWER: ...`. A thin “answer this” prompt is not enough (§2.5).
- Agent may cite paragraph indices in reasoning (not scored in v1).
- Hard cap on LLM round-trips: **1–3 turns** (configurable).
- No sub-agent delegation.
- This run has no tools, so the prompt does not include tool-calling steps.

### 7.2 Multi-Agent Architecture: Custom Workflow + Sub-Agents + Code Supervisor

The multi-agent arm uses a **fixed custom workflow** of **specialized sub-agents**, coordinated by a **code-based supervisor** (`orchestrator.py`). The supervisor is plain Python — it does **not** make LLM calls and does **not** see or reason over paragraph content. It only manages state, filters context, invokes sub-agents in order, and logs metrics.

#### 7.2.1 Pattern Decision

| Pattern | v1 decision | Rationale |
|---|---|---|
| **Custom workflow** | **Adopt** | HotpotQA has a natural fixed pipeline (select → reason → verify); reproducible and easy to benchmark per-stage |
| **Sub-agents** | **Adopt** | Separate LLM calls per stage enable different prompt payloads per task |
| **Code-based supervisor** | **Adopt** | Enforces context isolation policy (§2.1); no extra LLM tokens; deterministic routing |
| **Handoff** | **Partial** | Verifier → reasoner retry only, max 1 (§7.2.8). The supervisor keeps control |
| **Router (LLM)** | **Reject** | Non-deterministic; adds LLM calls that confound quality vs cost comparison. A dynamic router is the right tool when the next step depends on the input (§2.6 row 7). HotpotQA does not. |
| **Skills (single agent)** | **Reject** | One shared context window; does not test context-isolation hypothesis |
| **LLM supervisor** | **Reject** | Would see full context and add token overhead; undermines §2.1. Calling sub-agents as tools of a parent model is still multi-agent (§2.6 note). v1 keeps that parent as code. |

> **Context isolation is enforced by supervisor policy, not by the pattern name.** Sub-agents make isolation *possible*; the code supervisor makes it *real* by building a scoped payload for each sub-agent call.

#### 7.2.2 Workflow Topology

The supervisor is the main coordinator. It does not call an LLM. Each box shows who acts and what context that step is allowed to see. The only branch is one retry.

**Sequential, not parallel.** The retriever, reasoner, and verifier run one after another on each question. The reasoner needs the retriever's top-k indices, and the verifier needs the reasoner's answer and citations, so these sub-agents have no independent work to run at the same time. The retry is sequential too: the reasoner runs again only after the verifier returns `fail`. Running different questions at the same time is a separate eval choice (§14) and does not make the sub-agents parallel.

```mermaid
flowchart TD
  in["HotpotQA example<br/>question + 10 paragraphs<br/>2 gold, 8 distractors"]
  s1["Supervisor · no LLM<br/>hold the example in state"]
  retriever["Retriever · LLM<br/>sees question + all 10<br/>returns top-k indices"]
  s2["Supervisor · no LLM<br/>drop every paragraph outside top-k"]
  reasoner["Reasoner · LLM<br/>sees question + top-k only<br/>returns answer + citations"]
  s3["Supervisor · no LLM<br/>keep the answer and cited sentences only"]
  verifier["Verifier · LLM<br/>sees question + answer + cited sentences<br/>returns pass or fail"]
  gate{"Supervisor · no LLM<br/>verifier result"}
  retry["Supervisor · no LLM<br/>pass verifier feedback to the reasoner<br/>one retry only"]
  done["Supervisor · no LLM<br/>parse FINAL ANSWER and write the trace"]

  in --> s1 --> retriever --> s2 --> reasoner --> s3 --> verifier --> gate
  gate -->|pass| done
  gate -->|fail, first time| retry --> reasoner
  gate -->|fail after the retry| done
```

**Workflow steps (deterministic):**

| Step | Actor | Action |
|---|---|---|
| 1 | Supervisor | Load question + 10 paragraphs; initialize run state |
| 2 | Retriever sub-agent | Rank paragraphs; return top-k indices + brief rationale |
| 3 | Supervisor | Filter context to top-k paragraphs only; pass to reasoner |
| 4 | Reasoner sub-agent | Multi-hop reasoning; return candidate answer + cited paragraph/sentence indices |
| 5 | Supervisor | Build verifier payload: question + answer + cited facts only (no full paragraphs) |
| 6 | Verifier sub-agent | Validate grounding and consistency; return `pass` or `fail` + feedback |
| 7a | Supervisor (pass) | Emit final answer; write traces |
| 7b | Supervisor (fail) | Hand off feedback to reasoner — **one retry only** (step 4 repeat) |
| 8 | Supervisor | Emit final answer (or best attempt after retry); write traces |

#### 7.2.3 Sub-Agent Roles

| Sub-agent | LLM? | Responsibility |
|---|---|---|
| **Retriever** | Yes | Select top-k relevant paragraphs from the 10 provided |
| **Reasoner** | Yes | Perform multi-hop reasoning over supervisor-filtered paragraphs |
| **Verifier** | Yes | Check answer is grounded in cited facts; flag unsupported claims |
| **Supervisor** | **No** | Run workflow, filter context between steps, enforce `max_rounds`, aggregate metrics |

#### 7.2.4 Context Isolation Policy

The supervisor builds a **different prompt payload** for each sub-agent. This is the core mechanism behind §2.1.

| Sub-agent | Sees | Does NOT see |
|---|---|---|
| **Retriever** | Question + all 10 paragraphs (titles + sentences) | Other agents' reasoning traces |
| **Reasoner** | Question + top-k paragraphs selected by retriever. On the one retry, also the handoff payload in §7.2.8 | The other (10−k) distractor paragraphs; verifier feedback on the first pass |
| **Verifier** | Question + candidate answer + cited facts (indexed sentences) | Full paragraph bodies beyond cited sentences |

Supervisor pseudocode:

```python
# Step 2 — retriever gets everything (must search across all 10)
retriever_input = {"question": q, "paragraphs": all_10}

# Step 3 — supervisor filters before reasoner call
selected = retriever_output["top_k_indices"]
reasoner_input = {"question": q, "paragraphs": [all_10[i] for i in selected]}

# Step 5 — supervisor strips down for verifier
verifier_input = {
    "question": q,
    "answer": reasoner_output["answer"],
    "cited_facts": reasoner_output["citations"],  # title + sentence only
}
```

#### 7.2.5 Supervisor Responsibilities

| Responsibility | Implementation |
|---|---|
| Run fixed workflow | State machine: `retrieve → reason → verify → [retry?] → done` |
| Filter context | Build per-agent payloads per §7.2.4 |
| Enforce turn limits | `max_rounds` default 6, `max_retries` 1, and `max_total_tokens` per question (§7.2.7) |
| Handle handoff | On verifier fail, re-call the reasoner once with the retry payload in §7.2.8. Do not re-run the retriever |
| Stop if the retry repeats the same issue | Compare verifier issue codes. Same issue → stop and emit the best attempt (§7.2.7) |
| Log metrics | Per-step latency, input/output tokens, LLM call count, stop reason |
| Emit final answer | Parse `FINAL ANSWER: ...`. If the loop stopped on a fail, a repeated issue, or the token budget, mark the trace `incomplete` |

#### 7.2.6 Constraints (Fairness)

- Multi-agent system gets the **same raw context** as single-agent (no extra documents).
- Context isolation is **supervisor-enforced** — sub-agents never receive paragraphs outside their scoped payload.
- Supervisor adds **zero LLM tokens**; its wall-clock time is logged as orchestration overhead.
- Total LLM calls capped at `max_rounds` (default: 6).
- Per-question token budget capped at `max_total_tokens`. The supervisor checks it before every LLM call (§7.2.7).
- All sub-agents use the **same base model** as the single-agent baseline. The model does not change mid-question.
- Both arms use **good prompts**. Each prompt has a role, guided steps, constraints, and a parseable output. The single agent is not given a weaker prompt to help multi-agent win.
- Prompt quality is held fair. Multi-agent prompts are narrower because each stage sees scoped context. That scope difference is the mechanism under test, not a hidden prompt handicap.
- Few-shot examples are optional. If used, add the same kind of examples to both answering prompts, keep them short, and do not take them from the eval subset.

#### 7.2.7 Loop Control: Retry, Same-Issue Stop, Token Budget

The supervisor decides when a question is done. That decision is code. It does not call a model to plan, verify, or merge, and it does not start the pipeline over.

**One pass, then at most one gap-fix.**

```text
retriever sees all 10 → supervisor drops the rest
reasoner sees question + top-k → answer + citations
verifier sees question + answer + cited sentences → pass/fail + issue

if pass: emit FINAL ANSWER and stop

# gap-fix, once: same top-k, plus the verifier feedback
# the retriever is not called again
reasoner runs again (prompts/reasoner_retry.txt)
verifier runs again
emit the latest FINAL ANSWER
if still failing: mark the trace incomplete (best attempt)
```

**Same-issue stop.** The verifier's criteria do not use the gold answer. It returns `pass` or `fail` plus a short issue code: `unsupported_claim` or `citation_not_in_payload`. If the second fail uses the same issue code as the first, the supervisor logs `same_issue` and stops. Another identical reasoner call is not allowed. If the issue code changed but the check still fails, it also stops, because `max_retries` is 1, and logs `still_failing`.

**Caps, checked before each LLM call** (`configs/multi_agent.yaml`):

| Cap | What it stops |
|---|---|
| `max_output_tokens` | Per call. Same value as the single agent, so one stage cannot write an unbounded completion |
| `max_total_tokens` | Per question. Running sum of input + output. If the next call would cross it, skip that call, emit the best answer so far, and log `budget_stop` |
| `max_rounds` | Hard cap on LLM calls, default 6, including the retry |
| `max_retries` | The reasoner may be repeated once. Default 1 |

`top_k` stays the context cap: the reasoner never receives all 10 paragraphs. Tokens are still logged when a cap stops the run. The cap bounds the question. It does not hide the cost.

#### 7.2.8 Handoff Retry Architecture

This is the only handoff. It is a payload the supervisor builds, not a transfer of control. The verifier does not call the reasoner. The reasoner does not call the verifier. On `fail`, and only while `retries_used` is 0, the supervisor calls the reasoner again with `prompts/reasoner_retry.txt`. The retriever is not called again. The same top-k paragraphs stay in scope. Stop rules stay in §7.2.7.

```mermaid
flowchart LR
  v1["Verifier · fail<br/>issue code + feedback"]
  sup["Supervisor · no LLM<br/>build the retry payload<br/>keep the same top-k"]
  r2["Reasoner · LLM<br/>question + top-k<br/>+ prior answer<br/>+ verifier feedback"]
  sup2["Supervisor · no LLM<br/>rebuild the verifier payload<br/>from the new answer"]
  v2["Verifier · LLM<br/>fresh check of the new answer"]
  stop["Supervisor · no LLM<br/>pass, same_issue,<br/>still_failing, or a cap"]

  v1 --> sup --> r2 --> sup2 --> v2 --> stop
```

**Retry payload.** The second reasoner call receives this and nothing wider:

| Field | Source | Why it is included |
|---|---|---|
| `question` | Run state | Unchanged from the first pass |
| `paragraphs` | First retriever's top-k | Same paragraphs. Distractors stay dropped |
| `prior_answer` | First reasoner output | The answer that failed the check |
| `prior_citations` | First reasoner output | The sentences that failed the check |
| `issue_code` | Verifier | `unsupported_claim` or `citation_not_in_payload` |
| `feedback` | Verifier | Short note the reasoner can act on |

Left out of that payload: the other (10−k) paragraphs, the retriever's rationale, the gold answer, and any verifier text beyond `issue_code` and `feedback`.

**Return path.** The reasoner returns a new answer and new citations. The supervisor then builds the verifier input the same way as §7.2.4: question, new answer, newly cited sentences. The second verifier call does not see the first fail. It checks the new answer on its own.

**Stop.** The supervisor always stops after that second verifier call. `pass` emits the new answer. A second `fail` with the same issue code logs `same_issue`. A second `fail` with a different issue code logs `still_failing`. Either fail emits the latest answer and marks the trace `incomplete`. If the next call would cross `max_total_tokens` or `max_rounds`, the supervisor skips it, logs `budget_stop` or the round cap, and emits the best answer so far.

**Trace.** Log one handoff event per retry: `from=verifier`, `to=reasoner`, `attempt=2`, `issue_code`, input and output tokens, and latency. That event is the handoff timestamp in §8.2.

### 7.3 Shared Infrastructure

| Component | Requirement |
|---|---|
| LLM client | Unified wrapper with token counting hooks |
| Prompt templates | Versioned in `prompts/` |
| Config | YAML/JSON per experiment run |
| Logging | Structured JSONL per question |
| Scoring | Shared evaluation module |

---

## 8. Metrics

### 8.1 Quality Metrics

Use standard HotpotQA **answer** metrics:

| Metric | Description |
|---|---|
| **Exact Match (EM)** | Normalized prediction equals gold answer |
| **Token F1** | Token-level overlap F1 after normalization |

**Normalization** (match official HotpotQA eval):

- Lowercase
- Remove punctuation
- Remove articles (`a`, `an`, `the`)
- Strip whitespace

Report aggregate and breakdowns:

- Overall EM / F1
- By `type`: bridge, comparison
- By `level`: easy, medium, hard

**Reliability metrics** (to test §2.2 claims):

| Metric | Description |
|---|---|
| **Hallucination rate** | % of answers citing facts/entities not present in any provided paragraph |
| **Mis-citation rate** | % of answers referencing wrong paragraph indices vs gold `supporting_facts` |
| **Supporting Facts EM/F1** | Official HotpotQA supporting-facts match (optional v1.1, primary for mis-citation) |

**Optional (v1.1):** Joint EM/F1 (answer + supporting facts both correct).

### 8.2 Latency Metrics

| Metric | Description |
|---|---|
| **End-to-end latency** | Wall-clock time from prompt assembly to final answer (ms) |
| **LLM call latency** | Per API call round-trip time |
| **Orchestration overhead** | Time outside LLM calls (multi-agent only) |
| **p50 / p95 / p99** | Percentiles across the eval set |

Record timestamps at:

- Experiment start / end
- Each LLM request / response
- Each agent handoff (multi-agent)

### 8.3 Token & Cost Metrics

| Metric | Description |
|---|---|
| **Input tokens** | Prompt tokens sent to the LLM |
| **Output tokens** | Completion tokens returned |
| **Total tokens** | Input + output per question |
| **LLM calls** | Number of API round-trips per question |
| **Estimated cost (USD)** | `input_tokens × input_price + output_tokens × output_price` |

Per-agent token breakdown required for multi-agent runs.

**Cost table** (configurable in `configs/pricing.yaml`):

```yaml
gpt-6.1-terra:
  input_per_1m: 1.00
  output_per_1m: 5.00
gpt-6-luna:
  input_per_1m: 0.10
  output_per_1m: 0.50
```

### 8.4 Efficiency Ratios (Derived)

| Ratio | Formula | Insight |
|---|---|---|
| **EM per 1k tokens** | `EM / (total_tokens / 1000)` | Quality efficiency |
| **EM per second** | `EM / latency_seconds` | Speed-quality tradeoff |
| **Cost per correct answer** | `total_cost / correct_count` | Economic efficiency |

---

## 9. Experiment Design

### 9.1 Controlled Variables

| Variable | Control |
|---|---|
| Dataset subset | Identical `subset_ids.json` for both architectures |
| Base model | Same model + version. First run: `gpt-6.1-terra` |
| Temperature | Fixed at `0` for both architectures. See note below |
| Context formatting | Shared formatter |
| Prompts | Both arms well prompted. Same output-format strictness. Single agent is a strong baseline (§2.5, §7.2.6) |
| Scoring | Shared evaluator |
| Random seed | Fixed and logged |

**Why temperature is a controlled variable.** This benchmark compares architectures. Temperature changes how widely the model samples the next token. If one arm ran hotter than the other, an EM gap could come from sampling noise rather than scoped context. `temperature: 0` makes each call pick the highest-probability token, which cuts run-to-run answer flips on the same question. That matters here because EM is binary and the smoke set is only 50 questions. Temperature stays in config, not hard-coded, so both arms read the same value and a later ablation can change it. On `gpt-6.1-terra`, `temperature: 0` is accepted only when `reasoning_effort` is `none`; both settings are logged with the run. Temperature `0` reduces variance. It does not make the API fully deterministic, so raw completions are still logged (§12).

### 9.2 Independent Variable

- `architecture`: `single` | `multi`

### 9.3 Runs

Each experiment run produces a directory:

```
results/
  {run_id}/
    config.yaml
    subset_ids.json
    single/
      predictions.jsonl
      metrics.json
      traces.jsonl
    multi/
      predictions.jsonl
      metrics.json
      traces.jsonl
    comparison.json        # side-by-side summary
    comparison.md          # generated per-run numbers and ranking
```

The written final report is **not** stored under `results/`. It lives at `report/report.md` and is drafted from the run artifacts plus `report/notes-for-reports.md` (§9.5).

### 9.4 Prediction Format

Each line in `predictions.jsonl`:

```json
{
  "id": "5a8b57f25542995d3e8f5c3a",
  "question": "...",
  "gold_answer": "yes",
  "predicted_answer": "Yes",
  "em": 1,
  "f1": 1.0,
  "type": "comparison",
  "level": "hard",
  "latency_ms": 3421,
  "input_tokens": 2840,
  "output_tokens": 156,
  "llm_calls": 3,
  "estimated_cost_usd": 0.0086,
  "architecture": "multi",
  "agent_breakdown": {
    "retriever": { "input_tokens": 900, "output_tokens": 40, "latency_ms": 800 },
    "reasoner":  { "input_tokens": 1200, "output_tokens": 80, "latency_ms": 1100 },
    "verifier":  { "input_tokens": 740, "output_tokens": 36, "latency_ms": 900 }
  }
}
```

### 9.5 Final Report

There are two report files, plus one generated artifact:

| File | Role |
|---|---|
| `results/{run_id}/comparison.md` | Generated per run. Tables and rankings from that run's metrics. |
| `report/notes-for-reports.md` | Working notes kept during the project. Decisions, surprising traces, caveats, and draft sentences for the final report. Update it as each phase finishes. |
| `report/report.md` | The final research article. Phase 5 completes this file. |

`report/report.md` is a short empirical research article. Use this structure:

| Section | Contents |
|---|---|
| **Title, author, affiliation** | Article title, author name, and contact line. |
| **Abstract** | 150–250 words. Problem, comparison, dataset and model, quality result, delay and cost result, and verdict. Write this section last. |
| **Keywords** | Multi-agent systems; large language models; multi-hop question answering; HotpotQA; context isolation. |
| **1. Introduction** | Multi-hop QA with distractor paragraphs; why architecture is an open design choice; the research question; contributions; paper roadmap. |
| **2. Related Work** | Multi-hop QA and HotpotQA; distractors and long-context use; multi-agent systems, debate, and cost. Close with the gap this study fills. Cite the sources in §9.7 at the claims they support. |
| **3. Research Question and Hypotheses** | Point 1 (§2.1), H1–H7 (§11.3), the null hypothesis (§2.5), and the proof criteria (§2.4). |
| **4. Method** | Dataset and evaluation subset; single-agent baseline; multi-agent workflow and context isolation; metrics; controlled variables and fairness. |
| **5. Results** | Answer quality (EM / F1); hallucination and citation; latency; token cost; breakdown by question type and difficulty. Report numbers from the 1,000-question sample. Explain delay and cost in prose: the size of the penalty, where it comes from, and the latency ratio, cost per correct answer, and EM per 1k tokens (§2.3). |
| **6. Discussion** | Whether scoped context improved quality; whether the quality and reliability gains pay for the extra delay and cost; where the split helps or fails; scope of the claim; when a single agent remains the better choice. If the gains do not pay for the penalty, prefer the single agent for this task. |
| **7. Limitations** | 1,000-question sample, distractor setting, one primary model on the first run, automated reliability proxies, sequential workflow, and claims that this study does not test. |
| **8. Conclusion** | Restate the question, the quality result, the delay and cost result, and the architecture recommendation for this task. |
| **Acknowledgements** | AI-use statement that follows §9.6. Check the application or venue instructions first. |
| **References** | Author–date list that follows §9.7. Cite only sources that have been read. |
| **Appendix** | Optional. Example question, prompt outlines, and additional tables. |

**Discussion coverage.** Section 6 must still carry the scope note and the single-agent note:

- Name the three claimed benefits of a split (§2.6 note): smaller context, easier per-stage debugging, and a parallel run. Smaller context is Point 1 and is the only one the numbers speak to. Easier debugging and a parallel run are named only, along with the other untested situations in §2.6 (a fresh-context reviewer, per-role models or permissions, background work, and a dynamic orchestrator that picks sub-agents at runtime). State that this study tests **Point 1** (scoped context, §2.1), and that the reported numbers are evidence for that claim, plus the delay and cost of the split (§2.3). The fixed code supervisor is the planned design because every question has the same three stages (§2.6 row 7, §7.2.1).
- Name the four situations in §2.7. Tie a "prefer single agent" verdict only to the two this run can speak to: the task is small (`easy` vs `hard` / `bridge`, H6) and coordination costs more than the work (the delay and token bill, §2.3). Tightly linked coding steps, and agents conflicting on the same files, stay named as wider design rules.

During Phases 0–4, add notes to `report/notes-for-reports.md` whenever a decision, failed run, prompt change, or surprising result would otherwise be forgotten. Phase 5 writes `report/report.md` from those notes and from the latest `comparison.md`. Do not invent numbers in either file.

### 9.6 AI Acknowledgement

The Acknowledgements section of `report/report.md` (Phase 5) must include an AI acknowledgement. Three rules:

**1. Spelling and grammar only.** Most journal policies do not require disclosing basic spelling or grammar checks. For a PhD application, still add one sentence. It costs nothing, shows integrity, and avoids doubt if an AI-text detector flags the writing.

> Generative AI (ChatGPT) was used only for spelling and grammar correction. All ideas, analysis, and text are the author's own.

Name the tool actually used. Do not claim "spelling and grammar only" if the model drafted analysis or rewrote paragraphs.

**2. Images and figures.**

| Figure type | Rule |
|---|---|
| Results and data plots (charts, tables, metrics) | Never AI-generated. They must come from this repo's code and data (matplotlib or the analysis notebook). Invented or redrawn-by-model numbers are a research-integrity failure. |
| Architecture or method diagrams (agent pipeline, system design) | Draw them yourself (draw.io, Excalidraw, TikZ, or Mermaid). Using AI to help write the Mermaid or TikZ source is fine. The author designs the content. The workflow graph in §7.2.2 is in this category. |
| Decorative or illustrative images | Do not include them. |

If an AI image is used anyway, the caption must say "Generated with …" and the AI statement must mention it.

**3. AI-assisted code.** Declare it. In this project, say what the author designed and what the model implemented, and how the author checked the code.

> Code was developed with AI assistance (Claude Code / GitHub Copilot). The author designed the system architecture, experiments, and evaluation; all generated code was reviewed, tested, and validated by the author. Source code is available at [repository URL].

The statement should also make these points, in the author's words:

- The author can explain every part. Interviewers will ask why a piece was implemented a certain way and what happens in an edge case. Not being able to explain the code is the risk. The AI use itself is not.
- Checks are real: tests, manual review, and a run that reproduces the logged metrics.
- The repo is public enough for a reviewer to run it: README plus dependency pins (`requirements.txt` or equivalent).
- A short reflection is welcome: where AI-assisted coding helped, and where it failed. That reflection can sit in the acknowledgement or a short method note. It is not a new hypothesis for the HotpotQA numbers.

### 9.7 References

Every written document ends with a **References** list. A broad literature search is not required. Read and cite the five papers below. They are the sources that match this repo's question: distractors hurt reasoning, and a multi-agent split may or may not be worth the extra delay and tokens. Add a paper only when a claim in the text depends on it.

Rules:

- Put the reference list after Acknowledgements. An optional Appendix may follow References.
- Use a consistent author–date style. Give authors, year, title, venue, and a stable URL (arXiv or the publisher).
- In the text, cite the paper at the claim it supports. Do not leave a reference list that the prose never mentions.
- Say what this experiment does that the cited paper does not. None of these papers is a HotpotQA single-agent versus code-supervised multi-agent comparison, so they motivate the question. They do not answer it.
- Do not cite a blog post, a framework README, or a model card as if it were a study, unless the sentence is only naming a tool.

| Read this | Why it belongs | What not to claim from it |
|---|---|---|
| Yang et al. (2018) | Defines HotpotQA: multi-hop questions, bridge vs comparison, the distractor setting (2 gold paragraphs + 8 distractors), and answer EM/F1 plus supporting-fact metrics | That a particular agent architecture is better. The paper introduces the dataset and the metrics |
| Shi et al. (2023) | Shows that irrelevant sentences in the prompt sharply reduce reasoning accuracy. This is the evidence behind Point 1 | That splitting into agents is the fix. Their mitigations are prompting and self-consistency, on math problems, not HotpotQA |
| Liu et al. (2024) | Shows that models use long context unevenly: accuracy drops when the relevant passage sits in the middle of distractors | That 10 HotpotQA paragraphs are a long-context stress test, or that position is what this repo measures. This repo filters paragraphs. It does not move the gold passage |
| Gao et al. (2025) | Compares multi-agent and single-agent systems on quality and cost, and finds the multi-agent advantage shrinks as the base model gets stronger. This is the closest prior result to H7 and §2.3 | That their numbers transfer to HotpotQA. Their tasks are coding, math, and planning, and their multi-agent setup is not this code supervisor |
| Du et al. (2024) | Shows that several model copies debating can improve factuality over one model. Related to "a second look can catch a bad answer" | That this repo tests debate. The verifier is one scoped check with one retry, and §2.6 says that check is not its own hypothesis |

Starter entries. Confirm the page numbers against the PDF before submission.

Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., & Manning, C. D. (2018). HotpotQA: A dataset for diverse, explainable multi-hop question answering. In *Proceedings of EMNLP 2018*. https://arxiv.org/abs/1809.09600

Shi, F., Chen, X., Misra, K., Scales, N., Dohan, D., Chi, E., Schärli, N., & Zhou, D. (2023). Large language models can be easily distracted by irrelevant context. In *Proceedings of ICML 2023*. https://arxiv.org/abs/2302.00093

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics*. https://arxiv.org/abs/2307.03172

Gao, M., Li, Y., Liu, B., Yu, Y., Wang, P., Lin, C.-Y., & Lai, F. (2025). Single-agent or multi-agent systems? Why not both? arXiv:2505.18286. https://arxiv.org/abs/2505.18286

Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2024). Improving factuality and reasoning in language models through multiagent debate. In *Proceedings of ICML 2024*. https://arxiv.org/abs/2305.14325

If the single-agent section describes a ReAct loop, also cite Yao et al. (2023), *ReAct: Synergizing reasoning and acting in language models* (ICLR 2023, https://arxiv.org/abs/2210.03629). That citation supports the baseline design only.

---

## 10. System Architecture

```
single-agent-vs-multiple-agent/
├── PRD.md
├── README.md
├── configs/
│   ├── experiment.yaml           # model, subset size, architecture toggles
│   ├── multi_agent.yaml          # top_k, max_rounds, max_retries, max_total_tokens
│   └── pricing.yaml              # per-model token pricing
├── data/
│   └── subsets/
│       ├── validation_50.json
│       └── validation_1000.json
├── src/
│   ├── dataset/
│   │   └── hotpot.py             # load & format HotpotQA
│   ├── agents/
│   │   ├── single.py             # single-agent baseline (§7.1)
│   │   ├── base.py               # shared sub-agent interface
│   │   └── multi/
│   │       ├── orchestrator.py   # code-based supervisor (no LLM)
│   │       ├── workflow.py       # state machine: retrieve → reason → verify → retry
│   │       ├── context_filter.py # context isolation policy (§7.2.4)
│   │       ├── types.py          # workflow state & sub-agent I/O types
│   │       ├── retriever.py      # retriever sub-agent (LLM)
│   │       ├── reasoner.py       # reasoner sub-agent (LLM)
│   │       └── verifier.py       # verifier sub-agent (LLM)
│   ├── llm/
│   │   └── client.py             # unified LLM client + token tracking
│   ├── eval/
│   │   ├── metrics.py            # EM, F1 normalization
│   │   ├── reliability.py        # hallucination & mis-citation rates
│   │   └── compare.py            # generate per-run comparison.md
│   ├── utils/
│   │   ├── io.py                 # config loading, JSONL I/O
│   │   └── tracing.py            # per-step workflow trace logging
│   └── runner/
│       └── experiment.py         # CLI entry point
├── prompts/
│   ├── single_agent.txt
│   ├── retriever.txt
│   ├── reasoner.txt
│   ├── reasoner_retry.txt        # reasoner prompt after verifier handoff
│   ├── verifier.txt
│   └── orchestrator.txt          # unused in v1 (supervisor is code)
├── scripts/
│   └── generate_subsets.py
├── results/                      # gitignored experiment outputs
├── notebooks/
│   └── analysis.ipynb
└── report/
    ├── notes-for-reports.md      # running notes for the final report
    └── report.md                 # final research article (§9.5)
```

### 10.1 CLI (target)

```bash
# Run single-agent on the 1,000-question report set
python -m src.runner.experiment \
  --architecture single \
  --subset data/subsets/validation_1000.json \
  --model gpt-6.1-terra \
  --output results/run_001/single

# Run multi-agent on same subset
python -m src.runner.experiment \
  --architecture multi \
  --subset data/subsets/validation_1000.json \
  --model gpt-6.1-terra \
  --output results/run_001/multi

# Generate per-run comparison numbers
python -m src.eval.compare \
  --single results/run_001/single \
  --multi results/run_001/multi \
  --output results/run_001/comparison.md

# Final research article (Phase 5): report/report.md
# Working notes during the project: report/notes-for-reports.md
```

---

## 11. Success Criteria

### 11.1 MVP (v1.0)

- [ ] Load HotpotQA distractor validation split from Hugging Face
- [ ] Single-agent solver runnable on a 50-question smoke set
- [ ] Multi-agent custom workflow runnable: code supervisor + retriever/reasoner/verifier sub-agents
- [ ] Supervisor context isolation verified: reasoner payload excludes non-selected paragraphs
- [ ] EM and F1 computed with official normalization
- [ ] Per-question latency and token counts logged
- [ ] Side-by-side `comparison.json` and `comparison.md` generated
- [ ] Running notes kept in `report/notes-for-reports.md`
- [ ] README with setup and reproduction steps

### 11.2 Benchmark Complete (v1.1)

- [ ] 1,000-question validation sample run for both architectures
- [ ] Breakdown by type and level
- [ ] Per-agent token/latency breakdown for multi-agent
- [ ] At least 2 models tested (e.g. `gpt-6.1-terra` + one cheaper model such as `gpt-6-luna`)
- [ ] Research article `report/report.md` follows the structure in §9.5 and explains the delay and cost trade-off and whether the quality gain is worth it (§2.3)
- [ ] Research article includes an AI acknowledgement for writing, figures, and code (§9.6)
- [ ] Research article ends with a reference list citing the sources in §9.7

### 11.3 Hypotheses to Test

Aligned with **§2 What We Want to Prove**. All of H1–H7 test **Point 1 only** (scoped context), plus the delay and cost of that split. They do not test parallel speedup, per-stage debuggability, fresh-context review as its own effect, per-role models or permissions, background work, or a dynamic orchestrator that chooses sub-agents at runtime (§2.6). They also do not test the "keep a single agent" rules in §2.7, except that H6 and the delay/cost verdict speak to a small task that already fits in one context, and to coordination cost.

| # | Hypothesis | Maps to |
|---|---|---|
| H1 | Multi-agent achieves **higher EM/F1**, especially on `hard` / `bridge` questions, because each agent sees filtered context | §2.2 Higher accuracy |
| H2 | Multi-agent produces **fewer hallucinations** — answers not grounded in provided paragraphs | §2.2 Less hallucination |
| H3 | Multi-agent produces **fewer mis-citations** — wrong supporting paragraph attribution | §2.2 Fewer mis-citations |
| H4 | Multi-agent has **≥2× latency** vs single-agent due to orchestration and extra LLM rounds | §2.3 Slower |
| H5 | Multi-agent consumes **≥1.5× tokens** due to inter-agent message passing | §2.3 Higher token cost |
| H6 | Single-agent is more **cost-efficient per correct answer** on `easy` questions where context filtering adds little value | §2.4 Cost per correct answer; §2.7 the task is small |
| H7 | Multi-agent advantage **diminishes** when the base model is stronger (better at ignoring distractors) | §2.5 Null hypothesis |

---

## 12. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| API cost on full validation set | High spend | Smoke 50, then a 1,000-question report sample; skip the full 7,405 run; cache LLM responses |
| Non-deterministic LLM outputs | Irreproducible results | `temperature=0` and `reasoning_effort=none` on `gpt-6.1-terra`; log raw completions; optional rerun |
| Multi-agent prompt bloat | Unfair token comparison | Cap context per agent; log prompt sizes |
| Rate limits | Failed runs | Exponential backoff; resume from checkpoint |
| Answer extraction errors | Scoring noise | Strict output format (`FINAL ANSWER: ...`); parser tests |
| Overfitting prompts to subset | Misleading conclusions | Debug on the 50-question smoke set. Do not retune prompts on the 1,000 report IDs after seeing those scores |
| Weak single-agent prompt | False multi-agent win | Give the single agent a good guided prompt; keep prompt quality fair across arms (§2.5, §7.2.6) |

---

## 13. Timeline (Suggested)

| Phase | Duration | Deliverable |
|---|---|---|
| **Phase 0 — Setup** | 2–3 days | Dataset loader, LLM client, eval metrics |
| **Phase 1 — Single agent** | 2–3 days | Working single-agent + smoke test results |
| **Phase 2 — Multi agent** | 4–5 days | Code supervisor + 3 sub-agents (custom workflow) |
| **Phase 3 — Report run** | 2 days | 1,000-question `comparison.md`; notes added to `report/notes-for-reports.md` |
| **Phase 4 — Analysis** | 1–2 days | Breakdowns and analysis notebook on the 1,000-question run; notes updated. No full 7,405 run |
| **Phase 5 — Write-up** | 1–2 days | `report/report.md` as a short research article (§9.5), with an AI acknowledgement (§9.6) and references (§9.7) |

**Total estimate:** ~2–3 weeks

---

## 14. Open Questions

1. **Which base model(s)?** Decided for the first run: `gpt-6.1-terra` with `temperature: 0` and `reasoning_effort: none` (§7). A later second-model run should add one cheaper model, such as `gpt-6-luna`, for cost sensitivity and H7.
2. **Retriever strategy:** LLM-based paragraph ranking vs embedding similarity — affects fairness if only multi-agent gets embeddings.
3. **Verifier loop:** Decided in §7.2.7 — one gap-fix retry, then stop. A repeated verifier issue stops immediately. No further rounds.
4. **Answer format:** Free-form vs forced `FINAL ANSWER: <short phrase>` — recommend forced format for reliable EM.
5. **Question-level parallelism:** Run questions concurrently (faster wall-clock) vs sequentially (cleaner latency per question)? Sub-agents stay sequential either way (§7.2.2).

---

## 15. Appendix

### A. HotpotQA Official Metrics Reference

- [HotpotQA Leaderboard](https://hotpotqa.github.io/)
- Answer EM/F1: normalized string match
- Joint EM/F1 (optional): answer correct AND supporting facts correct

### B. Example Multi-Hop Question

> **Q:** What government position was held by the woman who portrayed Corliss Archer in the film *Kiss and Tell*?  
> **A:** Chief of Protocol  
> **Hop 1:** Identify actress who played Corliss Archer → Shirley Temple  
> **Hop 2:** Find government position held by Shirley Temple → Chief of Protocol

### C. Glossary

| Term | Definition |
|---|---|
| **Multi-hop QA** | QA requiring chaining facts from ≥2 documents |
| **Distractor setting** | 10 paragraphs provided; 2 are gold, 8 are noise |
| **EM** | Exact Match — binary correctness |
| **F1** | Token-level F1 between prediction and gold |
| **Orchestrator** | Agent that routes tasks and aggregates outputs (v1: implemented as **code supervisor**, not LLM) |
| **Code supervisor** | Python state machine that runs the custom workflow, filters context, and invokes sub-agents |
| **Sub-agent** | A specialized LLM call with a task-specific prompt and scoped context payload |
| **Custom workflow** | Fixed pipeline (retrieve → reason → verify) with deterministic step order |
| **Handoff** | The one verifier → reasoner retry (§7.2.8). The supervisor passes a scoped payload and keeps control |
| **Round-trip** | One LLM request + response pair |
