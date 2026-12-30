# Single-Agent vs Multi-Agent on HotpotQA

Benchmark of two LLM question-answering architectures on [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) distractor examples (10 paragraphs: 2 gold, 8 distractors). One arm is a single agent. The other is a fixed workflow of sub-agents run by a code supervisor. Both use the same base model, temperature, and max output tokens. Both arms also get good prompts. The single agent is a strong baseline, so a multi-agent quality win can be read as scoped context, not as a weak opposing prompt.

Design detail is in [PRD.md](PRD.md). The three diagrams below match §7.1, §7.2.2, and §7.2.8.

## Setup

Use the repo virtualenv, then install the pinned dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set an OpenAI API key before any live model call. Copy the example file and paste your key into `.env`:

```bash
cp .env.example .env
```

`.env` is gitignored. The runner loads it automatically. An already exported `OPENAI_API_KEY` still wins over the file.

The first model is `gpt-6.1-terra`. Shared call settings live in `configs/experiment.yaml`: `temperature: 0`, `reasoning_effort: none`, `max_output_tokens: 1024`. Why we pick this model, and why temperature is `0`, is in [Why this model, and why temperature 0](#why-this-model-and-why-temperature-0).

Load the saved smoke IDs, then the matching HotpotQA examples:

```python
from src.dataset.hotpot import load_hotpot_subset

examples = load_hotpot_subset("data/subsets/validation_50.json")
```

Do not reshuffle IDs at run time. Both architectures must use `data/subsets/validation_50.json` or `data/subsets/validation_1000.json`.

Run the setup tests:

```bash
python -m pytest
```

Run both arms on the smoke set, then write the comparison files, with one command:

```bash
python -m src.runner.experiment \
  --subset data/subsets/validation_50.json \
  --model gpt-6.1-terra \
  --output results/run_smoke
```

`--architecture` defaults to `both`. That command writes `results/run_smoke/single/`, `results/run_smoke/multi/`, `results/run_smoke/comparison.md`, and `results/run_smoke/comparison.json`.

Use `--limit 1` to try one question first. The runner resumes from `predictions.jsonl` if a run stops early. Pass `--no-resume` to start that output directory over. The terminal prints one progress line per question.

To rerun only one arm:

```bash
python -m src.runner.experiment \
  --architecture single \
  --subset data/subsets/validation_50.json \
  --model gpt-6.1-terra \
  --output results/run_smoke/single
```

If both arms already finished, rewrite only the comparison files with:

```bash
python -m src.runner.experiment \
  --output results/run_smoke \
  --compare-only
```

The old `python -m src.eval.compare` command still works. These commands write generated numbers only. They do not write `report/report.md`.

## Why this model, and why temperature 0

The first run uses **`gpt-6.1-terra`**. Both arms share that one model, the same temperature, and the same output cap. The independent variable is architecture. If the two arms used different models or different sampling settings, a quality gap could come from those settings.

We pick Terra for three reasons.

1. **It is a current capable model.** GPT-4o is scheduled to shut down on the OpenAI API on **2027-01-14**. A first run on GPT-4o would stop working soon after this project starts.
2. **It still accepts `temperature: 0`.** This benchmark holds temperature at `0` (see below). On `gpt-6.1-terra`, that setting is accepted only when **`reasoning_effort` is `none`**. Terra supports `none`. Some stronger GPT-6 models, such as GPT-6 Astra and GPT-6.1 Sol, do not. Current Claude Sonnet models reject `temperature`.
3. **The cheaper model is saved for a later run.** `gpt-6-luna` is cheaper and also supports `reasoning_effort: none`. The plan uses Luna later for cost sensitivity and H7: the multi-agent advantage should shrink as the base model gets stronger.

Shared call settings:

```yaml
model: gpt-6.1-terra
temperature: 0
reasoning_effort: none
max_output_tokens: 1024
```

**Why temperature 0.** Temperature controls how widely the model samples the next token. Higher temperature makes answers more random. If one arm sampled more widely than the other, an Exact Match gap could come from that randomness.

`temperature: 0` makes each call pick the highest-probability token. That cuts run-to-run answer flips on the same question. It matters here because:

- **EM is binary.** A small wording change can flip a question from correct to wrong.
- **The smoke set is only 50 questions.** A few random flips can move the score enough to look like a real architecture difference.

Temperature stays in `configs/experiment.yaml`, so both arms read the same value. Temperature `0` reduces variance. It does not make the API fully deterministic, so raw completions are still logged.

## Why this dataset

We use HotpotQA distractor because the questions are **multi-hop**, and each question comes with **distractor** paragraphs.

**Multi-hop** means one paragraph is not enough. The answer needs facts from two places.

Simple example:

> Were Scott Derrickson and Ed Wood of the same nationality?

- Hop 1: find Derrickson's nationality. He is American.
- Hop 2: find Ed Wood's nationality. He is American.
- Answer: `yes`.

**Distractors** are extra paragraphs. Each question has 10 paragraphs. 2 hold the needed facts. 8 are related text that can mislead.

This setup fits the two arms we compare:

- The **single agent** sees all 10 paragraphs, finds the useful facts, and answers.
- The **multi-agent** path splits the work. The retriever picks a few paragraphs. The reasoner answers from those. The verifier checks the cited sentences. If the check fails, the supervisor can hand the work back to the reasoner once.

Both arms get the same question and the same 10 paragraphs. We then compare the answers with the gold answer.

## Why we use only part of the questions

Hugging Face HotpotQA distractor **validation** has **7,405** questions. Running every question on both arms costs more tokens and time. So we use a smaller fixed sample.

We do **not** take the first 50 questions in file order. We **shuffle** the 7,405 validation IDs with seed `42`, then keep a saved list. Both arms later run on that same list.

| Stage | Size | File | Why |
|---|---|---|---|
| Smoke | **50** | `data/subsets/validation_50.json` | Cheap check that the code runs |
| Report | **1,000** | `data/subsets/validation_1000.json` | Final comparison for the report |

We do **not** run the full 7,405 questions. The report numbers come from the 1,000-question sample.

The 50 IDs are the first 50 of the same shuffled 1,000. The smoke set sits inside the report set.

Simple picture:

1. Load 7,405 validation IDs from Hugging Face.
2. Shuffle them with seed 42.
3. Save 50 IDs, then 1,000 IDs.
4. Smoke-test both architectures on the 50.
5. Run both architectures on the 1,000 and write the report from that run.

The script is `scripts/generate_subsets.py`. Do not reshuffle at run time. If the two arms see different questions, the comparison is unfair.

## After the 50-question smoke test

The 50-question smoke rerun was close. After the prompt fix, both arms had EM **0.72**. Multi F1 was 0.856 vs single 0.863. Multi still used more time and tokens. These are smoke numbers, not the report result.

Next, run both arms on the 1,000-question set with `gpt-6.1-terra`:

```bash
python -m src.runner.experiment \
  --subset data/subsets/validation_1000.json \
  --model gpt-6.1-terra \
  --output results/run_001
```

Do not retune prompts on those 1,000 IDs after seeing the scores.

If the 1,000-question Terra run shows that multi-agent does not beat the single agent, keep that Terra result as it is. Then run the same 1,000 IDs on the cheaper model `gpt-6-luna`. Both arms still share one model on that second run.

The point of the cheaper-model run is H7: compare whether the gap changes when the model is weaker or cheaper. A stronger model may already ignore the distractor paragraphs, so the split helps less. A cheaper model may need the scoped context more.

Do not switch models just to force a multi-agent win. Report the Terra result first. Then report whether Luna changes the gap.

## Why cite paragraph and sentence indices

Each paragraph and sentence gets a number in the prompt:

```text
[2] Scott Derrickson
[2.0] Scott Derrickson is an American film director.

[7] Ed Wood
[7.0] Edward Davis Wood Jr. was an American filmmaker.
```

`[2]` is the paragraph. `[2.0]` is a sentence in that paragraph.

The multi-agent stages pass these numbers when they hand work on:

1. The retriever returns paragraph indices, for example `[2, 7]`.
2. The supervisor keeps only those paragraphs.
3. The reasoner returns the answer plus sentence indices, for example `[2.0]` and `[7.0]`.
4. The supervisor looks up those sentences and gives only them to the verifier.
5. If the verifier fails, the retry handoff still uses the same paragraph indices and the prior sentence citations.

The single agent sees the same numbered paragraphs. Its required output is still `FINAL ANSWER: ...`. The multi-agent path needs the indices so each stage can tell the supervisor which text to keep.

## Metrics we will evaluate

We score every run on three groups: **quality**, **delay**, and **cost**. Quality is the main test. Delay and cost say whether a quality gain is worth the extra work.

### Quality

| Metric | What it asks |
|---|---|
| **Exact Match (EM)** | After cleaning, is the answer exactly the gold answer? |
| **Token F1** | After cleaning, how many answer words overlap with the gold answer? |
| **Breakdowns** | Same EM / F1 by question type (`bridge`, `comparison`) and level (`easy`, `medium`, `hard`) |

### Reliability

| Metric | What it asks |
|---|---|
| **Hallucination rate** | Did the answer use a fact that is not in the given paragraphs? |
| **Mis-citation rate** | Did the answer point at the wrong paragraph or sentence? |
| **Supporting Facts EM / F1** | Optional later score: do the cited sentences match the gold supporting facts? |

### Delay

| Metric | What it asks |
|---|---|
| **End-to-end latency** | How long from start to final answer? |
| **LLM call latency** | How long did each model call take? |
| **Orchestration overhead** | How much time did the supervisor spend outside model calls? |
| **p50 / p95** | Typical time, and slow-tail time |

### Cost

Cost comes from tokens. Every model call goes through `src/llm/client.py`, which logs input tokens, output tokens, and estimated USD.

| Metric | What it asks |
|---|---|
| **Input tokens** | How many prompt tokens were sent to the model? |
| **Output tokens** | How many completion tokens came back? |
| **Total tokens** | Input + output for that question |
| **LLM calls** | How many model round-trips per question? |
| **Estimated USD** | Token cost from `configs/pricing.yaml` |
| **Per-agent tokens** | For multi-agent: how many tokens did retriever, reasoner, and verifier each use? |
| **Cost per correct answer** | Total cost divided by the number of EM-correct answers |
| **EM per 1k tokens** | How much answer quality we get per 1,000 tokens |
| **EM per second** | How much answer quality we get per second of latency |

**Price table** (`configs/pricing.yaml`, USD per 1 million tokens):

| Model | Input | Output |
|---|---|---|
| `gpt-6.1-terra` | $1.00 | $5.00 |
| `gpt-6-luna` | $0.10 | $0.50 |

**Cost formula**

```text
estimated_cost_usd =
  (input_tokens × input_price + output_tokens × output_price) / 1,000,000
```

Simple example, one Terra call:

- Input: 1,000 tokens
- Output: 20 tokens

```text
(1000 × 1.00 + 20 × 5.00) / 1,000,000 = $0.0011
```

Output tokens cost 5× input tokens, so a long answer raises the bill faster than a long prompt.

**Efficiency formulas**

```text
cost per correct answer = total_cost / number_of_EM_correct_answers
EM per 1k tokens        = EM / (total_tokens / 1000)
EM per second           = EM / latency_seconds
```

Both arms use the same metrics. A multi-agent win on EM only counts if we also show the extra delay and cost. Multi-agent is expected to use more tokens, because each stage sends its own prompt.

## Normalize the answer before comparing with gold

The model may add capitals, a period, or a small word like `the`. Those should not count as a wrong answer. So we **clean both strings first**, then compare.

Simple example.

Gold answer:

```text
Chief of Protocol
```

Model answer:

```text
The Chief of Protocol.
```

Cleaning steps:

1. Lowercase: `the chief of protocol.`
2. Remove punctuation: `the chief of protocol`
3. Remove `a` / `an` / `the`: `chief of protocol`
4. Collapse extra spaces: `chief of protocol`

The gold answer becomes the same string: `chief of protocol`.

Now they match, so **EM = 1**.

If the model said `Shirley Temple` and the gold answer is `Shirley Temple Black`:

- After cleaning they still differ, so **EM = 0**
- Two of the three gold words are present, so **F1** gives partial credit

Yes/no answers stay strict. Gold `yes` and model `yes` match. Gold `yes` and model `no` score 0.

Code for this cleaning and scoring is in `src/eval/metrics.py`.

**Limit of normalization.** This cleaning cannot make the score fully accurate. It does not fully handle curly quotes, dashes, hyphens, paraphrase, or word-form changes such as `website` versus `web site`. A second LLM could judge meaning, but that extra pass would add cost. This report therefore uses normalization and automated string checks.

## Architectures

### 1. Single agent

One LLM call chain sees the question and all 10 paragraphs, then returns the answer. Cap: 1–3 turns. No sub-agent delegation.

```mermaid
flowchart TD
  in["HotpotQA example<br/>question + 10 paragraphs<br/>2 gold, 8 distractors"]
  agent["Single agent · LLM<br/>1–3 turns<br/>read → reason → answer<br/>sees all 10 on every call"]
  done["Final answer<br/>FINAL ANSWER: ..."]

  in --> agent --> done
```

### 2. Multi-agent sequential

A code supervisor (no LLM) calls the retriever, reasoner, and verifier one after another. Each call gets a scoped payload. The retriever sees all 10 paragraphs. The reasoner sees the top-k only. The verifier sees the question, the answer, and the cited sentences.

Each stage has one job:

| Stage | Job in short |
|---|---|
| **Retriever** | Read all 10 paragraphs. Pick the few that look useful. Return their numbers. Do not answer. |
| **Supervisor** | Keep only those picked paragraphs. Drop the rest. Pass the short list to the reasoner. |
| **Reasoner** | Read the kept paragraphs. Answer the question. Cite the sentences used. |
| **Supervisor** | Keep the answer and the cited sentences only. Pass that small pack to the verifier. |
| **Verifier** | Check that the cited sentences support the answer. Return pass or fail. Do not write a new answer. |
| **Supervisor** | If pass, keep the answer. If fail, send the reasoner back once with the same paragraphs and the fail note. |

The supervisor is code. It does not call a model. It only runs the steps and cuts the text each stage may see.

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
  done["Supervisor · no LLM<br/>parse FINAL ANSWER and write the trace"]
  retry["Handoff retry<br/>diagram 3 · one retry only"]

  in --> s1 --> retriever --> s2 --> reasoner --> s3 --> verifier --> gate
  gate -->|pass| done
  gate -->|fail, first time| retry
```

### 3. Multi-agent handoff retry

The only handoff. On the first `fail`, the supervisor builds a retry payload and calls the reasoner again with `prompts/reasoner_retry.txt`. The retriever is not called again. The same top-k stays in scope. The second verifier check sees the new answer only. The supervisor then stops.

Retry payload: `question`, `paragraphs` (same top-k), `prior_answer`, `prior_citations`, `issue_code` (`unsupported_claim` or `citation_not_in_payload`), and `feedback`.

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

## Prompt drafts

Both arms need **fair, good prompts**. The null hypothesis is that multi-agent does not beat a well-prompted single agent (PRD §2.5). So the single-agent prompt must be strong: guided steps, constraints, and a strict output line. Do not weaken it to help the split win.

A good prompt here is not a tool-calling refund template. This run has no tools. Each prompt still needs a role, the steps for that stage, what the stage must not do, and one parseable output.

If few-shot examples are added later, add the same kind of short examples to both answering prompts, and do not take those examples from the eval subset.

A prompt for the single agent and for every sub-agent uses the same blocks:

1. **Role and scope** — what it does, and what it must leave alone.
2. **Explicit goal** — the question text, written out in that prompt.
3. **Structured findings from previous sub-agents** — the distilled prior result. Raw traces stay out.
4. **Boundaries** — the search scope and the stop rule.
5. **Soft constraints** — how to rank, how short to be, when to cite.
6. **Output format** — one shape the caller can parse.

The single agent's findings block is empty: nothing ran before it, and all 10 paragraphs are the task itself. Each sub-agent starts blank, so its prompt repeats the question and includes only the previous result the code supervisor kept.

The supervisor does that filtering in code. It does not ask a model to summarize.

| | Single agent | Retriever | Reasoner | Verifier | Reasoner retry |
|---|---|---|---|---|---|
| **File** | `prompts/single_agent.txt` | `prompts/retriever.txt` | `prompts/reasoner.txt` | `prompts/verifier.txt` | `prompts/reasoner_retry.txt` |
| **Role** | Read, reason, and answer | Rank paragraphs | Answer and cite | Pass or fail the answer | Revise the failed answer |
| **Must leave alone** | Other agents, outside facts | The answer itself | Selecting new paragraphs, self-check | Writing a new answer, the gold label | A new retrieval, a second retry |
| **Goal in the prompt** | The question | The question, plus `top_k` | The question again | The question and the candidate answer | The question again |
| **Previous result** | None | None. First sub-agent | Kept paragraphs only. Rationale dropped | Answer, citation list, resolved sentences | Same paragraphs, prior answer, prior citations, issue code, feedback |
| **Scope** | Paragraphs `[0]`–`[9]`, at most 3 turns | Those same 10 paragraphs | The top-k paragraphs only | Cited sentences only | The same top-k paragraphs |
| **Output** | `FINAL ANSWER: <short phrase>` | JSON `top_k_indices` + short rationale | JSON `answer` + citation indices | JSON `verdict`, `issue_code`, `feedback` | Same JSON as the reasoner |

Paragraphs are shared-formatted. A sentence the model may cite looks like `[0.1]` under paragraph `[0]`. The reasoner returns `paragraph_index` and `sentence_index`. The supervisor turns those indices into title plus sentence before the verifier sees them. The verifier never receives the other paragraphs, and the second verifier call does not receive the first failure.

## LLM call hook

The plan uses one LLM-call hook, on the shared client (`src/llm/client.py`, §7.3). The same wrapper covers the single agent and every sub-agent call, including the reasoner retry. This run has no tools, so there is no pre-tool or post-tool hook.

The hook has two sides. The supervisor runs them in code around every model call (§7.2.7).

**Before the call**

- Check `max_total_tokens` and `max_rounds`. If the next call would cross either cap, skip it, emit the best answer so far, and log `budget_stop`.
- Build that stage's scoped prompt. The single agent gets the question and all 10 paragraphs. The retriever gets the same. The reasoner gets the top-k only. The verifier gets the question, the answer, and the cited sentences.
- Send the call with the shared `max_output_tokens` cap.

**After the call**

- Record input tokens, output tokens, latency, and the LLM call count.
- Parse the stage output: `FINAL ANSWER:` for the single agent, JSON for each sub-agent.
- Log the stop reason when the run ends: `pass`, `same_issue`, `still_failing`, or `budget_stop`.

Time spent outside the model call, including payload filtering, is orchestration overhead. It is logged separately from the hook's LLM latency (§8.2). The supervisor itself adds no tokens.
