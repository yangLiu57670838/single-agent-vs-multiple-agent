# Notes for the final report

Working notes for `report/report.md`. Add an entry when a decision, failed run, prompt change, or surprising result would otherwise be forgotten. Do not invent metrics here.

## How to use this file

- Date each note.
- Say which phase it belongs to.
- Link the artifact if one exists (`results/...`, a config, a prompt, a trace).
- Mark whether the note is a decision, a caveat, or a draft sentence for the report.

## Open items for `report/report.md`

- [ ] Quality: EM / F1 overall and by type / level
- [ ] Hallucination and mis-citation
- [ ] Delay: mean, p50, p95, per-stage time, latency ratio
- [ ] Cost: tokens, USD, cost per correct answer, EM per 1k tokens
- [ ] Verdict: is the split worth it?
- [ ] Confirm the single-agent prompt was a strong baseline before claiming a multi-agent win
- [ ] Scope note (§2.6) and single-agent note (§2.7)
- [ ] AI acknowledgement (§9.6)
- [ ] Bibliography of papers actually read (§9.7)

## Log

### 2026-12-26 — Phase 0 — Report location

- **Decision.** The final written report is `report/report.md`. Running notes stay in this file. Per-run generated numbers stay in `results/{run_id}/comparison.md`.
- **Why.** `results/` is gitignored experiment output. The written report and the notes need to live in the repo.

### 2026-12-26 — Phase 0 — First model

- **Decision.** First model is `gpt-6.1-terra`, with `temperature: 0` and `reasoning_effort: none`.
- **Why.** GPT-4o is scheduled to shut down on 2027-01-14. Current Claude Sonnet models reject `temperature`. Terra still accepts temperature 0 when reasoning effort is `none`.
- **Later.** A second, cheaper model such as `gpt-6-luna` is still planned for H7 and the cost comparison.
- **Draft sentence.** The first run uses `gpt-6.1-terra` so both architectures share one current model that still accepts temperature 0.

### 2026-12-26 — Phase 0 — Temperature

- **Decision.** Temperature is a controlled variable, fixed at `0` for both architectures.
- **Why.** The independent variable is architecture. If one arm sampled more widely, an EM gap could come from noise. Temperature `0` cuts run-to-run flips. It does not make the API fully deterministic, so raw completions still need to be logged.
- **Draft sentence.** Both arms used temperature 0 so a quality difference can be read as an architecture difference, not a sampling difference.

### 2026-12-29 — Phase 0 — Why Terra, and why temperature 0

- **Decision.** Keep `gpt-6.1-terra` as the first model, and keep `temperature: 0` with `reasoning_effort: none`. Both arms share those settings from `configs/experiment.yaml`.
- **Why this GPT model.** Terra is a current capable model that can still run the settings this benchmark needs. GPT-4o shuts down on the OpenAI API on 2027-01-14, so it is a poor first-run choice. On GPT-6 models, `temperature` is accepted only when reasoning effort is `none`. Terra supports `none`. GPT-6 Astra and GPT-6.1 Sol do not. Current Claude Sonnet models reject `temperature`.
- **Why not Luna first.** `gpt-6-luna` is cheaper (`$0.10` / `$0.50` per 1M tokens) and also supports `reasoning_effort: none`. The first run uses Terra so both architectures share one capable current model. Luna stays planned for a later cost-sensitivity run and for H7: the multi-agent advantage should shrink as the base model gets stronger.
- **Why temperature 0.** Temperature controls how widely the model samples the next token. If one arm ran hotter than the other, an EM gap could come from sampling noise. `temperature: 0` makes each call pick the highest-probability token, which cuts run-to-run answer flips on the same question. That matters here because EM is binary, and the smoke set is only 50 questions.
- **Caveat.** Temperature `0` reduces variance. It does not make the API fully deterministic. Raw completions still need to be logged. On Terra, `temperature: 0` is accepted only when `reasoning_effort` is `none`.
- **Draft sentence.** The first run used `gpt-6.1-terra` with temperature 0 and reasoning effort none, so both architectures shared one current model that still accepts temperature 0, and a quality difference can be read as an architecture difference.
- **Report use.** In Setup, name `gpt-6.1-terra`, `temperature: 0`, and `reasoning_effort: none`. Say why Terra was chosen, and why temperature was held at 0. Point to `configs/experiment.yaml`. Do not invent run numbers here.

### 2026-12-26 — Phase 0 — Dataset loader

- **Done.** `src/dataset/hotpot.py` loads HotpotQA distractor validation and formats paragraphs as `[index] Title` plus sentence labels `[index.sentence_index]`.
- **Checked.** Validation load returned 7,405 examples. The first example has 10 paragraphs.
- **Caveat.** Both architectures must later run on the same saved subset IDs.

### 2026-12-28 — Phase 0 — Fair, good prompts

- **Decision.** Both architectures get good prompts. The single agent is a well-prompted baseline: guided steps (`read → reason → answer`), constraints, and `FINAL ANSWER: ...`.
- **Why.** The claim under test is scoped context. If the single agent is weakly prompted, a multi-agent win does not prove Point 1. The null hypothesis is that multi-agent does not beat a well-prompted single agent (PRD §2.5).
- **Fairness.** Same model, temperature, and output cap. Prompt quality stays high on both arms. Multi-agent prompts are narrower because each stage sees scoped context. That is the planned difference.
- **Not used.** A tool-calling system prompt with few-shot refund examples. This run has no tools.
- **Few-shot.** Optional. If added, use the same kind of short examples on both answering prompts, and keep them off the eval subset.
- **Draft sentence.** The single-agent baseline used a guided prompt with constraints and a strict answer line, so a multi-agent quality gain can be compared against a strong single-agent prompt.
- **Report use.** In the verdict, say whether the single agent was well prompted. Do not claim a multi-agent win until that is true.

### 2026-12-28 — Phase 0 — Why HotpotQA, and why cite indices

- **Decision.** Use HotpotQA distractor because the questions are multi-hop and each question has distractor paragraphs. Cite paragraph and sentence indices on the multi-agent path.
- **Why this dataset.** A multi-hop question needs facts from two places. Example: “Were Scott Derrickson and Ed Wood of the same nationality?” Hop 1 finds Derrickson is American. Hop 2 finds Ed Wood is American. The answer is `yes`. Each question also has 10 paragraphs: 2 useful, 8 distractors. That noise is what the single agent must read through, and what the multi-agent retriever can drop.
- **Why this fits the comparison.** The single agent sees all 10 and answers. The multi-agent path splits the work: retrieve, reason, verify, and one retry handoff if the check fails. Both arms get the same question and the same 10 paragraphs.
- **Why cite indices.** Stages pass numbers, then the supervisor keeps the matching text. The retriever returns paragraph indices such as `[2, 7]`. The reasoner cites sentences such as `[2.0]` and `[7.0]`. The supervisor gives only those sentences to the verifier. The retry handoff reuses the same paragraph indices and the prior citations.
- **Draft sentence.** We used HotpotQA distractor because its multi-hop questions and extra paragraphs match a retrieve-then-reason split, and the multi-agent stages cite paragraph and sentence indices when they pass work to the next stage.
- **Report use.** In Setup, say why this dataset fits the single-agent vs multi-agent test. Say that multi-agent citations use `[paragraph]` and `[paragraph.sentence]` labels.

### 2026-12-28 — Phase 0 — EM / F1 scoring

- **Done.** `src/eval/metrics.py` scores answers with official HotpotQA normalization, Exact Match, and token F1.
- **Normalization.** Lowercase, remove punctuation, remove `a` / `an` / `the`, collapse whitespace.
- **Yes/no rule.** If either side is `yes`, `no`, or `noanswer` and the two sides differ, F1 is 0. This matches `hotpot_evaluate_v1.py`.
- **Checked.** `"The Chief of Protocol."` matches `"chief of protocol"`. `"yes"` vs `"no"` scores 0. `"Shirley Temple"` vs `"Shirley Temple Black"` has EM 0 and F1 0.8.
- **Draft sentence.** Answers were scored with official HotpotQA normalization, Exact Match, and token F1.

### 2026-12-28 — Phase 0 — Metrics list, and why we normalize

- **Decision.** Every run reports quality, reliability, delay, and cost. Both arms use the same metrics.
- **Quality.** Exact Match (EM) and token F1 after normalization. Also break down by `type` and `level`.
- **Reliability.** Hallucination rate and mis-citation rate. Supporting Facts EM / F1 is optional later.
- **Delay.** End-to-end latency, LLM call latency, orchestration overhead, p50 and p95.
- **Cost.** Input, output, and total tokens; LLM call count; estimated USD; cost per correct answer; EM per 1k tokens.
- **Why normalize.** The model may write `The Chief of Protocol.` when gold is `Chief of Protocol`. Cleaning both sides first stops capitals, a period, or `the` from counting as a wrong answer.
- **Simple example.** Gold: `Chief of Protocol`. Model: `The Chief of Protocol.` After lowercase, remove punctuation, remove `the`, and collapse spaces, both become `chief of protocol`. EM = 1.
- **Partial credit.** Gold `Shirley Temple Black` vs model `Shirley Temple`: EM = 0, F1 gives partial credit for the overlapping words.
- **Draft sentence.** We cleaned each predicted answer and the gold answer before scoring EM and F1, and we also logged delay and token cost for both architectures.
- **Report use.** In Setup, list the metrics. In Quality, say that answers were normalized before comparison with gold. Do not invent scores here.

### 2026-12-28 — Phase 0 — Subset IDs

- **Done.** `scripts/generate_subsets.py` wrote `data/subsets/validation_50.json` and `validation_500.json` with seed 42.
- **Checked.** 50 unique IDs, 500 unique IDs, all from the 7,405 validation examples. The 50 smoke IDs are the first 50 of the 500 pilot IDs.
- **Decision.** Both architectures must use these saved ID files. Do not resample at run time.
- **Why only part of the questions.** Full validation has 7,405 questions. Running all of them on both arms costs more tokens and time. We start with a shuffled subset, then grow.
- **How.** Load the 7,405 Hugging Face validation IDs, shuffle with seed 42, save 50 IDs for smoke and 500 IDs for the pilot. The final run uses all 7,405.
- **Stages.** 50 smoke → 500 pilot → 7,405 full validation.
- **Draft sentence.** To save cost, we shuffled HotpotQA distractor validation with seed 42 and first evaluated 50 questions, then 500, then the full 7,405.
- **Report use.** In Setup, say the early runs used a fixed shuffled subset, and the final benchmark used the full validation split.
- **Superseded.** The 2026-12-28 scope cut below replaces the 500 / 7,405 plan.

### 2026-12-28 — Phase 0 — Scope cut: 50 smoke, then 1,000 for the report

- **Decision.** Smoke-run 50 questions first. The final report uses a fixed 1,000-question sample. Do not run the full 7,405 validation set.
- **Why.** A full both-arm Terra run is roughly tens of dollars, plus reruns. 50 is enough to debug. 1,000 is enough for a sample comparison of quality, delay, and cost.
- **How.** Shuffle the 7,405 Hugging Face validation IDs with seed 42. Save 50 IDs in `data/subsets/validation_50.json` and 1,000 IDs in `data/subsets/validation_1000.json`. The 50 smoke IDs are the first 50 of the 1,000.
- **Cleanup.** Removed unused `data/subsets/validation_500.json`. The current ID files are 50 and 1,000.
- **Caveat.** Report numbers are from 1,000 questions, not from the full validation split. Say that in Setup.
- **Fairness.** Debug prompts on the 50. Do not retune prompts on the 1,000 after seeing those scores.
- **Draft sentence.** To save cost, we shuffled HotpotQA distractor validation with seed 42, smoke-tested 50 questions, and wrote the report from a fixed 1,000-question sample. We did not run the full 7,405 set.
- **Report use.** In Setup, name the 50 and 1,000 files, and state that the full 7,405 run was skipped.

### 2026-12-28 — Phase 0 — Shared LLM client and I/O helpers

- **Done.** `src/llm/client.py` is the shared wrapper for every model call. `src/utils/io.py` loads YAML configs and reads/writes JSONL logs.
- **Call settings.** The client reads `gpt-6.1-terra`, `temperature: 0`, `reasoning_effort: none`, and `max_output_tokens: 1024` from `configs/experiment.yaml`.
- **Logged per call.** Input tokens, output tokens, latency, and estimated USD from `configs/pricing.yaml`.
- **Hook.** Optional before/after hooks sit on the client. Budget checks can attach later. No live API call was made in this step.
- **Checked.** A fake completion returned usage, cost, and hook events. Config load and JSONL round-trip also passed.
- **Draft sentence.** Both architectures used one shared LLM client with the same model settings, and each call logged tokens, latency, and estimated cost.

### 2026-12-29 — Phase 0 — Cost metrics

- **Decision.** Every run logs token and USD cost for both architectures. Multi-agent also logs per-agent tokens.
- **Per call.** `src/llm/client.py` records input tokens, output tokens, total tokens, latency, and estimated USD.
- **Per question.** Also log LLM call count. Multi-agent expected to use more calls and more tokens (H5, about ≥1.5× tokens).
- **Prices.** `gpt-6.1-terra`: $1.00 / 1M input, $5.00 / 1M output. Later `gpt-6-luna`: $0.10 / $0.50.
- **Formula.** `(input_tokens × input_price + output_tokens × output_price) / 1,000,000`.
- **Simple example.** Terra call with 1,000 input tokens and 20 output tokens costs `$0.0011`.
- **Efficiency.** Cost per correct answer = total cost / EM-correct count. EM per 1k tokens = EM / (total_tokens / 1000). EM per second = EM / latency_seconds.
- **Draft sentence.** We estimated cost from logged tokens and `configs/pricing.yaml`, then compared cost per correct answer and EM per 1k tokens across the two architectures.
- **Report use.** In Cost, show tokens, USD, call count, per-agent breakdown, and the efficiency ratios. Do not invent run numbers here.

### 2026-12-29 — Phase 0 — Remaining setup: subset load, metrics, traces, comparison

- **Done.** `load_hotpot_subset()` loads the saved ID files in order. `src/eval/metrics.py` now aggregates EM / F1 overall and by type / level, plus delay, tokens, cost, and efficiency ratios.
- **Done.** `src/eval/parse.py` extracts `FINAL ANSWER:` and rejects a missing answer line. `src/eval/reliability.py` flags hallucination and mis-citation. `src/utils/tracing.py` writes JSONL traces. `src/eval/compare.py` writes `comparison.json` and `comparison.md`.
- **Hallucination proxy.** An answer is flagged if a cited sentence is absent from the 10 paragraphs, or if a non-yes/no answer cannot be found in that context. Yes/no answers are scored through citations when citations exist.
- **Mis-citation proxy.** A row is flagged when a cited paragraph is not a gold supporting-fact title. Rows with no citations are left unscored. Single-agent citations stay optional in v1.
- **Caveat.** These reliability checks are automated proxies, not a human audit. Supporting Facts EM / F1 is still optional for v1.1.
- **Checked.** Unit tests cover normalization, parsing, subset order, reliability flags, tracing, and comparison files. No live API call was made.
- **Draft sentence.** Answers were scored with official HotpotQA EM / F1, and reliability was estimated by checking whether answers and citations were grounded in the provided paragraphs.
- **Still to do.** Implement the single-agent solver and multi-agent workflow. No experiment numbers exist yet.

### 2026-12-29 — Phase 1 — Single-agent solver and runner

- **Done.** `src/agents/single.py` fills `prompts/single_agent.txt` with the question and all 10 paragraphs, calls the shared client, and stops on `FINAL ANSWER:` or the 3-turn cap.
- **Done.** `python -m src.runner.experiment --architecture single` writes `predictions.jsonl`, `metrics.json`, and `traces.jsonl`. It resumes from completed IDs unless `--no-resume` is set.
- **Turn rule.** If a turn has no parseable `FINAL ANSWER:` line, the runner asks the same agent to continue. The 10 paragraphs stay in the conversation. After 3 turns with no parseable answer, the row is marked `incomplete` and scored as an empty prediction.
- **Citations.** Single-agent citations stay optional and unscored in v1, so mis-citation is left unscored on this arm.
- **Checked.** Unit tests cover prompt fill, the turn cap, resume, and artifact writing with a fake client. No live API call was made in this step, so there are still no smoke-set scores.
- **Draft sentence.** The single-agent baseline saw all 10 paragraphs on every turn, used a guided prompt, and had to end with `FINAL ANSWER:`.
- **Still to do.** Run the 50-question smoke set with a live model, then implement the multi-agent workflow.

### 2026-12-29 — Phase 1 — Load OPENAI_API_KEY from .env

- **Decision.** Live runs read `OPENAI_API_KEY` from a gitignored `.env` file. `.env.example` is the committed template.
- **Why.** The key should stay out of source files and shell history when possible. The runner and the shared LLM client load `.env` automatically.
- **Rule.** An already exported environment variable wins over the file. Do not commit `.env`.

### 2026-12-26 — Phase 0 — Still to do

- Implement the single-agent solver and multi-agent workflow.
- No experiment numbers exist yet. `report/report.md` stays a draft until a scored run is logged.
