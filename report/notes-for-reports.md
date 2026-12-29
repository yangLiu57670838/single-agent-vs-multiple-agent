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

### 2026-12-29 — Phase 1 — Single-agent smoke run

- **Done.** Live single-agent smoke run on `data/subsets/validation_50.json` with `gpt-6.1-terra`.
- **Checked.** 50 / 50 IDs matched the saved subset. All 50 parsed `FINAL ANSWER:` on turn 1.
- **Smoke numbers.** EM 0.72, F1 0.863, mean latency 1.55 s, estimated cost $0.092. These are smoke numbers, not the 1,000-question report result.
- **Caveat.** All 50 smoke questions are labeled `hard`. Comparison EM was 0.556. One hallucination flag looks like a curly-apostrophe grounding miss.
- **Draft sentence.** On the 50-question smoke set, the well-prompted single agent reached EM 0.72, so a later multi-agent gain has to beat a competent baseline.

### 2026-12-29 — Phase 2 — Multi-agent workflow

- **Done.** Code supervisor runs retrieve → reason → verify, with one reasoner retry. The supervisor makes no LLM calls.
- **Isolation.** Retriever sees all 10 paragraphs. Reasoner sees top-k only. Verifier sees the answer and cited sentences only. Retry reuses the same top-k.
- **Stop rules.** `pass`, `same_issue`, `still_failing`, or `budget_stop`. Caps come from `configs/multi_agent.yaml`.
- **Checked.** Unit tests cover isolation, pass, retry, same-issue stop, budget stop, and artifact writing with a fake client. No live multi-agent smoke numbers yet.
- **Still to do.** Run the 50-question multi-agent smoke set, then compare it with the single-agent smoke run.

### 2026-12-29 — Phase 2 — What each multi-agent stage does

- **Decision.** Describe each multi-agent stage in short, easy words. Use the same wording in the README and later in the report.
- **Retriever.** Read all 10 paragraphs. Pick the few that look useful. Return their numbers. Do not answer the question.
- **Reasoner.** Read only the kept paragraphs. Answer the question. Cite the sentences used.
- **Verifier.** Read the question, the answer, and the cited sentences. Check that those sentences support the answer. Return pass or fail. Do not write a new answer. Do not use the gold answer. Do not judge from outside knowledge.
- **Supervisor.** Code only. Run the steps in order. After retrieve, drop the unused paragraphs. After reason, keep only the cited sentences. On the first fail, send the reasoner back once with the same paragraphs and the fail note.
- **Why the verifier exists.** The reasoner already has an answer. That answer can still cite the wrong sentence, or state a fact the cited sentences do not say. The verifier checks that match. A pass means the cited sentences support the answer. It does not mean the answer matches gold.
- **Draft sentence.** In the multi-agent path, the retriever picks a few paragraphs, the reasoner answers from those paragraphs and cites sentences, and the verifier checks that the cited sentences support the answer. The code supervisor drops unused text between stages.
- **Report use.** In Method, list these four jobs in this short form. Say the verifier checks grounding in the cited sentences. Do not say it checks the answer from the model's own knowledge.

### 2026-12-29 — Phase 2 — Why multi-agent has one retry

- **Decision.** Keep one reasoner retry on the multi-agent path only. The single agent has no verifier, so it has no fail-and-retry step.
- **Purpose.** The verifier can fail the first answer. The retry gives the reasoner one chance to fix that gap: change the answer, or cite better sentences.
- **Why only multi-agent.** The single agent reads all 10 paragraphs and answers. Its extra turns, up to 3, only finish a missing `FINAL ANSWER:` line. The same 10 paragraphs stay in the chat. It has no pass/fail check.
- **What the retry sees.** The same top-k paragraphs as the first reasoner call, plus the prior answer, prior citations, issue code, and short feedback. The retriever does not run again. Unused paragraphs stay dropped.
- **What stays small.** The verifier still sees only the question, the answer, and the cited sentences. The retry itself goes back to the same kept paragraphs, because the reasoner may need another sentence from that set.
- **Stop.** After the retry, the verifier checks the new answer once. Pass keeps the new answer. A second fail stops. There is no third try.
- **Draft sentence.** Multi-agent retries once only after the verifier fails. The reasoner then sees the same kept paragraphs plus the fail note, and tries to fix the answer or the citations.
- **Report use.** In Method, say the retry exists because the verifier can fail. Say the retry reuses the same top-k. Do not say the retry uses a smaller paragraph set than the first reasoner call.

### 2026-12-29 — Phase 2 — Multi-agent smoke run, then prompt fix

- **Done.** Live multi-agent smoke run on `data/subsets/validation_50.json` with `gpt-6.1-terra`. Compared with the single-agent smoke run in `results/run_smoke/comparison.md`.
- **Pipeline check.** All 50 questions ran retrieve, reason, and verify. 4 questions retried. JSON parsed on every call. Retriever kept both gold paragraphs on all 50.
- **Smoke numbers.** Multi EM 0.70, F1 0.820. Single EM 0.72, F1 0.863. These are smoke numbers from the old prompts, not the 1,000-question report result.
- **Clearly broken.** The reasoner sometimes refused with "Cannot be determined from the provided paragraphs." The verifier passed that refusal. On two retries, a correct first answer (`No`, `Bass`) was failed for being implied rather than restated, then the retry wrote "Not established" or "Not stated in the provided paragraphs."
- **Prompt fix.** `prompts/reasoner.txt` and `prompts/reasoner_retry.txt` now require a short answer, and yes/no when the question asks yes or no. They forbid those refusal phrases. `prompts/verifier.txt` now fails a refusal, and can pass a yes/no that follows from the cited sentences.
- **Not changed.** Retriever prompt. The gold paragraphs were already in top-k. Other EM misses look like short-answer wording (`Armenia` vs `Armenian`, `Film director` vs `director`), not a broken stage.
- **Caveat.** The current smoke comparison used the old prompts. Rerun the 50-question multi-agent smoke set before reading those numbers as the fixed pipeline.
- **Draft sentence.** On the first multi-agent smoke run, retrieve, reason, verify, and retry all ran. The prompts were then tightened so the reasoner must give a short answer, and the verifier must fail a refusal.
- **Report use.** If the report uses smoke traces, say the first smoke run found refusal answers, and the prompts were fixed on the 50 before any 1,000-question run. Do not mix old-prompt smoke EM with later scores.

### 2026-12-29 — Phase 2 — Multi-agent smoke rerun after prompt fix

- **Done.** Reran the 50-question multi-agent smoke set after the prompt fix. Regenerated `results/run_smoke/comparison.md`.
- **Pipeline check.** All 50 questions ran retrieve, reason, and verify. 4 questions retried. Retriever kept both gold paragraphs on all 50.
- **Smoke numbers.** Multi EM 0.72, F1 0.856. Single EM 0.72, F1 0.863. Hallucination 0.04 multi vs 0.08 single. These are smoke numbers, not the 1,000-question report result.
- **What improved.** The earlier `No` and `Bass` retries now pass. Comparison EM rose from 0.333 to 0.444. Multi EM now matches single EM on this smoke set.
- **Still open.** One yes/no question still ended as `Cannot be determined` after retry: `5a8778d25542994846c1cd89`. The first reasoner answer was `Yes`. The verifier failed it, and the retry refused. The verifier then failed the refusal, and the run stopped on `same_issue`.
- **Other misses.** Most remaining EM misses are short-answer wording shared with the single agent, such as `Armenia` vs `Armenian` and `Film director` vs `director`.
- **Delay and cost.** Multi mean latency about 5.6 s vs 1.6 s single. Multi used 158 LLM calls and about $0.183 vs $0.092 single.
- **Draft sentence.** After the prompt fix, the 50-question smoke set had multi EM 0.72, matching the single agent, with higher delay and token cost.
- **Report use.** Use these rerun smoke numbers only as a debug check. The report numbers still come from the 1,000-question run.

### 2026-12-29 — Phase 2 — Plan if the 1,000-question Terra run is close

- **Decision.** After the 50-question smoke test, the result looks close. Next run both arms on the 1,000-question set with `gpt-6.1-terra`. If multi-agent cannot beat the single agent on that Terra run, then switch to the cheaper model `gpt-6-luna` and compare whether the gap changes when the model is weaker or cheaper.
- **Why.** Smoke EM was 0.72 on both arms after the prompt fix. A strong model may already ignore the 8 distractor paragraphs, so scoped context helps less. A cheaper model may need that split more. This is the planned H7 check.
- **Order.** Finish and report the Terra 1,000-question result first. Do not retune prompts on those 1,000 IDs. Then run both arms on Luna with the same IDs and the same prompts.
- **Fairness.** On each run, both arms share one model. Do not give multi-agent Terra and single-agent Luna. Do not keep changing models until multi-agent wins.
- **How to read it.** Terra tie or single-agent win, then Luna multi-agent win: the split helped more on the weaker or cheaper model. Both runs close: on this task the split did not buy quality, and it still cost more.
- **Draft sentence.** The 50-question smoke scores were close, so the 1,000-question Terra run comes next. If multi-agent does not beat the single agent there, a later Luna run will check whether the gap changes on a cheaper model.
- **Report use.** In Setup or Limitations, say the first report run uses Terra. If a Luna run is done, report it as the H7 check, not as a replacement for the Terra result.

### 2026-12-29 — Phase 2 — Smoke lesson: multi-agent risk if sub-agents are weak

- **Decision.** Record the 50-question smoke lesson: multi-agent has more ways to fail if each sub-agent is not designed well. A single well-prompted LLM call can be safer on this small task.
- **Why this showed up.** The single agent makes one call and keeps that answer. Multi-agent adds retrieve, reason, verify, and one retry. A weak reasoner, a strict verifier, or a bad retry can turn a usable first answer into a worse final answer.
- **First smoke fail.** The first multi-agent smoke run used the old prompts. Multi EM was 0.70 vs single 0.72. The pipeline ran, and the retriever kept both gold paragraphs. The failures were in the answering and checking prompts.
- **Fail 1.** Question `5a8778d25542994846c1cd89`: “Has Stefan Edberg won more events than Édouard Roger-Vasselin?” Gold `yes`. Single answered `Yes`. Multi reasoner answered `Cannot be determined from the provided paragraphs.` The verifier passed that refusal.
- **Fail 2.** Question `5a7f275d55429934daa2fd01`: “Are both Jonathan Marray and Wayne Black British?” Gold `no`. Single answered `No`. Multi first answer was `No`. The verifier failed it because the sentences said Black is from Zimbabwe, but did not use the words “not British.” The retry then answered `Not established`, and the verifier passed that refusal.
- **Fail 3.** Question `5a810d7655429903bc27b915`: “What instrument does Duff McKagan play on Macy Gray's single, Kissed It?” Gold `bass`. Multi first answer was `Bass`. The verifier failed it because the sentences named him as a bassist and said he featured on the song, but did not restate the instrument on that track. The retry then answered `Not stated in the provided paragraphs`.
- **Prompt fix.** We changed three prompts on the 50-question set only.
  - `prompts/reasoner.txt`: always give the best short answer; if the question asks yes or no, answer yes or no; do not answer with “cannot be determined”, “not stated”, or “not established”.
  - `prompts/reasoner_retry.txt`: keep a yes/no answer as yes or no; do not change a short answer into those refusal phrases.
  - `prompts/verifier.txt`: fail a refusal; pass a yes/no that follows from the cited sentences even if the sentences do not use the words yes or no.
- **After the fix.** The rerun multi EM rose to 0.72, matching the single agent. The `No` and `Bass` cases now pass. One refusal remained on the Edberg question after retry.
- **Caveat.** This is a smoke lesson from 50 hard questions, not the 1,000-question report result. Extra stages add extra failure points. That does not by itself prove multi-agent is worse. It shows the split needs tight sub-agent prompts.
- **Draft sentence.** The first 50-question multi-agent smoke run showed that a weak reasoner or verifier can refuse, or can overturn a correct first answer. Tightening those prompts raised multi EM from 0.70 to 0.72, matching the single agent on the smoke set.
- **Report use.** In Discussion or Limitations, say multi-agent has higher failure risk if the sub-agents are poorly designed. Give the first-smoke refusal and retry examples, then say the prompts were fixed on the 50 before the 1,000-question run. Do not treat the smoke scores as the report result.

### 2026-12-29 — Phase 3 — One command for both arms and comparison

- **Decision.** `python -m src.runner.experiment` now defaults to `--architecture both`. One command runs single-agent, then multi-agent, then writes `comparison.md` and `comparison.json`.
- **Output.** `--output results/run_001` writes `results/run_001/single/`, `results/run_001/multi/`, and the comparison files in `results/run_001/`.
- **Resume.** The same command resumes unfinished IDs. `--compare-only` rewrites the comparison files without new model calls.
- **Progress.** The terminal prints one line per question, so a 1,000-question run is visible without tailing `traces.jsonl`.
- **Draft sentence.** Both architectures were run from one command on the same saved IDs, and the comparison files were written at the end of that run.
- **Report use.** In Setup, give the one both-arm command. The older one-arm commands remain available.

### 2026-12-26 — Phase 0 — Still to do

- Implement the single-agent solver and multi-agent workflow.
- No experiment numbers exist yet. `report/report.md` stays a draft until a scored run is logged.
