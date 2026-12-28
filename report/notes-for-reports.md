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

### 2026-12-26 — Phase 0 — Dataset loader

- **Done.** `src/dataset/hotpot.py` loads HotpotQA distractor validation and formats paragraphs as `[index] Title` plus sentence labels `[index.sentence_index]`.
- **Checked.** Validation load returned 7,405 examples. The first example has 10 paragraphs.
- **Caveat.** Subset ID files are still placeholders. Both architectures must later run on the same saved IDs.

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

### 2026-12-26 — Phase 0 — Still to do

- Generate deterministic `validation_50.json` and `validation_500.json`.
- Implement the shared LLM client, EM/F1 scoring, single-agent solver, and multi-agent workflow.
- No experiment numbers exist yet. `report/report.md` stays a draft until a scored run is logged.
