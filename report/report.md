# A Comparison of Single-Agent and Multi-Agent Architectures on HotpotQA

**Author:** [Yang Liu]  
**Date:** 30 December 2026

## Abstract

Multi-agent systems are often proposed for multi-step reasoning on the claim that each stage can work from a smaller and more relevant context. This study tests that claim on HotpotQA in the distractor setting, where each question is paired with 10 paragraphs and only two of them support the answer. We compare a well-prompted single agent, which reads all 10 paragraphs, with a code-supervised workflow of a retriever, a reasoner, and a verifier. Both systems used `gpt-6.1-terra`, temperature 0, and the same sample of 1,000 validation questions. The single agent reached Exact Match 0.614 and token F1 0.802. The multi-agent workflow reached Exact Match 0.635 and token F1 0.807. Its automated hallucination rate was 0.047, compared with 0.069 for the single agent. The quality difference is small. Multi-agent inference used 1.77 times as many tokens, cost $3.68 compared with $1.88, and had 3.82 times the p95 latency. Cost per correct answer was $0.0058 compared with $0.0031. On this task, the single agent achieved similar answer quality with lower cost and a faster response. When the full context already fits in one prompt, the measured evidence favors the single-agent design.

**Keywords:** multi-agent systems; large language models; multi-hop question answering; HotpotQA; context isolation

## 1. Introduction

HotpotQA questions need facts from more than one document (Yang et al., 2018). In the distractor setting, each question comes with 10 paragraphs. Two of them support the answer. The other eight are distractors. A single language-model agent can read all 10 paragraphs and answer. A multi-agent system can split the same job into retrieve, reason, and verify, and can drop unused paragraphs between those stages.

The two designs spend context differently. The single agent keeps every paragraph in view, including the distractors. The multi-agent workflow gives each stage a smaller payload. That smaller payload may reduce interference from irrelevant text (Shi et al., 2023). It also adds model calls, so any quality gain has to be weighed against delay and token cost (Gao et al., 2025).

This study was designed to test whether that split improves answer quality. The research question is:

> For multi-hop QA on HotpotQA distractor, does splitting work across a retriever, a reasoner, and a verifier — each seeing only task-relevant context — improve answer quality and reduce hallucination, and if so, at what cost in latency and tokens?

The claim under test is **scoped context**. Irrelevant paragraphs that remain in the prompt can interfere with the answer. The multi-agent workflow gives each stage only the context required for its own task. Quality, hallucination, and citation test that claim. Latency and token cost are the trade-off. A useful result is a measured answer to the research question, including a result in which the single agent remains competitive.

**Contributions.**

1. A controlled comparison of a well-prompted single agent and a code-supervised multi-agent workflow on the same HotpotQA questions, model, and decoding settings.
2. Joint measurement of answer quality, reliability, latency, and token cost on a fixed 1,000-question sample.
3. An empirical finding that, on this task, the two architectures reach similar answer quality, while the single agent is cheaper and faster.

## 2. Related Work

### 2.1 Multi-hop question answering

Yang et al. (2018) introduced HotpotQA as a Wikipedia question-answering set whose questions require reasoning over multiple supporting documents. The set includes bridge questions, where an intermediate entity connects two facts, and comparison questions, where two entities are compared. The distractor setting supplies gold paragraphs together with distractor paragraphs. Official scoring uses Exact Match and token F1 after normalization, and the dataset also labels supporting facts. This study uses those answer metrics. Supporting-fact prediction is outside the primary score.

### 2.2 Distractors and long-context use

Shi et al. (2023) showed that irrelevant sentences in the prompt sharply reduce reasoning accuracy, even when the added text leaves the gold solution unchanged. Their mitigations are prompting and self-consistency on arithmetic problems. Liu et al. (2024) showed that models use long context unevenly: accuracy falls when the relevant passage sits among distractors, especially in the middle of the input. That paper studies passage position. This study holds paragraph order fixed and asks whether dropping unselected paragraphs before the answering stage changes HotpotQA answers. Both papers motivate the scoped-context claim. Neither compares these two agent architectures.

### 2.3 Multi-agent systems, debate, and cost

Gao et al. (2025) compared multi-agent and single-agent systems across coding, math, and planning tasks. They report that multi-agent systems can solve some tasks a single agent misses, and that the multi-agent advantage shrinks as the base model gets stronger, while interaction cost remains. Their tasks and their multi-agent setups differ from this HotpotQA workflow. Du et al. (2024) showed that several copies of a model can improve factuality by debating over rounds. This study uses one scoped verifier check, with at most one retry. The single-agent baseline is a guided read-reason-answer prompt. Yao et al. (2023) is background for agent loops and is not the baseline implemented here.

### 2.4 Gap

Prior work shows that distractors hurt reasoning, and that multi-agent systems can change both quality and cost. The missing comparison is a HotpotQA distractor test of a strong single-agent baseline against a fixed retrieve-reason-verify workflow whose coordinator is code, with quality, delay, and token cost measured on the same questions. That is the comparison reported here.

## 3. Research Question and Hypotheses

The claim under test is scoped context. The single agent sees all 10 paragraphs on every call. The multi-agent workflow lets the retriever read all 10, then the supervisor drops unselected paragraphs before the reasoner is called, and later keeps only the answer and cited sentences for the verifier.

| ID | Hypothesis |
|---|---|
| H1 | Multi-agent achieves higher EM / F1, especially on `hard` and `bridge` questions. |
| H2 | Multi-agent produces fewer hallucinations. |
| H3 | Multi-agent produces fewer mis-citations. |
| H4 | Multi-agent has at least 2× latency versus the single agent. |
| H5 | Multi-agent consumes at least 1.5× tokens. |
| H6 | The single agent is more cost-efficient per correct answer on `easy` questions. |
| H7 | The multi-agent advantage diminishes when the base model is stronger. |

The null hypothesis is that context splitting leaves answer quality close to that of a well-prompted single agent, and still costs more and runs slower. The scoped-context claim is treated as supported if multi-agent shows a meaningful improvement on at least two of answer EM / F1, hallucination rate, and mis-citation. The article then reports whether any gain is worth the extra delay and cost. H7 concerns model strength and remains outside the present run.

## 4. Method

### 4.1 Dataset and evaluation subset

The study uses HotpotQA in the distractor setting. Each example contains a question, a short gold answer, a type (`bridge` or `comparison`), a level (`easy`, `medium`, or `hard`), 10 titled paragraphs, and gold supporting facts.

HotpotQA was chosen because the questions are multi-hop and the distractor setting supplies unused paragraphs. A multi-hop question needs facts from two places. In the example “Were Scott Derrickson and Ed Wood of the same nationality?”, the first hop finds that Derrickson is American, the second hop finds that Ed Wood is American, and the answer is `yes`. Each question also has 10 paragraphs: 2 supporting paragraphs and 8 distractors. The single agent must read through that noise. The multi-agent retriever can drop it. Both arms receive the same question and the same 10 paragraphs.

The reported comparison uses a fixed sample of 1,000 validation questions. Validation IDs were shuffled with seed 42. The 50 smoke-test IDs are the first 50 of that same shuffled 1,000. Both architectures ran on that identical question list. The reported numbers come from this 1,000-question sample. The full 7,405-question validation split was not run.

Paragraphs were formatted with stable indices. A paragraph is labeled `[index] Title`. A sentence is labeled `[index.sentence_index]`. Multi-agent stages cite these indices when they pass work forward. The retriever returns paragraph indices such as `[2, 7]`. The reasoner cites sentences such as `[2.0]` and `[7.0]`. The supervisor then keeps only the matching text. Index citations keep the handoff short and make the scoped payload checkable.

### 4.2 Model, temperature, and shared call settings

Both arms used `gpt-6.1-terra` with temperature 0, reasoning effort none, and a maximum of 1,024 output tokens. The independent variable is architecture. Shared decoding settings keep a quality difference from being read as a model or sampling difference.

Terra was chosen as a current capable model that still accepts the settings this benchmark requires. GPT-4o is scheduled to shut down on the OpenAI API on 2027-01-14. On GPT-6 models, temperature is accepted when reasoning effort is none. Terra supports that setting. Current Claude Sonnet models reject temperature. A cheaper model was left unused in this reported run so that both architectures shared one capable model.

Temperature controls how widely the model samples the next token. Temperature 0 makes each call select the highest-probability token and reduces run-to-run answer flips. That control matters because Exact Match is binary. Temperature 0 reduces variance. It does not make the API fully deterministic, so raw completions were logged. On Terra, temperature 0 is accepted when reasoning effort is `none`.

### 4.3 Single-agent workflow

One agent received the question and all 10 paragraphs and produced the final answer. The single-agent prompt is a strong baseline: a role, guided steps (read, reason, answer), constraints, and a strict final-answer line. The agent answered directly, with no sub-agents and no tools. The same 10 paragraphs stayed in context on every turn.

```mermaid
flowchart TD
  in["Question + all 10 paragraphs"]
  agent["Single agent: read, reason, answer"]
  parse{"FINAL ANSWER line parsed?"}
  more{"Turns remaining?"}
  cont["Continue turn; same 10 paragraphs stay in context"]
  done["Final answer"]
  empty["Empty prediction; scored as incorrect"]
  in --> agent --> parse
  parse -->|yes| done
  parse -->|no| more
  more -->|"yes, under 3 turns"| cont --> agent
  more -->|no| empty
```

The agent could take 1–3 turns. Extra turns finished a missing answer line. After 3 turns with no parseable final-answer line, the item was marked incomplete and scored as an empty prediction. On this run, all 1,000 single-agent questions finished with a parsed answer line. Single-agent citations were optional and unscored.

### 4.4 Multi-agent workflow and context isolation

The multi-agent arm is a fixed workflow of three LLM sub-agents, coordinated by a code supervisor that makes no LLM calls.

```mermaid
flowchart TD
  in["Question + 10 paragraphs"]
  retriever["Retriever reads all 10 and returns top-k indices"]
  filter["Supervisor drops unselected paragraphs"]
  reasoner["Reasoner reads top-k only; returns answer and sentence citations"]
  cited["Supervisor keeps the answer and cited sentences"]
  verifier["Verifier checks grounding; returns pass or fail"]
  retry["One reasoner retry on the same top-k plus the fail note"]
  recheck["Verifier checks the revised answer once"]
  done["Final answer"]
  in --> retriever --> filter --> reasoner --> cited --> verifier
  verifier -->|pass| done
  verifier -->|first fail| retry --> recheck
  recheck -->|pass or second fail| done
```

The four jobs are:

- **Retriever.** Read all 10 paragraphs. Select the useful ones. Return their indices. Do not answer.
- **Reasoner.** Read only the kept paragraphs. Answer the question. Cite the sentences used.
- **Verifier.** Read the question, the answer, and the cited sentences. Return pass or fail. Do not write a new answer. Do not use the gold answer.
- **Supervisor.** Run the stages in order. After retrieval, drop unused paragraphs. After reasoning, keep only the cited sentences. On the first fail, return the work to the reasoner once.

The retriever returned 3 paragraphs. A verifier pass means the cited sentences support the answer. Official correctness is scored later against the gold answer.

### 4.5 Multi-agent retry algorithm

The retry exists because the verifier can fail the first answer. The single agent has no verifier, so it has no fail-and-retry step. Its extra turns only complete a missing answer line.

The retry proceeds as follows.

1. Run retrieve, then reason, then verify.
2. If the verifier returns `pass`, keep that answer and stop.
3. If the verifier returns `fail`, call the reasoner once more. The retry sees the same top-k paragraphs, the prior answer, the prior citations, the issue code, and the short feedback. The retriever does not run again. Unused paragraphs stay dropped.
4. The verifier checks the revised answer once.
5. A pass keeps the revised answer. A second fail stops the question. If the second fail repeats the first issue code, the run stops on a repeated issue. Otherwise it stops as still failing. There is no third attempt.

Caps were 6 model calls, 1 retry, and 20,000 tokens per question. A budget stop ends the question as incomplete. The stages run in sequence. Each step needs the previous result. Both arms receive the same raw 10 paragraphs.

### 4.6 Prompt revision after the first smoke test

Prompts were debugged on the 50-question smoke set and then held fixed for the 1,000-question run. The first multi-agent smoke run completed retrieve, reason, verify, and retry. The retriever kept both gold paragraphs on all 50 questions. The answering and checking prompts were still too loose.

Three failure patterns appeared. The reasoner sometimes refused with “Cannot be determined from the provided paragraphs,” and the verifier passed that refusal. On retry, a correct first answer such as `No` or `Bass` could be failed because the cited sentences implied the fact without restating it, after which the retry wrote “Not established” or “Not stated.” These smoke traces are diagnostic. They are not the 1,000-question result.

Three prompts were then revised on the 50-question set only.

- Reasoner prompt: give the best short answer; answer yes or no when the question asks yes or no; do not refuse with “cannot be determined,” “not stated,” or “not established.”
- Reasoner retry prompt: keep a yes/no answer as yes or no; do not replace a short answer with those refusal phrases.
- Verifier prompt: fail a refusal; pass a yes/no answer that follows from the cited sentences even if those sentences do not use the words yes or no.

The retriever prompt was left unchanged. After the revision, the 50-question multi-agent smoke Exact Match matched the single-agent smoke Exact Match. The 1,000-question run used the revised prompts.

### 4.7 Metrics

Every run reports quality, reliability, delay, and cost. Both arms use the same metrics.

**Normalization.** Predicted and gold answers were cleaned before scoring. Normalization lowercases the text, removes punctuation, removes `a`, `an`, and `the`, and collapses whitespace. This step stops capitals, a final period, or the article `the` from counting as a wrong answer. For example, gold `Chief of Protocol` and prediction `The Chief of Protocol.` both become `chief of protocol`, so Exact Match is 1. Normalization is a limited procedure. It does not fully resolve curly quotation marks, dashes, hyphens, paraphrase, or word-form variation, so it cannot guarantee a fully accurate score. A second language model could be used as a judge of meaning, but that additional evaluation would add cost. This study therefore relies on official normalization and automated string checks.

**Quality.** Exact Match and token F1 after that normalization, overall and by type and level. Exact Match is 1 only when the normalized strings are identical. Token F1 gives partial credit for overlapping words. If either side is `yes`, `no`, or `noanswer` and the two sides differ, F1 is 0, matching the official HotpotQA scorer.

**Reliability.** Hallucination rate and mis-citation rate. An answer is flagged as a hallucination if a cited sentence is absent from the 10 paragraphs, or if a non-yes/no answer cannot be found in that context after normalization. A row is flagged as a mis-citation when a cited paragraph is outside the gold supporting-fact titles. Single-agent citations were optional, so mis-citation is reported for the multi-agent arm only. These checks are automated proxies. They inherit the limits of string normalization.

**Delay.** End-to-end latency as mean, p50, and p95; per-stage time; and orchestration overhead. The latency ratio is multi-agent p95 divided by single-agent p95.

**Cost.** Input, output, and total tokens; LLM call count; and estimated USD. For Terra, cost is (input tokens × 1.00 + output tokens × 5.00) / 1,000,000. A call with 1,000 input tokens and 20 output tokens costs $0.0011. Efficiency ratios are cost per correct answer, Exact Match per 1,000 tokens, and Exact Match per second. Cost per correct answer is total cost divided by the Exact Match count. Exact Match per 1,000 tokens is Exact Match divided by total tokens / 1,000. Multi-agent runs also record tokens by stage.

Paired Exact Match outcomes were compared with an exact McNemar test on the discordant questions. The token F1 difference was summarized with a paired bootstrap of 5,000 resamples and seed 42.

### 4.8 Controlled variables and fairness

The independent variable is architecture. Both arms used the same model, temperature, reasoning effort, output cap, and question list. Both arms used task-fit prompts. The single-agent prompt was a guided baseline, so the quality comparison is against a competent one-call system. The planned prompt difference is context scope. Prompts were revised on the 50-question smoke set and were held fixed for the 1,000-question run.

## 5. Results

All numbers below come from the fixed 1,000-question sample. Each architecture was scored on the same 1,000 questions.

### 5.1 Answer quality

| Architecture | N | EM | F1 | Correct answers |
|---|---:|---:|---:|---:|
| Single | 1000 | 0.614 | 0.802 | 614 |
| Multi | 1000 | 0.635 | 0.807 | 635 |

Multi-agent Exact Match is higher by 0.021, or 21 questions. Token F1 is higher by 0.005. On the same questions, both arms were correct on 595, only multi-agent was correct on 40, only the single agent was correct on 19, and both were wrong on 346. An exact McNemar test on the 59 discordant questions gives a two-sided p-value of 0.0086. The Exact Match difference is detectable and small. The paired bootstrap 95% interval for the F1 difference is -0.006 to 0.017, which includes zero. Exact Match therefore favors multi-agent by a narrow margin, and token F1 is close to a tie.

### 5.2 Hallucination and citation

| Architecture | Hallucination rate | Mis-citation rate |
|---|---:|---:|
| Single | 0.069 | — |
| Multi | 0.047 | 0.068 |

The hallucination proxy flagged 69 single-agent answers and 47 multi-agent answers. Multi-agent produced fewer flagged answers on this automated check. The check is a normalized string comparison against the provided paragraphs. It can flag a grounded paraphrase, a curly quotation mark, or a refusal, so the rates are approximate. Mis-citation is scored on the multi-agent arm, where citations are required. On that arm, 68 answers cited a paragraph outside the gold supporting-fact titles. A mis-citation flag can still accompany a correct answer: 32 of those 68 answers matched gold under Exact Match.

### 5.3 Latency

| Architecture | Mean ms | p50 ms | p95 ms |
|---|---:|---:|---:|
| Single | 1550 | 1449 | 2251 |
| Multi | 5571 | 5215 | 8610 |

The latency ratio, multi-agent p95 divided by single-agent p95, is 3.824. Multi-agent is slower because each question uses at least three sequential model calls. Mean stage latency was 1,937 ms for the retriever, 1,917 ms for the reasoner, and 1,707 ms for the verifier. Mean orchestration overhead was 10.5 ms. The delay comes from the extra model calls. Supervisor time is a small part of the wall-clock total.

### 5.4 Token cost

| Architecture | Input tokens | Output tokens | Total tokens | LLM calls | USD | Cost / correct | EM / 1k tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single | 1,824,552 | 11,273 | 1,835,825 | 1,000 | 1.8809 | 0.0031 | 0.000334 |
| Multi | 3,141,778 | 107,667 | 3,249,445 | 3,122 | 3.6801 | 0.0058 | 0.000195 |

Multi-agent used 1.770 times the tokens and 1.96 times the USD. The single agent answered each question in one call. Multi-agent used 3 calls on 939 questions and 5 calls on 61 questions, for 3,122 calls in total.

The retriever spent 1,871,598 tokens. That input volume is close to the whole single-agent arm, because the retriever still reads all 10 paragraphs. The reasoner spent 809,178 tokens. The verifier spent 568,669 tokens. Each later stage starts a new prompt and re-sends the question plus its slice of context.

### 5.5 Breakdown by question type and difficulty

| Group | N | Single EM | Single F1 | Multi EM | Multi F1 |
|---|---:|---:|---:|---:|---:|
| Bridge | 803 | 0.597 | 0.806 | 0.621 | 0.811 |
| Comparison | 197 | 0.685 | 0.784 | 0.690 | 0.790 |
| Hard | 1000 | 0.614 | 0.802 | 0.635 | 0.807 |

The Exact Match difference is larger on bridge questions, 0.621 compared with 0.597, than on comparison questions, 0.690 compared with 0.685. Every question in this sample is labeled `hard`. Difficulty comparisons inside this run are therefore limited to that label.

## 6. Discussion

### 6.1 Did scoped context improve quality?

The two architectures reached similar answer quality. Multi-agent Exact Match was higher by 2.1 percentage points, and token F1 differed by 0.5 points. The single agent was well prompted: the 50-question smoke run reached Exact Match 0.72, and the 1,000-question single-agent Exact Match is 0.614 on this harder mix. The comparison is therefore against a competent baseline.

H1 receives limited support. Exact Match rose from 0.614 to 0.635, more clearly on bridge questions than on comparison questions. F1 rose from 0.802 to 0.807, and the paired interval for that F1 difference includes zero. H2 is supported on the automated proxy: the hallucination rate was 0.047 compared with 0.069. H3 remains unscored on the single-agent arm. Exact Match and the hallucination proxy moved in the predicted direction. The size of the quality change is small.

A closer reading of the paired Exact Match wins helps interpret that small gap. Of the 40 questions that only multi-agent answered with Exact Match, 23 single-agent answers already contained the gold phrase and then added extra words, such as `Bass guitar` against gold `bass`, or `Yes, both are associated with Disney.` against gold `yes`. Five further single-agent misses used a curly apostrophe or quotation mark that the official normalizer leaves in place. The official scores remain the reported scores. These cases help explain why F1, which gives partial credit for overlapping tokens, stayed close.

The Exact Match gap is also a limited reading of dropped distractors. The retriever kept both gold paragraph titles on 981 of 1,000 questions, and on 39 of the 40 multi-only Exact Match wins. Of the 365 multi-agent Exact Match misses, 12 were missing a gold title. Most failures occurred after the useful paragraphs were available. Both arms received the same 10 paragraphs. The quality result is therefore a small official Exact Match difference, a near tie on F1, and a lower hallucination proxy.

### 6.2 Is the quality gain worth the extra delay and cost?

The quality and reliability differences are smaller than the delay and cost differences. H4 predicted at least 2× latency. The p95 ratio is 3.824. H5 predicted at least 1.5× tokens. The token ratio is 1.770. Cost per correct answer is $0.0058 for multi-agent and $0.0031 for the single agent. Exact Match per 1,000 tokens is 0.000195 compared with 0.000334. The single agent produces more Exact Match credit per token and per dollar.

The extra cost has a clear source. The retriever re-reads the full context. The reasoner and the verifier then each start from a new prompt. The supervisor adds almost no time and no model tokens. Coordination here is the extra calls and the repeated question text.

On this task, the single agent achieved similar answer quality with lower cost and a faster response. That is the practical answer to the research question.

### 6.3 Where the split helps or fails

The split’s Exact Match difference is larger on bridge questions, where Exact Match was 0.621 compared with 0.597. Comparison questions were already easier for the single agent, at 0.685, and multi-agent Exact Match was 0.690. H6 remains open because the sample contains `hard` questions only. A related observation is still available. These 10 paragraphs fit in one prompt, and the single agent answered them in about 1.5 seconds. Multi-agent Exact Match was slightly higher, so the shared context left a small quality difference. That difference was still too small to pay for three or more calls.

The split also introduces failure modes that a single call avoids. Multi-agent has more stages, so a weak reasoner, a strict verifier, or a poor retry can replace a usable first answer. The first 50-question smoke run showed that risk: the reasoner could refuse, the verifier could pass that refusal, and a retry could overturn a correct short answer. The prompts were revised on the smoke set before the 1,000-question run. On that later run, 6 of the 19 questions that only the single agent answered correctly still stopped after the verifier repeated the same issue, and several of those final answers were refusals such as “Cannot be determined.” Other single-agent wins are short-answer mismatches in the other direction, or a wrong entity chosen from paragraphs the retriever had kept. Extra stages therefore require tight sub-agent prompts. A single well-prompted call can be safer on this small task.

Both arms missed the same 346 questions. The split left most shared hard questions unsolved. A verifier `pass` records support from the cited sentences. Official correctness is a separate score.

### 6.4 Scope of the claim

A split into smaller sub-agents is often said to help in three ways: a smaller context, easier per-stage debugging, and a parallel run. This study measures the smaller context. Easier debugging and a parallel run are named here as design motives that this experiment leaves untested. The same is true of a fresh-context reviewer as its own effect, per-role models or permissions, background work, and a dynamic orchestrator that chooses sub-agents at runtime.

The reported numbers speak to scoped context, and to the delay and cost of that split. Every HotpotQA question in this workflow uses the same three stages, so the coordinator is code. The traces log each stage separately, so a bad answer can be inspected at retrieve, reason, or verify. This study leaves the time cost of that inspection unmeasured. The latency numbers describe a sequential workflow, because the reasoner needs the retriever result and the verifier needs the reasoner result.

### 6.5 When a single agent remains the better choice

A single agent remains a strong choice when the steps are tightly linked, when the task is small, when consistency matters, or when coordination costs more than the work. This run can speak to two of those cases.

The task is small: 10 paragraphs fit in one prompt. Multi-agent Exact Match was slightly higher on these `hard` questions, so a shared context still left a small quality difference. The second case decides the recommendation. Coordination cost more than the work. The extra delay and tokens were larger than the quality difference, and cost per correct answer was higher. Tightly linked coding steps, and agents conflicting on the same documents, remain wider design questions outside this dataset.

## 7. Limitations

- The reported comparison uses 1,000 validation questions from a 7,405-question split.
- Every question in this sample is labeled `hard`, so H6 on `easy` questions remains untested.
- The study uses the distractor setting. Live Wikipedia retrieval is a separate design.
- The reported comparison uses one model, `gpt-6.1-terra`. H7, the claim that a multi-agent advantage shrinks as the base model gets stronger, remains untested.
- Hallucination and mis-citation are automated proxies. A human audit would be a separate check. Mis-citation is scored on the multi-agent arm only.
- Official normalization is limited. It cannot guarantee a fully accurate Exact Match, F1, or hallucination score, because curly quotation marks, dashes, hyphens, paraphrase, and word-form variation may remain after cleaning. A second language model could judge meaning, but that evaluation was not used because it would add cost. This study therefore reports scores based on normalization and automated string checks.
- The multi-agent workflow is sequential. The latency numbers describe that sequential design.
- Parallel execution, per-stage debugging time, heterogeneous tools or models, and a dynamic LLM orchestrator lie outside this study.
- Temperature 0 reduces variance. API calls can still vary. This report uses one run of each arm.
- The first multi-agent smoke run used looser answering and checking prompts. Those prompts were revised on the 50-question set before the reported run. Residual refusal failures remain possible.

## 8. Conclusion

This study asked whether a retriever, a reasoner, and a verifier, each seeing only task-relevant context, would answer HotpotQA distractor questions more accurately and with fewer hallucinations than one agent reading all 10 paragraphs, and what that split would cost. On 1,000 questions with `gpt-6.1-terra`, multi-agent Exact Match was 0.635 compared with 0.614, token F1 was 0.807 compared with 0.802, and the hallucination rate was 0.047 compared with 0.069. Multi-agent used 1.77 times the tokens, cost about twice as much, and had 3.82 times the p95 latency. Answer quality was similar. The single agent was cheaper and faster. For this task, the evidence favors the single-agent design.

## Acknowledgements

An AI agent helped refine the code and the report structure, collect and evaluate the result data, and draw the tables. Source code is available at https://github.com/yangLiu57670838/single-agent-vs-multiple-agent.

## References

Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2024). Improving factuality and reasoning in language models through multiagent debate. In *Proceedings of ICML 2024*. https://arxiv.org/abs/2305.14325

Gao, M., Li, Y., Liu, B., Yu, Y., Wang, P., Lin, C.-Y., & Lai, F. (2025). Single-agent or multi-agent systems? Why not both? arXiv:2505.18286. https://arxiv.org/abs/2505.18286

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics*. https://arxiv.org/abs/2307.03172

Shi, F., Chen, X., Misra, K., Scales, N., Dohan, D., Chi, E., Schärli, N., & Zhou, D. (2023). Large language models can be easily distracted by irrelevant context. In *Proceedings of ICML 2023*. https://arxiv.org/abs/2302.00093

Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., & Manning, C. D. (2018). HotpotQA: A dataset for diverse, explainable multi-hop question answering. In *Proceedings of EMNLP 2018*. https://arxiv.org/abs/1809.09600

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. In *Proceedings of ICLR 2023*. https://arxiv.org/abs/2210.03629

## Appendix

### A. Example question

> **Q:** What government position was held by the woman who portrayed Corliss Archer in the film *Kiss and Tell*?  
> **A:** Chief of Protocol  
> **Hop 1:** Identify the actress who played Corliss Archer → Shirley Temple  
> **Hop 2:** Find the government position held by Shirley Temple → Chief of Protocol

### B. Prompt outlines

- Single-agent prompt: read all 10 paragraphs, reason, and end with a final-answer line. At most 3 turns.
- Retriever prompt: rank paragraphs and return exactly 3 indices.
- Reasoner prompt: answer from the kept paragraphs only, cite sentence indices, and give a short answer.
- Reasoner retry prompt: same kept paragraphs, plus the previous answer, citations, issue code, and verifier feedback.
- Verifier prompt: pass or fail the candidate answer against the cited sentences only.

### C. Additional tables

| Multi-agent stop reason | Questions |
|---|---:|
| Verifier passed | 963 |
| Repeated verifier issue | 36 |
| Still failing after retry | 1 |

| Paired Exact Match | Questions |
|---|---:|
| Both correct | 595 |
| Only multi-agent correct | 40 |
| Only single-agent correct | 19 |
| Both wrong | 346 |

| Retriever gold-title coverage | Questions |
|---|---:|
| Both gold titles in top-k | 981 |
| Only some gold titles in top-k | 18 |
| No gold title in top-k | 1 |
