# Scoped Context in Multi-Hop Question Answering: A Comparison of Single-Agent and Multi-Agent Architectures on HotpotQA

**Author:** [Author name]  
**Affiliation:** [Institution]  
**Date:** [Date]  
**Status:** Draft. Experiment numbers for the 1,000-question sample are not in yet.

## Abstract

_Write 150–250 words after the Results and Discussion are complete. State the problem, the two architectures, the dataset and model, the quality result, the delay and cost result, and the verdict._

**Keywords:** multi-agent systems; large language models; multi-hop question answering; HotpotQA; context isolation

## 1. Introduction

HotpotQA requires finding and combining facts from more than one paragraph. In the distractor setting, each question is paired with 10 paragraphs: 2 gold paragraphs and 8 distractors. A single language-model agent can read all 10 paragraphs and answer. A multi-agent system can split the same job into retrieve, reason, and verify, and can drop unused paragraphs between those stages.

The research question is:

> For multi-hop QA on HotpotQA distractor, does splitting work across a retriever, a reasoner, and a verifier — each seeing only task-relevant context — improve answer quality and reduce hallucination, and if so, at what cost in latency and tokens?

This study tests one claim: **scoped context**. Irrelevant paragraphs that remain in the prompt can interfere with the answer. The multi-agent workflow gives each stage only the context required for its own task. Quality, hallucination, and citation test that claim. Latency and token cost are the trade-off.

**Contributions.**

1. A controlled comparison of a well-prompted single agent and a code-supervised multi-agent workflow on the same HotpotQA questions, model, and decoding settings.
2. Joint measurement of answer quality, reliability, latency, and token cost.
3. A verdict on whether any quality gain pays for the extra delay and cost on this task.

Section 2 reviews related work. Section 3 states the hypotheses. Section 4 describes the method. Section 5 reports results. Section 6 discusses the trade-off and the scope of the claim. Section 7 lists limitations. Section 8 concludes.

## 2. Related Work

### 2.1 Multi-hop question answering

_Summarize HotpotQA: multi-hop questions, bridge and comparison types, the distractor setting, and answer EM / F1. Cite Yang et al. (2018)._

### 2.2 Distractors and long-context use

_Summarize evidence that irrelevant context reduces reasoning accuracy, and that models use long context unevenly. Cite Shi et al. (2023) and Liu et al. (2024). State that those papers motivate the scoped-context claim and do not themselves compare agent architectures on HotpotQA._

### 2.3 Multi-agent systems, debate, and cost

_Summarize prior comparisons of single-agent and multi-agent systems on quality and cost, and work on multi-agent debate. Cite Gao et al. (2025) and Du et al. (2024). If the single-agent baseline is described as a ReAct-style loop, also cite Yao et al. (2023)._

### 2.4 Gap

_State what this study adds: a HotpotQA distractor comparison of a strong single-agent baseline against a fixed retrieve–reason–verify workflow whose coordinator is code, with quality, delay, and token cost measured on the same questions._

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

The null hypothesis is that context splitting does not materially improve answer quality over a well-prompted single agent, and still costs more and runs slower. The scoped-context claim is supported if multi-agent improves at least two of answer EM / F1, hallucination rate, and mis-citation. The article then reports whether that gain is worth the extra delay and cost.

## 4. Method

### 4.1 Dataset and evaluation subset

The study uses HotpotQA distractor from Hugging Face (`hotpotqa/hotpot_qa`). Each example contains a question, a short gold answer, a type (`bridge` or `comparison`), a level (`easy`, `medium`, or `hard`), 10 titled paragraphs, and gold supporting facts.

To control cost, the reported comparison uses a fixed sample of 1,000 validation questions. Validation IDs are shuffled with seed 42. The 50 smoke IDs are the first 50 of that same shuffled 1,000. Both architectures run on the identical saved ID file. The full 7,405-question validation split is outside the reported sample. Paragraphs are formatted with stable indices so agents can cite `[paragraph]` and `[paragraph.sentence]` labels.

### 4.2 Single-agent baseline

One agent receives the question and all 10 paragraphs and produces the final answer. The prompt is a strong baseline: a role, guided steps (`read → reason → answer`), constraints, and a strict `FINAL ANSWER:` line. The agent may take 1–3 turns. It does not delegate to sub-agents and does not call tools. All 10 paragraphs remain in context on every turn.

### 4.3 Multi-agent workflow and context isolation

The multi-agent arm is a fixed workflow of three LLM sub-agents, coordinated by a code supervisor that makes no LLM calls. The retriever sees the question and all 10 paragraphs and returns top-k indices. The supervisor drops the other paragraphs. The reasoner sees the question and the top-k paragraphs only, and returns an answer with citations. The supervisor then keeps the answer and the cited sentences. The verifier sees the question, the answer, and those cited sentences, and returns `pass` or `fail`. On the first `fail`, the supervisor may call the reasoner once more with the same top-k paragraphs and the verifier feedback. The retriever is not called again.

The stages run in sequence. Each step needs the previous result. The supervisor enforces context isolation by building a different payload for each sub-agent. Both arms receive the same raw 10 paragraphs.

### 4.4 Metrics

Answers are scored with official HotpotQA normalization, Exact Match, and token F1, overall and by type and level. Reliability is estimated by hallucination rate and mis-citation rate. Delay is end-to-end latency (mean, p50, p95), per-stage time, and orchestration overhead. Cost is input and output tokens, LLM call count, estimated USD, cost per correct answer, and EM per 1k tokens.

### 4.5 Controlled variables and fairness

The independent variable is architecture. Both arms use the same base model, temperature, reasoning effort, and maximum output tokens. The first run uses `gpt-6.1-terra` with `temperature: 0` and `reasoning_effort: none`. Both arms use good prompts. The planned prompt difference is context scope. Prompts are debugged on the 50-question smoke set and are not retuned on the 1,000 report IDs after those scores are seen.

## 5. Results

_Fill this section from `results/{run_id}/comparison.md` and the logged traces. Do not invent metrics. State that the numbers come from the fixed 1,000-question sample._

### 5.1 Answer quality

_Report overall EM and F1 for both architectures, and say which architecture is higher._

_Pending experiment results._

### 5.2 Hallucination and citation

_Report hallucination rate and mis-citation rate. Say which architecture produces fewer unsupported claims and fewer wrong paragraph attributions._

_Pending experiment results._

### 5.3 Latency

_Report mean, p50, and p95 latency, the latency ratio (multi-agent p95 / single-agent p95), per-stage time, and orchestration overhead. Explain where the time goes._

_Pending experiment results._

### 5.4 Token cost

_Report input and output tokens, LLM calls, estimated USD, cost per correct answer, and EM per 1k tokens. For the multi-agent arm, report which stage spends the tokens._

_Pending experiment results._

### 5.5 Breakdown by question type and difficulty

_Report EM / F1 by `bridge` and `comparison`, and by `easy`, `medium`, and `hard`. Say where the multi-agent workflow wins or loses._

_Pending experiment results._

## 6. Discussion

### 6.1 Did scoped context improve quality?

_Interpret the quality and reliability results against H1–H3 and the null hypothesis. Confirm that the single-agent prompt was a strong baseline before reading a multi-agent gain as evidence for scoped context._

_Pending experiment results._

### 6.2 Is the quality gain worth the extra delay and cost?

_Use the delay and cost results, cost per correct answer, latency ratio, and EM per 1k tokens. If the quality and reliability gains do not pay for the extra delay and cost, prefer the single agent for this task._

_Pending experiment results._

### 6.3 Where the split helps or fails

_Use the type and level breakdown, including H6 on `easy` questions._

_Pending experiment results._

### 6.4 Scope of the claim

A split into smaller sub-agents is often said to help in three ways: a smaller context, easier per-stage debugging, and a parallel run. This study measures the smaller context. Easier debugging and a parallel run are named only. The same is true of a fresh-context reviewer, per-role models or permissions, background work, and a dynamic orchestrator that chooses sub-agents at runtime. The reported numbers are evidence for scoped context, and for the delay and cost of that split. Every HotpotQA question in this workflow uses the same three stages, so the coordinator is code.

### 6.5 When a single agent remains the better choice

A single agent remains the better choice when the steps are tightly linked, when the task is small, when consistency matters, or when coordination costs more than the work. This run can speak to two of those cases: a small task that already fits in one context, and the extra delay and tokens of coordination. Tightly linked coding steps, and agents conflicting on the same files, are wider design rules.

## 7. Limitations

- The reported comparison uses 1,000 validation questions, not the full 7,405-question split.
- The study uses the distractor setting. Live Wikipedia retrieval is outside this design.
- The first run uses one primary model. A second, cheaper model is planned for cost sensitivity and H7.
- Hallucination and mis-citation are automated proxies, not a human audit.
- The multi-agent workflow is sequential. The latency numbers are not a parallel speedup.
- The study does not test parallel execution, per-stage debugging time, heterogeneous tools or models, or a dynamic LLM orchestrator.

## 8. Conclusion

_Restate the research question, the quality result, the delay and cost result, and the architecture recommendation for this task._

_Pending experiment results._

## Acknowledgements

_Write the AI-use statement in the author's words after the experiments and the write-up are done. Name the tools actually used. Cover writing, figures, and code. Check the application instructions first._

## References

_Add only sources that have been read. Use a consistent author–date style. The starter list is:_

Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., & Manning, C. D. (2018). HotpotQA: A dataset for diverse, explainable multi-hop question answering. In *Proceedings of EMNLP 2018*. https://arxiv.org/abs/1809.09600

Shi, F., Chen, X., Misra, K., Scales, N., Dohan, D., Chi, E., Schärli, N., & Zhou, D. (2023). Large language models can be easily distracted by irrelevant context. In *Proceedings of ICML 2023*. https://arxiv.org/abs/2302.00093

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics*. https://arxiv.org/abs/2307.03172

Gao, M., Li, Y., Liu, B., Yu, Y., Wang, P., Lin, C.-Y., & Lai, F. (2025). Single-agent or multi-agent systems? Why not both? arXiv:2505.18286. https://arxiv.org/abs/2505.18286

Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2024). Improving factuality and reasoning in language models through multiagent debate. In *Proceedings of ICML 2024*. https://arxiv.org/abs/2305.14325

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. In *Proceedings of ICLR 2023*. https://arxiv.org/abs/2210.03629

## Appendix

### A. Example question

> **Q:** What government position was held by the woman who portrayed Corliss Archer in the film *Kiss and Tell*?  
> **A:** Chief of Protocol  
> **Hop 1:** Identify the actress who played Corliss Archer → Shirley Temple  
> **Hop 2:** Find the government position held by Shirley Temple → Chief of Protocol

### B. Prompt outlines

_Summarize the single-agent, retriever, reasoner, reasoner-retry, and verifier prompts. Point to the files in `prompts/`._

### C. Additional tables

_Place extra breakdown tables here if they interrupt the Results narrative._
