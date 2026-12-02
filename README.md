# Single-Agent vs Multi-Agent on HotpotQA

Benchmark of two LLM question-answering architectures on [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa) distractor examples (10 paragraphs: 2 gold, 8 distractors). One arm is a single agent. The other is a fixed workflow of sub-agents run by a code supervisor. Both use the same base model, temperature, and max output tokens.

Design detail is in [PRD.md](PRD.md). The three diagrams below match §7.1, §7.2.2, and §7.2.8.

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
