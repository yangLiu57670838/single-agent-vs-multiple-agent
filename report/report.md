# Single-Agent vs Multi-Agent on HotpotQA

**Status:** Draft. Experiment numbers are not in yet.  
**Final report path:** `report/report.md` (PRD §9.5)  
**Working notes:** `report/notes-for-reports.md`  
**Per-run numbers:** `results/{run_id}/comparison.md`

This file is the Phase 5 write-up. Fill each section from logged run artifacts and from the notes file. Do not invent metrics.

## 1. Question

For multi-hop QA on HotpotQA distractor, does splitting work across a retriever, reasoner, and verifier — each seeing only task-relevant context — improve answer quality and reduce hallucination, and if so, at what cost in latency and tokens?

This repo tests **Point 1 only**: scoped context (PRD §2.1).

## 2. Setup

- Dataset: HotpotQA distractor, validation split
- First model: `gpt-6.1-terra`
- Temperature: `0`
- Reasoning effort: `none`
- Architectures: single-agent vs code-supervised multi-agent
- Subset: TBD (`data/subsets/validation_50.json`, then 500, then full validation)

## 3. Quality

Which architecture has higher EM / F1?

_Pending experiment results._

## 4. Hallucination and mis-citation

Which architecture produces less hallucination and fewer mis-citations?

_Pending experiment results._

## 5. Delay

How much slower is multi-agent (mean, p50, p95), where does the time go, and what is the latency ratio?

_Pending experiment results._

## 6. Cost

How many more tokens and how much more USD does multi-agent use, which stage spends them, and what is the cost per correct answer and EM per 1k tokens?

_Pending experiment results._

## 7. Verdict

Do the quality and reliability gains pay for the extra delay and cost? If they do not, prefer the single agent for this task.

_Pending experiment results._

## 8. Breakdown by type and level

Where does multi-agent win or lose (`bridge` / `comparison`, `easy` / `medium` / `hard`)?

_Pending experiment results._

## 9. Scope

Name the three claimed benefits of a split: smaller context, easier per-stage debugging, and a parallel run. Only smaller context is measured here. Also name the other untested situations in PRD §2.6, including a dynamic orchestrator. State that this repo only tries to prove Point 1.

## 10. When to keep a single agent

Name the four situations in PRD §2.7. Tie a "prefer single agent" verdict only to the two this run can speak to: the task is small, and coordination costs more than the work.

## 11. AI acknowledgement

_Write this in the author's words after the experiments and the write-up are done. Follow PRD §9.6. Name the tools actually used._

## 12. Bibliography

_Add only sources that have been read. Follow PRD §9.7. The starter list is Yang et al. (2018), Shi et al. (2023), Liu et al. (2024), Gao et al. (2025), and Du et al. (2024)._
