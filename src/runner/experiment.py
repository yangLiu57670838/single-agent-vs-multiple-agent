"""CLI entry point: run single-agent or multi-agent experiments on a HotpotQA subset."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Sequence

from src.agents.multi import run_multi_agent
from src.agents.single import run_single_agent
from src.dataset.hotpot import HotpotExample, load_hotpot_subset
from src.eval.metrics import score_answer, summarize_run
from src.eval.reliability import score_reliability
from src.llm.client import LLMClient
from src.utils.env import load_env
from src.utils.io import (
    REPO_ROOT,
    append_jsonl,
    load_experiment_config,
    load_multi_agent_config,
    load_pricing,
    read_jsonl,
    write_json,
)
from src.utils.tracing import TraceLogger


def prediction_from_single_result(
    example: HotpotExample,
    result: Any,
) -> dict[str, Any]:
    """Build one §9.4 prediction row from a single-agent result."""
    score = score_answer(result.predicted_answer, example.answer)
    row: dict[str, Any] = {
        "id": example.id,
        "question": example.question,
        "gold_answer": example.answer,
        "predicted_answer": result.predicted_answer,
        "em": score.exact_match,
        "f1": score.f1,
        "type": example.type,
        "level": example.level,
        "latency_ms": result.latency_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "llm_calls": result.llm_calls,
        "estimated_cost_usd": result.estimated_cost_usd,
        "architecture": "single",
        "stop_reason": result.stop_reason,
        "incomplete": result.incomplete,
    }
    row.update(score_reliability(row, example))
    return row


def prediction_from_multi_result(
    example: HotpotExample,
    result: Any,
) -> dict[str, Any]:
    """Build one §9.4 prediction row from a multi-agent result."""
    score = score_answer(result.predicted_answer, example.answer)
    row: dict[str, Any] = {
        "id": example.id,
        "question": example.question,
        "gold_answer": example.answer,
        "predicted_answer": result.predicted_answer,
        "em": score.exact_match,
        "f1": score.f1,
        "type": example.type,
        "level": example.level,
        "latency_ms": result.latency_ms,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "llm_calls": result.llm_calls,
        "estimated_cost_usd": result.estimated_cost_usd,
        "architecture": "multi",
        "stop_reason": result.stop_reason,
        "incomplete": result.incomplete,
        "citations": result.citations,
        "top_k_indices": result.top_k_indices,
        "orchestration_overhead_ms": result.orchestration_overhead_ms,
        "agent_breakdown": result.agent_breakdown,
    }
    row.update(score_reliability(row, example))
    return row


def completed_ids(predictions_path: Path) -> set[str]:
    """Return example IDs already written to predictions.jsonl."""
    if not predictions_path.exists():
        return set()
    return {str(row["id"]) for row in read_jsonl(predictions_path) if "id" in row}


def run_single_experiment(
    *,
    examples: Sequence[HotpotExample],
    client: LLMClient,
    output_dir: str | Path,
    max_turns: int = 3,
    resume: bool = True,
) -> dict[str, Any]:
    """Run the single-agent baseline and write predictions, metrics, and traces."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    predictions_path = output_path / "predictions.jsonl"
    traces_path = output_path / "traces.jsonl"
    done = completed_ids(predictions_path) if resume else set()
    if not resume:
        if predictions_path.exists():
            predictions_path.unlink()
        if traces_path.exists():
            traces_path.unlink()

    tracer = TraceLogger(traces_path)
    tracer.log(
        event="experiment_start",
        architecture="single",
        n=len(examples),
        max_turns=max_turns,
        resume=resume,
    )

    for example in examples:
        if example.id in done:
            tracer.log(
                event="skip_completed",
                architecture="single",
                example_id=example.id,
                stage="single",
            )
            continue
        result = run_single_agent(
            example,
            client,
            max_turns=max_turns,
            tracer=tracer,
        )
        row = prediction_from_single_result(example, result)
        append_jsonl(predictions_path, row)
        tracer.log(
            event="question_done",
            architecture="single",
            example_id=example.id,
            stage="single",
            predicted_answer=result.predicted_answer,
            stop_reason=result.stop_reason,
            incomplete=result.incomplete,
            em=row["em"],
            f1=row["f1"],
        )

    predictions = read_jsonl(predictions_path)
    metrics = summarize_run(predictions)
    write_json(output_path / "metrics.json", metrics)
    tracer.log(event="experiment_end", architecture="single", n=len(predictions))
    return metrics


def run_multi_experiment(
    *,
    examples: Sequence[HotpotExample],
    client: LLMClient,
    output_dir: str | Path,
    multi_config: dict[str, Any] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Run the multi-agent workflow and write predictions, metrics, and traces."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    predictions_path = output_path / "predictions.jsonl"
    traces_path = output_path / "traces.jsonl"
    done = completed_ids(predictions_path) if resume else set()
    if not resume:
        if predictions_path.exists():
            predictions_path.unlink()
        if traces_path.exists():
            traces_path.unlink()

    workflow_config = dict(multi_config or load_multi_agent_config())
    tracer = TraceLogger(traces_path)
    tracer.log(
        event="experiment_start",
        architecture="multi",
        n=len(examples),
        resume=resume,
        top_k=workflow_config.get("top_k"),
        max_rounds=workflow_config.get("max_rounds"),
    )

    for example in examples:
        if example.id in done:
            tracer.log(
                event="skip_completed",
                architecture="multi",
                example_id=example.id,
                stage="supervisor",
            )
            continue
        result = run_multi_agent(
            example,
            client,
            config=workflow_config,
            tracer=tracer,
        )
        row = prediction_from_multi_result(example, result)
        append_jsonl(predictions_path, row)
        tracer.log(
            event="question_done",
            architecture="multi",
            example_id=example.id,
            stage="supervisor",
            predicted_answer=result.predicted_answer,
            stop_reason=result.stop_reason,
            incomplete=result.incomplete,
            em=row["em"],
            f1=row["f1"],
        )

    predictions = read_jsonl(predictions_path)
    metrics = summarize_run(predictions)
    write_json(output_path / "metrics.json", metrics)
    tracer.log(event="experiment_end", architecture="multi", n=len(predictions))
    return metrics


def build_client(experiment_config: dict[str, Any], model: str | None = None) -> LLMClient:
    """Build the shared client, optionally overriding the config model name."""
    config = dict(experiment_config)
    if model:
        config["model"] = model
    return LLMClient.from_config(config, load_pricing())


def write_run_metadata(
    output_dir: Path,
    *,
    experiment_config: dict[str, Any],
    subset_path: Path,
    architecture: str,
    model: str,
) -> None:
    """Copy the run config and subset IDs next to the architecture outputs."""
    payload = dict(experiment_config)
    payload["architecture"] = architecture
    payload["model"] = model
    payload["subset_path"] = str(subset_path)
    write_json(output_dir / "config.json", payload)
    shutil.copyfile(subset_path, output_dir / "subset_ids.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("single", "multi"), required=True)
    parser.add_argument("--subset", required=True, help="Saved subset ID file")
    parser.add_argument("--model", default=None, help="Override configs/experiment.yaml model")
    parser.add_argument("--output", required=True, help="Directory for this architecture's outputs")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on how many subset questions to run",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing predictions.jsonl and start the output directory over",
    )
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()
    experiment_config = load_experiment_config()
    model = args.model or str(experiment_config["model"])
    subset_path = Path(args.subset)
    if not subset_path.is_absolute():
        subset_path = (REPO_ROOT / subset_path).resolve()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    examples = load_hotpot_subset(subset_path)
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be at least 1")
        examples = examples[: args.limit]

    write_run_metadata(
        output_dir,
        experiment_config=experiment_config,
        subset_path=subset_path,
        architecture=args.architecture,
        model=model,
    )
    client = build_client(experiment_config, model=model)
    if args.architecture == "single":
        metrics = run_single_experiment(
            examples=examples,
            client=client,
            output_dir=output_dir,
            max_turns=int(experiment_config.get("max_turns", 3)),
            resume=not args.no_resume,
        )
    else:
        metrics = run_multi_experiment(
            examples=examples,
            client=client,
            output_dir=output_dir,
            multi_config=load_multi_agent_config(),
            resume=not args.no_resume,
        )
    print(
        f"wrote {metrics['n']} {args.architecture}-agent predictions to {output_dir} "
        f"(EM={metrics['em']:.3f}, F1={metrics['f1']:.3f})"
    )


if __name__ == "__main__":
    main()
