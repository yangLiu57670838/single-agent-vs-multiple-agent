"""CLI entry point: run one or both architectures and write comparison files."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Sequence

from src.agents.multi import run_multi_agent
from src.agents.single import run_single_agent
from src.dataset.hotpot import HotpotExample, load_hotpot_subset
from src.eval.compare import write_comparison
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
    progress: bool = False,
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

    total = len(examples)
    for index, example in enumerate(examples, start=1):
        if example.id in done:
            tracer.log(
                event="skip_completed",
                architecture="single",
                example_id=example.id,
                stage="single",
            )
            if progress:
                _print_progress("single", index, total, example.id, "skip")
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
        if progress:
            _print_progress("single", index, total, example.id, f"EM={row['em']:.0f}")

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
    progress: bool = False,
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

    total = len(examples)
    for index, example in enumerate(examples, start=1):
        if example.id in done:
            tracer.log(
                event="skip_completed",
                architecture="multi",
                example_id=example.id,
                stage="supervisor",
            )
            if progress:
                _print_progress("multi", index, total, example.id, "skip")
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
        if progress:
            _print_progress("multi", index, total, example.id, f"EM={row['em']:.0f}")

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


def run_both_experiment(
    *,
    examples: Sequence[HotpotExample],
    client: LLMClient,
    output_dir: str | Path,
    experiment_config: dict[str, Any],
    subset_path: str | Path,
    model: str,
    multi_config: dict[str, Any] | None = None,
    resume: bool = True,
    progress: bool = False,
) -> dict[str, Any]:
    """Run both architectures on the same questions, then write comparison files."""
    run_dir = Path(output_dir)
    single_dir = run_dir / "single"
    multi_dir = run_dir / "multi"
    single_dir.mkdir(parents=True, exist_ok=True)
    multi_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(
        single_dir,
        experiment_config=experiment_config,
        subset_path=Path(subset_path),
        architecture="single",
        model=model,
    )
    write_run_metadata(
        multi_dir,
        experiment_config=experiment_config,
        subset_path=Path(subset_path),
        architecture="multi",
        model=model,
    )
    if progress:
        print(f"running single-agent on {len(examples)} questions -> {single_dir}")
    single_metrics = run_single_experiment(
        examples=examples,
        client=client,
        output_dir=single_dir,
        max_turns=int(experiment_config.get("max_turns", 3)),
        resume=resume,
        progress=progress,
    )
    if progress:
        print(f"running multi-agent on {len(examples)} questions -> {multi_dir}")
    multi_metrics = run_multi_experiment(
        examples=examples,
        client=client,
        output_dir=multi_dir,
        multi_config=multi_config,
        resume=resume,
        progress=progress,
    )
    comparison = write_comparison(
        single_dir=single_dir,
        multi_dir=multi_dir,
        output_md=run_dir / "comparison.md",
    )
    return {
        "single": single_metrics,
        "multi": multi_metrics,
        "comparison": comparison,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architecture",
        choices=("single", "multi", "both"),
        default="both",
        help="Run one arm, or both arms plus comparison files. Default: both",
    )
    parser.add_argument("--subset", default=None, help="Saved subset ID file")
    parser.add_argument("--model", default=None, help="Override configs/experiment.yaml model")
    parser.add_argument(
        "--output",
        required=True,
        help="Run directory for --architecture both, or one architecture directory otherwise",
    )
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
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Skip model calls and write comparison files from existing both-arm outputs",
    )
    return parser.parse_args()


def main() -> None:
    load_env()
    args = parse_args()
    experiment_config = load_experiment_config()
    model = args.model or str(experiment_config["model"])
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.compare_only:
        if args.architecture != "both":
            raise SystemExit("--compare-only requires --architecture both")
        comparison = write_comparison(
            single_dir=output_dir / "single",
            multi_dir=output_dir / "multi",
            output_md=output_dir / "comparison.md",
        )
        print(
            f"wrote comparison to {output_dir / 'comparison.md'} "
            f"(EM winner={comparison['quality_winner']})"
        )
        return

    if not args.subset:
        raise SystemExit("--subset is required unless --compare-only is set")
    subset_path = Path(args.subset)
    if not subset_path.is_absolute():
        subset_path = (REPO_ROOT / subset_path).resolve()

    examples = load_hotpot_subset(subset_path)
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be at least 1")
        examples = examples[: args.limit]

    client = build_client(experiment_config, model=model)
    if args.architecture == "both":
        result = run_both_experiment(
            examples=examples,
            client=client,
            output_dir=output_dir,
            experiment_config=experiment_config,
            subset_path=subset_path,
            model=model,
            multi_config=load_multi_agent_config(),
            resume=not args.no_resume,
            progress=True,
        )
        single = result["single"]
        multi = result["multi"]
        print(
            f"wrote both-arm run to {output_dir} "
            f"(single EM={single['em']:.3f}, multi EM={multi['em']:.3f})"
        )
        print(f"wrote comparison to {output_dir / 'comparison.md'}")
        return

    write_run_metadata(
        output_dir,
        experiment_config=experiment_config,
        subset_path=subset_path,
        architecture=args.architecture,
        model=model,
    )
    if args.architecture == "single":
        metrics = run_single_experiment(
            examples=examples,
            client=client,
            output_dir=output_dir,
            max_turns=int(experiment_config.get("max_turns", 3)),
            resume=not args.no_resume,
            progress=True,
        )
    else:
        metrics = run_multi_experiment(
            examples=examples,
            client=client,
            output_dir=output_dir,
            multi_config=load_multi_agent_config(),
            resume=not args.no_resume,
            progress=True,
        )
    print(
        f"wrote {metrics['n']} {args.architecture}-agent predictions to {output_dir} "
        f"(EM={metrics['em']:.3f}, F1={metrics['f1']:.3f})"
    )


def _print_progress(
    architecture: str,
    index: int,
    total: int,
    example_id: str,
    status: str,
) -> None:
    print(f"[{architecture} {index}/{total}] {example_id} {status}", flush=True)


if __name__ == "__main__":
    main()
