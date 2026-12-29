"""HotpotQA answer scoring: normalization, Exact Match (EM), and token-level F1.

Matches the official HotpotQA eval (`hotpot_evaluate_v1.py`):
lowercase, remove punctuation, remove articles, collapse whitespace.
Yes/no/noanswer mismatches score F1 = 0.
"""

from __future__ import annotations

import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = set(string.punctuation)
_YES_NO = frozenset({"yes", "no", "noanswer"})


@dataclass(frozen=True)
class AnswerScore:
    """One prediction scored against one gold answer."""

    exact_match: float
    f1: float
    precision: float
    recall: float


def normalize_answer(text: str) -> str:
    """Normalize an answer the same way as the official HotpotQA eval."""
    lowered = text.lower()
    without_punc = "".join(ch for ch in lowered if ch not in _PUNCTUATION)
    without_articles = _ARTICLES.sub(" ", without_punc)
    return " ".join(without_articles.split())


def exact_match_score(prediction: str, gold: str) -> float:
    """Return 1.0 if normalized prediction equals normalized gold, else 0.0."""
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> tuple[float, float, float]:
    """Return token F1, precision, and recall after official normalization."""
    normalized_prediction = normalize_answer(prediction)
    normalized_gold = normalize_answer(gold)

    if normalized_prediction in _YES_NO and normalized_prediction != normalized_gold:
        return 0.0, 0.0, 0.0
    if normalized_gold in _YES_NO and normalized_prediction != normalized_gold:
        return 0.0, 0.0, 0.0

    prediction_tokens = normalized_prediction.split()
    gold_tokens = normalized_gold.split()
    common = Counter(prediction_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(gold_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def score_answer(prediction: str, gold: str) -> AnswerScore:
    """Score one predicted answer against the gold answer."""
    f1, precision, recall = f1_score(prediction, gold)
    return AnswerScore(
        exact_match=exact_match_score(prediction, gold),
        f1=f1,
        precision=precision,
        recall=recall,
    )


def mean(values: Sequence[float]) -> float:
    """Return the arithmetic mean of a non-empty sequence."""
    if not values:
        raise ValueError("mean needs at least one value")
    return sum(values) / len(values)


def scored_prediction(row: Mapping[str, Any]) -> dict[str, Any]:
    """Return a prediction row with EM and F1 filled in when missing."""
    scored = dict(row)
    if "em" not in scored or "f1" not in scored:
        gold = str(scored.get("gold_answer", ""))
        prediction = str(scored.get("predicted_answer", ""))
        score = score_answer(prediction, gold)
        scored["em"] = score.exact_match
        scored["f1"] = score.f1
    return scored


def aggregate_answer_scores(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return overall EM / F1 and breakdowns by type and level."""
    scored_rows = [scored_prediction(row) for row in rows]
    if not scored_rows:
        raise ValueError("aggregate_answer_scores needs at least one prediction")

    summary = {
        "n": len(scored_rows),
        "em": mean([float(row["em"]) for row in scored_rows]),
        "f1": mean([float(row["f1"]) for row in scored_rows]),
        "by_type": _group_answer_scores(scored_rows, "type"),
        "by_level": _group_answer_scores(scored_rows, "level"),
    }
    return summary


def efficiency_ratios(
    *,
    em: float,
    total_tokens: float,
    total_cost_usd: float,
    correct_count: float,
    latency_seconds: float,
) -> dict[str, float | None]:
    """Return cost per correct answer, EM per 1k tokens, and EM per second."""
    return {
        "cost_per_correct_answer": (
            None if correct_count <= 0 else total_cost_usd / correct_count
        ),
        "em_per_1k_tokens": None if total_tokens <= 0 else em / (total_tokens / 1000.0),
        "em_per_second": None if latency_seconds <= 0 else em / latency_seconds,
    }


def summarize_run(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize one architecture run from prediction rows (§8, §9.4)."""
    from src.utils.io import latency_percentiles

    scored_rows = [scored_prediction(row) for row in rows]
    quality = aggregate_answer_scores(scored_rows)
    latencies = [float(row["latency_ms"]) for row in scored_rows if "latency_ms" in row]
    input_tokens = sum(int(row.get("input_tokens", 0)) for row in scored_rows)
    output_tokens = sum(int(row.get("output_tokens", 0)) for row in scored_rows)
    total_tokens = input_tokens + output_tokens
    llm_calls = sum(int(row.get("llm_calls", 0)) for row in scored_rows)
    total_cost = sum(float(row.get("estimated_cost_usd", 0.0)) for row in scored_rows)
    correct_count = sum(float(row["em"]) for row in scored_rows)
    latency_summary = latency_percentiles(latencies) if latencies else None
    mean_latency_seconds = (
        None if not latencies else (sum(latencies) / len(latencies)) / 1000.0
    )
    architecture = scored_rows[0].get("architecture")

    summary: dict[str, Any] = {
        "n": quality["n"],
        "architecture": architecture,
        "em": quality["em"],
        "f1": quality["f1"],
        "by_type": quality["by_type"],
        "by_level": quality["by_level"],
        "correct_count": correct_count,
        "latency_ms": latency_summary,
        "tokens": {
            "input": input_tokens,
            "output": output_tokens,
            "total": total_tokens,
            "mean_total": total_tokens / len(scored_rows),
        },
        "llm_calls": {
            "total": llm_calls,
            "mean": llm_calls / len(scored_rows),
        },
        "estimated_cost_usd": total_cost,
        **efficiency_ratios(
            em=quality["em"],
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            correct_count=correct_count,
            latency_seconds=0.0 if mean_latency_seconds is None else mean_latency_seconds,
        ),
        "hallucination_rate": _optional_rate(scored_rows, "hallucination"),
        "mis_citation_rate": _optional_rate(scored_rows, "mis_citation"),
        "agent_breakdown": _aggregate_agent_breakdown(scored_rows),
    }
    return summary


def _group_answer_scores(
    rows: Sequence[Mapping[str, Any]],
    key: str,
) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key, "unknown"))].append(row)
    return {
        name: {
            "n": len(group),
            "em": mean([float(row["em"]) for row in group]),
            "f1": mean([float(row["f1"]) for row in group]),
        }
        for name, group in sorted(grouped.items())
    }


def _optional_rate(rows: Sequence[Mapping[str, Any]], key: str) -> float | None:
    values = [row[key] for row in rows if key in row and row[key] is not None]
    if not values:
        return None
    return mean([float(value) for value in values])


def _aggregate_agent_breakdown(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, float]] | None:
    totals: dict[str, dict[str, float]] = {}
    seen = False
    for row in rows:
        breakdown = row.get("agent_breakdown")
        if not isinstance(breakdown, Mapping):
            continue
        seen = True
        for agent, stats in breakdown.items():
            if not isinstance(stats, Mapping):
                continue
            bucket = totals.setdefault(
                str(agent),
                {"input_tokens": 0.0, "output_tokens": 0.0, "latency_ms": 0.0, "n": 0.0},
            )
            bucket["input_tokens"] += float(stats.get("input_tokens", 0))
            bucket["output_tokens"] += float(stats.get("output_tokens", 0))
            bucket["latency_ms"] += float(stats.get("latency_ms", 0))
            bucket["n"] += 1.0
    if not seen:
        return None
    return {
        agent: {
            "input_tokens": stats["input_tokens"],
            "output_tokens": stats["output_tokens"],
            "total_tokens": stats["input_tokens"] + stats["output_tokens"],
            "latency_ms": stats["latency_ms"],
            "mean_latency_ms": stats["latency_ms"] / stats["n"] if stats["n"] else 0.0,
        }
        for agent, stats in totals.items()
    }
