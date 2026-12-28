"""HotpotQA answer scoring: normalization, Exact Match (EM), and token-level F1.

Matches the official HotpotQA eval (`hotpot_evaluate_v1.py`):
lowercase, remove punctuation, remove articles, collapse whitespace.
Yes/no/noanswer mismatches score F1 = 0.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass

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
