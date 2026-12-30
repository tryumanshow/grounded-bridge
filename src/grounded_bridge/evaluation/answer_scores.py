"""Exact match and F1 of an answer, with the normalization of SQuAD."""

import re
import string
from collections import Counter
from collections.abc import Sequence
from typing import Final

from grounded_bridge.core.checks import require_instance, require_items
from grounded_bridge.core.errors import ArgumentValueError

__all__ = ["exact_match", "f1_score", "normalize_answer"]

_ARTICLE: Final = re.compile(r"\b(?:a|an|the)\b")


def normalize_answer(text: str) -> str:
    """Return an answer in lowercase without punctuation, articles and extra spaces.

    Args:
        text: The answer.

    Returns:
        The normalized answer; may be empty.

    Raises:
        ArgumentTypeError: If the answer is not a string.
    """
    require_instance("text", text, str)
    plain = "".join(letter for letter in text.lower() if letter not in string.punctuation)
    return " ".join(_ARTICLE.sub(" ", plain).split())


def exact_match(prediction: str, answers: Sequence[str]) -> float:
    """Tell whether an answer equals an accepted one after normalization.

    Args:
        prediction: The given answer.
        answers: The accepted answers, at least one.

    Returns:
        1.0 or 0.0.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no accepted answer.
    """
    require_instance("prediction", prediction, str)
    _require_answers(answers)
    given = normalize_answer(prediction)
    return float(any(given == normalize_answer(answer) for answer in answers))


def f1_score(prediction: str, answers: Sequence[str]) -> float:
    """Return the F1 of the shared words with the accepted answer that fits best.

    Args:
        prediction: The given answer.
        answers: The accepted answers, at least one.

    Returns:
        A number from 0 to 1; two answers without any word count as equal.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no accepted answer.
    """
    require_instance("prediction", prediction, str)
    _require_answers(answers)
    given = normalize_answer(prediction).split()
    return max(_overlap(given, normalize_answer(answer).split()) for answer in answers)


def _require_answers(answers: Sequence[str]) -> None:
    require_items("answers", answers, str)
    if not answers:
        raise ArgumentValueError("answers must hold at least one answer")


def _overlap(given: list[str], wanted: list[str]) -> float:
    if not given or not wanted:
        return float(given == wanted)
    shared = sum((Counter(given) & Counter(wanted)).values())
    return 2 * shared / (len(given) + len(wanted))
