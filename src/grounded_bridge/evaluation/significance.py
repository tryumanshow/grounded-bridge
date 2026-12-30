"""Whether a difference between two methods is more than chance."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from grounded_bridge.core.checks import require_count, require_items, require_positive
from grounded_bridge.core.errors import ArgumentValueError

__all__ = ["Comparison", "paired_bootstrap", "sign_test"]

# Paper §5 and Appendix G: the paired bootstrap draws 10,000 resamples.
RESAMPLES: Final = 10_000
# Paper §5: a win is judged at alpha=.05.
SIGNIFICANCE_LEVEL: Final = 0.05
# Keeps the drawn questions of one step within a few megabytes.
_RESAMPLES_AT_ONCE: Final = 500
# A mean this close to zero is zero but for the rounding of its sum.
_ROUNDING: Final = 1e-12


@dataclass(frozen=True, slots=True)
class Comparison:
    """One method against another over the same questions.

    Attributes:
        difference: Mean score of the first less that of the second.
        p_value: Two-sided p-value of the difference.
        verdict: ``win`` or ``loss`` of the first if the p-value is below the level, else ``tie``, which does not
            claim that they are equal.
        interval: Bounds of the bootstrap confidence interval of the difference; 95% at the level 0.05.
    """

    difference: float
    p_value: float
    verdict: Literal["win", "loss", "tie"]
    interval: tuple[float, float]


def paired_bootstrap(
    first: Sequence[float],
    second: Sequence[float],
    resamples: int = RESAMPLES,
    level: float = SIGNIFICANCE_LEVEL,
    seed: int = 0,
) -> Comparison:
    """Resample the questions with replacement and see how often the difference changes sign.

    Args:
        first: Scores of the first method, one per question.
        second: Scores of the second method for the same questions.
        resamples: Number of resamples.
        level: Level of significance.
        seed: Seed of the random numbers; the same seed gives the same result.

    Returns:
        The comparison.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no score, the two differ in length, a score is not finite, or a number is
            out of range.
    """
    differences = _scores("first", first) - _scores("second", second, len(first))
    require_count("resamples", resamples)
    require_count("seed", seed, minimum=0)
    if not 0 < require_positive("level", level) < 1:
        raise ArgumentValueError(f"level must be below 1, got {level}")
    generator = np.random.default_rng(seed)
    drawn_means: list[NDArray[np.float64]] = []
    for start in range(0, resamples, _RESAMPLES_AT_ONCE):
        drawn = min(_RESAMPLES_AT_ONCE, resamples - start)
        drawn_means.append(
            differences[generator.integers(len(differences), size=(drawn, len(differences)))].mean(axis=1)
        )
    means = np.concatenate(drawn_means)
    below, above = int((means <= _ROUNDING).sum()), int((means >= -_ROUNDING).sum())  # zero speaks for both sides
    difference = float(differences.mean())
    low, high = np.quantile(means, [level / 2, 1 - level / 2])
    p_value = min(1.0, 2 * min(below, above) / resamples)
    winner: Literal["win", "loss"] = "win" if difference > 0 else "loss"
    return Comparison(difference, p_value, "tie" if p_value >= level else winner, (float(low), float(high)))


def sign_test(gained: int, lost: int) -> float:
    """Return the two-sided p-value of so many gains against so many losses if both were equally likely.

    Args:
        gained: Questions that got better.
        lost: Questions that got worse.

    Returns:
        A number from 0 to 1; 1 if nothing changed.

    Raises:
        ArgumentTypeError: If a count is not a whole number.
        ArgumentValueError: If a count is negative.
    """
    fewer, trials = sorted((require_count("gained", gained, 0), require_count("lost", lost, 0)))[0], gained + lost
    as_uneven = sum(math.comb(trials, successes) for successes in range(fewer + 1))
    return min(1.0, float(Fraction(2 * as_uneven, 2**trials)))


def _scores(name: str, scores: Sequence[float], length: int | None = None) -> NDArray[np.float64]:
    require_items(name, scores, Real)
    if not scores or (length is not None and len(scores) != length):
        raise ArgumentValueError(f"{name} must hold one score per question for the same questions, got {len(scores)}")
    numbers = np.array(scores, dtype=np.float64)
    if not np.isfinite(numbers).all():
        raise ArgumentValueError(f"{name} must hold only finite scores")
    return numbers
