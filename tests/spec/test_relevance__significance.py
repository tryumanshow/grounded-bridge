"""The paired bootstrap and its verdicts."""

import inspect
from statistics import NormalDist

import numpy as np
import pytest
from helpers_relevance import paired_scores


@pytest.mark.parametrize("z", [0.5, 1.5, -1.5, 2.2])
def test_p_value_is_two_sided(z):
    """Paper: "uses a two-sided paired bootstrap". Near the normal p-value of both tails."""
    from grounded_bridge.evaluation.significance import paired_bootstrap

    first, second = paired_scores(z)
    found = paired_bootstrap(first, second)
    assert found.difference == pytest.approx(np.mean(first) - np.mean(second))
    assert found.p_value == pytest.approx(2 * NormalDist().cdf(-abs(z)), abs=0.02)


def test_resamples_differences_of_the_same_query():
    """Paper: "of the per-query metric difference". A steady gain shows through noisy scores."""
    from grounded_bridge.evaluation.significance import paired_bootstrap

    second = [0.0, 1.0] * 50
    gains = [0.01, 0.02, 0.03, 0.04] * 25
    first = [score + gain for score, gain in zip(second, gains, strict=True)]
    paired = paired_bootstrap(first, second)
    assert paired.difference == pytest.approx(0.025)
    assert 0.0 <= paired.p_value <= 0.001
    assert paired.verdict == "win"
    # The same scores matched to other queries: the gain drowns.
    assert paired_bootstrap(first, second[1:] + second[:1]).verdict == "tie"


def test_methods_are_compared_query_by_query():
    """Paper: "the per-query metric difference" of two methods over the same questions."""
    from grounded_bridge.core.contracts import TokenUsage
    from grounded_bridge.evaluation.benchmark import QuestionResult, compare_methods
    from grounded_bridge.evaluation.significance import paired_bootstrap

    def results(recalls):
        return [
            QuestionResult(
                question_id=f"q{n}",
                kind="",
                selected=(),
                recall=recall,
                complete=recall == 1.0,
                rerank_usage=TokenUsage(),
                answer=None,
                f1=None,
                exact=None,
                reader_usage=TokenUsage(),
            )
            for n, recall in enumerate(recalls)
        ]

    first, second = [1.0, 0.5, 1.0, 0.5] * 10, [0.5, 0.5, 1.0, 0.0] * 10
    compared = compare_methods(results(first), results(second))
    assert paired_bootstrap(first, second) in compared.values()


def test_ten_thousand_resamples():
    """The default number of resamples.

    §5 "paired bootstrap (10k resamples)", Appendix G "from a paired bootstrap (B=10,000",
    Table 13 "(paired bootstrap, B=10,000)".
    """
    from grounded_bridge.evaluation.significance import paired_bootstrap

    first, second = paired_scores(1.5)
    assert inspect.signature(paired_bootstrap).parameters["resamples"].default == 10_000
    assert paired_bootstrap(first, second) == paired_bootstrap(first, second, resamples=10_000)


def test_seed_is_fixed():
    """Our reading of Appendix G: seed 0, a setting."""
    from grounded_bridge.evaluation.significance import paired_bootstrap

    first, second = paired_scores(1.5)
    found = paired_bootstrap(first, second)
    assert paired_bootstrap(first, second) == found
    assert paired_bootstrap(first, second, seed=0) == found
    assert len({paired_bootstrap(first, second, seed=seed).p_value for seed in range(8)}) > 1


@pytest.mark.parametrize(
    ("z", "verdict"),
    [(2.2, "win"), (1.75, "tie"), (-1.75, "tie"), (-2.2, "loss")],
)
def test_judged_at_five_percent(z, verdict):
    """The p-values are about .028 and .080.

    §5 "with wins judged at α=.05", "write tie for a non-significant difference".
    """
    from grounded_bridge.evaluation.significance import paired_bootstrap

    assert paired_bootstrap(*paired_scores(z)).verdict == verdict


def test_level_is_what_the_p_value_is_held_against():
    """Paper: "with wins judged at α=.05". The verdict turns where the level passes p."""
    from grounded_bridge.evaluation.significance import paired_bootstrap

    first, second = paired_scores(1.5)
    p_value = paired_bootstrap(first, second).p_value
    assert paired_bootstrap(first, second, level=p_value + 1e-6).verdict == "win"
    assert paired_bootstrap(first, second, level=p_value - 1e-6).verdict == "tie"


def test_equal_scores_tie():
    """Paper: "we write tie for a non-significant difference"."""
    from grounded_bridge.evaluation.significance import paired_bootstrap

    found = paired_bootstrap([0.5, 1.0, 0.0], [0.5, 1.0, 0.0])
    assert found.difference == 0.0
    assert 0.05 < found.p_value <= 1.0
    assert found.verdict == "tie"


@pytest.mark.parametrize(
    ("first", "second", "options", "error"),
    [
        ([], [], {}, "ArgumentValueError"),
        ([1.0, 0.0], [1.0], {}, "ArgumentValueError"),
        ([1.0, float("nan")], [1.0, 0.0], {}, "ArgumentValueError"),
        ([1.0, float("inf")], [1.0, 0.0], {}, "ArgumentValueError"),
        ([1.0, 0.0], [1.0, 0.0], {"resamples": 0}, "ArgumentValueError"),
        ([1.0, 0.0], [1.0, 0.0], {"level": -0.1}, "ArgumentValueError"),
        ([1.0, 0.0], [1.0, 0.0], {"level": 1.5}, "ArgumentValueError"),
        (["1", "0"], [1.0, 0.0], {}, "ArgumentTypeError"),
    ],
    ids=["empty", "unpaired", "nan", "inf", "no-resamples", "level-low", "level-high", "text"],
)
def test_refuses_what_cannot_be_paired(first, second, options, error):
    """Paper: "two-sided paired bootstrap". Needs two equally long lists of finite numbers."""
    from grounded_bridge.core import errors
    from grounded_bridge.evaluation.significance import paired_bootstrap

    with pytest.raises(getattr(errors, error)):
        paired_bootstrap(first, second, **options)
