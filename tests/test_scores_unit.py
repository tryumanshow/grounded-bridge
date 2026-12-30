"""Scores of selections and answers, their significance, and the diagnosis of pools."""

import pytest

from grounded_bridge import Passage
from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError
from grounded_bridge.evaluation.answer_scores import exact_match, f1_score, normalize_answer
from grounded_bridge.evaluation.diagnosis import diagnose_pools, hop_positions, lexical_overlap
from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop
from grounded_bridge.evaluation.retrieval_scores import (
    GoldAccount,
    GroundingEffect,
    account_for_gold,
    complete_support,
    grounding_effect,
    mean_gold_found,
    reachable_recall,
    recall,
)
from grounded_bridge.evaluation.significance import paired_bootstrap, sign_test


def passages(names: str) -> list[Passage]:
    return [Passage(name, "", f"text {name}") for name in names]


def test_recall_and_complete_support() -> None:
    assert recall(passages("abc"), {"a", "z"}) == 0.5
    assert not complete_support(passages("abc"), {"a", "z"})
    assert complete_support(passages("abc"), {"a", "c"})
    with pytest.raises(ArgumentValueError, match="gold_ids"):
        recall(passages("a"), set())
    with pytest.raises(ArgumentTypeError, match="gold_ids"):
        recall(passages("a"), "a")


def test_every_gold_passage_is_counted_once() -> None:
    selections, pools = [passages("ab"), passages("c")], [passages("abx"), passages("cde")]
    account = account_for_gold(selections, pools, [{"a", "x"}, {"c", "d", "z"}])
    assert account == GoldAccount(2 / 5, 1 / 3, 2 / 3, 0.5)
    assert account_for_gold([passages("a")], [passages("a")], [{"a"}]) == GoldAccount(1, 0, 0, 1)
    with pytest.raises(ArgumentValueError, match="as long as"):
        account_for_gold(selections, pools, [{"a"}])


def test_gold_behind_the_pool_counts_as_outside() -> None:
    pool = [*(Passage(f"p{number}", "", "text") for number in range(59)), Passage("a", "", "text")]
    assert account_for_gold([pool[:5]], [pool], [{"a"}]) == GoldAccount(0, 1, 0, 0)
    assert account_for_gold([pool[:5]], [pool], [{"a"}], pool_size=60) == GoldAccount(0, 0, 1, 1)
    first, last = hop_positions([question("one", "ap", (Hop("b", "a"), Hop("e", "p0")))], [pool])
    assert (first.median_rank, last.median_rank) == (None, 1)


def test_best_recall_that_a_pool_allows() -> None:
    assert reachable_recall(passages("abcd"), {"a", "d", "z"}, 5) == pytest.approx(2 / 3)
    assert reachable_recall(passages("abcd"), {"a", "d", "z"}, 1) == pytest.approx(1 / 3)
    assert reachable_recall(passages("abcd"), {"a", "d"}, pool_size=3) == 0.5


def test_mean_number_of_gold_passages() -> None:
    assert mean_gold_found([passages("abx"), passages("c")], [{"a", "b"}, {"d"}]) == 1
    with pytest.raises(ArgumentValueError, match="gold_ids"):
        mean_gold_found([passages("a")], [])


def test_effect_of_grounding() -> None:
    before = [passages("ab"), passages("ab"), passages("ab"), passages("ab")]
    after = [passages("ba"), passages("ac"), passages("ac"), passages("ac")]
    assert grounding_effect(before, after, [{"a"}, {"c"}, {"b"}, {"z"}]) == GroundingEffect(3, 1, 1, 0)
    both = grounding_effect([passages("ab")], [passages("ac")], [{"b", "c"}])
    assert both == GroundingEffect(fires=1, gained=1, lost=1, net_gold=0)


def test_answers_are_compared_as_in_squad() -> None:
    assert normalize_answer("The  U.S.-based, an Apple!") == "usbased apple"
    assert exact_match("the June 1982.", ["May", "june 1982"]) == 1
    assert f1_score("in June 1982", ["1982", "June 1982"]) == pytest.approx(0.8)
    assert f1_score("the", [""]) == 1
    assert f1_score("June", ["the"]) == 0
    with pytest.raises(ArgumentValueError, match="answers"):
        exact_match("a", [])


def test_bootstrap_tells_a_win_from_a_tie() -> None:
    win = paired_bootstrap([1.0] * 30 + [0.0] * 10, [0.0] * 40)
    assert (win.verdict, win.difference) == ("win", 0.75)
    assert win.p_value < 0.001
    assert paired_bootstrap([0.0] * 40, [1.0] * 30 + [0.0] * 10).verdict == "loss"
    same = paired_bootstrap([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
    assert (same.verdict, same.p_value) == ("tie", 1)
    assert paired_bootstrap([0.3, 0.1], [0.1, 0.3]).verdict == "tie"


def test_interval_holds_the_difference() -> None:
    found = paired_bootstrap([1.0] * 30 + [0.0] * 70, [0.0] * 100)
    low, high = found.interval
    assert low == pytest.approx(0.21, abs=0.02)
    assert high == pytest.approx(0.39, abs=0.02)
    narrow = paired_bootstrap([1.0] * 30 + [0.0] * 70, [0.0] * 100, level=0.5).interval
    assert low < narrow[0] < 0.3 < narrow[1] < high


def test_same_seed_gives_the_same_result() -> None:
    first, second = [0.2, 0.9, 0.4, 0.7, 0.1], [0.3, 0.1, 0.5, 0.2, 0.2]
    assert paired_bootstrap(first, second, seed=3) == paired_bootstrap(first, second, seed=3)


@pytest.mark.parametrize(
    "wrong", [{"second": [1.0]}, {"second": [1.0, float("nan")]}, {"level": 1.0}, {"resamples": 0}, {"seed": -1}]
)
def test_bootstrap_names_what_is_wrong(wrong: dict[str, object]) -> None:
    arguments: dict[str, object] = {"first": [1.0, 0.0], "second": [0.0, 0.0]} | wrong
    with pytest.raises(ArgumentValueError, match=next(iter(wrong))):
        paired_bootstrap(**arguments)  # type: ignore[arg-type]


def test_sign_test_is_exact() -> None:
    assert sign_test(0, 0) == 1
    assert sign_test(5, 0) == sign_test(0, 5) == 2 / 32
    assert sign_test(3, 3) == 1
    assert 0 < sign_test(3000, 2000) < 1e-9


def test_overlap_counts_content_words() -> None:
    assert lexical_overlap("Who was in charge of Castricum?", "Castricum is of the province") == pytest.approx(1 / 3)
    assert lexical_overlap("who is it", "of the") == 0


def question(text: str, gold: str, hops: tuple[Hop, ...] = ()) -> BenchmarkQuestion:
    return BenchmarkQuestion(text, text, ("x",), frozenset(gold), "", hops)


def test_diagnosis_of_pools() -> None:
    pool = [Passage("a", "red", "house"), *passages("bc"), Passage("d", "green", "tree"), Passage("e", "blue", "sea")]
    found = diagnose_pools([question("red house", "ad"), question("blue lake", "ez")], [pool, pool], 2)
    assert found.selection_gap == pytest.approx((0.5 + 0.5) / 2)
    assert found.ranked_below == pytest.approx(2 / 3)
    assert found.overlap_rank_correlation < 0
    assert (found.low_overlap_median_rank, found.high_overlap_median_rank) == (4, 1)
    with pytest.raises(ArgumentValueError, match="gold"):
        diagnose_pools([question("red", "z")], [pool])


def test_equal_overlaps_are_not_split_by_rank() -> None:
    pool = passages("abcdefghi")
    found = diagnose_pools([question("red", "abcdef")], [pool])
    assert (found.low_overlap_median_rank, found.high_overlap_median_rank) == (3.5, 3.5)


def test_equal_overlaps_have_no_correlation() -> None:
    assert diagnose_pools([question("red", "abc")], [passages("abc")]).overlap_rank_correlation == 0


def test_positions_of_first_and_last_step() -> None:
    hops = (Hop("bridge", "a"), Hop("end", "d"))
    asked = [question("one", "ad", hops), question("two", "ad", hops), question("no steps", "a")]
    first, last = hop_positions(asked, [passages("abcd"), passages("xa"), passages("a")], 2)
    assert (first.top_rate, first.median_rank) == (1, 1.5)
    assert (last.top_rate, last.median_rank) == (0, 4)
    with pytest.raises(ArgumentValueError, match="two steps"):
        hop_positions(asked[2:], [passages("a")])
