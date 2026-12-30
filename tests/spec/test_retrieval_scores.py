"""Recall, complete support, gold accounting and the effect of grounding."""

import pytest
from helpers_retrieval_scores import evaluate_in_retriever_order, passages, ranked
from hypothesis import given
from hypothesis import strategies as st

NAMES = "abcdefgh"
name_sets = st.sets(st.sampled_from(NAMES))
gold_sets = st.sets(st.sampled_from(NAMES), min_size=1)


@pytest.mark.parametrize(
    ("gold", "expected"),
    [
        ({"a"}, 1.0),
        ({"x"}, 0.0),
        ({"e", "x"}, 0.5),
        ({"a", "c", "x"}, 2 / 3),
        ({"a", "b", "c", "d", "e", "x", "y", "z"}, 5 / 8),
    ],
)
def test_recall_is_the_fraction_of_gold(gold, expected):
    # "the per-query fraction of gold passages in the top-5"
    from grounded_bridge.evaluation.retrieval_scores import recall

    assert recall(passages(*"abcde"), gold) == pytest.approx(expected)


def test_recall_of_an_empty_selection_is_zero():
    # "fraction of gold passages in the top-5"
    from grounded_bridge.evaluation.retrieval_scores import recall

    assert recall((), {"a"}) == 0.0


def test_recall_without_gold_is_refused():
    # "fraction of gold passages": no fraction exists without gold
    from grounded_bridge.evaluation.retrieval_scores import recall

    with pytest.raises(ValueError):
        recall(passages("a"), frozenset())


def test_recall_is_macro_averaged_and_stops_at_rank_five():
    # "gold passages in the top-5, macro-averaged over queries": pooled gold would give 2/5
    from grounded_bridge.evaluation.benchmark import summarize

    results = evaluate_in_retriever_order([{"5"}, {"1", "6", "7", "8"}], ranked(8))
    assert [result.recall for result in results] == pytest.approx([1.0, 0.25])
    assert summarize(results).recall == pytest.approx(0.625)


@pytest.mark.parametrize(("size", "expected"), [(1, 0.0), (2, 0.5), (3, 0.5), (4, 1.0)])
def test_coverage_is_recall_at_any_k(size, expected):
    # "coverage of a query’s gold within the top-k is, operationally, recall@k"
    from grounded_bridge.evaluation.retrieval_scores import recall

    assert recall(passages(*"abcd"[:size]), {"b", "d"}) == pytest.approx(expected)


@given(order=st.permutations("abcde"), gold=gold_sets)
def test_prop_coverage_ignores_the_order(order, gold):
    # "selection maximizes information coverage, not relevance"
    from grounded_bridge.evaluation.retrieval_scores import recall

    assert recall(passages(*order), gold) == pytest.approx(len(gold & set("abcde")) / len(gold))


@pytest.mark.parametrize(
    ("gold", "expected"),
    [({"a"}, True), ({"a", "e"}, True), ({"a", "x"}, False), ({"x"}, False), (set("abcde"), True)],
)
def test_complete_support_needs_every_gold_passage(gold, expected):
    # "every gold passage of the query in the top-5"
    from grounded_bridge.evaluation.retrieval_scores import complete_support

    assert complete_support(passages(*"abcde"), gold) is expected


def test_an_empty_selection_supports_nothing():
    # "every gold passage of the query in the top-5"
    from grounded_bridge.evaluation.retrieval_scores import complete_support

    assert complete_support((), {"a"}) is False


@given(selected=name_sets, gold=gold_sets)
def test_prop_complete_exactly_when_no_gold_is_missing(selected, gold):
    # "every gold passage of the query in the top-5"
    from grounded_bridge.evaluation.retrieval_scores import complete_support

    assert complete_support(passages(*sorted(selected)), gold) is (gold <= selected)


def test_complete_support_is_a_fraction_of_queries():
    # "the fraction of queries with every gold passage inside the selected top-5"
    from grounded_bridge.evaluation.benchmark import summarize

    golds = [{"1", "5"}, {"1", "6"}, {"1", "2", "3", "8"}, {"7"}]
    results = evaluate_in_retriever_order(golds, ranked(8))
    assert [result.complete for result in results] == [True, False, False, False]
    assert summarize(results).complete_support == pytest.approx(0.25)


def test_effect_counts_queries_and_net_passages():
    # "= top-5 changed; ±gold q = queries gaining/losing gold"
    from grounded_bridge.evaluation.retrieval_scores import grounding_effect

    cases = [
        ("abcde", "abcde", "a"),  # unchanged
        ("abcde", "abcdx", "a"),  # changed, gold as before
        ("abcde", "abcdx", "ax"),  # gains one
        ("abcde", "abcdx", "e"),  # loses one
        ("abcde", "abcxy", "xy"),  # gains two
    ]
    before = [passages(*case[0]) for case in cases]
    after = [passages(*case[1]) for case in cases]
    effect = grounding_effect(before, after, [set(case[2]) for case in cases])
    assert (effect.fires, effect.gained, effect.lost, effect.net_gold) == (4, 2, 1, 2)


def test_effect_can_be_a_net_loss():
    # "±gold q = queries gaining/losing gold": two passages lost by one query
    from grounded_bridge.evaluation.retrieval_scores import grounding_effect

    effect = grounding_effect([passages(*"abcde")], [passages(*"abcxy")], [{"d", "e"}])
    assert (effect.fires, effect.gained, effect.lost, effect.net_gold) == (1, 0, 1, -2)


def test_effect_of_the_musique_row():
    # "±gold q = queries gaining/losing gold": the row 10.6%, 2.1%, 0.9%, +12 of 1,000 queries
    from grounded_bridge.evaluation.retrieval_scores import grounding_effect

    old, new = passages(*"abcde"), passages(*"abcdx")
    after = [new] * 106 + [old] * 894
    gold = [{"x"}] * 21 + [{"e"}] * 9 + [{"a"}] * 970
    effect = grounding_effect([old] * 1000, after, gold)
    assert (effect.fires, effect.gained, effect.lost, effect.net_gold) == (106, 21, 9, 12)


@pytest.mark.parametrize("lengths", [(1, 2, 2), (2, 1, 2), (2, 2, 1)])
def test_effect_refuses_unpaired_queries(lengths):
    # "±gold q = queries gaining/losing gold" compares the same queries before and after
    from grounded_bridge.evaluation.retrieval_scores import grounding_effect

    before, after, gold = lengths
    with pytest.raises(ValueError):
        grounding_effect([passages("a")] * before, [passages("b")] * after, [{"a"}] * gold)


def test_gold_is_counted_over_all_instances():
    # "denominator (all gold instances per cell)": 2 of 5, where a mean of queries would give 5/8
    from grounded_bridge.evaluation.retrieval_scores import account_for_gold

    selections = [passages("a"), passages("b")]
    pools = [passages("a", "x"), passages("b", "c", "x")]
    account = account_for_gold(selections, pools, [{"a"}, {"b", "c", "d", "e"}])
    missed = 1 - account.selected
    assert account.selected == pytest.approx(2 / 5)
    assert missed * account.missed_outside_pool == pytest.approx(2 / 5)
    assert missed * account.missed_in_pool == pytest.approx(1 / 5)


@given(
    queries=st.lists(st.tuples(gold_sets, gold_sets, st.integers(1, 5)), min_size=1, max_size=6),
)
def test_prop_three_places_hold_all_gold(queries):
    # "inside the top-5, missed because it lies outside the top-50 pool, or in the pool but dropped"
    from grounded_bridge.evaluation.retrieval_scores import account_for_gold

    golds = [gold for gold, _, _ in queries]
    pools = [pool for _, pool, _ in queries]
    chosen = [set(sorted(pool)[:size]) for _, pool, size in queries]
    account = account_for_gold(
        [passages(*sorted(names)) for names in chosen],
        [passages(*sorted(names)) for names in pools],
        golds,
    )
    total = sum(map(len, golds))
    inside = sum(len(gold & names) for gold, names in zip(golds, chosen, strict=True))
    outside = sum(len(gold - names) for gold, names in zip(golds, pools, strict=True))
    missed = total - inside
    assert account.selected == pytest.approx(inside / total)
    if missed:
        assert account.missed_outside_pool == pytest.approx(outside / missed)
        assert account.missed_in_pool == pytest.approx((missed - outside) / missed)


@pytest.mark.parametrize("lengths", [(1, 2, 2), (2, 1, 2), (2, 2, 1)])
def test_account_refuses_unpaired_queries(lengths):
    # "denominator (all gold instances per cell)" needs the gold of every query
    from grounded_bridge.evaluation.retrieval_scores import account_for_gold

    selections, pools, gold = lengths
    with pytest.raises(ValueError):
        account_for_gold([passages("a")] * selections, [passages("a")] * pools, [{"a"}] * gold)


@pytest.mark.parametrize(
    ("golds", "expected"),
    [
        (["axyz", "ab"], (2 / 6, 3 / 4, 1 / 4, 1 / 2)),
        (["ax", "ay", "a"], (3 / 5, 1.0, 0.0, 1 / 3)),
        (["ab", "ac"], (2 / 4, 0.0, 1.0, 1.0)),
    ],
    ids=["both", "outside only", "in pool only"],
)
def test_misses_are_shares_of_missed_gold(golds, expected):
    # "share of missed gold outside the top-50 pool vs. in-pool-but-dropped"
    from grounded_bridge.evaluation.retrieval_scores import account_for_gold

    count = len(golds)
    account = account_for_gold([passages("a")] * count, [passages(*"abc")] * count, [set(gold) for gold in golds])
    found = (
        account.selected,
        account.missed_outside_pool,
        account.missed_in_pool,
        account.questions_all_in_pool,
    )
    assert found == pytest.approx(expected)


def test_nothing_missed_reports_no_miss():
    # "gold placed in the top-5" is everything, "queries whose every supporting passage" too
    from grounded_bridge.evaluation.retrieval_scores import account_for_gold

    account = account_for_gold([passages(*"ab")], [passages(*"abc")], [{"a", "b"}])
    assert (account.selected, account.questions_all_in_pool) == (1.0, 1.0)
    assert not account.missed_outside_pool > 0
    assert not account.missed_in_pool > 0
