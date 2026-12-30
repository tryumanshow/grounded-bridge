"""Relevance s(p), utility u(p) and the cross-encoder baseline."""

import re

import pytest
from helpers_relevance import FixedScores, SharedWords, filler_pool, passage, settings, words
from hypothesis import given
from hypothesis import strategies as st

QUERY_WORDS = ["castle", "river", "director", "film", "born"]
BRIDGE_WORDS = ["castricum", "temple", "ghana", "oslo"]
OTHER_WORDS = ["stone", "market", "violin"]

queries = st.lists(st.sampled_from(QUERY_WORDS), min_size=1, unique=True).map(" ".join)
bridge_lists = st.lists(st.sampled_from(BRIDGE_WORDS), min_size=1, unique=True)
text_lists = st.lists(
    st.lists(st.sampled_from(QUERY_WORDS + BRIDGE_WORDS + OTHER_WORDS), min_size=1).map(" ".join),
    min_size=1,
    max_size=6,
)


def named(texts):
    return [passage(f"p{i}", text) for i, text in enumerate(texts)]


@given(queries, bridge_lists, text_lists)
def test_prop_utility_is_conditioned_on_query_and_bridges(query, bridges, texts):
    """Our reading of §3: u(p) scores the question followed by the bridge entities."""
    from grounded_bridge.baselines.relevance import utility_scores

    scores = utility_scores(SharedWords(), query, bridges, named(texts))
    assert isinstance(scores, tuple)
    known = words(query) | set(bridges)
    assert scores == tuple(float(len(known & words(text))) for text in texts)


def test_question_comes_first_then_every_bridge():
    """Our reading of §3: the question followed by the bridge entities, nothing else."""
    from grounded_bridge.baselines.relevance import utility_scores

    scorer = SharedWords()
    query = "Who directed the film?"
    utility_scores(scorer, query, ["Shirley Temple", "North Holland"], filler_pool(2))
    assert [name for _, name in scorer.asked] == ["p1", "p2"]
    for asked, _ in scorer.asked:
        assert asked.startswith(query)
        added = re.findall(r"\w+", asked[len(query) :])
        assert added == ["Shirley", "Temple", "North", "Holland"]


@given(queries, text_lists)
def test_prop_relevance_reads_query_and_passage_alone(query, texts):
    """Paper: "query–passage surface match alone". The other passages do not matter."""
    from grounded_bridge.baselines.relevance import relevance_scores

    scorer = SharedWords()
    passages = named(texts)
    scores = relevance_scores(scorer, query, passages)
    assert isinstance(scores, tuple)
    assert scores == tuple(float(len(words(query) & words(text))) for text in texts)
    assert {asked for asked, _ in scorer.asked} == {query}
    assert relevance_scores(scorer, query, passages[::-1]) == scores[::-1]
    assert relevance_scores(scorer, query, passages[:1]) == scores[:1]


@given(queries, bridge_lists, st.lists(st.sampled_from(OTHER_WORDS)))
def test_prop_relevance_underestimates_utility_without_the_bridge(query, bridges, others):
    """Paper: "carries no bridge signal" when b is not in q. No gap is left once q names b."""
    from grounded_bridge.baselines.relevance import relevance_scores, utility_scores

    later_hop = [passage("later", " ".join(bridges + others))]
    hidden = relevance_scores(SharedWords(), query, later_hop)
    useful = utility_scores(SharedWords(), query, bridges, later_hop)
    assert hidden == (0.0,)
    assert useful == (float(len(bridges)),)
    naming = " ".join([query, *bridges])
    assert relevance_scores(SharedWords(), naming, later_hop) == useful
    assert utility_scores(SharedWords(), naming, bridges, later_hop) == useful


def test_no_bridge_leaves_plain_relevance():
    """Our reading of §3: both are the score of the same relevance scorer."""
    from grounded_bridge.baselines.relevance import relevance_scores, utility_scores

    passages = named(["castle river", "stone", "river"])
    plain = relevance_scores(SharedWords(), "castle river", passages)
    assert plain == (2.0, 0.0, 1.0)
    assert utility_scores(SharedWords(), "castle river", [], passages) == plain


@pytest.mark.parametrize("bridged", [False, True])
@pytest.mark.parametrize(
    ("query", "size", "error"),
    [(" ", 2, "ArgumentValueError"), ("river", 0, "ArgumentValueError"), (3, 2, "ArgumentTypeError")],
)
def test_refuses_what_cannot_be_scored(bridged, query, size, error):
    """A score needs a query and a passage.

    §3 "utility of a later-hop gold passage", "standard reranker estimates".
    """
    from grounded_bridge.baselines.relevance import relevance_scores, utility_scores
    from grounded_bridge.core import errors

    passages = filler_pool(size)
    with pytest.raises(getattr(errors, error)):
        if bridged:
            utility_scores(SharedWords(), query, ["Oslo"], passages)
        else:
            relevance_scores(SharedWords(), query, passages)


def test_names_the_supervised_cross_encoder():
    """Paper: "bge-reranker-large (Xiao et al. 2024): a strong supervised cross-encoder"."""
    from grounded_bridge.core.config import CROSS_ENCODER_NAME

    assert CROSS_ENCODER_NAME.rsplit("/", 1)[-1] == "bge-reranker-large"


def test_scores_every_pair_and_keeps_the_five_highest():
    """Paper: "scores each query–passage pair independently and keeps the five highest"."""
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.core.contracts import TokenUsage

    pool = filler_pool(50)
    scores = {p.passage_id: -float(i) for i, p in enumerate(pool, start=1)}
    scores |= {"p50": 9.0, "p6": 8.0, "p31": 7.5, "p2": 7.25, "p17": 0.5, "p1": 0.25}
    scorer = FixedScores(scores)
    chosen = RelevanceReranker(scorer).rerank("Which river?", pool)
    assert [p.passage_id for p in chosen.passages] == ["p50", "p6", "p31", "p2", "p17"]
    assert sorted(scorer.asked) == sorted(("Which river?", p.passage_id) for p in pool)
    assert chosen.usage == TokenUsage(input_tokens=0, output_tokens=0, calls=0)


@pytest.mark.parametrize(
    ("scores", "options", "expected"),
    [
        ([1.0, 3.0, 2.0], {}, ["p2", "p3", "p1"]),
        ([1.0], {}, ["p1"]),
        ([0.0] * 7, {}, ["p1", "p2", "p3", "p4", "p5"]),
        ([1.0, 3.0, 2.0], {"selection_size": 2}, ["p2", "p3"]),
        ([1.0, 2.0, 3.0], {"pool_size": 2}, ["p2", "p1"]),
    ],
    ids=["fewer-than-five", "single", "ties-keep-pool-order", "selection-size", "pool-size"],
)
def test_keeps_the_highest_of_any_pool(scores, options, expected):
    """Paper: "keeps the five highest", or all of a smaller pool."""
    from grounded_bridge.baselines.relevance import RelevanceReranker

    pool = filler_pool(len(scores))
    scorer = FixedScores({p.passage_id: s for p, s in zip(pool, scores, strict=True)})
    chosen = RelevanceReranker(scorer, settings(**options)).rerank("river", pool)
    assert [p.passage_id for p in chosen.passages] == expected


@pytest.mark.parametrize("case", ["blank query", "empty pool", "passage twice"])
def test_refuses_a_bad_query_or_pool(case):
    """Paper: "scores each query–passage pair". Needs a query and distinct passages."""
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.core.errors import ArgumentValueError

    pool = filler_pool(3)
    query = " " if case == "blank query" else "river"
    pools = {"empty pool": [], "passage twice": [*pool, pool[0]]}
    with pytest.raises(ArgumentValueError):
        RelevanceReranker(SharedWords()).rerank(query, pools.get(case, pool))


@pytest.mark.parametrize("answer", [[1.0], [1.0, float("nan"), 2.0]], ids=["too-few", "nan"])
def test_refuses_scores_that_cannot_be_ranked(answer):
    """Paper: "keeps the five highest". Needs one comparable score per passage."""
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.core.errors import GroundedBridgeError

    class Broken(SharedWords):
        def score(self, query, passages):
            return answer

    with pytest.raises(GroundedBridgeError):
        RelevanceReranker(Broken()).rerank("river", filler_pool(3))


def test_rescores_the_pool_with_the_chain_entities_appended():
    """Paper: "appending the Stage-1 chain entities to the query"."""
    from grounded_bridge.baselines.relevance import RelevanceReranker

    query = "castle river"
    pool = [passage(f"near{i}", f"castle stone{i}") for i in range(1, 8)]
    pool.append(passage("later", "Castricum lies in North Holland"))
    scorer = SharedWords()
    reranker = RelevanceReranker(scorer)
    plain = reranker.rerank(query, pool)
    assert [p.passage_id for p in plain.passages] == [f"near{i}" for i in range(1, 6)]
    assert {asked for asked, _ in scorer.asked} == {query}

    scorer.asked.clear()
    bridged = reranker.rerank(query, pool, bridges=["Castricum", "North Holland"])
    assert [p.passage_id for p in bridged.passages] == ["later", "near1", "near2", "near3", "near4"]
    assert sorted(name for _, name in scorer.asked) == sorted(p.passage_id for p in pool)
    for asked, _ in scorer.asked:
        assert asked.startswith(query)
        added = re.findall(r"\w+", asked[len(query) :])
        assert added == ["Castricum", "North", "Holland"]
