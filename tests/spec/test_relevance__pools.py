"""Candidate pools and the diagnosis measured on them."""

import numpy as np
import pytest
from helpers_relevance import diagnose, diagnosis_case, filler_pool, overlap_of, passage
from hypothesis import given
from hypothesis import strategies as st

CONTENT = ["river", "castle", "violin", "market", "fox", "1984"]
SKIPPED = ["the", "and", "of", "ox"]
texts = st.lists(st.sampled_from(CONTENT + SKIPPED), min_size=1)

# Three gold passages inside the top five, so that every overlap group has a member.
BASE = [("a", [(9, 1)]), ("b", [(6, 2)]), ("c", [(3, 3)])]


class TableEncoder:
    """Embeds the text ``<anything> <n>`` as row n of a table."""

    name = "table"

    def __init__(self, rows):
        self.rows = np.asarray(rows, dtype=np.float32)

    def encode_queries(self, queries):
        return self.rows[[int(q.split()[-1]) for q in queries]]

    def encode_passages(self, passages):
        return self.encode_queries([p.text for p in passages])


def on_a_circle(count):
    """Rows of length 1 that move away from row 0 step by step."""
    angles = np.arange(count) * 0.02
    return np.stack([np.cos(angles), np.sin(angles)], axis=1)


@pytest.mark.parametrize(
    ("rank", "gap", "below"),
    [(5, 0.0, 0.0), (6, 0.25, 0.25), (50, 0.25, 0.25), (51, 0.0, 0.0)],
)
def test_measures_the_ordered_top_50_pool(rank, gap, below):
    """Paper: "ordered top50 pool and the gold labels"."""
    cases = [diagnosis_case(name, golds) for name, golds in BASE]
    cases.append(diagnosis_case("d", [(1, rank)], size=60))
    found = diagnose(cases)
    assert found.selection_gap == pytest.approx(gap)
    assert found.ranked_below == pytest.approx(below)


def test_uses_every_gold_label_of_a_question():
    """Paper: "ordered top50 pool and the gold labels". Two labels, and one outside the pool."""
    cases = [diagnosis_case(name, golds) for name, golds in BASE]
    cases.append(diagnosis_case("d", [(5, 4), (2, 9)]))
    cases.append(diagnosis_case("e", [(4, None)]))
    found = diagnose(cases)
    assert found.selection_gap == pytest.approx(0.5 / 5)
    assert found.ranked_below == pytest.approx(1 / 5)
    wider = diagnose(cases, selection_size=9)
    assert wider.selection_gap == pytest.approx(0.0)
    assert wider.ranked_below == pytest.approx(0.0)


@pytest.mark.parametrize("case", ["no question", "a pool missing", "selection size 0"])
def test_refuses_input_without_a_pool_per_question(case):
    """Paper: "ordered top50 pool and the gold labels". Every question needs both."""
    from grounded_bridge.core.errors import ArgumentValueError
    from grounded_bridge.evaluation.diagnosis import diagnose_pools

    cases = [diagnosis_case(name, golds) for name, golds in BASE]
    questions = [q for q, _ in cases]
    pools = [pool for _, pool in cases]
    options = {"selection_size": 0} if case == "selection size 0" else {}
    if case == "no question":
        questions, pools = [], []
    if case == "a pool missing":
        pools = pools[:-1]
    with pytest.raises(ArgumentValueError):
        diagnose_pools(questions, pools, **options)


@pytest.mark.parametrize(
    ("question", "gold", "expected"),
    [
        ("River Castle", "river CASTLE", 1.0),
        ("the river and castle", "river with the castle", 1.0),
        ("ox river", "river", 1.0),
        ("fox river", "river", 1 / 2),
        ("river river castle", "river", 1 / 2),
        ("river castle violin", "castle violin market", 2 / 4),
        ("river", "castle", 0.0),
        ("the of", "river", 0.0),
        ("the", "and", 0.0),
    ],
    ids=[
        "lowercased",
        "stopwords",
        "two-letters-dropped",
        "three-letters-kept",
        "repeats-count-once",
        "partial",
        "disjoint",
        "question-without-content",
        "both-without-content",
    ],
)
def test_overlap_is_jaccard_of_content_words(question, gold, expected):
    """Paper: "similarity of query and gold content words"."""
    from grounded_bridge.evaluation.diagnosis import lexical_overlap

    assert lexical_overlap(question, gold) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("question", "gold", "expected"),
    [
        ("river-castle, (violin)?", "river castle violin", 1.0),
        ("castle's river", "castle river", 1.0),
        ("river_castle", "river castle", 1.0),
        ("1984 river", "1984 castle", 1 / 3),
        ("Zürich", "rich", 0.0),
    ],
)
def test_words_are_runs_of_letters_and_digits(question, gold, expected):
    """Our reading of §3: words are runs of letters and digits."""
    from grounded_bridge.evaluation.diagnosis import lexical_overlap

    assert lexical_overlap(question, gold) == pytest.approx(expected)


@given(texts, texts)
def test_prop_overlap_matches_the_sets(question, gold):
    """Paper: "query and gold content words (lowercased"."""
    from grounded_bridge.evaluation.diagnosis import lexical_overlap

    left, right = set(question) - set(SKIPPED), set(gold) - set(SKIPPED)
    expected = len(left & right) / len(left | right) if left | right else 0.0
    assert lexical_overlap(" ".join(question), " ".join(gold)) == pytest.approx(expected)
    assert lexical_overlap(" ".join(gold), " ".join(question)) == pytest.approx(expected)


def test_rank_is_the_position_in_the_pool():
    """Paper: "rank is pool position". Counted from 1, over the gold passages in the pool."""
    cases = [
        diagnosis_case("a", [(9, 1), (1, 8)]),
        diagnosis_case("b", [(8, 3), (2, 4)]),
        diagnosis_case("c", [(5, 20)]),
        diagnosis_case("d", [(4, 30), (0, None)]),
    ]
    found = diagnose(cases)
    assert found.low_overlap_median_rank == pytest.approx(6.0)
    assert found.high_overlap_median_rank == pytest.approx(2.0)


def test_correlation_is_pearson():
    """Over all gold passages, also for news questions without annotated hops.

    §3 "rank is pool position; correlations are Pearson",
    Table 1 "extends to the news-domain MultiHop-RAG".
    """
    golds = [(9, 1), (7, 2), (5, 3), (3, 10), (2, 30), (1, 50)]
    cases = [
        diagnosis_case("a", golds[:2], kind="inference_query"),
        diagnosis_case("b", golds[2:5], kind="comparison_query"),
        diagnosis_case("c", golds[5:], kind="temporal_query"),
    ]
    overlaps = [overlap_of(shared) for shared, _ in golds]
    expected = np.corrcoef(overlaps, [rank for _, rank in golds])[0, 1]
    # A rank correlation of the same pairs would be -1.
    assert expected > -0.9
    assert diagnose(cases).overlap_rank_correlation == pytest.approx(expected)


def test_retriever_returns_fifty_candidates_in_score_order():
    """Paper: "a retriever R returns a score-ordered candidate" list, N = 50."""
    from grounded_bridge.core.config import POOL_SIZE
    from grounded_bridge.retrieval.dense import DenseRetriever

    order = np.random.default_rng(3).permutation(60)
    corpus = [passage(f"p{n}", f"passage {n}") for n in order]
    pools = DenseRetriever(corpus, TableEncoder(on_a_circle(60))).search(["query 0", "query 59"])
    assert POOL_SIZE == 50
    assert [[p.passage_id for p in pool] for pool in pools] == [
        [f"p{n}" for n in range(50)],
        [f"p{n}" for n in range(59, 9, -1)],
    ]
    assert set(pools[0]) <= set(corpus)


@pytest.mark.parametrize(("corpus_size", "pool_size", "expected"), [(3, 50, 3), (60, 1, 1), (60, 7, 7)])
def test_list_is_as_long_as_corpus_and_size_allow(corpus_size, pool_size, expected):
    """Paper: "passages drawn from a corpus". Never more than it has."""
    from grounded_bridge.retrieval.dense import DenseRetriever

    corpus = [passage(f"p{n}", f"passage {n}") for n in range(corpus_size)]
    retriever = DenseRetriever(corpus, TableEncoder(on_a_circle(60)))
    (pool,) = retriever.search(["query 0"], pool_size=pool_size)
    assert [p.passage_id for p in pool] == [f"p{n}" for n in range(expected)]


@pytest.mark.parametrize(("questions", "pool_size"), [([], 50), ([" "], 50), (["query 0"], 0)])
def test_refuses_a_search_without_query_or_size(questions, pool_size):
    """Paper: "For a query q, a retriever R returns" a list. Needs a query and a size."""
    from grounded_bridge.core.errors import ArgumentValueError
    from grounded_bridge.retrieval.dense import DenseRetriever

    corpus = [passage(f"p{n}", f"passage {n}") for n in range(3)]
    retriever = DenseRetriever(corpus, TableEncoder(on_a_circle(3)))
    with pytest.raises(ArgumentValueError):
        retriever.search(questions, pool_size=pool_size)


@pytest.mark.parametrize(("size", "kept"), [(49, 49), (50, 50), (51, 50)])
def test_a_pool_is_cut_to_its_first_candidates(size, kept):
    """Paper: "returns a score-ordered candidate". The order stays, the first N are read."""
    from grounded_bridge.core.passages import check_pool

    pool = filler_pool(size)
    assert check_pool(pool, 50) == tuple(pool[:kept])


@pytest.mark.parametrize("case", ["empty", "passage twice"])
def test_refuses_what_is_no_candidate_list(case):
    """Paper: "returns a score-ordered candidate" list. Of distinct passages."""
    from grounded_bridge.core.errors import ArgumentValueError
    from grounded_bridge.core.passages import check_pool

    pool = filler_pool(2)
    with pytest.raises(ArgumentValueError):
        check_pool([] if case == "empty" else [*pool, pool[0]], 50)


def test_single_hop_benchmark_of_the_size_of_nq():
    """Paper: "NQ single-hop 1 1,000 9,633". One hop, 1,000 questions, 9,633 passages."""
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.evaluation.benchmark import evaluate_reranker, summarize
    from grounded_bridge.evaluation.questions import Benchmark, BenchmarkQuestion, Hop
    from grounded_bridge.retrieval.dense import DenseRetriever

    rows = np.random.default_rng(0).normal(size=(9633, 32))
    rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    questions = tuple(
        BenchmarkQuestion(
            question_id=f"q{n}",
            text=f"question {n}",
            answers=("answer",),
            gold_ids=frozenset({f"p{n}"}),
            hops=(Hop(answer="answer", gold_id=f"p{n}"),),
        )
        for n in range(1000)
    )
    corpus = tuple(passage(f"p{n}", f"passage {n}") for n in range(9633))
    nq = Benchmark(corpus=corpus, questions=questions)
    assert all(q.bridges == () for q in nq.questions)
    pools = DenseRetriever(nq.corpus, TableEncoder(rows)).search([q.text for q in nq.questions])
    assert {len(pool) for pool in pools} == {50}
    summary = summarize(evaluate_reranker(RetrieverOrder(), nq.questions, pools))
    assert summary.questions == 1000
    assert summary.recall == pytest.approx(1.0)
