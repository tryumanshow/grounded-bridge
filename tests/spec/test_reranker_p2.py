"""Spec of the whole reranker: one call, then grounding without a model."""

import json
from collections import Counter

import pytest
from helpers_reranker_p2 import (
    BRIDGE,
    HOP_ONE,
    LABELS,
    QUERY,
    ids,
    make_pool,
    make_reply,
    make_reranker,
    make_settings,
    outside_passages,
)


@pytest.mark.parametrize(
    ("bridge_ranks", "outside", "passes"),
    [((), 0, False), ((41,), 0, True), ((41,), 4, True), ((41,), 5, False)],
    ids=["df0", "df1", "df5", "df6"],
)
def test_gate_counts_the_whole_corpus(bridge_ranks, outside, passes):
    # Abstract "named-entity index with a global-frequency gate"
    # Algorithm 1 "1 ≤ df(e) ≤ θ"; the passages outside the pool count too
    pool = make_pool(bridge_ranks=bridge_ranks)
    reranker, _ = make_reranker(pool + outside_passages(outside), make_reply(HOP_ONE))
    result = reranker.rerank(QUERY, pool)
    assert result.bridges == (frozenset({"north holland"}) if passes else frozenset())
    assert ids(result.inserted) == (["p41"] if passes else [])
    assert ids(result.passages) == (["p1", "p41", "p2", "p3", "p4"] if passes else ["p1", "p2", "p3", "p4", "p5"])


def test_promotes_what_relevance_leaves_behind():
    # Abstract "promoting the query-invisible gold into the top-5 with no extra LLM call"
    # Appendix H "GBR promotes it into the top-5 via the bridge entity"
    from grounded_bridge.baselines.relevance import RelevanceReranker, relevance_scores
    from grounded_bridge.testing.fakes import WordScorer

    pool = make_pool()
    scores = relevance_scores(WordScorer(), QUERY, pool)
    assert all(scores[40] < score for rank, score in enumerate(scores, 1) if rank != 41)
    assert "p41" not in ids(RelevanceReranker(WordScorer()).rerank(QUERY, pool).passages)

    reranker, model = make_reranker(pool, make_reply(HOP_ONE))
    assert "p41" in ids(reranker.rerank(QUERY, pool).passages)
    assert len(model.requests) == 1


def test_chain_of_the_paper_cites_rank_41():
    # Appendix H "this query-invisible passage near the bottom of the pool"
    pool = make_pool()
    reply = make_reply(
        "h1: [1] -> North Holland (Castricum is in North Holland)", "h2: [41] -> Johan Remkes", selected=(1, 41)
    )
    reranker, _ = make_reranker(pool, reply)
    result = reranker.rerank(QUERY, pool)
    assert ids(result.cited) == ["p1", "p41"]
    assert result.inserted == ()
    assert ids(result.passages) == ["p1", "p41", "p2", "p3", "p4"]


def test_grounds_the_entity_of_the_chain_not_of_the_query():
    # §1 "the model names the bridge entity and reasons through it"
    # p30 holds the entity of the query and stands before p41
    pool = make_pool(castricum_ranks=(1, 30))
    reranker, model = make_reranker(pool, make_reply(HOP_ONE))
    result = reranker.rerank(QUERY, pool)
    assert BRIDGE.lower() not in QUERY.lower()
    assert ids(result.inserted) == ["p41"]
    assert result.bridges == {"north holland"}
    assert len(model.requests) == 1


def test_chain_without_entity_grounds_nothing():
    # §1 "we ground that entity against the corpus"; here the chain names none
    pool = make_pool()
    reranker, _ = make_reranker(pool, make_reply("h1: [1] -> a province by the sea"))
    result = reranker.rerank(QUERY, pool)
    assert result.bridges == frozenset()
    assert result.inserted == ()
    assert ids(result.passages) == ["p1", "p2", "p3", "p4", "p5"]


def test_one_zeroshot_call_shows_the_pool_as_it_came():
    # §2.1 "one zeroshot call over the unchanged pool"
    pool = make_pool()
    before = list(pool)
    reranker, model = make_reranker(pool, make_reply(HOP_ONE))
    reranker.rerank(QUERY, pool)
    assert pool == before
    assert len(model.requests) == 1
    assert model.requests[0].examples == ()
    lines = [f"[{rank}] {passage.title}: {passage.text}" for rank, passage in enumerate(pool, 1)]
    places = [model.requests[0].prompt.find(line) for line in lines]
    assert -1 not in places
    assert places == sorted(places)


def test_never_adds_a_passage_from_outside_the_pool():
    # §2.1 "one zeroshot call over the unchanged pool"; the bridge is only outside it
    pool = make_pool(bridge_ranks=())
    reranker, _ = make_reranker(pool + outside_passages(2), make_reply(HOP_ONE))
    result = reranker.rerank(QUERY, pool)
    assert result.bridges == {"north holland"}
    assert result.inserted == ()
    assert ids(result.passages) == ["p1", "p2", "p3", "p4", "p5"]


def test_reason_returns_the_cited_chain():
    # §4.2 "emits a citation-bearing reasoning chain τ = M(q, Pq ) in a single zero-shot call"
    pool = make_pool()
    reply = make_reply(HOP_ONE, "h2: [41] -> Johan Remkes", selected=(41, 1))
    reranker, model = make_reranker(pool, reply)
    reasoning = reranker.reason(QUERY, pool)
    assert len(reasoning.chain.hops) == 2
    assert reasoning.chain.cited_numbers(50) == (1, 41)
    assert reasoning.chain.selected == (41, 1)
    assert reasoning.usage.calls == 1
    assert reasoning.usage.input_tokens > 0
    assert reasoning.usage.output_tokens > 0
    assert len(model.requests) == 1
    assert QUERY in model.requests[0].prompt
    assert model.requests[0].examples == ()


def test_unusable_reply_is_an_error_not_a_second_call():
    # §4.2 "in a single zero-shot call"
    from grounded_bridge.core.errors import ModelReplyError

    pool = make_pool()
    reranker, model = make_reranker(pool, "I would pick the first one.", make_reply(HOP_ONE))
    with pytest.raises(ModelReplyError):
        reranker.rerank(QUERY, pool)
    assert len(model.requests) == 1


@pytest.mark.parametrize("case", ["blank query", "number as query", "empty pool", "passage twice", "texts as pool"])
def test_refuses_bad_arguments_before_the_call(case):
    # §4.2 "citation-bearing reasoning chain τ = M(q, Pq )" needs a question and a pool
    from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError

    pool = make_pool()
    query, given, error = {
        "blank query": (" ", pool, ArgumentValueError),
        "number as query": (3, pool, ArgumentTypeError),
        "empty pool": (QUERY, [], ArgumentValueError),
        "passage twice": (QUERY, [pool[0], pool[1], pool[0]], ArgumentValueError),
        "texts as pool": (QUERY, ["a text"], ArgumentTypeError),
    }[case]
    reranker, model = make_reranker(pool, make_reply(HOP_ONE))
    with pytest.raises(error):
        reranker.rerank(query, given)
    assert model.requests == []


def test_order_is_that_of_the_chain():
    # §4.2 "selects by chain completion, not by the query-relevance score"
    # the best match of the query stands at rank 6 and is not cited
    from grounded_bridge import Passage

    pool = make_pool(bridge_ranks=())
    pool[5] = Passage("copy", "Question", QUERY)
    reply = make_reply("h1: [44] -> a province", "h2: [9] -> a person", selected=(6, 9, 44))
    reranker, _ = make_reranker(pool, reply)
    result = reranker.rerank(QUERY, pool)
    assert ids(result.cited) == ["p44", "p9"]
    assert ids(result.passages) == ["p44", "p9", "p1", "p2", "p3"]


@pytest.mark.parametrize(
    ("hops", "selected", "expected"),
    [
        (("h1: [7] -> a town", "h2: [3] -> a person"), (9, 8), ["p7", "p3", "p1", "p2", "p4"]),
        (("h1: a town", "h2: a person"), (9, 8), ["p9", "p8", "p1", "p2", "p3"]),
        (("h1: a town",), (9, 8, 7, 6, 12, 3), ["p9", "p8", "p7", "p6", "p12"]),
        (("h1: North Holland",), (9, 8), ["p9", "p8", "p41", "p1", "p2"]),
    ],
    ids=["cited", "fallback", "fallback of six", "fallback then grounding"],
)
def test_base_is_cited_or_else_proposed(hops, selected, expected):
    # Algorithm 1 "B ← cit(τ ) if nonempty else fallback"
    pool = make_pool(bridge_ranks=(41,))
    reranker, _ = make_reranker(pool, make_reply(*hops, selected=selected))
    assert ids(reranker.rerank(QUERY, pool).passages) == expected


@pytest.mark.parametrize(
    ("limit", "inserted", "expected"),
    [
        (0, [], ["p1", "p2", "p3", "p4", "p5"]),
        (1, ["p20"], ["p1", "p20", "p2", "p3", "p4"]),
        (2, ["p20", "p30"], ["p1", "p20", "p30", "p2", "p3"]),
        (9, ["p20", "p30", "p41"], ["p1", "p20", "p30", "p41", "p2"]),
    ],
)
def test_inserts_the_first_of_the_pool_outside_the_base(limit, inserted, expected):
    # Algorithm 1 "6: A ← (p ∈ Pq \ B : ϕ(p) ∩ E ∗ ̸= ∅)[:a] 7: return fillk (B ∥ A, Pq )"
    # p1 has the bridge too but is in B
    pool = make_pool(bridge_ranks=(1, 20, 30, 41))
    reranker, _ = make_reranker(pool, make_reply(HOP_ONE), settings=make_settings(max_inserted=limit))
    result = reranker.rerank(QUERY, pool)
    assert ids(result.inserted) == inserted
    assert ids(result.passages) == expected


@pytest.mark.parametrize(
    ("numbers", "expected"),
    [
        ((10, 9, 8, 7), ["p10", "p9", "p8", "p7", "p41"]),
        ((10, 9, 8, 7, 6), ["p10", "p9", "p8", "p7", "p6"]),
        ((10, 9, 8, 7, 6, 2), ["p10", "p9", "p8", "p7", "p6"]),
        ((2, 1), ["p2", "p1", "p41", "p3", "p4"]),
    ],
    ids=["one place left", "full", "over full", "filled around the base"],
)
def test_fill_cuts_at_k_and_fills_from_the_pool(numbers, expected):
    # Algorithm 1 "return fillk (B ∥ A, Pq )"
    pool = make_pool(bridge_ranks=(41,))
    hops = [f"h{step}: [{number}] -> North Holland" for step, number in enumerate(numbers, 1)]
    reranker, _ = make_reranker(pool, make_reply(*hops, selected=numbers))
    assert ids(reranker.rerank(QUERY, pool).passages) == expected


@pytest.mark.parametrize(("size", "expected"), [(1, ["p1"]), (3, ["p1", "p3", "p2"])])
def test_pool_smaller_than_k_is_returned_whole(size, expected):
    # Algorithm 1 "return fillk (B ∥ A, Pq )": the pool has nothing more to fill with
    pool = make_pool(size=size, bridge_ranks=(1, 3))
    reranker, _ = make_reranker(pool, make_reply(HOP_ONE))
    assert ids(reranker.rerank(QUERY, pool).passages) == expected


def test_one_call_per_query_plus_the_reader():
    # §4.3 "One LLM call per query (Stage 1) plus the reader"
    from grounded_bridge.evaluation.benchmark import evaluate_reranker
    from grounded_bridge.evaluation.questions import BenchmarkQuestion
    from grounded_bridge.evaluation.reader import Reader
    from grounded_bridge.testing.fakes import ScriptedModel

    pool = make_pool()
    count = 3
    questions = [BenchmarkQuestion(f"q{n}", QUERY, ("Johan Remkes",), frozenset({"p1", "p41"})) for n in range(count)]
    reranker, model = make_reranker(pool, *[make_reply(HOP_ONE)] * count)
    reader_model = ScriptedModel(["Thought: he governed it.\nAnswer: Johan Remkes"] * count)
    results = evaluate_reranker(reranker, questions, [pool] * count, Reader(reader_model))
    assert [result.rerank_usage.calls for result in results] == [1] * count
    assert [result.reader_usage.calls for result in results] == [1] * count
    assert len(model.requests) == count
    assert len(reader_model.requests) == count


def test_grounding_looks_passages_up_and_does_not_tag_them_again():
    # §4.3 "Stage 2 is pure hash lookups"
    from grounded_bridge.testing.fakes import PhraseTagger

    class RecordingTagger:
        """Keeps every text it was given."""

        name = "recording"

        def __init__(self):
            self.inner = PhraseTagger(LABELS)
            self.texts = []

        def tag(self, texts):
            self.texts.extend(texts)
            return self.inner.tag(texts)

    pool = make_pool()
    tagger = RecordingTagger()
    reranker, _ = make_reranker(pool, make_reply(HOP_ONE), tagger=tagger)
    assert len(tagger.texts) >= len(pool)
    tagger.texts.clear()
    assert ids(reranker.rerank(QUERY, pool).inserted) == ["p41"]
    assert not [text for text in tagger.texts for passage in pool if passage.text in text]


@pytest.mark.parametrize(("threshold", "inserted"), [(5, ["p41"]), (0, [])], ids=["fires", "closed"])
def test_grounding_costs_no_tokens(threshold, inserted):
    # §6 "Stage 2 adds zero LLM tokens"
    # Appendix A "Stage 2 grounding costs no LLM tokens"
    pool = make_pool()
    reranker, model = make_reranker(pool, make_reply(HOP_ONE))
    reasoning = reranker.reason(QUERY, pool)
    result = reranker.select(reasoning, pool, make_settings(max_document_frequency=threshold))
    assert ids(result.inserted) == inserted
    assert result.usage == reasoning.usage
    assert result.chain == reasoning.chain
    assert len(model.requests) == 1


def test_same_reranker_serves_any_retriever():
    # §7 "training-free, singlecall, retriever-orthogonal reranker"
    pool = make_pool()
    orders = [pool, pool[::-1], pool[25:] + pool[:25], pool]
    replies = [make_reply(f"h1: [{ids(order).index('p1') + 1}] -> North Holland") for order in orders]
    reranker, model = make_reranker(pool, *replies)
    results = [reranker.rerank(QUERY, order) for order in orders]
    assert [ids(result.passages)[:2] for result in results] == [["p1", "p41"]] * 4
    assert ids(results[1].passages) == ["p1", "p41", "p50", "p49", "p48"]
    assert results[3] == results[0]
    assert len(model.requests) == 4


@pytest.mark.parametrize("where", ["constructor", "select"])
def test_closed_gate_leaves_stage_one_alone(where):
    # Appendix C "GBR closes its gate (GB-core)"
    pool = make_pool()
    closed = make_settings(max_document_frequency=0)
    if where == "constructor":
        reranker, _ = make_reranker(pool, make_reply("h1: [8] -> North Holland"), settings=closed)
        result = reranker.rerank(QUERY, pool)
    else:
        reranker, _ = make_reranker(pool, make_reply("h1: [8] -> North Holland"))
        reasoning = reranker.reason(QUERY, pool)
        assert ids(reranker.select(reasoning, pool).inserted) == ["p1"]
        result = reranker.select(reasoning, pool, closed)
    assert result.bridges == frozenset()
    assert result.inserted == ()
    assert ids(result.cited) == ["p8"]
    assert ids(result.passages) == ["p8", "p1", "p2", "p3", "p4"]


def write_news(folder, articles, questions):
    """Write the two published files of MultiHop-RAG and return their paths."""
    questions_file, articles_file = folder / "MultiHopRAG.json", folder / "corpus.json"
    questions_file.write_text(json.dumps(questions), encoding="utf-8")
    articles_file.write_text(json.dumps(articles), encoding="utf-8")
    return questions_file, articles_file


def news_article(number, body):
    """One article in the published form."""
    return {
        "title": f"Story {number}",
        "author": "A. Writer",
        "source": "The Paper",
        "published_at": "2023-10-01T00:00:00+00:00",
        "category": "business",
        "url": f"https://example.com/{number}",
        "body": body,
    }


def news_question(number, kind, articles):
    """One question in the published form; each article supports it with its whole body."""
    evidence = [{key: value for key, value in article.items() if key != "body"} for article in articles]
    for item, article in zip(evidence, articles, strict=True):
        item["fact"] = article["body"]
    answer = "Yes" if articles else "Insufficient information."
    return {"query": f"Question {number}?", "answer": answer, "question_type": kind, "evidence_list": evidence}


def test_scores_the_2255_answerable_questions(tmp_path):
    # §3 "and n=2255 for MultiHop-RAG."
    # Table 3 "MultiHop-RAG news — 2,255 4,216"; §5 splits them 816/856/583 without the null queries
    from grounded_bridge.evaluation.news import load_news_benchmark

    articles = [news_article(1, "Alpha opened a plant in Ohio."), news_article(2, "Beta closed a shop in Texas.")]
    counts = {"inference_query": 816, "null_query": 301, "comparison_query": 856, "temporal_query": 583}
    kinds = [kind for kind, count in counts.items() for _ in range(count)]
    questions = [news_question(n, kind, [] if kind == "null_query" else articles) for n, kind in enumerate(kinds)]
    benchmark = load_news_benchmark(*write_news(tmp_path, articles, questions))
    assert len(benchmark.questions) == 2255
    assert Counter(q.kind for q in benchmark.questions) == {"inference": 816, "comparison": 856, "temporal": 583}
    assert len({q.question_id for q in benchmark.questions}) == 2255
    assert {q.gold_ids for q in benchmark.questions} == {frozenset(ids(benchmark.corpus))}


def test_corpus_holds_every_chunk_of_the_609_articles(tmp_path):
    # Table 3 "MultiHop-RAG news — 2,255 4,216": 562 articles of 7 chunks and 47 of 6
    from grounded_bridge.evaluation.news import load_news_benchmark

    sentence = "Report " + "word " * 254 + "end."
    articles = [news_article(n, " ".join([sentence] * (7 if n < 562 else 6))) for n in range(609)]
    fact = news_article(609, "Gamma sold a mill in Utah.")
    questions = [news_question(0, "inference_query", [fact])]
    articles[0]["body"] = fact["body"] + " " + articles[0]["body"]
    questions[0]["evidence_list"][0].update(title=articles[0]["title"], url=articles[0]["url"])
    benchmark = load_news_benchmark(*write_news(tmp_path, articles, questions))
    assert len(benchmark.corpus) == 4216
    assert len(set(ids(benchmark.corpus))) == 4216
    assert {passage.title for passage in benchmark.corpus} == {article["title"] for article in articles}
