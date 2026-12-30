"""Spec tests of the two-stage reranker: one model call, then a lookup in the entity index."""

import pytest
from helpers_reranker import (
    ListTagger,
    RecordingModel,
    chain_reply,
    ids,
    make_reranker,
    paper_settings,
    plain_passages,
)
from hypothesis import given, settings
from hypothesis import strategies as st

QUERY = "What government post was held by the woman who played Corliss Archer in Kiss and Tell?"
BRIDGE = "Shirley Temple"
BRIDGE_TEXT = "Shirley Temple served as Chief of Protocol."
PEOPLE = {BRIDGE: "PERSON"}
BRIDGE_CHAIN = chain_reply(["h1: [1] -> Shirley Temple"], [1])


def test_one_call_recovers_bridge_from_cited_chain():
    # Abstract "recovers the bridge entity through a citation-backed reasoning chain"
    from grounded_bridge.core.contracts import TokenUsage

    pool = plain_passages(9, {8: BRIDGE_TEXT})
    hops = ["h1: [3] -> Shirley Temple", "h2: [2] -> a government post"]
    model = RecordingModel(chain_reply(hops, [2, 3]))
    result = make_reranker(pool, model, ListTagger(PEOPLE)).rerank(QUERY, pool)

    assert len(model.requests) == 1
    assert QUERY in model.requests[0].prompt
    assert result.usage == TokenUsage(input_tokens=120, output_tokens=30, calls=1)
    assert len(result.chain.hops) == 2
    assert result.chain.selected == (2, 3)
    assert ids(result.cited) == ["p3", "p2"]
    assert result.bridges == frozenset({"shirley temple"})
    assert ids(result.inserted) == ["p8"]
    assert ids(result.passages) == ["p3", "p2", "p8", "p1", "p4"]


def test_malformed_reply_is_not_asked_again():
    # Abstract "a citation-backed reasoning chain in a single LLM"
    from grounded_bridge.core.errors import ModelReplyError

    pool = plain_passages(6)
    model = RecordingModel("I cannot answer this question.")
    reranker = make_reranker(pool, model, ListTagger({}))
    with pytest.raises(ModelReplyError):
        reranker.rerank(QUERY, pool)
    assert len(model.requests) == 1


@pytest.mark.parametrize("query", [None, 7, ["a question"]])
def test_query_of_wrong_type_makes_no_call(query):
    # Abstract "recovers the bridge entity through"
    pool = plain_passages(6)
    model = RecordingModel(BRIDGE_CHAIN)
    reranker = make_reranker(pool, model, ListTagger({}))
    with pytest.raises(TypeError, match="query"):
        reranker.rerank(query, pool)
    assert model.requests == []


@pytest.mark.parametrize(
    ("cited", "expected"),
    [
        ([1], ["p1", "p50", "p2", "p3", "p4"]),
        ([1, 2, 3, 4], ["p1", "p2", "p3", "p4", "p50"]),
        ([5, 4, 3, 2, 1], ["p5", "p4", "p3", "p2", "p1"]),
        ([6, 5, 4, 3, 2, 1], ["p6", "p5", "p4", "p3", "p2"]),
    ],
    ids=["one-cited", "last-place-free", "places-taken", "more-than-five-cited"],
)
def test_grounded_passage_reaches_top_five_from_last_rank(cited, expected):
    # Abstract "promoting the query-invisible gold into the top-5"
    pool = plain_passages(50, {50: BRIDGE_TEXT})
    hops = [f"h{step}: [{number}] -> Shirley Temple" for step, number in enumerate(cited, start=1)]
    model = RecordingModel(chain_reply(hops, cited[:5]))
    result = make_reranker(pool, model, ListTagger(PEOPLE)).rerank(QUERY, pool)
    assert ids(result.passages) == expected
    assert len(model.requests) == 1


def test_second_stage_selects_from_saved_reasoning_without_model():
    # §1 "needs neither a graph nor a second LLM"
    from grounded_bridge.core.contracts import TokenUsage

    pool = plain_passages(9, {7: BRIDGE_TEXT, 9: BRIDGE_TEXT})
    model = RecordingModel(BRIDGE_CHAIN)
    reranker = make_reranker(pool, model, ListTagger(PEOPLE))
    reasoning = reranker.reason(QUERY, pool)
    assert reasoning.usage == TokenUsage(input_tokens=120, output_tokens=30, calls=1)
    assert reasoning.chain.cited_numbers(len(pool)) == (1,)

    default = reranker.select(reasoning, pool)
    wider = reranker.select(reasoning, pool, paper_settings(max_inserted=2))
    narrow = reranker.select(reasoning, pool, paper_settings(max_document_frequency=1))
    assert len(model.requests) == 1
    assert ids(default.passages) == ["p1", "p7", "p2", "p3", "p4"]
    assert ids(wider.passages) == ["p1", "p7", "p9", "p2", "p3"]
    assert ids(narrow.passages) == ["p1", "p2", "p3", "p4", "p5"]
    assert default.usage == reasoning.usage
    assert default.chain == reasoning.chain
    assert reranker.rerank(QUERY, pool) == default


def test_same_bridge_is_grounded_for_every_retriever_order():
    # §1 "grounds the recovered bridge by a named-entity index"
    corpus = plain_passages(9, {8: BRIDGE_TEXT})
    reversed_pool = corpus[::-1]
    tagger = ListTagger(PEOPLE)
    first = make_reranker(corpus, RecordingModel(BRIDGE_CHAIN), tagger).rerank(QUERY, corpus)
    reply = chain_reply(["h1: [9] -> Shirley Temple"], [9])
    second = make_reranker(corpus, RecordingModel(reply), tagger).rerank(QUERY, reversed_pool)
    assert ids(first.passages) == ["p1", "p8", "p2", "p3", "p4"]
    assert ids(second.passages) == ["p1", "p8", "p9", "p7", "p6"]
    assert first.bridges == second.bridges == frozenset({"shirley temple"})


def test_model_stage_runs_before_entity_stage():
    # Figure 1 "plus an LLM-free entity-grounding stage"
    from grounded_bridge.core.contracts import Reranker

    events = []
    pool = plain_passages(8, {7: BRIDGE_TEXT})
    model = RecordingModel(BRIDGE_CHAIN, events)
    reranker = make_reranker(pool, model, ListTagger(PEOPLE, events))
    assert isinstance(reranker, Reranker)
    assert reranker.name.strip()
    events.clear()
    result = reranker.rerank(QUERY, pool)
    assert events[0] == "model"
    assert events.count("model") == 1
    assert "tag" in events[1:]
    assert ids(result.inserted) == ["p7"]


def test_assembled_reranker_joins_both_stages():
    # Figure 1 "a single-call Grounded Bridge stage"
    from grounded_bridge.app.assembly import open_reranker

    pool = plain_passages(8, {7: BRIDGE_TEXT})
    model = RecordingModel(BRIDGE_CHAIN)
    result = open_reranker(pool, model=model, tagger=ListTagger(PEOPLE)).rerank(QUERY, pool)
    assert ids(result.passages) == ["p1", "p7", "p2", "p3", "p4"]
    assert ids(result.cited) == ["p1"]
    assert ids(result.inserted) == ["p7"]
    assert len(model.requests) == 1


@pytest.mark.parametrize("pool_length", [1, 4, 5, 6, 50])
def test_whole_pool_is_read_in_one_call(pool_length):
    # §2.2 "path enumeration, re-retrieval, or per-candidate calls"
    pool = plain_passages(pool_length)
    model = RecordingModel(chain_reply([f"h1: [{pool_length}] -> an answer"], [pool_length]))
    result = make_reranker(pool, model, ListTagger({})).rerank(QUERY, pool)
    assert len(model.requests) == 1
    lines = model.requests[0].prompt.splitlines()
    for rank, passage in enumerate(pool, start=1):
        assert f"[{rank}] {passage.title}: {passage.text}" in lines
    last = f"p{pool_length}"
    others = [name for name in ids(pool) if name != last]
    assert ids(result.passages) == [last, *others][:5]


def test_passage_outside_pool_is_never_selected():
    # §2.2 "a single-call fixed-pool remedy"
    pool = plain_passages(7)
    outside = plain_passages(1, {1: BRIDGE_TEXT}, prefix="outside")
    model = RecordingModel(BRIDGE_CHAIN)
    result = make_reranker(pool + outside, model, ListTagger(PEOPLE)).rerank(QUERY, pool)
    assert result.bridges == frozenset({"shirley temple"})
    assert result.inserted == ()
    assert ids(result.passages) == ["p1", "p2", "p3", "p4", "p5"]


def test_walkthrough_inserts_second_hop_gold():
    # §4.3 "inserts the query-invisible hop-2 gold"
    texts = {1: "Kiss and Tell stars Shirley Temple as Corliss Archer.", 8: BRIDGE_TEXT}
    pool = plain_passages(10, texts)
    tagger = ListTagger(PEOPLE | {"Corliss Archer": "PERSON"})
    reply = chain_reply(["h1: [1] -> Shirley Temple (played Corliss Archer)"], [1])
    result = make_reranker(pool, RecordingModel(reply), tagger).rerank(QUERY, pool)
    assert ids(result.cited) == ["p1"]
    assert result.bridges == frozenset({"shirley temple", "corliss archer"})
    assert ids(result.inserted) == ["p8"]
    assert ids(result.passages) == ["p1", "p8", "p2", "p3", "p4"]


@pytest.mark.parametrize(("elsewhere", "passes"), [(0, True), (4, True), (5, False)], ids=["df-1", "df-5", "df-6"])
def test_only_corpus_rare_bridge_passes(elsewhere, passes):
    # §4.3 "the corpus-rare bridge passes the gate"
    pool = plain_passages(8, {8: BRIDGE_TEXT})
    same_name = dict.fromkeys(range(1, elsewhere + 1), "Shirley Temple is named here.")
    corpus = pool + plain_passages(elsewhere, same_name, prefix="other")
    model = RecordingModel(BRIDGE_CHAIN)
    result = make_reranker(corpus, model, ListTagger(PEOPLE)).rerank(QUERY, pool)
    assert ids(result.inserted) == (["p8"] if passes else [])
    assert result.bridges == (frozenset({"shirley temple"}) if passes else frozenset())
    assert ("p8" in ids(result.passages)) is passes


@pytest.mark.parametrize("with_file", [False, True], ids=["in-memory", "index-file"])
def test_corpus_is_tagged_once_offline(tmp_path, with_file):
    # Algorithm 1 "Offline (once): build"
    from grounded_bridge.app.assembly import open_reranker

    corpus = plain_passages(8, {7: BRIDGE_TEXT})
    tagger = ListTagger(PEOPLE)
    index_file = tmp_path / "entities.json" if with_file else None
    reranker = open_reranker(corpus, index_file, RecordingModel(BRIDGE_CHAIN), tagger)
    assert sum(BRIDGE_TEXT in text for text in tagger.texts) == 1
    if with_file:
        reranker = open_reranker(corpus, index_file, RecordingModel(BRIDGE_CHAIN), tagger)
    results = [reranker.rerank(QUERY, corpus) for _ in range(2)]
    assert sum(BRIDGE_TEXT in text for text in tagger.texts) == 1
    assert [ids(result.inserted) for result in results] == [["p7"], ["p7"]]


def test_chain_without_citation_falls_back_to_proposed_numbers():
    # Algorithm 1 "extract cited passages"
    pool = plain_passages(12, {12: BRIDGE_TEXT})
    reply = chain_reply(["h1: Shirley Temple held a post"], [9, 4])
    result = make_reranker(pool, RecordingModel(reply), ListTagger(PEOPLE)).rerank(QUERY, pool)
    assert ids(result.passages) == ["p9", "p4", "p12", "p1", "p2"]
    assert ids(result.inserted) == ["p12"]


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_prop_selection_follows_algorithm(data):
    # Algorithm 1 "single LLM call"
    size = data.draw(st.integers(1, 12), label="pool size")
    ranks = st.integers(1, size)
    cited = data.draw(st.lists(ranks, min_size=1, max_size=7, unique=True), label="cited")
    holders = data.draw(st.sets(ranks), label="pool passages with the bridge")
    elsewhere = data.draw(st.integers(0, 6), label="other passages with the bridge")
    cap = data.draw(st.sampled_from([0, 1, 5, None]), label="theta")
    room = data.draw(st.integers(1, 3), label="a")

    pool = plain_passages(size, dict.fromkeys(holders, BRIDGE_TEXT))
    others = plain_passages(elsewhere, dict.fromkeys(range(1, 7), BRIDGE_TEXT), prefix="other")
    hops = [f"h{step}: [{number}] -> Shirley Temple" for step, number in enumerate(cited, start=1)]
    model = RecordingModel(chain_reply(hops, cited[:5]))
    reranker = make_reranker(pool + others, model, ListTagger(PEOPLE), max_document_frequency=cap, max_inserted=room)
    result = reranker.rerank(QUERY, pool)

    frequency = len(holders) + elsewhere
    is_open = frequency >= 1 and (cap is None or frequency <= cap)
    grounded = [rank for rank in sorted(holders) if rank not in cited][:room] if is_open else []
    front = cited + grounded
    order = front + [rank for rank in range(1, size + 1) if rank not in front]
    assert ids(result.passages) == [f"p{rank}" for rank in order[:5]]
    assert result.bridges == (frozenset({"shirley temple"}) if is_open else frozenset())
    assert len(model.requests) == 1


def test_grounding_costs_no_tokens():
    # §6 "adds a smaller, LLM-free gain"
    pool = plain_passages(8, {8: BRIDGE_TEXT})
    tagger = ListTagger(PEOPLE)
    models = [RecordingModel(BRIDGE_CHAIN), RecordingModel(BRIDGE_CHAIN)]
    grounded = make_reranker(pool, models[0], tagger).rerank(QUERY, pool)
    core = make_reranker(pool, models[1], tagger, max_document_frequency=0).rerank(QUERY, pool)
    assert ids(grounded.inserted) == ["p8"]
    assert core.inserted == ()
    assert grounded.usage == core.usage
    assert models[0].requests == models[1].requests
    assert len(models[0].requests) == 1


def test_earlier_questions_leave_no_trace():
    # §6 "Finally, GBR is training-free"
    pool = plain_passages(9, {8: BRIDGE_TEXT, 9: "Ralph Rapson died in Minneapolis."})
    tagger = ListTagger(PEOPLE | {"Ralph Rapson": "PERSON"})
    other_query = "Where did the designer die?"

    def reply(request):
        if other_query in request.prompt:
            return chain_reply(["h1: [2] -> Ralph Rapson"], [2])
        return BRIDGE_CHAIN

    model = RecordingModel(reply)
    reranker = make_reranker(pool, model, tagger)
    before = reranker.rerank(QUERY, pool)
    between = reranker.rerank(other_query, pool)
    after = reranker.rerank(QUERY, pool)
    assert ids(before.passages) == ["p1", "p8", "p2", "p3", "p4"]
    assert ids(between.passages) == ["p2", "p9", "p1", "p3", "p4"]
    assert after == before
    assert model.requests[0] == model.requests[2]


@pytest.mark.parametrize(
    ("phrase", "label", "in_corpus"),
    [
        ("the child star", None, True),
        ("Shirley Temple", "PERSON", False),
        ("Shirley Temple", "CARDINAL", True),
        ("USA", "GPE", True),
        ("12 May 1945", "EVENT", True),
    ],
    ids=["common-noun", "not-in-corpus", "other-entity-type", "three-characters", "date-pattern"],
)
def test_without_named_bridge_result_is_first_stage(phrase, label, in_corpus):
    # §8 "bridges: unnamed events, paraphrased or" ... "GBR degrades to GB-core"
    pool = plain_passages(8, {8: f"A page about {phrase}."} if in_corpus else {})
    tagger = ListTagger({phrase: label} if label else {})
    model = RecordingModel(chain_reply([f"h1: [6] -> {phrase}"], [6]))
    result = make_reranker(pool, model, tagger).rerank(QUERY, pool)
    assert result.bridges == frozenset()
    assert result.inserted == ()
    assert ids(result.passages) == ["p6", "p1", "p2", "p3", "p4"]


def test_closed_gate_reduces_to_first_stage():
    # Appendix C "closes its gate and reduces to GB-core"
    pool = plain_passages(8, {8: BRIDGE_TEXT})
    tagger = ListTagger(PEOPLE)
    model = RecordingModel(chain_reply(["h1: [6] -> Shirley Temple"], [6]))
    closed = make_reranker(pool, model, tagger, max_document_frequency=0).rerank(QUERY, pool)
    opened = make_reranker(pool, model, tagger)
    switched = opened.select(opened.reason(QUERY, pool), pool, paper_settings(max_document_frequency=0))
    assert ids(closed.passages) == ["p6", "p1", "p2", "p3", "p4"]
    assert closed.bridges == frozenset()
    assert closed.inserted == ()
    assert switched == closed
    assert ids(opened.rerank(QUERY, pool).passages) == ["p6", "p8", "p1", "p2", "p3"]


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ({}, ["p41", "p7", "p1", "p2", "p3"]),
        ({"Johan Remkes": "PERSON"}, ["p41", "p7", "p30", "p1", "p2"]),
    ],
    ids=["no-named-entity", "named-entity"],
)
def test_first_stage_needs_no_named_entity(labels, expected):
    # Appendix E "chaining does not require a named-entity bridge"
    pool = plain_passages(50, {30: "Johan Remkes was a commissioner."})
    reply = chain_reply(["h1: [41] -> Johan Remkes", "h2: [7] -> the post"], [41, 7])
    result = make_reranker(pool, RecordingModel(reply), ListTagger(labels)).rerank(QUERY, pool)
    assert ids(result.cited) == ["p41", "p7"]
    assert ids(result.passages) == expected
