"""Specification of the whole procedure: one model call, then grounding inside the pool."""

import inspect

import pytest
from helpers_reranker_p3 import NAMES, chain_reply, ids, make_index, make_pool, make_reranker
from hypothesis import given, settings
from hypothesis import strategies as st

QUESTION = "Which office did the founder hold?"
BRIDGE = "alpha works"
FIRES = chain_reply(["h1: [2] -> founder = Alpha Works"], [2])


def test_walkthrough_recovers_the_bridge_then_grounds_it_in_the_pool():
    """§1 "recovers the bridge entity through a citation-backed reasoning"."""
    from grounded_bridge import Passage, open_reranker
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    film = Passage("film", "Kiss and Tell", "A film starring Shirley Temple as Corliss Archer.")
    office = Passage("office", "Protocol", "Shirley Temple served as Chief of Protocol.")
    others = make_pool(8)
    pool = (film, *others, office)
    model = ScriptedModel([chain_reply(["h1: [1] -> Corliss Archer was played by Shirley Temple"], [1, 2])])
    tagger = PhraseTagger({"Shirley Temple": "PERSON"})
    reranker = open_reranker([*others, office, film], model=model, tagger=tagger)

    chosen = reranker.rerank("What post was held by the woman who played Corliss Archer?", pool)

    assert chosen.passages == (film, office, *others[:3])
    assert chosen.cited == (film,)
    assert chosen.bridges == frozenset({"shirley temple"})
    assert chosen.inserted == (office,)
    assert chosen.chain.hops == ("h1: [1] -> Corliss Archer was played by Shirley Temple",)
    assert chosen.chain.selected == (1, 2)
    assert chosen.usage.calls == len(model.requests) == 1


@pytest.mark.parametrize(("frequency", "fires"), [(1, True), (5, True), (6, False)])
def test_default_gate_counts_the_corpus_not_the_pool(frequency, fires):
    """The pool holds the bridge once; the rest of its passages are elsewhere in the corpus.

    §1 "using corpus-global entity statistics"; Appendix E "the default (θ=5, a=1)".
    """
    holders = [9, *range(31, 30 + frequency)]
    reranker, _ = make_reranker(FIRES, dict.fromkeys(holders, (BRIDGE,)))
    chosen = reranker.rerank(QUESTION, make_pool(10))
    assert ids(chosen.passages) == ([2, 9, 1, 3, 4] if fires else [2, 1, 3, 4, 5])
    assert ids(chosen.inserted) == ([9] if fires else [])
    assert chosen.bridges == (frozenset({BRIDGE}) if fires else frozenset())


def test_default_inserts_one_passage_and_equals_the_explicit_setting():
    """Appendix E "the default (θ=5, a=1)"."""
    from grounded_bridge.core.config import MAX_DOCUMENT_FREQUENCY, MAX_INSERTED, RerankSettings

    assert (MAX_DOCUMENT_FREQUENCY, MAX_INSERTED) == (5, 1)
    default = RerankSettings()
    assert (default.max_document_frequency, default.max_inserted) == (5, 1)
    entities = dict.fromkeys([7, 9], (BRIDGE,))
    explicit = RerankSettings(max_document_frequency=5, max_inserted=1)
    chosen = make_reranker(FIRES, entities)[0].rerank(QUESTION, make_pool(10))
    assert ids(chosen.passages) == [2, 7, 1, 3, 4]
    assert chosen == make_reranker(FIRES, entities, explicit)[0].rerank(QUESTION, make_pool(10))


@pytest.mark.parametrize("kind", [list, tuple])
@pytest.mark.parametrize("size", [1, 3, 5, 6, 50])
def test_any_length_of_candidate_list(size, kind):
    """§1 "it operates on any candidate list"."""
    reranker, _ = make_reranker(chain_reply([f"h1: [{size}] -> found"], [size]))
    chosen = reranker.rerank(QUESTION, kind(make_pool(size)))
    assert ids(chosen.passages) == [size, *range(1, size)][:5]


def test_follows_the_order_of_whichever_retriever_made_the_list():
    """§1 "GBR is orthogonal to the retriever"."""
    from grounded_bridge.retrieval.dense import DenseRetriever
    from grounded_bridge.testing.fakes import WordEncoder

    corpus = make_pool(12)
    dense = DenseRetriever(corpus, WordEncoder()).search([QUESTION], 12)[0]
    reranker, _ = make_reranker(FIRES, {6: [BRIDGE]})
    for pool in (dense, corpus[::-1], corpus[4:] + corpus[:4]):
        cited = pool[1]
        bridge = [p for p in pool if p.passage_id == "p6" and p != cited]
        rest = [p for p in pool if p != cited and p not in bridge]
        assert list(reranker.rerank(QUESTION, pool).passages) == [cited, *bridge, *rest][:5]


@pytest.mark.parametrize(
    ("query", "change", "error"),
    [
        (QUESTION, lambda pool: [], ValueError),
        (QUESTION, lambda pool: [*pool, pool[0]], ValueError),
        (QUESTION, lambda pool: ["p1", "p2"], TypeError),
        (QUESTION, lambda pool: None, TypeError),
        ("  ", lambda pool: pool, ValueError),
        (None, lambda pool: pool, TypeError),
    ],
    ids=["empty", "twice", "no passages", "none", "blank query", "no query"],
)
def test_refuses_what_is_no_candidate_list(query, change, error):
    """§1 "it operates on any candidate list": anything else is refused."""
    from grounded_bridge.core.errors import GroundedBridgeError

    reranker, _ = make_reranker(FIRES)
    with pytest.raises(error) as caught:
        reranker.rerank(query, change(make_pool(6)))
    assert isinstance(caught.value, GroundedBridgeError)


@pytest.mark.parametrize(
    ("size", "pool_size", "holder"),
    [(10, 50, 20), (55, 50, 51), (12, 8, 9)],
    ids=["not retrieved", "just below the top 50", "just below a smaller pool"],
)
def test_never_brings_in_a_passage_from_outside_the_pool(size, pool_size, holder):
    """§2.2 "we operate postretrieval, over the existing pool": the bridge passage is
    in the corpus but not in the pool.
    """
    from grounded_bridge.core.config import RerankSettings

    reranker, model = make_reranker(FIRES, {holder: [BRIDGE]}, RerankSettings(pool_size=pool_size))
    chosen = reranker.rerank(QUESTION, make_pool(size))
    assert ids(chosen.passages) == [2, 1, 3, 4, 5]
    assert chosen.inserted == ()
    assert f"Plain words of page {min(size, pool_size)}." in model.requests[0].prompt
    assert f"Plain words of page {holder}." not in model.requests[0].prompt


def test_last_place_of_the_pool_still_counts():
    """§2.2 "we operate postretrieval, over the existing pool".

    Rank 50 is the last that can be promoted.
    """
    reranker, _ = make_reranker(FIRES, {50: [BRIDGE]})
    assert ids(reranker.rerank(QUESTION, make_pool(55)).passages) == [2, 50, 1, 3, 4]


@pytest.mark.parametrize(
    ("hops", "selected", "entities", "expected"),
    [
        (["h1: [1] -> North Holland", "h2: [41] -> Johan Remkes"], [1, 41], {}, [1, 41, 2, 3, 4]),
        (["h1: [7] -> one", "h2: [3] -> two"], [1, 2], {}, [7, 3, 1, 2, 4]),
        (["h1: one", "h2: two"], [9, 4], {}, [9, 4, 1, 2, 3]),
        (["h1: one"], [9, 8, 7, 6, 5, 4], {}, [9, 8, 7, 6, 5]),
        (["h1: Alpha Works"], [9, 4], {4: [BRIDGE], 6: [BRIDGE]}, [9, 4, 6, 1, 2]),
        (["h1: [6] -> Alpha Works"], [6], {6: [BRIDGE]}, [6, 1, 2, 3, 4]),
        (["h1: [6] -> Alpha Works"], [6], {6: [BRIDGE], 8: [BRIDGE]}, [6, 8, 1, 2, 3]),
        ([f"h{n}: [{n + 10}] -> Alpha Works" for n in range(1, 5)], [1], {9: [BRIDGE]},
         [11, 12, 13, 14, 9]),
        ([f"h{n}: [{n + 10}] -> Alpha Works" for n in range(1, 6)], [1], {9: [BRIDGE]},
         [11, 12, 13, 14, 15]),
        ([f"h{n}: [{n + 10}] -> x" for n in range(1, 8)], [1], {}, [11, 12, 13, 14, 15]),
    ],
    ids=[
        "rank 41 is promoted", "order of the chain", "fallback", "fallback keeps five",
        "grounding after fallback", "bridge only in the base", "base is skipped",
        "one place left", "no place left", "more than five citations",
    ],
)  # fmt: skip
def test_steps_of_the_algorithm(hops, selected, entities, expected):
    """Algorithm 1 "Algorithm 1 summarizes the procedure"."""
    reranker, _ = make_reranker(chain_reply(hops, selected), entities)
    assert ids(reranker.rerank(QUESTION, make_pool(50)).passages) == expected


@settings(max_examples=150, deadline=None)
@given(data=st.data())
def test_prop_equals_the_algorithm_written_out(data):
    """Algorithm 1 "Algorithm 1 summarizes the procedure", line by line over random inputs."""
    from grounded_bridge.core.config import RerankSettings

    size = data.draw(st.integers(1, 12), label="pool")
    numbers = st.integers(1, size)
    hops = data.draw(
        st.lists(st.tuples(st.none() | numbers, st.none() | st.sampled_from(NAMES)), min_size=1, max_size=6)
    )
    selected = data.draw(st.lists(numbers, min_size=1, max_size=7, unique=True), label="selected")
    held = data.draw(
        st.fixed_dictionaries({n: st.sets(st.sampled_from([name.lower() for name in NAMES])) for n in range(1, 16)})
    )
    cap = data.draw(st.none() | st.integers(0, 6), label="theta")
    most = data.draw(st.integers(0, 3), label="a")
    keep = data.draw(st.integers(3, 6), label="k")

    lines = [
        f"h{place}: " + (f"[{number}] -> " if number else "") + (name or "nothing named")
        for place, (number, name) in enumerate(hops, start=1)
    ]
    options = RerankSettings(selection_size=keep, max_document_frequency=cap, max_inserted=most)
    reranker, _ = make_reranker(chain_reply(lines, selected), held, options)
    chosen = reranker.rerank(QUESTION, make_pool(size))

    base = list(dict.fromkeys(n for n, _ in hops if n)) or selected[:keep]
    frequency = {name: sum(name.lower() in row for row in held.values()) for _, name in hops if name}
    gated = {name.lower() for name, count in frequency.items() if count >= 1 and (cap is None or count <= cap)}
    added = [n for n in range(1, size + 1) if n not in base and held[n] & gated][:most]
    expected = list(dict.fromkeys([*base, *added, *range(1, size + 1)]))[:keep]
    assert ids(chosen.passages) == expected
    assert chosen.bridges == gated


@pytest.mark.parametrize(("cap", "expected"), [(0, [2, 1, 3, 4, 5]), (1, [2, 9, 1, 3, 4])])
def test_gate_closes_at_zero_and_not_at_one(cap, expected):
    """§4.3 "we close the gate (θ=0)": an entity found once passes 1 but never 0."""
    from grounded_bridge.core.config import RerankSettings

    options = RerankSettings(max_document_frequency=cap)
    chosen = make_reranker(FIRES, {9: [BRIDGE]}, options)[0].rerank(QUESTION, make_pool(10))
    assert ids(chosen.passages) == expected
    assert (chosen.inserted == ()) is (cap == 0)
    assert (chosen.bridges == frozenset()) is (cap == 0)


@pytest.mark.parametrize("hops", [1, 2, 4])
def test_works_without_being_told_the_number_of_hops(hops):
    """§4.3 "no hop-count oracle is required": question and pool are all it is given."""
    from grounded_bridge.method.reranker import GroundedBridgeReranker

    assert list(inspect.signature(GroundedBridgeReranker.rerank).parameters) == ["self", "query", "pool"]
    lines = [f"h{n}: [{n + 5}] -> step" for n in range(1, hops)]
    lines.append(f"h{hops}: [{hops + 5}] -> Alpha Works")
    reranker, _ = make_reranker(chain_reply(lines, [1]), {20: [BRIDGE]})
    cited = list(range(6, 6 + hops))
    assert ids(reranker.rerank(QUESTION, make_pool(20)).passages) == [*cited, 20, 1, 2, 3, 4][:5]


@pytest.mark.parametrize(
    ("hop", "entities"),
    [
        ("h1: [2] -> in 1945", {9: [BRIDGE]}),
        ("h1: [2] -> Alpha Works", {9: ["bravo works"]}),
        ("h1: [2] -> Alpha Works", {2: [BRIDGE]}),
        ("h1: the answer is given directly", {9: [BRIDGE]}),
    ],
    ids=["no entity", "not in the corpus", "only in the cited passage", "no citation"],
)
def test_without_a_bridge_the_open_gate_selects_like_the_closed_one(hop, entities):
    """Appendix F.3 "GBR closes its gate and reduces to GBcore"."""
    from grounded_bridge.core.config import RerankSettings

    reranker, _ = make_reranker(chain_reply([hop], [2, 4]), entities)
    pool = make_pool(10)
    reasoning = reranker.reason(QUESTION, pool)
    opened = reranker.select(reasoning, pool)
    closed = reranker.select(reasoning, pool, RerankSettings(max_document_frequency=0))
    assert opened.passages == closed.passages
    assert opened.inserted == closed.inserted == ()
    assert ids(closed.passages) == ([2, 1, 3, 4, 5] if "[2]" in hop else [2, 4, 1, 3, 5])


def test_earlier_questions_teach_it_nothing():
    """§6 "GBR is training-free": the same question gets the same request and selection."""
    reranker, model = make_reranker(FIRES, {9: [BRIDGE]})
    first = reranker.rerank(QUESTION, make_pool(10))
    reranker.rerank("Who wrote the other book?", make_pool(10, start=21))
    again = reranker.rerank(QUESTION, make_pool(10))
    fresh, _ = make_reranker(FIRES, {9: [BRIDGE]})
    assert first == again == fresh.rerank(QUESTION, make_pool(10))
    assert ids(first.passages) == [2, 9, 1, 3, 4]
    assert model.requests[0] == model.requests[2]


@pytest.mark.parametrize(
    "reply",
    [FIRES, chain_reply(["h1: nothing cited"], [3]), chain_reply([f"h{n}: [{n}] -> x" for n in range(1, 8)])],
    ids=["grounding fires", "fallback", "long chain"],
)
def test_one_call_for_every_question(reply):
    """§8 "one LLM call per query"."""
    reranker, model = make_reranker(reply, {9: [BRIDGE]})
    for count in (1, 2, 3):
        assert reranker.rerank(f"{QUESTION} {count}", make_pool(10)).usage.calls == 1
        assert len(model.requests) == count


def test_an_unusable_reply_is_not_asked_for_again():
    """§8 "one LLM call per query", also when the reply is not the asked JSON."""
    from grounded_bridge.core.errors import ModelReplyError

    reranker, model = make_reranker("I cannot tell.")
    with pytest.raises(ModelReplyError):
        reranker.rerank(QUESTION, make_pool(10))
    assert len(model.requests) == 1


def test_chaining_stage_alone_keeps_the_chain_and_grounds_nothing():
    """§4.3 "Stage 1 alone, no grounding"; Table 7 "chaining stage of GBR (grounding omitted"."""
    from grounded_bridge.core.config import RerankSettings

    reply = chain_reply(["h1: [7] -> founder = Alpha Works", "h2: [3] -> Bravo Works"], [1])
    entities = {4: [BRIDGE], 9: ["bravo works"]}
    core, model = make_reranker(reply, entities, RerankSettings(max_document_frequency=0))
    chosen = core.rerank(QUESTION, make_pool(10))
    assert ids(chosen.passages) == [7, 3, 1, 2, 4]
    assert ids(chosen.cited) == [7, 3]
    assert chosen.bridges == frozenset()
    assert chosen.inserted == ()
    assert chosen.chain.hops == ("h1: [7] -> founder = Alpha Works", "h2: [3] -> Bravo Works")
    assert chosen.chain.selected == (1,)
    assert chosen.usage.calls == len(model.requests) == 1


def test_is_measured_by_its_selection_without_a_reader():
    """Table 7 "grounding omitted; selection only, no reader"."""
    from grounded_bridge.core.config import RerankSettings
    from grounded_bridge.evaluation.benchmark import evaluate_reranker
    from grounded_bridge.evaluation.questions import BenchmarkQuestion

    core, model = make_reranker(FIRES, {9: [BRIDGE]}, RerankSettings(max_document_frequency=0))
    question = BenchmarkQuestion("q1", QUESTION, ("Chief",), frozenset({"p2", "p9"}))
    [result] = evaluate_reranker(core, [question], [make_pool(10)])
    assert ids(result.selected) == [2, 1, 3, 4, 5]
    assert (result.recall, result.complete) == (0.5, False)
    assert (result.answer, result.f1, result.exact) == (None, None, None)
    assert (result.rerank_usage.calls, result.reader_usage.calls) == (1, 0)
    assert len(model.requests) == 1


@pytest.mark.parametrize(
    ("cap", "most", "expected"),
    [
        (0, 1, [2, 1, 3, 4, 5]),
        (1, 1, [2, 8, 1, 3, 4]),
        (2, 1, [2, 8, 1, 3, 4]),
        (3, 1, [2, 6, 1, 3, 4]),
        (3, 2, [2, 6, 7, 1, 3]),
        (3, 3, [2, 6, 7, 8, 1]),
        (None, 1, [2, 6, 1, 3, 4]),
        (None, 0, [2, 1, 3, 4, 5]),
    ],
)
def test_any_gate_is_recomputed_from_the_frozen_chain_and_index(tmp_path, cap, most, expected):
    """Appendix E "from the frozen chain and corpus-entity index": the model is not asked again."""
    from grounded_bridge.core.config import RerankSettings
    from grounded_bridge.evaluation.retrieval_scores import recall
    from grounded_bridge.index.entity_index import EntityIndex

    entities = {6: [BRIDGE], 7: [BRIDGE], 40: [BRIDGE], 8: ["bravo works"]}
    reply = chain_reply(["h1: [2] -> Alpha Works and Bravo Works"], [2])
    make_index(entities).save(tmp_path / "index")
    reranker, model = make_reranker(reply, index=EntityIndex.load(tmp_path / "index"))
    pool = make_pool(10)
    reasoning = reranker.reason(QUESTION, pool)
    options = RerankSettings(max_document_frequency=cap, max_inserted=most)
    chosen = reranker.select(reasoning, pool, options)

    assert ids(chosen.passages) == expected
    assert chosen == reranker.select(reasoning, pool, options)
    assert len(model.requests) == 1
    assert (reasoning.usage.calls, chosen.chain) == (1, reasoning.chain)
    assert recall(chosen.passages, {"p2", "p8"}) == (1.0 if 8 in expected else 0.5)
    assert chosen == make_reranker(reply, entities, options)[0].rerank(QUESTION, pool)


def test_without_other_settings_the_own_gate_is_used():
    """Appendix E "recomputed deterministically for any gate": none given means that of the reranker."""
    from grounded_bridge.core.config import RerankSettings

    options = RerankSettings(max_document_frequency=0)
    reranker, _ = make_reranker(FIRES, {9: [BRIDGE]}, options)
    pool = make_pool(10)
    reasoning = reranker.reason(QUESTION, pool)
    assert ids(reranker.select(reasoning, pool).passages) == [2, 1, 3, 4, 5]
    assert ids(reranker.select(reasoning, pool, RerankSettings()).passages) == [2, 9, 1, 3, 4]


def test_stage_one_is_a_single_zero_shot_call_at_temperature_zero():
    """Appendix F.1 "issues a single zero-shot call (temperature 0)"."""
    reranker, model = make_reranker(FIRES)
    reranker.reason(QUESTION, make_pool(3))
    [request] = model.requests
    assert request.examples == ()
    assert request.temperature == 0
    assert " ".join(request.system.split()).startswith("You select a SET of passages that TOGETHER")
    lines = [f"[{n}] Page {n}: Plain words of page {n}." for n in (1, 2, 3)]
    parts = [f"Question: {QUESTION}", *lines, "Solve this as a CHAIN", "respond only with JSON"]
    prompt = " ".join(request.prompt.split())
    places = [prompt.find(part) for part in parts]
    assert -1 not in places
    assert places == sorted(places)


def test_sends_the_messages_built_for_its_own_settings():
    """Appendix F.1 "system and user messages below", with the pool and passage length that are set."""
    from grounded_bridge.core.config import RerankSettings
    from grounded_bridge.prompts.selection_prompts import bridge_request

    options = RerankSettings(pool_size=5, candidate_characters=9)
    reranker, model = make_reranker(FIRES, settings=options)
    pool = make_pool(6)
    reranker.rerank(QUESTION, pool)
    assert model.requests == [bridge_request(QUESTION, pool[:5], 9)]
