"""The published settings: their values, and what the methods do with them when nothing is set."""

import math

import pytest
from helpers_settings import (
    BRIDGE,
    QUERY,
    grounded,
    ids,
    make_reranker,
    record,
    recording_server,
    records,
    tagger,
)

ENTITY_TYPES = ["PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "FAC", "EVENT", "NORP", "PRODUCT", "LAW"]
BASELINES = ["base", "relevance", "listwise", "coverage"]


@pytest.mark.parametrize(
    ("constant", "field", "value"),
    [
        ("POOL_SIZE", "pool_size", 50),
        ("SELECTION_SIZE", "selection_size", 5),
        ("MAX_DOCUMENT_FREQUENCY", "max_document_frequency", 5),
        ("MAX_INSERTED", "max_inserted", 1),
    ],
)
def test_published_values_are_the_defaults(constant, field, value):
    """§4.3 "Hyperparameters: N =50", "N =50, k=5", "k=5, θ=5", "θ=5, a=1"."""
    from grounded_bridge.core import config

    assert getattr(config, constant) == value
    assert getattr(config.RerankSettings(), field) == value


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("pool_size", 0, ValueError),
        ("pool_size", -1, ValueError),
        ("pool_size", "50", TypeError),
        ("pool_size", None, TypeError),
        ("selection_size", 0, ValueError),
        ("selection_size", -1, ValueError),
        ("selection_size", 5.5, TypeError),
        ("selection_size", None, TypeError),
        ("max_document_frequency", -1, ValueError),
        ("max_document_frequency", math.nan, TypeError),
        ("max_document_frequency", "5", TypeError),
        ("max_inserted", -1, ValueError),
        ("max_inserted", math.inf, TypeError),
        ("max_inserted", None, TypeError),
    ],
)
def test_impossible_values_are_refused_by_name(field, value, error):
    """§4.3 "Hyperparameters: N =50", "N =50, k=5", "k=5, θ=5", "θ=5, a=1"."""
    from grounded_bridge.core.config import RerankSettings
    from grounded_bridge.core.errors import GroundedBridgeError

    with pytest.raises(error, match=field) as caught:
        RerankSettings(**{field: value})
    assert isinstance(caught.value, GroundedBridgeError)


def test_other_sizes_replace_the_defaults():
    """§4.3 "Hyperparameters: N =50", "N =50, k=5": both are settings of a method."""
    from grounded_bridge.core.config import RerankSettings

    settings = RerankSettings(pool_size=10, selection_size=3)
    pool = records(12)
    reranker = make_reranker("relevance", pool, (), settings)
    assert ids(reranker.rerank(QUERY, pool).passages) == [10, 9, 8]


@pytest.mark.parametrize("size", [1, 49, 50, 51])
def test_model_sees_the_first_fifty_candidates(size):
    """§4.1 "drawn from a corpus C, N =50.", Appendix F "the N =50 pool,": later candidates are not shown."""
    pool = records(size)
    reranker, model = grounded(pool)
    reranker.rerank(QUERY, pool)
    (request,) = model.requests
    shown = [n for n in range(1, size + 1) if f"Record {n:03d}" in request.prompt]
    assert shown == list(range(1, min(size, 50) + 1))


@pytest.mark.parametrize("size", [3, 49, 50, 51])
def test_retriever_returns_fifty_by_default(size):
    """§5 "Each retriever returns a top-50 pool;": a smaller corpus is returned whole."""
    from grounded_bridge.retrieval.dense import DenseRetriever
    from grounded_bridge.testing.fakes import WordEncoder

    pools = DenseRetriever(records(size), WordEncoder()).search([QUERY, "Which village is quiet?"])
    assert [len(pool) for pool in pools] == [min(size, 50)] * 2
    assert all(len(set(ids(pool))) == len(pool) for pool in pools)


@pytest.mark.parametrize("label", ENTITY_TYPES)
def test_each_of_the_ten_types_is_kept(label):
    """Figure 1 "five of the ten entity types", §4.2 "keeping mentions of ten entity types"."""
    from grounded_bridge.core.config import ENTITY_TYPES as CONFIGURED
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.index.entities import keep_entities

    assert len(CONFIGURED) == 10
    assert set(CONFIGURED) == set(ENTITY_TYPES)
    assert keep_entities([Mention("Castricum", label)]) == frozenset({"castricum"})


@pytest.mark.parametrize(
    "label",
    ["DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL", "LANGUAGE", ""],
)
def test_other_types_are_dropped(label):
    """§4.2 "keeping mentions of ten entity types": the rest of OntoNotes is left out."""
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.index.entities import keep_entities

    mentions = [Mention("Castricum", label), Mention("Corliss Archer", "PERSON")]
    assert keep_entities(mentions) == frozenset({"corliss archer"})


@pytest.mark.parametrize(
    ("text", "kept"),
    [("", False), ("Ur", False), ("USA", False), ("Åbo", False), ("Rome", True), ("Köln", True), ("Paris", True)],
)
def test_entities_have_four_characters_or_more(text, kept):
    """§4.2 "of length ≥ 4 characters", §4.3 "min. entity length 4"."""
    from grounded_bridge.core.config import MIN_ENTITY_CHARACTERS
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.index.entities import keep_entities

    assert MIN_ENTITY_CHARACTERS == 4
    assert keep_entities([Mention(text, "GPE")]) == (frozenset({text.lower()}) if kept else frozenset())


@pytest.mark.parametrize(
    ("frequency", "limits", "passes"),
    [
        (0, {}, False),
        (1, {}, True),
        (5, {}, True),
        (6, {}, False),
        (1, {"max_document_frequency": 0}, False),
        (6, {"max_document_frequency": 6}, True),
        (6, {"max_document_frequency": None}, True),
    ],
)
def test_gate_keeps_bridges_in_one_to_five_passages(frequency, limits, passes):
    """§4.3 "≤ df(e) ≤ θ}, θ=5.": both ends count, and the frequency is that of the corpus."""
    from grounded_bridge.core.config import RerankSettings

    # The pool holds one carrier (rank 8), the others are elsewhere in the corpus.
    corpus = records(20, carriers=[8, 15, 16, 17, 18, 19][:frequency])
    reranker, _ = grounded(corpus, settings=RerankSettings(**limits) if limits else None)
    selection = reranker.rerank(QUERY, corpus[:10])
    assert selection.bridges == (frozenset({BRIDGE.lower()}) if passes else frozenset())
    assert ids(selection.inserted) == ([8] if passes else [])
    assert ids(selection.passages) == ([1, 8, 2, 3, 4] if passes else [1, 2, 3, 4, 5])


@pytest.mark.parametrize(
    ("carriers", "limits", "inserted"),
    [
        ([], {}, []),
        ([8], {}, [8]),
        ([7, 8, 9], {}, [7]),
        ([1], {}, []),
        ([1, 9], {}, [9]),
        ([7, 8, 9], {"max_inserted": 2}, [7, 8]),
        ([7, 8], {"max_inserted": 3}, [7, 8]),
    ],
)
def test_one_passage_is_inserted_by_default(carriers, limits, inserted):
    """§4.3 "up to a=1 pool passages that contain", Appendix E "the default insert cap a=1;"."""
    from grounded_bridge.core.config import RerankSettings

    pool = records(10, carriers)
    reranker, _ = grounded(pool, settings=RerankSettings(**limits) if limits else None)
    selection = reranker.rerank(QUERY, pool)
    assert ids(selection.inserted) == inserted
    assert ids(selection.passages) == [1, *inserted, 2, 3, 4, 5][:5]


@pytest.mark.parametrize("frequency", [5, 6])
def test_default_gate_is_five_and_one(frequency):
    """Appendix E "the default (θ=5, a=1) reproduces", Table 12 "Bold = default (θ=5), which reproduces"."""
    from grounded_bridge.core.config import RerankSettings

    pool = records(20, carriers=range(8, 8 + frequency))
    reranker, _ = grounded(pool)
    reasoning = reranker.reason(QUERY, pool)
    default = reranker.select(reasoning, pool)
    stated = reranker.select(reasoning, pool, RerankSettings(max_document_frequency=5, max_inserted=1))
    assert default == stated
    assert ids(default.inserted) == ([8] if frequency == 5 else [])


@pytest.mark.parametrize("size", [12, 400])
@pytest.mark.parametrize(("frequency", "inserted"), [(5, [6]), (6, [])])
def test_gate_is_the_same_for_every_corpus(size, frequency, inserted):
    """§6 "The gate needs no percorpus tuning", Appendix E "No per-dataset tuning is used"."""
    from grounded_bridge import open_reranker
    from grounded_bridge.testing.fakes import ScriptedModel

    corpus = records(size, carriers=range(6, 6 + frequency))
    model = ScriptedModel(['{"chain": ["h1: [1] -> North Holland"], "selected": [1]}'])
    reranker = open_reranker(corpus, model=model, tagger=tagger())
    assert ids(reranker.rerank(QUERY, corpus[:12]).inserted) == inserted


@pytest.mark.parametrize("kind", ["relevance", "listwise", "coverage", "grounded"])
def test_five_come_from_the_first_fifty(kind):
    """§5 "every reranker selects top-5", "each selecting five passages from the same top-50"."""
    # Each method likes the end of the pool best; rank 51 is out of reach and rank 50 is not.
    pool = records(60)
    reranker = make_reranker(kind, pool, (51, 50, 49, 48, 47, 46, 45))
    assert ids(reranker.rerank(QUERY, pool).passages) == [50, 49, 48, 47, 46]


@pytest.mark.parametrize("size", [1, 4, 5, 6])
@pytest.mark.parametrize("kind", [*BASELINES, "grounded"])
def test_small_pools_give_what_they_have(kind, size):
    """§5 "every reranker selects top-5", "each selecting five passages from the same"."""
    pool = records(size)
    chosen = ids(make_reranker(kind, pool, (1,)).rerank(QUERY, pool).passages)
    assert len(chosen) == len(set(chosen)) == min(size, 5)
    assert set(chosen) <= set(ids(pool))


@pytest.mark.parametrize("kind", BASELINES)
def test_bad_pools_are_refused(kind):
    """§5 "each selecting five passages from the same top-50 pool": there has to be a pool."""
    from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError

    reranker = make_reranker(kind, records(3), (1,))
    for pool in ([], [record(1), record(1)]):
        with pytest.raises(ArgumentValueError):
            reranker.rerank(QUERY, pool)
    with pytest.raises(ArgumentTypeError):
        reranker.rerank(QUERY, ["Castricum"])


@pytest.mark.parametrize("size", [1, 4, 5, 6, 60])
def test_base_is_the_start_of_the_pool(size):
    """§5 "the retriever’s top-5 with no reranking": the same order, and no model call."""
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.core.contracts import TokenUsage

    pool = records(size)[::-1]
    selection = RetrieverOrder().rerank(QUERY, pool)
    assert selection.passages == tuple(pool[:5])
    assert selection.usage == TokenUsage()


def test_reader_gets_the_five_selected_passages():
    """§1 "the top-5 actually passed to the reader": no sixth passage reaches the prompt."""
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.evaluation.benchmark import evaluate_reranker
    from grounded_bridge.evaluation.questions import BenchmarkQuestion
    from grounded_bridge.evaluation.reader import Reader
    from grounded_bridge.testing.fakes import ScriptedModel

    model = ScriptedModel(lambda request: "Thought: It is known. Answer: Johan Remkes")
    question = BenchmarkQuestion("q1", QUERY, ("Johan Remkes",), frozenset({"5", "6"}))
    pool = records(8)
    (result,) = evaluate_reranker(RetrieverOrder(), [question], [pool], Reader(model))
    (request,) = model.requests
    assert ids(result.selected) == [1, 2, 3, 4, 5]
    assert result.recall == 0.5
    assert [n for n in range(1, 9) if f"Record {n:03d}" in request.prompt] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("role", ["listwise", "coverage", "reader", "chain reader", "search"])
def test_every_model_call_has_temperature_zero(role):
    """§5 "run at temperature 0": the rerankers, the reader and the search loop alike."""
    from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.evaluation.reader import Reader
    from grounded_bridge.method.chain import BridgeChain
    from grounded_bridge.testing.fakes import ScriptedModel

    pool = records(6)
    answer = "Thought: It is known. So the answer is: Johan Remkes. Answer: Johan Remkes"
    reply = {"listwise": "[2] > [1]", "coverage": '{"selected": [2, 1]}'}.get(role, answer)
    model = ScriptedModel(lambda request: reply)
    if role == "listwise":
        ListwiseReranker(model).rerank(QUERY, pool)
    elif role == "coverage":
        CoverageSelector(model).rerank(QUERY, pool)
    elif role == "reader":
        Reader(model).answer(QUERY, pool[:5])
    elif role == "chain reader":
        Reader(model).answer_from_chain(QUERY, BridgeChain(hops=("h1: [1] -> North Holland",), selected=(1,)))
    else:
        InterleavedSearch(model, lambda query: pool).run(QUERY)
    assert model.requests
    assert [request.temperature for request in model.requests] == [0] * len(model.requests)


@pytest.mark.parametrize(
    ("value", "error"),
    [(-0.1, ValueError), (math.nan, ValueError), (math.inf, ValueError), ("0", TypeError), (None, TypeError)],
)
def test_impossible_temperatures_are_refused(value, error):
    """§5 "run at temperature 0": the default of a request, and no value that is no temperature."""
    from grounded_bridge.core.config import TEMPERATURE
    from grounded_bridge.core.contracts import ModelRequest

    assert TEMPERATURE == 0
    assert ModelRequest(system="Rank.", prompt="Which?").temperature == 0
    with pytest.raises(error, match="temperature"):
        ModelRequest(system="Rank.", prompt="Which?", temperature=value)


def test_stage_one_is_one_call_at_temperature_zero():
    """Our reading of §5, Appendix F.1 "(temperature 0) with the system and user messages below"."""
    pool = records(6)
    reranker, model = grounded(pool)
    reranker.rerank(QUERY, pool)
    (request,) = model.requests
    assert request.temperature == 0
    assert request.examples == ()
    assert "You select a SET of passages that TOGETHER" in " ".join(request.system.split())
    assert request.prompt.startswith(f"Question: {QUERY}")
    assert "Decompose the question into ordered hops." in " ".join(request.prompt.split())


@pytest.mark.parametrize("client", ["claude", "openai"])
def test_temperature_is_sent_only_where_it_is_taken(client, monkeypatch):
    """Our reading of §5: a request carries 0; a client whose model takes none does not send it."""
    from grounded_bridge.adapters.claude_model import ClaudeModel
    from grounded_bridge.adapters.openai_model import OpenAIModel
    from grounded_bridge.core.contracts import ModelRequest
    from grounded_bridge.core.errors import ModelCallError

    monkeypatch.setenv("ANTHROPIC_API_KEY", "none")
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with recording_server() as (address, bodies):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", address)
        if client == "claude":
            model = ClaudeModel(max_retries=0)
        else:
            model = OpenAIModel("local", base_url=f"{address}/v1", max_retries=0)
        # The server refuses the call; only what was sent matters here.
        with pytest.raises(ModelCallError):
            model.complete(ModelRequest(system="Rank.", prompt="Which?"))
    (body,) = bodies
    if client == "claude":
        assert "temperature" not in body
    else:
        assert body["temperature"] == 0
