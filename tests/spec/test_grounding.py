"""Stage 2: the gate, the insertion, the filled selection, and what they never do."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from helpers_grounding import (
    RecordingTagger,
    ids,
    make_index,
    make_pool,
    make_reasoning,
    make_reply,
    make_reranker,
    make_settings,
    make_tagger,
    unique,
)
from hypothesis import given
from hypothesis import strategies as st

BRIDGE = "shirley temple"
FIRST_HOP = "h1: [1] -> Shirley Temple"
QUERY = "What post was held by the woman who portrayed Corliss Archer?"


@pytest.mark.parametrize(
    ("holders_in_corpus", "inserted"),
    [(5, ["p7"]), (6, [])],
    ids=["rare in the corpus", "common in the corpus, rare in the pool"],
)
def test_gate_reads_corpus_frequency_not_pool_frequency(holders_in_corpus, inserted):
    """§2.3 "gated by global corpus rarity": the pool holds the entity once in both cases."""
    pool = make_pool(10)
    outside = [f"c{number}" for number in range(1, holders_in_corpus)]
    index = make_index(pool, {BRIDGE: ["p7", *outside]}, extra=outside)
    reranker, _ = make_reranker(index, make_tagger("Shirley Temple"))
    chosen = reranker.select(make_reasoning(FIRST_HOP), pool)
    assert ids(chosen.inserted) == inserted


def test_entities_the_chain_does_not_name_move_nothing():
    """§2.3 "use entities only as a grounding target for the LLM-recovered bridge"."""
    pool = make_pool(10)
    index = make_index(pool, {"corliss archer": ["p8"], "johan remkes": ["p9"]})
    tagger = make_tagger("Shirley Temple", "Corliss Archer", "Johan Remkes")
    reranker, _ = make_reranker(index, tagger, [make_reply(FIRST_HOP, selected=[1])])
    chosen = reranker.rerank(QUERY, pool)
    assert chosen.inserted == ()
    assert chosen.bridges == frozenset()
    assert ids(chosen.passages) == ["p1", "p2", "p3", "p4", "p5"]


def test_each_passage_is_looked_up_at_most_once():
    """§2.3 "constant-time per-passage lookup over the pool"; §4.3 "per-passage occurrence test"."""
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.grounding import grounded_passages

    looked_up = []

    class CountingIndex(EntityIndex):
        def entities_of(self, passage_id):
            looked_up.append(passage_id)
            return super().entities_of(passage_id)

    pool = make_pool(50)
    held = {passage.passage_id: set() for passage in pool}
    held["p50"] = {BRIDGE}
    index = CountingIndex(held, "phrases")
    bridges = {BRIDGE, "johan remkes", "north holland"}
    found = grounded_passages(pool, pool[:2], bridges, index, 1)
    assert ids(found) == ["p50"]
    assert len(looked_up) == len(set(looked_up))
    assert set(looked_up) <= set(ids(pool))


def test_pool_text_is_not_tagged_again():
    """§4.3 "O(1) per-passage occurrence test": only the chain is tagged at query time."""
    pool = make_pool(10)
    tagger = RecordingTagger(make_tagger("Shirley Temple"))
    reranker, _ = make_reranker(make_index(pool, {BRIDGE: ["p9"]}), tagger)
    chosen = reranker.select(make_reasoning(FIRST_HOP), pool)
    assert ids(chosen.inserted) == ["p9"]
    assert [text.strip() for text in tagger.texts] == [FIRST_HOP]


def test_grounds_the_pool_of_a_dense_retriever():
    """§4.3 "applies equally to a pure dense retriever": no graph, only the order of its pool."""
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.retrieval.dense import DenseRetriever
    from grounded_bridge.testing.fakes import WordEncoder

    corpus = [
        Passage("d1", "Kiss and Tell", "Shirley Temple portrayed Corliss Archer in the film."),
        Passage("d2", "Shirley Temple", "Shirley Temple served as Chief of Protocol."),
        *(Passage(f"d{n}", f"Film {n}", f"The film number {n} has an archer.") for n in range(3, 12)),
    ]
    tagger = make_tagger("Shirley Temple")
    pool = DenseRetriever(corpus, WordEncoder()).search([QUERY], pool_size=11)[0]
    assert len(pool) == 11
    number = ids(pool).index("d1") + 1
    reranker, _ = make_reranker(EntityIndex.build(corpus, tagger), tagger)
    chosen = reranker.select(make_reasoning(f"h1: [{number}] -> Shirley Temple"), pool)
    assert ids(chosen.inserted) == ["d2"]
    assert ids(chosen.passages) == ["d1", "d2", *[i for i in ids(pool) if i not in ("d1", "d2")][:3]]


def test_the_tagger_is_the_small_english_pipeline():
    """§4.2 "off-the-shelf spaCy NER tagger (en_core_web_sm)"."""
    from grounded_bridge.adapters.spacy_tagger import SpacyTagger
    from grounded_bridge.core.config import SPACY_MODEL

    assert SPACY_MODEL == "en_core_web_sm"
    tagger = SpacyTagger()
    assert tagger.name.startswith("en_core_web_sm")
    found = tagger.tag(["Shirley Temple was born in California."])
    assert [(m.text, m.label) for m in found[0]] == [("Shirley Temple", "PERSON"), ("California", "GPE")]


def test_open_reranker_tags_with_spacy_unless_told_otherwise():
    """§4.2 "off-the-shelf spaCy NER tagger": for the corpus and for the chain."""
    from grounded_bridge import Passage, open_reranker
    from grounded_bridge.testing.fakes import ScriptedModel

    corpus = [
        Passage("a", "Kiss and Tell", "Kiss and Tell is a film."),
        Passage("b", "Biography", "Shirley Temple was born in California."),
    ]
    model = ScriptedModel([make_reply("h1: [1] -> She was born in California.", selected=[1])])
    chosen = open_reranker(corpus, model=model, settings=make_settings()).rerank(QUERY, corpus)
    assert "california" in chosen.bridges
    assert ids(chosen.inserted) == ["b"]


@pytest.mark.parametrize(
    "hops",
    [
        ["h1: [1] -> North Holland (Castricum is in North Holland)", "h2: [41] -> Johan Remkes"],
        ["h1: [8] -> designer = Ralph Rapson"],
    ],
    ids=["Appendix H", "Appendix F.1"],
)
def test_cited_passages_and_chain_text_are_read_apart(hops):
    """§4.2 "extract the cited passages"; tag the joined chain with its marks (our reading)."""
    pool = make_pool(50)
    tagger = RecordingTagger(make_tagger("North Holland", "Johan Remkes", "Ralph Rapson"))
    index = make_index(pool, {})
    reranker, _ = make_reranker(index, tagger, [make_reply(*hops, selected=[1])])
    chosen = reranker.rerank("Who was in charge of the place where Castricum is located?", pool)
    assert [text.strip() for text in tagger.texts] == [" ".join(hops)]
    numbers = [hop.split("[")[1].split("]")[0] for hop in hops]
    assert ids(chosen.cited) == [f"p{number}" for number in numbers]


def test_entities_of_every_hop_are_chain_entities():
    """§4.2 "chain entities E(τ )": the first and the last hop both give bridges."""
    pool = make_pool(10)
    index = make_index(pool, {"north holland": ["p1"], "johan remkes": ["p4"]})
    reranker, _ = make_reranker(index, make_tagger("North Holland", "Johan Remkes"))
    reasoning = make_reasoning("h1: [1] -> North Holland", "h2: [4] -> Johan Remkes")
    assert reranker.select(reasoning, pool).bridges == {"north holland", "johan remkes"}


def test_grounding_makes_no_model_call():
    """§4.3 "Entity grounding (LLM-free)"; "no graph built or traversed, no LLM call"."""
    pool = make_pool(50)
    index = make_index(pool, {BRIDGE: ["p1", "p41"]})
    reply = make_reply(FIRST_HOP, selected=[1])
    reranker, model = make_reranker(index, make_tagger("Shirley Temple"), [reply])
    chosen = reranker.rerank(QUERY, pool)
    assert ids(chosen.inserted) == ["p41"]
    assert len(model.requests) == 1
    assert chosen.usage.calls == 1


@pytest.mark.parametrize("off", [{"max_document_frequency": 0}, {"max_inserted": 0}], ids=["theta=0", "a=0"])
def test_grounding_can_be_left_out(off):
    """§4.3 "Stage 2 is a lightweight, optional refinement": without it the selection is that of Stage 1."""
    pool = make_pool(10)
    index = make_index(pool, {BRIDGE: ["p9"]})
    reranker, model = make_reranker(index, make_tagger("Shirley Temple"))
    reasoning = make_reasoning("h1: [3] -> Shirley Temple")
    full = reranker.select(reasoning, pool)
    core = reranker.select(reasoning, pool, make_settings(**off))
    assert ids(full.passages) == ["p3", "p9", "p1", "p2", "p4"]
    assert ids(core.passages) == ["p3", "p1", "p2", "p4", "p5"]
    assert core.inserted == ()
    assert core.usage == full.usage == reasoning.usage
    assert core.chain == reasoning.chain
    assert len(model.requests) == 0


def test_the_gate_of_the_paper_is_five():
    """§4.3 "keeps only discriminative bridges", with θ=5 and a=1 as they come."""
    from grounded_bridge.core.config import MAX_DOCUMENT_FREQUENCY, MAX_INSERTED

    assert MAX_DOCUMENT_FREQUENCY == 5
    assert MAX_INSERTED == 1


@pytest.mark.parametrize(
    ("limit", "kept"),
    [
        (5, {"held by one", "held by five"}),
        (4, {"held by one"}),
        (1, {"held by one"}),
        (0, set()),
        (None, {"held by one", "held by five", "held by six"}),
    ],
)
def test_gate_edges(limit, kept):
    """§4.3 "keeps only discriminative bridges": both edges belong to it, df=0 never does."""
    from grounded_bridge.method.grounding import gate_bridges

    pool = make_pool(6)
    names = ids(pool)
    index = make_index(pool, {"held by one": names[:1], "held by five": names[:5], "held by six": names})
    entities = {"held by none", "held by one", "held by five", "held by six"}
    assert gate_bridges(entities, index, limit) == kept
    assert gate_bridges(set(), index, limit) == frozenset()


ENTITIES = ["shirley temple", "north holland", "johan remkes", "ralph rapson"]
HOLDERS = st.dictionaries(st.sampled_from(ENTITIES), st.sets(st.integers(1, 9), max_size=9))


@given(holders=HOLDERS, named=st.sets(st.sampled_from(ENTITIES)), limit=st.integers(0, 10))
def test_prop_gate_is_the_set_of_the_equation(holders, named, limit):
    """§4.3 "A specificity gate keeps only discriminative bridges"."""
    from grounded_bridge.method.grounding import gate_bridges

    pool = make_pool(9)
    index = make_index(pool, {e: [f"p{n}" for n in held] for e, held in holders.items()})
    expected = {e for e in named if 1 <= len(holders.get(e, ())) <= limit}
    assert gate_bridges(named, index, limit) == expected
    assert gate_bridges(named, index, limit) <= gate_bridges(named, index, limit + 1)


@pytest.mark.parametrize(
    ("base", "bridges", "most", "expected"),
    [
        ([2], [BRIDGE], 1, ["p4"]),
        ([2], [BRIDGE], 2, ["p4", "p6"]),
        ([2], [BRIDGE], 9, ["p4", "p6", "p8"]),
        ([2], [BRIDGE], 0, []),
        ([], [BRIDGE], 1, ["p2"]),
        ([2, 4, 6, 8], [BRIDGE], 1, []),
        ([2], [], 1, []),
        ([2], ["johan remkes", BRIDGE], 2, ["p3", "p4"]),
    ],
    ids=["a=1", "a=2", "a above the matches", "a=0", "empty base", "all in base", "no bridge", "two bridges"],
)
def test_takes_the_first_matches_outside_the_base(base, bridges, most, expected):
    """§4.3 "scanning Pq in retriever order"."""
    from grounded_bridge.method.grounding import grounded_passages

    pool = make_pool(8)
    index = make_index(pool, {BRIDGE: ["p8", "p6", "p4", "p2"], "johan remkes": ["p3"]})
    found = grounded_passages(pool, [pool[n - 1] for n in base], bridges, index, most)
    assert isinstance(found, tuple)
    assert ids(found) == expected


@given(
    holders=HOLDERS,
    base=st.lists(st.integers(1, 9), max_size=5, unique=True),
    bridges=st.sets(st.sampled_from(ENTITIES)),
    most=st.integers(0, 4),
)
def test_prop_insertion_is_the_prefix_of_the_equation(holders, base, bridges, most):
    """§4.3 "scanning Pq in retriever order"."""
    from grounded_bridge.method.grounding import grounded_passages

    pool = make_pool(9)
    index = make_index(pool, {e: [f"p{n}" for n in held] for e, held in holders.items()})
    matching = [f"p{n}" for n in range(1, 10) if n not in base and any(n in holders.get(e, ()) for e in bridges)]
    found = grounded_passages(pool, [pool[n - 1] for n in base], bridges, index, most)
    assert ids(found) == matching[:most]


@given(
    cited=st.lists(st.integers(1, 12), min_size=1, max_size=8),
    held=st.sets(st.integers(1, 12), min_size=1, max_size=5),
    most=st.integers(0, 3),
)
def test_prop_selection_is_base_then_inserted_then_pool(cited, held, most):
    """§4.3 "giving B ′ = B ∥ A (∥: order-preserving, de-duplicated concatenation)".

    §4.3 "truncated at k and backfilled in retriever order".
    """
    pool = make_pool(12)
    index = make_index(pool, {BRIDGE: [f"p{n}" for n in held]})
    reranker, _ = make_reranker(index, make_tagger("Shirley Temple"), max_inserted=most)
    hops = [f"h{step}: [{number}] -> Shirley Temple" for step, number in enumerate(cited, 1)]
    chosen = reranker.select(make_reasoning(*hops), pool)
    base = unique(cited)
    added = [n for n in sorted(held) if n not in base][:most]
    expected = unique([*base, *added, *range(1, 13)])[:5]
    assert ids(chosen.passages) == [f"p{n}" for n in expected]


def test_inserted_passage_follows_the_base():
    """§4.3 "giving B ′ = B ∥ A (∥: order-preserving, de-duplicated concatenation)": A is last."""
    pool = make_pool(10)
    index = make_index(pool, {BRIDGE: ["p2", "p7"]})
    reranker, _ = make_reranker(index, make_tagger("Shirley Temple"))
    reasoning = make_reasoning("h1: [7] -> Shirley Temple", "h2: [5] -> a post", "h3: [7] -> a post")
    chosen = reranker.select(reasoning, pool)
    assert ids(chosen.cited) == ["p7", "p5"]
    assert ids(chosen.inserted) == ["p2"]
    assert ids(chosen.passages) == ["p7", "p5", "p2", "p1", "p3"]


def test_only_passages_of_the_pool_are_promoted():
    """§4.3 "promotes bridge passages already there"; "never enlarging the candidate set"."""
    pool = make_pool(10)
    index = make_index(pool, {BRIDGE: ["outside", "p10"], "johan remkes": ["outside"]}, extra=["outside"])
    reranker, _ = make_reranker(index, make_tagger("Shirley Temple", "Johan Remkes"), max_inserted=3)
    chosen = reranker.select(make_reasoning("h1: [1] -> Shirley Temple", "h2: [2] -> Johan Remkes"), pool)
    assert ids(chosen.inserted) == ["p10"]
    assert ids(chosen.passages) == ["p1", "p2", "p10", "p3", "p4"]


@pytest.mark.parametrize(("rank", "inserted"), [(50, ["p50"]), (51, [])])
def test_the_pool_ends_at_its_size(rank, inserted):
    """§4.3 "remains a fixed-pool reranker": a candidate below the top 50 is out of reach."""
    pool = make_pool(60)
    index = make_index(pool, {BRIDGE: [f"p{rank}"]})
    reply = make_reply(FIRST_HOP, selected=[1])
    reranker, _ = make_reranker(index, make_tagger("Shirley Temple"), [reply])
    chosen = reranker.rerank(QUERY, pool)
    assert ids(chosen.inserted) == inserted
    assert ids(chosen.passages) == unique(["p1", *inserted, "p2", "p3", "p4", "p5"])[:5]


@pytest.mark.parametrize("size", [1, 3, 5, 6])
def test_a_small_pool_is_never_added_to(size):
    """§4.3 "never enlarging the candidate set": fewer than k candidates give fewer passages."""
    pool = make_pool(size)
    index = make_index(pool, {BRIDGE: ["outside"]}, extra=["outside"])
    reranker, _ = make_reranker(index, make_tagger("Shirley Temple"))
    chosen = reranker.select(make_reasoning(f"h1: [{size}] -> Shirley Temple"), pool)
    assert ids(chosen.passages) == unique([f"p{size}", *ids(pool)])[:5]


@pytest.mark.parametrize(
    ("chosen", "size", "expected"),
    [
        ([], 5, [1, 2, 3, 4, 5]),
        ([7, 2], 5, [7, 2, 1, 3, 4]),
        ([8, 7, 6, 5, 4], 5, [8, 7, 6, 5, 4]),
        ([8, 7, 6, 5, 4, 3], 5, [8, 7, 6, 5, 4]),
        ([7, 2], 1, [7]),
        ([7, 2], 20, [7, 2, 1, 3, 4, 5, 6, 8]),
    ],
    ids=["nothing chosen", "backfilled", "exactly k", "above k", "k=1", "k above the pool"],
)
def test_fill_keeps_order_cuts_and_backfills(chosen, size, expected):
    """§4.3 "truncated at k and backfilled in retriever order"."""
    from grounded_bridge.method.grounding import fill_selection

    pool = make_pool(8)
    filled = fill_selection([pool[n - 1] for n in chosen], pool, size)
    assert isinstance(filled, tuple)
    assert ids(filled) == [f"p{n}" for n in expected]


def test_order_is_that_of_the_chain_not_of_the_field_selected():
    """§4.3 "keeps chain-citation order"; `selected` counts only without citations (our reading of §4.2 and Appendix F.1)."""
    pool = make_pool(10)
    reply = make_reply("h1: [6] -> a woman", "h2: [2] -> a post", selected=[2, 6, 9])
    reranker, _ = make_reranker(make_index(pool, {}), make_tagger("Shirley Temple"), [reply])
    assert ids(reranker.rerank(QUERY, pool).passages) == ["p6", "p2", "p1", "p3", "p4"]


def test_a_full_base_leaves_no_place_for_the_inserted_passage():
    """§4.3 "keeps chain-citation order, truncated at k": five citations use up the budget."""
    pool = make_pool(10)
    index = make_index(pool, {BRIDGE: ["p10"]})
    reranker, _ = make_reranker(index, make_tagger("Shirley Temple"))
    hops = [f"h{step}: [{number}] -> Shirley Temple" for step, number in enumerate([9, 8, 7, 6, 5], 1)]
    assert ids(reranker.select(make_reasoning(*hops), pool).passages) == ["p9", "p8", "p7", "p6", "p5"]


@pytest.fixture
def chat_server():
    """A local server that speaks the chat API and keeps the requests it got."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append(body)
            asks_chain = "CHAIN" in json.dumps(body["messages"])
            text = make_reply("h1: [2] -> Shirley Temple", selected=[2]) if asks_chain else "Answer: Protocol."
            reply = {
                "id": "chat-1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            }
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            """Stay quiet."""

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", received
    server.shutdown()
    server.server_close()
    thread.join()


def test_model_of_the_paper_reranks_and_reads_behind_a_server(chat_server):
    """§5 "as both reader and LLM reranker", through an OpenAI-compatible server (our reading)."""
    from grounded_bridge.adapters.openai_model import OpenAIModel
    from grounded_bridge.core.config import PAPER_MODEL
    from grounded_bridge.evaluation.reader import Reader
    from grounded_bridge.method.reranker import GroundedBridgeReranker

    assert PAPER_MODEL.endswith("Qwen2.5-14B-Instruct-AWQ")
    address, received = chat_server
    model = OpenAIModel(PAPER_MODEL, base_url=address)
    pool = make_pool(6)
    index = make_index(pool, {BRIDGE: ["p6"]})
    reranker = GroundedBridgeReranker(model, index, make_tagger("Shirley Temple"), make_settings())
    chosen = reranker.rerank(QUERY, pool)
    assert ids(chosen.passages) == ["p2", "p6", "p1", "p3", "p4"]
    assert (chosen.usage.input_tokens, chosen.usage.output_tokens, chosen.usage.calls) == (7, 3, 1)
    assert "Protocol" in Reader(model).answer(QUERY, chosen.passages).text
    assert [body["model"] for body in received] == [PAPER_MODEL, PAPER_MODEL]


def test_claude_is_the_model_unless_told_otherwise(monkeypatch):
    """§5 "as both reader and LLM reranker": ours is Claude by default (our reading)."""
    from grounded_bridge import open_reranker
    from grounded_bridge.adapters.claude_code_model import ClaudeCodeModel
    from grounded_bridge.adapters.claude_model import ClaudeModel
    from grounded_bridge.core.config import DEFAULT_CLAUDE_MODEL
    from grounded_bridge.core.contracts import ModelReply, TokenUsage

    asked = []

    def answer(self, request):
        asked.append(self.name)
        usage = TokenUsage(input_tokens=1, output_tokens=1, calls=1)
        return ModelReply(text=make_reply("h1: [2] -> a woman", selected=[2]), usage=usage)

    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setattr(ClaudeModel, "complete", answer)
    monkeypatch.setattr(ClaudeCodeModel, "complete", answer)
    pool = make_pool(6)
    reranker = open_reranker(pool, tagger=make_tagger("Shirley Temple"), settings=make_settings())
    assert ids(reranker.rerank(QUERY, pool).passages) == ["p2", "p1", "p3", "p4", "p5"]
    assert len(asked) == 1
    assert DEFAULT_CLAUDE_MODEL.startswith("claude")
    assert DEFAULT_CLAUDE_MODEL in asked[0]
