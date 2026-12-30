"""Chain, grounding and the reranker, on the example of Appendix H."""

import json
from collections.abc import Sequence

import pytest

from grounded_bridge import EntityIndex, GroundedBridgeReranker, Passage, RerankSettings
from grounded_bridge.core.contracts import Mention
from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError, ModelCallError, ModelReplyError
from grounded_bridge.method.chain import BridgeChain, parse_chain
from grounded_bridge.method.grounding import fill_selection, gate_bridges, grounded_passages
from grounded_bridge.method.reranker import Reasoning
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

TAGGER = PhraseTagger({"North Holland": "GPE", "Castricum": "GPE", "Johan Remkes": "PERSON"})
POOL = [
    Passage("p1", "Castricum", "Castricum is a town in North Holland."),
    *(Passage(f"p{number}", "Filler", "Nothing of use.") for number in range(2, 8)),
    Passage("p8", "Commissioner", "Johan Remkes led North Holland."),
    Passage("p9", "Province", "North Holland is a province."),
]
INDEX = EntityIndex.build(POOL, TAGGER)
QUESTION = "Who was in charge of the place where Castricum is located?"


def reply(chain: list[str], selected: list[int]) -> str:
    return json.dumps({"chain": chain, "selected": selected})


def names(passages: tuple[Passage, ...]) -> list[str]:
    return [passage.passage_id for passage in passages]


def test_numbers_come_from_the_chain_in_its_order() -> None:
    chain = BridgeChain(("h1: [8] -> x", "h2: [2, 8] -> y [99]", "h3: [0] -> z"), (5,))
    assert chain.cited_numbers(50) == (8, 2)
    assert chain.base_numbers(50, 5) == (8, 2)


def test_proposal_counts_only_without_citation() -> None:
    chain = BridgeChain(("h1: Ralph Rapson",), (7, 7, 60, 1, 2, 3, 4, 5))
    assert chain.base_numbers(50, 5) == (7, 1, 2, 3, 4)
    assert BridgeChain((), ()).base_numbers(50, 5) == ()


def test_marks_are_no_part_of_the_statement() -> None:
    chain = BridgeChain(("h1: [8] -> designer = Ralph Rapson", "[3, 4] Minneapolis", " h2: [1] -> ", "Hop 3: Ohio"), ())
    assert chain.statements() == ("designer = Ralph Rapson", "Minneapolis", "Ohio")


@pytest.mark.parametrize(
    "text", ['{"selected": [1]}', '{"chain": "h1", "selected": []}', '{"chain": [1], "selected": []}']
)
def test_reply_without_chain_is_an_error(text: str) -> None:
    with pytest.raises(ModelReplyError):
        parse_chain(text)


def test_gate_keeps_entities_of_the_corpus_that_are_rare() -> None:
    entities = {"north holland", "johan remkes", "nowhere"}
    assert gate_bridges(entities, INDEX, 2) == {"johan remkes"}
    assert gate_bridges(entities, INDEX, 3) == {"north holland", "johan remkes"}
    assert gate_bridges(entities, INDEX, None) == {"north holland", "johan remkes"}
    assert gate_bridges(entities, INDEX, 0) == frozenset()


def test_first_passages_outside_the_base_are_taken() -> None:
    bridges = {"north holland"}
    assert names(grounded_passages(POOL, POOL[:1], bridges, INDEX, 1)) == ["p8"]
    assert names(grounded_passages(POOL, POOL[:1], bridges, INDEX, 5)) == ["p8", "p9"]
    assert grounded_passages(POOL, (), bridges, INDEX, 0) == ()


def test_selection_is_cut_or_filled_without_repeats() -> None:
    assert names(fill_selection([POOL[7], POOL[0], POOL[7]], POOL, 4)) == ["p8", "p1", "p2", "p3"]
    assert names(fill_selection(POOL[4:], POOL, 2)) == ["p5", "p6"]
    assert len(fill_selection((), POOL[:3], 5)) == 3


def test_bridge_brings_up_a_passage_the_chain_does_not_cite() -> None:
    model = ScriptedModel([reply(["h1: [1] -> North Holland"], [1])])
    selection = GroundedBridgeReranker(model, INDEX, TAGGER).rerank(QUESTION, POOL)
    assert names(selection.passages) == ["p1", "p8", "p2", "p3", "p4"]
    assert names(selection.cited) == ["p1"]
    assert names(selection.inserted) == ["p8"]
    assert selection.bridges == {"north holland"}
    assert len(model.requests) == selection.usage.calls == 1


def test_closed_gate_leaves_the_first_stage() -> None:
    model = ScriptedModel([reply(["h1: [1] -> North Holland"], [1])])
    reranker = GroundedBridgeReranker(model, INDEX, TAGGER, RerankSettings(max_document_frequency=0))
    assert reranker.name == "GB-core"
    assert names(reranker.rerank(QUESTION, POOL).passages) == ["p1", "p2", "p3", "p4", "p5"]


def test_frozen_chain_is_selected_again_without_a_call() -> None:
    model = ScriptedModel([reply(["h1: [1] -> North Holland"], [1])])
    reranker = GroundedBridgeReranker(model, INDEX, TAGGER)
    reasoning = reranker.reason(QUESTION, POOL)
    assert names(reranker.select(reasoning, POOL, RerankSettings(max_document_frequency=2)).passages)[1] == "p2"
    assert names(reranker.select(reasoning, POOL).passages)[1] == "p8"
    assert len(model.requests) == 1


def test_chain_without_words_falls_back_and_fills_up() -> None:
    selection = GroundedBridgeReranker(ScriptedModel([reply([], [9])]), INDEX, TAGGER).rerank(QUESTION, POOL)
    assert names(selection.passages) == ["p9", "p1", "p2", "p3", "p4"]


def test_parts_that_do_not_belong_together_are_refused() -> None:
    model = ScriptedModel([])
    with pytest.raises(ArgumentValueError, match="tagger"):
        GroundedBridgeReranker(model, INDEX, PhraseTagger({}, "other"))
    with pytest.raises(ArgumentTypeError, match="model"):
        GroundedBridgeReranker("claude", INDEX, TAGGER)  # type: ignore[arg-type]
    with pytest.raises(ArgumentValueError, match="query"):
        GroundedBridgeReranker(model, INDEX, TAGGER).rerank(" ", POOL)
    with pytest.raises(ArgumentTypeError, match="reasoning"):
        GroundedBridgeReranker(model, INDEX, TAGGER).select("chain", POOL)  # type: ignore[arg-type]


def test_passage_from_elsewhere_is_named() -> None:
    model = ScriptedModel([reply(["h1: [1] -> North Holland"], [])])
    with pytest.raises(ArgumentValueError, match="'z'"):
        GroundedBridgeReranker(model, INDEX, TAGGER).rerank(QUESTION, [POOL[0], Passage("z", "", "text")])


def test_prod_validation_foreign_passage_is_refused_before_a_call_is_paid_for() -> None:
    model = ScriptedModel([])
    with pytest.raises(ArgumentValueError, match="'z'"):
        GroundedBridgeReranker(model, INDEX, TAGGER).reason(QUESTION, [Passage("z", "", "text")])
    assert model.requests == []


@pytest.mark.parametrize("text", [reply([], []), reply([" "], [99])])
def test_reply_without_fact_and_candidate_is_an_error(text: str) -> None:
    with pytest.raises(ModelReplyError, match="neither"):
        GroundedBridgeReranker(ScriptedModel([text]), INDEX, TAGGER).rerank(QUESTION, POOL)


def test_tagger_that_skips_the_chain_is_an_error() -> None:
    class Short(PhraseTagger):
        def tag(self, texts: Sequence[str]) -> list[list[Mention]]:
            return super().tag(texts)[:-1]

    reranker = GroundedBridgeReranker(ScriptedModel([reply(["h1: [1] -> a", "h2: b"], [])]), INDEX, Short({}))
    with pytest.raises(ModelCallError, match="answered for 0"):
        reranker.rerank(QUESTION, POOL)


def test_every_number_in_the_chain_is_a_citation() -> None:
    hops = ("h1: [5] -> Sony", "h2: no label fits: [7] and [2] are unrelated, [3] is close", "h3: [1, 4] -> Tokyo [5]")
    assert BridgeChain(hops, (5, 3)).cited_numbers(9) == (5, 7, 2, 3, 1, 4)
    assert BridgeChain(("the film [7] names Sony [2]",), ()).cited_numbers(9) == (7, 2)


def test_reasoning_keeps_the_cost_of_the_call() -> None:
    reranker = GroundedBridgeReranker(ScriptedModel([reply([], [1])]), INDEX, TAGGER)
    reasoning = reranker.reason(QUESTION, POOL)
    assert isinstance(reasoning, Reasoning)
    assert reranker.select(reasoning, POOL).usage == reasoning.usage


def test_official_fidelity_leaves_no_free_place_without_citation() -> None:
    model = ScriptedModel([reply(["h1: Johan Remkes"], [1])] * 2)
    paper, official = (
        GroundedBridgeReranker(model, INDEX, TAGGER, settings=RerankSettings(selection_size=2, fidelity=fidelity))
        for fidelity in ("paper", "official")
    )
    assert names(paper.rerank(QUESTION, POOL).passages) == ["p1", "p8"]
    assert names(official.rerank(QUESTION, POOL).passages) == ["p1", "p2"]


def test_official_fidelity_changes_nothing_with_a_citation() -> None:
    model = ScriptedModel([reply(["h1: [1] -> Johan Remkes"], [])])
    official = GroundedBridgeReranker(
        model, INDEX, TAGGER, settings=RerankSettings(selection_size=2, fidelity="official")
    )
    assert names(official.rerank(QUESTION, POOL).passages) == ["p1", "p8"]
    with pytest.raises(ArgumentValueError, match="fidelity"):
        RerankSettings(fidelity="other")  # type: ignore[arg-type]


def test_model_is_told_the_selection_size_of_the_settings() -> None:
    pool = [Passage(name, "", f"text {name}") for name in "abcd"]
    tagger, model = PhraseTagger({}), ScriptedModel(['{"chain": ["h1: [1] -> x"], "selected": [1]}'])
    index = EntityIndex.build(pool, tagger)
    GroundedBridgeReranker(model, index, tagger, RerankSettings(selection_size=2)).rerank("Who?", pool)
    assert "(up to 2)" in model.requests[0].prompt
