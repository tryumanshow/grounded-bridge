"""Pools, chains and rerankers for the specification tests of the whole procedure."""

import json

NAMES = ("Alpha Works", "Bravo Works", "Delta Works", "Gamma Works")


def make_pool(size, start=1):
    """Return passages p<start>, p<start + 1>, ... that mention no entity."""
    from grounded_bridge.core.passages import Passage

    return tuple(
        Passage(f"p{number}", f"Page {number}", f"Plain words of page {number}.")
        for number in range(start, start + size)
    )


def chain_reply(hops, selected=(1,)):
    """Return the JSON that the prompt of Stage 1 asks for."""
    return json.dumps({"chain": list(hops), "selected": list(selected)})


def make_index(entities, size=60):
    """Index passages p1 to p<size>; ``entities`` names what some of them hold."""
    from grounded_bridge.index.entity_index import EntityIndex

    rows = {f"p{number}": entities.get(number, ()) for number in range(1, size + 1)}
    return EntityIndex(rows, "phrases")


def make_reranker(reply, entities=None, settings=None, index=None):
    """Return a reranker and its model, which gives the same reply to every request."""
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    model = ScriptedModel(lambda request: reply)
    tagger = PhraseTagger(dict.fromkeys(NAMES, "ORG"), name="phrases")
    index = make_index(entities or {}) if index is None else index
    return GroundedBridgeReranker(model, index, tagger, settings), model


def ids(passages):
    """Return the numbers in the names of passages."""
    return [int(passage.passage_id.removeprefix("p")) for passage in passages]
