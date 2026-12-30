"""Pools, replies and rerankers around the Castricum question of Appendix H."""

import json

QUERY = "Who was in charge of the place where Castricum is located?"
BRIDGE = "North Holland"
HOP_ONE = "h1: [1] -> North Holland"
LABELS = {"North Holland": "GPE", "Castricum": "GPE"}


def make_pool(size=50, bridge_ranks=(1, 41), castricum_ranks=(1,)):
    """Candidates p1, p2, ...; only those at bridge_ranks name the bridge."""
    from grounded_bridge import Passage

    pool = []
    for rank in range(1, size + 1):
        if rank in castricum_ranks:
            title, text = "Castricum", f"Castricum is the place by dune {rank}."
        elif rank in bridge_ranks:
            title, text = "Johan Remkes", f"Commissioner {rank} governed North Holland."
        else:
            title, text = f"Village {rank}", f"This is the place called village {rank}."
        if rank in bridge_ranks and rank in castricum_ranks:
            text += " It lies in North Holland."
        pool.append(Passage(passage_id=f"p{rank}", title=title, text=text))
    return pool


def outside_passages(count):
    """Corpus passages that name the bridge and are in no pool."""
    from grounded_bridge import Passage

    return [Passage(f"out{n}", "Province", f"Road {n} crosses North Holland.") for n in range(count)]


def make_settings(**changes):
    """The settings of the paper, with changes."""
    from grounded_bridge import RerankSettings

    values = {
        "pool_size": 50,
        "selection_size": 5,
        "max_document_frequency": 5,
        "max_inserted": 1,
        "candidate_characters": 200,
    }
    return RerankSettings(**(values | changes))


def make_reply(*hops, selected=(1,)):
    """A reply in the form that Appendix F.1 asks for."""
    return json.dumps({"chain": list(hops), "selected": list(selected)})


def make_reranker(corpus, *replies, settings=None, tagger=None):
    """A reranker over an index of the corpus, and its scripted model."""
    from grounded_bridge import EntityIndex, GroundedBridgeReranker
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    tagger = tagger or PhraseTagger(LABELS)
    model = ScriptedModel(list(replies))
    index = EntityIndex.build(corpus, tagger)
    return GroundedBridgeReranker(model, index, tagger, settings), model


def ids(passages):
    """Names of passages, in order."""
    return [passage.passage_id for passage in passages]
