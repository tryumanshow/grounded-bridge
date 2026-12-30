"""A small corpus after the Castricum example of Appendix H, and what an index of it answers."""

LABELS = {"North Holland": "GPE", "Johan Remkes": "PERSON"}
CHAIN_REPLY = '{"chain":["h1: [1] -> North Holland (Castricum is in North Holland)"], "selected":[1]}'
QUESTION = "Who was in charge of the place where Castricum is located?"


def castricum_corpus():
    """Seven passages; the last is the later-hop gold, which the question does not name."""
    from grounded_bridge.core.passages import Passage

    fillers = [Passage(f"filler{n}", f"Garden {n}", f"Tulip bed number {n} flowers in spring.") for n in range(1, 6)]
    first = Passage("castricum", "Castricum", "Castricum is a town in North Holland.")
    gold = Passage("remkes", "Johan Remkes", "He was the commissioner of NORTH HOLLAND.")
    return [first, *fillers, gold]


class RecordingTagger:
    """Tags like PhraseTagger and keeps every text it was given."""

    def __init__(self, labels, name="phrases"):
        from grounded_bridge.testing.fakes import PhraseTagger

        self._inner = PhraseTagger(labels, name)
        self.texts = []

    @property
    def name(self):
        return self._inner.name

    def tag(self, texts):
        self.texts.extend(texts)
        return self._inner.tag(texts)


def rerank(index, tagger, pool, reply=CHAIN_REPLY):
    """Run the whole method on a pool with a prepared chain."""
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import ScriptedModel

    return GroundedBridgeReranker(ScriptedModel([reply]), index, tagger).rerank(QUESTION, pool)


def ids(passages):
    return [passage.passage_id for passage in passages]


def observed(index):
    """Everything the index of the Castricum corpus answers, in a form that JSON keeps."""
    corpus = castricum_corpus()
    return {
        "tagger": index.tagger_name,
        "size": len(index),
        "entities": {passage.passage_id: sorted(index.entities_of(passage.passage_id)) for passage in corpus},
        "frequency": {name: index.document_frequency(name) for name in ["north holland", "johan remkes", "atlantis"]},
        "selection": ids(rerank(index, RecordingTagger(LABELS), corpus).passages),
    }


EXPECTED = {
    "tagger": "phrases",
    "size": 7,
    "entities": {
        "castricum": ["north holland"],
        "filler1": [],
        "filler2": [],
        "filler3": [],
        "filler4": [],
        "filler5": [],
        "remkes": ["johan remkes", "north holland"],
    },
    "frequency": {"north holland": 2, "johan remkes": 1, "atlantis": 0},
    "selection": ["castricum", "remkes", "filler1", "filler2", "filler3"],
}
