"""Inputs shared by the tests of grounding and of the causal probe."""

import json
import re


def words_of(text):
    """Lowercased runs of letters and digits, in order."""
    return re.findall(r"[a-z0-9]+", text.lower())


def make_pool(size, prefix="p"):
    """Passages p1, p2, ... so that the number in the id is the rank in the pool."""
    from grounded_bridge.core.passages import Passage

    return tuple(
        Passage(passage_id=f"{prefix}{rank}", title=f"Title {rank}", text=f"Text number {rank}.")
        for rank in range(1, size + 1)
    )


def ids(passages):
    """Names of passages, in order."""
    return [passage.passage_id for passage in passages]


def make_index(pool, holders, extra=()):
    """An entity index where every entity is held by the named passages, over the pool and extra ids."""
    from grounded_bridge.index.entity_index import EntityIndex

    held = {name: set() for name in [*ids(pool), *extra]}
    for entity, names in holders.items():
        for name in names:
            held[name].add(entity)
    return EntityIndex(held, "phrases")


def make_tagger(*phrases, label="PERSON"):
    """A tagger that knows the phrases, under the name that `make_index` records."""
    from grounded_bridge.testing.fakes import PhraseTagger

    return PhraseTagger(dict.fromkeys(phrases, label), name="phrases")


def make_settings(**changes):
    """The settings of the paper (N=50, k=5, theta=5, a=1), with changes."""
    from grounded_bridge.core.config import RerankSettings

    values = {
        "pool_size": 50,
        "selection_size": 5,
        "max_document_frequency": 5,
        "max_inserted": 1,
        "candidate_characters": 200,
    }
    return RerankSettings(**(values | changes))


def make_reply(*hops, selected=()):
    """A reply in the JSON form of Appendix F.1."""
    return json.dumps({"chain": list(hops), "selected": list(selected)})


def make_reranker(index, tagger, replies=(), **changes):
    """A reranker over a scripted model, which fails when asked more often than there are replies."""
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import ScriptedModel

    model = ScriptedModel(list(replies))
    return GroundedBridgeReranker(model, index, tagger, make_settings(**changes)), model


def make_reasoning(*hops, selected=()):
    """The outcome of Stage 1 without a model."""
    from grounded_bridge.core.contracts import TokenUsage
    from grounded_bridge.method.chain import BridgeChain
    from grounded_bridge.method.reranker import Reasoning

    usage = TokenUsage(input_tokens=10, output_tokens=5, calls=1)
    return Reasoning(chain=BridgeChain(hops=tuple(hops), selected=tuple(selected)), usage=usage)


def unique(items):
    """Items once each, at their first place."""
    return list(dict.fromkeys(items))


class RecordingTagger:
    """Passes texts on to another tagger and keeps them."""

    def __init__(self, tagger):
        self.tagger = tagger
        self.texts = []

    @property
    def name(self):
        return self.tagger.name

    def tag(self, texts):
        self.texts.extend(texts)
        return self.tagger.tag(texts)


class RecordingScorer:
    """Scores by shared words, a tie by the number in the passage id, and keeps every call."""

    def __init__(self):
        self.calls = []

    @property
    def name(self):
        return "recording"

    def score(self, query, passages):
        self.calls.append((query, tuple(passages)))
        asked = set(words_of(query))
        return [
            len(asked & set(words_of(f"{passage.title} {passage.text}")))
            - int(re.findall(r"\d+", passage.passage_id)[-1]) / 1000
            for passage in passages
        ]
