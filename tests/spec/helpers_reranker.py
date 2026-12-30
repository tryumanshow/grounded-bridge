"""Doubles and builders shared by the reranker spec tests."""

import json


class RecordingModel:
    """Answers every request with the given reply and keeps the requests."""

    def __init__(self, reply, events=None):
        self.reply = reply
        self.requests = []
        self.events = events if events is not None else []

    @property
    def name(self):
        return "recording-model"

    def complete(self, request):
        from grounded_bridge.core.contracts import ModelReply, TokenUsage

        self.requests.append(request)
        self.events.append("model")
        text = self.reply(request) if callable(self.reply) else self.reply
        return ModelReply(text=text, usage=TokenUsage(input_tokens=120, output_tokens=30, calls=1))


class ListTagger:
    """Tags every listed phrase that occurs in a text and keeps the texts it read."""

    def __init__(self, labels, events=None):
        self.labels = dict(labels)
        self.texts = []
        self.events = events if events is not None else []

    @property
    def name(self):
        return "list-tagger"

    def tag(self, texts):
        from grounded_bridge.core.contracts import Mention

        self.events.append("tag")
        self.texts.extend(texts)
        return [
            [Mention(text=phrase, label=label) for phrase, label in self.labels.items() if phrase in text]
            for text in texts
        ]


def chain_reply(hops, selected=()):
    return json.dumps({"chain": list(hops), "selected": list(selected)})


def plain_passages(count, texts=None, prefix="p"):
    """Passages p1..pN; `texts` maps a 1-based rank to a text of its own."""
    from grounded_bridge.core.passages import Passage

    texts = texts or {}
    return [
        Passage(
            passage_id=f"{prefix}{rank}",
            title=f"Page {prefix}{rank}",
            text=texts.get(rank, f"Plain words of page {rank}."),
        )
        for rank in range(1, count + 1)
    ]


def paper_settings(**changes):
    from grounded_bridge.core.config import RerankSettings

    values = {
        "pool_size": 50,
        "selection_size": 5,
        "max_document_frequency": 5,
        "max_inserted": 1,
        "candidate_characters": 200,
    }
    return RerankSettings(**(values | changes))


def make_reranker(corpus, model, tagger, **changes):
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.reranker import GroundedBridgeReranker

    index = EntityIndex.build(corpus, tagger)
    return GroundedBridgeReranker(model, index, tagger, paper_settings(**changes))


def ids(passages):
    return [passage.passage_id for passage in passages]
