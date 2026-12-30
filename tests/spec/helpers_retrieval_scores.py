"""Passages, pools and a scripted reranker for the tests of this package."""

import json


def passages(*names):
    """Make one passage per name."""
    from grounded_bridge.core.passages import Passage

    return tuple(Passage(name, f"Title {name}", f"Plain words about {name}.") for name in names)


def ranked(size):
    """Make a pool whose ids are the ranks, from 1."""
    return passages(*(str(rank) for rank in range(1, size + 1)))


def ids(selected):
    """Name the passages of a selection in order."""
    return [passage.passage_id for passage in selected]


def reply(chain, selected):
    """Write a reply in the JSON form of Appendix F."""
    return json.dumps({"chain": list(chain), "selected": list(selected)})


def rerank(pool, text, labels=None):
    """Run the reranker with its default settings on one prepared reply."""
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    tagger = PhraseTagger(labels or {"Zanzibar": "GPE"})
    index = EntityIndex.build(pool, tagger)
    return GroundedBridgeReranker(ScriptedModel([text]), index, tagger).rerank("Who was it?", pool)


def evaluate_in_retriever_order(golds, pool):
    """Score the retriever's own top-5 on one question per gold set."""
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.evaluation.benchmark import evaluate_reranker
    from grounded_bridge.evaluation.questions import BenchmarkQuestion

    questions = [
        BenchmarkQuestion(f"q{number}", "Who was it?", ("someone",), frozenset(gold))
        for number, gold in enumerate(golds)
    ]
    return evaluate_reranker(RetrieverOrder(), questions, [pool] * len(questions))
