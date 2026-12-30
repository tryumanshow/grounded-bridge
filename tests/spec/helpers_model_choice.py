"""Pools, questions and stand-ins shared by the spec tests of the model-choice bundle."""

import json
from types import SimpleNamespace

QUESTION = "Who was in charge of the place where Castricum is located?"


def make_pool(size):
    """Passages Town 1, Town 2, ... in the order of a retriever."""
    from grounded_bridge.core.passages import Passage

    return [Passage(f"p{n}", f"Town {n}", f"It has {n} mills.") for n in range(1, size + 1)]


def line(number):
    """The line of a passage of make_pool in the candidate block."""
    return f"[{number}] Town {number}: It has {number} mills."


def names(passages):
    return [passage.passage_id for passage in passages]


def ids(*numbers):
    return [f"p{number}" for number in numbers]


def flat(text):
    """Text with every run of white space as one space."""
    return " ".join(text.split())


def everything(request):
    """All that a request shows the model."""
    turns = [part for example in request.examples for part in example]
    return "\n".join([request.system, *turns, request.prompt])


def permutation(numbers):
    return " > ".join(f"[{number}]" for number in numbers)


def selected(numbers):
    return json.dumps({"selected": list(numbers)})


def make_settings(**changed):
    from grounded_bridge.core.config import RerankSettings

    fields = {
        "pool_size": 50,
        "selection_size": 5,
        "max_document_frequency": 5,
        "max_inserted": 1,
        "candidate_characters": 200,
    }
    return RerankSettings(**(fields | changed))


def make_kit():
    """Valid objects to call every public function with."""
    from grounded_bridge.core.contracts import Mention, TokenUsage
    from grounded_bridge.evaluation.benchmark import QuestionResult
    from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.chain import parse_chain
    from grounded_bridge.method.reranker import GroundedBridgeReranker, Reasoning
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel, WordEncoder, WordScorer

    pool = make_pool(6)
    tagger = PhraseTagger({f"Town {n}": "GPE" for n in range(1, 7)})
    index = EntityIndex.build(pool, tagger)
    reply = json.dumps({"chain": ["h1: [1] -> Town 2", "h2: [2] -> 2 mills"], "selected": [1, 2]})
    model = ScriptedModel(lambda request: reply)
    chain = parse_chain(reply)
    questions = [
        BenchmarkQuestion(
            question_id=f"q{n}",
            text=f"How many mills has the town after Town {n}?",
            answers=(str(n + 1),),
            gold_ids=frozenset({f"p{n}", f"p{n + 1}"}),
            hops=(Hop(f"Town {n + 1}", f"p{n}"), Hop(str(n + 1), f"p{n + 1}")),
        )
        for n in (1, 2, 3)
    ]
    results = [
        QuestionResult(
            question_id=question.question_id,
            kind="",
            selected=tuple(pool[:5]),
            recall=1.0,
            complete=True,
            rerank_usage=TokenUsage(),
            answer=None,
            f1=None,
            exact=None,
            reader_usage=TokenUsage(),
        )
        for question in questions
    ]
    return SimpleNamespace(
        pool=pool,
        pools=[pool, pool, pool],
        tagger=tagger,
        index=index,
        model=model,
        scorer=WordScorer(),
        encoder=WordEncoder(),
        chain=chain,
        reasoning=Reasoning(chain, TokenUsage()),
        reranker=GroundedBridgeReranker(model, index, tagger),
        questions=questions,
        results=results,
        mentions=[Mention("Town 1", "GPE")],
        usage=TokenUsage(),
    )
