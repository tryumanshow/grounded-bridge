"""The comparison of the paper: its rerankers side by side over the same questions and pools."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
from grounded_bridge.baselines.relevance import RelevanceReranker
from grounded_bridge.baselines.retriever_order import RetrieverOrder
from grounded_bridge.core.checks import require_callable, require_instance, require_items
from grounded_bridge.core.config import RerankSettings
from grounded_bridge.core.contracts import EntityTagger, LanguageModel, RelevanceScorer, Reranker
from grounded_bridge.core.errors import ArgumentValueError, ModelRefusalError, ModelReplyError
from grounded_bridge.core.passages import Passage
from grounded_bridge.evaluation.benchmark import QuestionResult, evaluate_reranker
from grounded_bridge.evaluation.questions import BenchmarkQuestion
from grounded_bridge.evaluation.reader import Reader
from grounded_bridge.index.entity_index import EntityIndex
from grounded_bridge.method.reranker import GroundedBridgeReranker

__all__ = ["evaluate_methods", "paper_methods"]


def paper_methods(
    model: LanguageModel,
    index: EntityIndex | None = None,
    tagger: EntityTagger | None = None,
    scorer: RelevanceScorer | None = None,
    settings: RerankSettings | None = None,
) -> dict[str, Reranker]:
    """Set up the rerankers that the paper compares, on one language model.

    Args:
        model: Writes the chains, rankings and selections.
        index: Entities of the corpus that the pools come from; None leaves ``gb-core`` and ``gbr`` out.
        tagger: The tagger that built the index; it goes with the index.
        scorer: Scores a passage for a question; None leaves ``cross-encoder`` out.
        settings: Hyperparameters of all methods; None takes those of the paper.

    Returns:
        ``none`` (the order of the retriever), ``cross-encoder``, ``rankgpt``, ``setr``, ``gb-core`` (the gate closed)
        and ``gbr``.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If only one of index and tagger is given, or the index was built with another tagger.
    """
    chosen = RerankSettings() if settings is None else settings
    require_instance("settings", chosen, RerankSettings)
    if (index is None) != (tagger is None):
        raise ArgumentValueError("index and tagger must be given together")
    methods: dict[str, Reranker] = {"none": RetrieverOrder(chosen)}
    if scorer is not None:
        methods["cross-encoder"] = RelevanceReranker(scorer, chosen)
    methods |= {"rankgpt": ListwiseReranker(model, chosen), "setr": CoverageSelector(model, chosen)}
    if index is not None and tagger is not None:
        closed = replace(chosen, max_document_frequency=0)
        methods["gb-core"] = GroundedBridgeReranker(model, index, tagger, closed)
        methods["gbr"] = GroundedBridgeReranker(model, index, tagger, chosen)
    return methods


def evaluate_methods(
    rerankers: Mapping[str, Reranker],
    questions: Sequence[BenchmarkQuestion],
    pools: Sequence[Sequence[Passage]],
    reader: Reader | None = None,
    workers: int = 1,
    on_result: Callable[[str, QuestionResult], None] | None = None,
    on_unanswered: Callable[[str, Exception], None] | None = None,
) -> dict[str, list[QuestionResult]]:
    """Run several methods over the same questions and keep those that every method answered.

    A question that a model refuses or answers out of form for one method would otherwise make the means of the methods
    speak of different questions.

    Args:
        rerankers: The methods by name.
        questions: The questions.
        pools: The pool of every question.
        reader: Answers from every selection; None measures the selections alone.
        workers: Questions to work on at the same time.
        on_result: Called with the name of the method and every result as it comes.
        on_unanswered: Called with the name of a method and the error that names the questions it has no result for.

    Returns:
        The results of every method, for the same questions in their order; empty lists if no question is shared.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no method or no question, or the questions and pools differ in length.
        ModelCallError: If a model failed.
    """
    require_instance("rerankers", rerankers, Mapping)
    require_items("rerankers", list(rerankers.values()), Reranker)
    if not rerankers:
        raise ArgumentValueError("rerankers are empty")
    for name, callback in (("on_result", on_result), ("on_unanswered", on_unanswered)):
        if callback is not None:
            require_callable(name, callback)
    results: dict[str, dict[str, QuestionResult]] = {}
    for name, reranker in rerankers.items():
        found = results.setdefault(name, {})

        def keep(result: QuestionResult, name: str = name, found: dict[str, QuestionResult] = found) -> None:
            found[result.question_id] = result
            if on_result is not None:
                on_result(name, result)

        try:
            evaluate_reranker(reranker, questions, pools, reader, workers, keep)
        except (ModelReplyError, ModelRefusalError) as error:
            if on_unanswered is not None:
                on_unanswered(name, error)
    shared = [q.question_id for q in questions if all(q.question_id in found for found in results.values())]
    return {name: [found[question_id] for question_id in shared] for name, found in results.items()}
