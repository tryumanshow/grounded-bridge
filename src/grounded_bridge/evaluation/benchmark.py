"""Runs rerankers over the same pools and compares them question by question."""

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from statistics import fmean
from typing import NoReturn

from grounded_bridge.core.checks import require_callable, require_count, require_instance, require_items
from grounded_bridge.core.contracts import Reranker, TokenUsage
from grounded_bridge.core.errors import ArgumentValueError, ModelCallError, ModelRefusalError, ModelReplyError
from grounded_bridge.core.passages import Passage
from grounded_bridge.evaluation.answer_scores import exact_match, f1_score
from grounded_bridge.evaluation.questions import BenchmarkQuestion, require_pairs
from grounded_bridge.evaluation.reader import Reader
from grounded_bridge.evaluation.retrieval_scores import complete_support, recall
from grounded_bridge.evaluation.significance import Comparison, paired_bootstrap

__all__ = ["MethodSummary", "QuestionResult", "compare_methods", "evaluate_reranker", "summarize"]


@dataclass(frozen=True, slots=True)
class QuestionResult:
    """What one method did with one question.

    Attributes:
        question_id: Name of the question.
        kind: Type of the question.
        selected: The passages it chose.
        recall: Fraction of the gold passages it chose.
        complete: Whether it chose every gold passage.
        rerank_usage: Tokens of choosing.
        answer: The answer of the reader; None without a reader.
        f1: F1 of the answer; None without a reader.
        exact: Exact match of the answer; None without a reader.
        reader_usage: Tokens of answering.
    """

    question_id: str
    kind: str
    selected: tuple[Passage, ...]
    recall: float
    complete: bool
    rerank_usage: TokenUsage
    answer: str | None = None
    f1: float | None = None
    exact: float | None = None
    reader_usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(frozen=True, slots=True)
class MethodSummary:
    """Means over questions, each question counting once.

    Attributes:
        questions: Number of questions.
        recall: Mean recall.
        complete_support: Fraction of questions with every gold passage.
        f1: Mean F1; None without a reader.
        exact: Mean exact match; None without a reader.
        rerank_tokens: Tokens of choosing, for all questions.
        reader_tokens: Tokens of answering, for all questions.
    """

    questions: int
    recall: float
    complete_support: float
    f1: float | None
    exact: float | None
    rerank_tokens: TokenUsage
    reader_tokens: TokenUsage


def evaluate_reranker(
    reranker: Reranker,
    questions: Sequence[BenchmarkQuestion],
    pools: Sequence[Sequence[Passage]],
    reader: Reader | None = None,
    workers: int = 1,
    on_result: Callable[[QuestionResult], None] | None = None,
) -> list[QuestionResult]:
    """Run one method over questions.

    Args:
        reranker: The method.
        questions: The questions.
        pools: The pool of every question; hand the same ones to every method.
        reader: Answers from the selection; None measures the selection alone.
        workers: Questions to work on at the same time.
        on_result: Called in this thread with every result as it comes, so that finished ones survive a failure.

    Returns:
        One result per question, in the order of the questions.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no question, the two differ in length, or there is no worker.
        ModelCallError: If a model failed; the questions that were running are finished and reported first, and no
            other is started. The message names the questions that failed.
        ModelRefusalError: If a model refused some questions; all others are finished and reported first.
        ModelReplyError: If a model did not answer some questions in the asked form; all others are finished and
            reported first. The message names them.
    """
    require_instance("reranker", reranker, Reranker)
    require_pairs(questions, pools)
    if reader is not None:
        require_instance("reader", reader, Reader)
    if on_result is not None:
        require_callable("on_result", on_result)
    require_count("workers", workers)
    results: dict[int, QuestionResult] = {}
    failures: dict[int, BaseException] = {}
    executor = ThreadPoolExecutor(workers)
    try:
        running = {
            executor.submit(_evaluate_question, reranker, question, pool, reader): place
            for place, (question, pool) in enumerate(zip(questions, pools, strict=True))
        }
        for done in as_completed(running):
            if done.cancelled():
                continue
            error = done.exception()
            if error is None:
                results[running[done]] = done.result()
                if on_result is not None:
                    on_result(done.result())
                continue
            failures[running[done]] = error
            if not isinstance(error, ModelReplyError | ModelRefusalError):
                # the service is down or the key is wrong, so the questions that wait would fail in the same way
                for waiting in running:
                    waiting.cancel()
    finally:
        executor.shutdown(cancel_futures=True)  # also if on_result fails: no further call is paid for
    if failures:
        _raise_naming({questions[place].question_id: failures[place] for place in sorted(failures)})
    return [results[place] for place in range(len(questions))]


def summarize(results: Sequence[QuestionResult], kind: str | None = None) -> MethodSummary:
    """Average the results of one method.

    Args:
        results: Its results.
        kind: Type of the questions to keep; None keeps all.

    Returns:
        The means.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If no result is left.
    """
    require_items("results", results, QuestionResult)
    if kind is not None:
        require_instance("kind", kind, str)
    kept = [result for result in results if kind is None or result.kind == kind]
    if not kept:
        raise ArgumentValueError(f"results hold no question of the kind {kind!r}" if results else "results are empty")
    f1, exact = _all_known([result.f1 for result in kept]), _all_known([result.exact for result in kept])
    return MethodSummary(
        questions=len(kept),
        recall=fmean(result.recall for result in kept),
        complete_support=fmean(result.complete for result in kept),
        f1=None if f1 is None else fmean(f1),
        exact=None if exact is None else fmean(exact),
        rerank_tokens=sum((result.rerank_usage for result in kept), TokenUsage()),
        reader_tokens=sum((result.reader_usage for result in kept), TokenUsage()),
    )


def compare_methods(
    first: Sequence[QuestionResult], second: Sequence[QuestionResult], seed: int = 0
) -> dict[str, Comparison]:
    """Compare two methods over the same questions with a paired bootstrap.

    Args:
        first: Results of the first method.
        second: Results of the second for the same questions in the same order.
        seed: Seed of the resampling.

    Returns:
        The comparison of ``recall``, and of ``f1`` and ``exact`` if both have answers.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no result or the questions differ.
    """
    require_items("first", first, QuestionResult)
    require_items("second", second, QuestionResult)
    if not first or [result.question_id for result in first] != [result.question_id for result in second]:
        raise ArgumentValueError("first and second must be results of the same questions in the same order")
    comparisons = {
        "recall": paired_bootstrap([one.recall for one in first], [other.recall for other in second], seed=seed)
    }
    for name in ("f1", "exact"):
        scores = [_all_known([getattr(result, name) for result in results]) for results in (first, second)]
        if scores[0] is not None and scores[1] is not None:
            comparisons[name] = paired_bootstrap(scores[0], scores[1], seed=seed)
    return comparisons


def _evaluate_question(
    reranker: Reranker, question: BenchmarkQuestion, pool: Sequence[Passage], reader: Reader | None
) -> QuestionResult:
    selection = reranker.rerank(question.text, pool)
    scored = question.under_gold_names(selection.passages)
    chosen = QuestionResult(
        question_id=question.question_id,
        kind=question.kind,
        selected=tuple(selection.passages),
        recall=recall(scored, question.gold_ids),
        complete=complete_support(scored, question.gold_ids),
        rerank_usage=selection.usage,
    )
    if reader is None:
        return chosen
    answer = reader.answer(question.text, selection.passages)
    return replace(
        chosen,
        answer=answer.text,
        f1=f1_score(answer.text, question.answers),
        exact=exact_match(answer.text, question.answers),
        reader_usage=answer.usage,
    )


def _raise_naming(failures: Mapping[str, BaseException]) -> NoReturn:
    cause = min(failures.values(), key=lambda error: isinstance(error, ModelReplyError | ModelRefusalError))
    for kind in (ModelRefusalError, ModelCallError, ModelReplyError):
        if isinstance(cause, kind):
            raise kind(f"no result for the questions {', '.join(failures)}: {cause}") from cause
    raise cause


def _all_known(scores: Sequence[float | None]) -> list[float] | None:
    known = [score for score in scores if score is not None]
    return known if len(known) == len(scores) else None
