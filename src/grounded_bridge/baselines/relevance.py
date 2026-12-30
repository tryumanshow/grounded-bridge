"""Reranking by relevance, one passage at a time, and what happens to it when the bridge is told."""

import math
from collections.abc import Sequence

from grounded_bridge.core.checks import require_instance, require_items, require_text
from grounded_bridge.core.config import RerankSettings
from grounded_bridge.core.contracts import RelevanceScorer, Selection, TokenUsage
from grounded_bridge.core.errors import ArgumentValueError, ModelCallError
from grounded_bridge.core.passages import Passage, check_pool

__all__ = ["RelevanceReranker", "relevance_scores", "utility_scores"]


def relevance_scores(scorer: RelevanceScorer, query: str, passages: Sequence[Passage]) -> tuple[float, ...]:
    """Score passages by the question alone, s(p) of the paper.

    Args:
        scorer: The model.
        query: The question.
        passages: The passages, at least one.

    Returns:
        One score per passage.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the query is blank or there is no passage.
        ModelCallError: If the model failed or gave another number of scores.
    """
    require_instance("scorer", scorer, RelevanceScorer)
    require_text("query", query)
    require_items("passages", passages, Passage)
    if not passages:
        raise ArgumentValueError("passages must hold at least one passage")
    scores = tuple(float(score) for score in scorer.score(query, passages))
    if len(scores) != len(passages) or not all(map(math.isfinite, scores)):
        raise ModelCallError(f"{scorer.name} gave {len(scores)} scores for {len(passages)} passages, or no finite ones")
    return scores


def utility_scores(
    scorer: RelevanceScorer, query: str, bridges: Sequence[str], passages: Sequence[Passage]
) -> tuple[float, ...]:
    """Score passages by the question and its bridge entities, u(p) of the paper.

    Args:
        scorer: The model.
        query: The question.
        bridges: Entities to append to the question, all of them, as in the paper.
        passages: The passages, at least one.

    Returns:
        One score per passage.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the query is blank or there is no passage.
        ModelCallError: If the model failed or gave another number of scores.
    """
    require_text("query", query)
    require_items("bridges", bridges, str)
    return relevance_scores(scorer, " ".join([query, *bridges]), passages)


def order_by_scores(passages: Sequence[Passage], scores: Sequence[float]) -> tuple[Passage, ...]:
    """Put the highest score first; equal scores keep their order. For the modules of this package only."""
    best = sorted(range(len(passages)), key=lambda place: -scores[place])
    return tuple(passages[place] for place in best)


class RelevanceReranker:
    """Keeps the passages that a cross-encoder scores highest, called bge in the paper."""

    def __init__(self, scorer: RelevanceScorer, settings: RerankSettings | None = None) -> None:
        """Put the parts together; no call is made yet.

        Args:
            scorer: The model.
            settings: Sizes of pool and selection; None takes those of the paper.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
        """
        require_instance("scorer", scorer, RelevanceScorer)
        self._scorer = scorer
        self._settings = RerankSettings() if settings is None else settings
        require_instance("settings", self._settings, RerankSettings)

    @property
    def name(self) -> str:
        """Name of the scorer."""
        return self._scorer.name

    def rerank(self, query: str, pool: Sequence[Passage], bridges: Sequence[str] = ()) -> Selection:
        """Keep the highest scores; equal scores stay in the order of the retriever.

        Args:
            query: The question.
            pool: Candidates in the order of the retriever.
            bridges: Entities to append to the question before scoring.

        Returns:
            The passages with the highest scores, highest first.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the query is blank, or the pool empty or with a passage twice.
            ModelCallError: If the model failed.
        """
        require_text("query", query)
        require_items("bridges", bridges, str)
        candidates = check_pool(pool, self._settings.pool_size)
        scores = utility_scores(self._scorer, query, bridges, candidates)
        return Selection(order_by_scores(candidates, scores)[: self._settings.selection_size], TokenUsage())
