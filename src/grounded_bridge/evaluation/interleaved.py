"""The loop that searches again after every sentence of reasoning, as an alternative to a fixed pool."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Final

from grounded_bridge.core.checks import require_callable, require_count, require_instance, require_text
from grounded_bridge.core.config import SELECTION_SIZE, RerankSettings
from grounded_bridge.core.contracts import EntityTagger, LanguageModel, TokenUsage
from grounded_bridge.core.errors import ModelReplyError
from grounded_bridge.core.passages import Passage
from grounded_bridge.index.entity_index import EntityIndex
from grounded_bridge.method.reranker import BridgeSelection, GroundedBridgeReranker
from grounded_bridge.prompts.reader_prompts import next_hop_request

__all__ = ["InterleavedSearch", "SearchTrace", "rerank_trace"]

# Our choice: six steps and the call that selects make the seven calls per question of paper Appendix I.
MAX_STEPS: Final = 6
_LAST_THOUGHT: Final = "so the answer is"


@dataclass(frozen=True, slots=True)
class SearchTrace:
    """What the loop found.

    Attributes:
        pool: The first pool, followed by new passages in the order they were found.
        thoughts: The sentences the model wrote; each but the last was a query.
        usage: Tokens of all calls.
    """

    pool: tuple[Passage, ...]
    thoughts: tuple[str, ...]
    usage: TokenUsage


class InterleavedSearch:
    """Lets a model write the query of the next hop until it knows the answer (in the style of IRCoT)."""

    def __init__(
        self,
        model: LanguageModel,
        search: Callable[[str], Sequence[Passage]],
        max_steps: int = MAX_STEPS,
        shown_passages: int = SELECTION_SIZE,
    ) -> None:
        """Put the parts together; no call is made yet.

        Args:
            model: Writes the reasoning.
            search: Returns the passages for one query, best first.
            max_steps: Most sentences to write.
            shown_passages: Passages of every search that the model sees.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If a number is below 1.
        """
        require_instance("model", model, LanguageModel)
        require_callable("search", search)
        self._model = model
        self._search = search
        self._max_steps = require_count("max_steps", max_steps)
        self._shown_passages = require_count("shown_passages", shown_passages)

    def run(self, question: str) -> SearchTrace:
        """Search, think, and search for the thought, until the answer comes or the steps run out.

        Args:
            question: The question; it is the first query.

        Returns:
            The enlarged pool and how it came about; ``rerank_trace`` selects from it.

        Raises:
            ArgumentTypeError: If the question is not a string.
            ArgumentValueError: If the question is blank.
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the model wrote nothing.
        """
        require_text("question", question)
        found: dict[str, Passage] = {}
        shown: dict[str, Passage] = {}
        thoughts: list[str] = []
        usage = TokenUsage()
        self._look_up(question, found, shown)
        for _ in range(self._max_steps):
            reply = self._model.complete(next_hop_request(question, tuple(shown.values()), thoughts))
            usage += reply.usage
            thought = " ".join(reply.text.split())
            if not thought:
                raise ModelReplyError(f"{self._model.name} wrote no thought")
            thoughts.append(thought)
            if _LAST_THOUGHT in thought.lower():
                break
            self._look_up(thought, found, shown)
        return SearchTrace(tuple(found.values()), tuple(thoughts), usage)

    def _look_up(self, query: str, found: dict[str, Passage], shown: dict[str, Passage]) -> None:
        for place, passage in enumerate(self._search(query)):
            found.setdefault(passage.passage_id, passage)
            if place < self._shown_passages:
                shown.setdefault(passage.passage_id, passage)


def rerank_trace(
    trace: SearchTrace,
    question: str,
    model: LanguageModel,
    index: EntityIndex,
    tagger: EntityTagger,
    settings: RerankSettings | None = None,
) -> BridgeSelection:
    """Select with Grounded-Bridge Reranking from everything that the loop found.

    What was found later stands behind the first pool, so the model is shown the whole pool and not its first 50.

    Args:
        trace: What the loop found for the question.
        question: The question.
        model: Writes the chain.
        index: Entities of the corpus that was searched.
        tagger: The tagger that built the index.
        settings: Hyperparameters; their pool size is replaced. None takes those of the paper.

    Returns:
        The selection.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the question is blank, the loop found nothing, or a passage is unknown to the index.
        ModelCallError: If the model failed, refused, or could not be reached.
        ModelReplyError: If the model did not answer in the asked form.
    """
    require_instance("trace", trace, SearchTrace)
    require_text("question", question)
    chosen = RerankSettings() if settings is None else settings
    require_instance("settings", chosen, RerankSettings)
    whole = replace(chosen, pool_size=max(1, len(trace.pool)))
    return GroundedBridgeReranker(model, index, tagger, whole).rerank(question, trace.pool)
