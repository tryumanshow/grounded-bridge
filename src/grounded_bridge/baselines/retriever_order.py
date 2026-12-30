"""No reranking: the first passages of the retriever."""

from collections.abc import Sequence

from grounded_bridge.core.checks import require_instance, require_text
from grounded_bridge.core.config import RerankSettings
from grounded_bridge.core.contracts import Selection, TokenUsage
from grounded_bridge.core.passages import Passage, check_pool

__all__ = ["RetrieverOrder"]


class RetrieverOrder:
    """The floor of the comparison, called base in the paper."""

    def __init__(self, settings: RerankSettings | None = None) -> None:
        """Choose the sizes.

        Args:
            settings: Sizes of pool and selection; None takes those of the paper.

        Raises:
            ArgumentTypeError: If the settings are of the wrong type.
        """
        self._settings = RerankSettings() if settings is None else settings
        require_instance("settings", self._settings, RerankSettings)

    @property
    def name(self) -> str:
        """``base``."""
        return "base"

    def rerank(self, query: str, pool: Sequence[Passage]) -> Selection:
        """Take the first passages.

        Args:
            query: The question.
            pool: Candidates in the order of the retriever.

        Returns:
            The first passages of the pool.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the query is blank, or the pool empty or with a passage twice.
        """
        require_text("query", query)
        return Selection(check_pool(pool, self._settings.pool_size)[: self._settings.selection_size], TokenUsage())
