"""The two baselines that ask a language model: an order of all candidates, and a set that covers the question."""

import re
from collections.abc import Sequence
from typing import Final

from grounded_bridge.core.checks import require_instance, require_text
from grounded_bridge.core.config import SHOWN_CHARACTERS, RerankSettings
from grounded_bridge.core.contracts import LanguageModel, Selection
from grounded_bridge.core.errors import ModelReplyError
from grounded_bridge.core.passages import Passage, check_pool
from grounded_bridge.method.grounding import fill_selection
from grounded_bridge.prompts.selection_prompts import (
    candidate_numbers,
    permutation_request,
    read_selected,
    set_selection_request,
)

__all__ = ["CoverageSelector", "ListwiseReranker"]

# Paper Appendix F.2: the reply ranks passages as `[2] > [1]`.
_IDENTIFIER: Final = re.compile(r"\[\s*(\d{1,9})\s*\]")


class ListwiseReranker:
    """One permutation of the whole pool in one window, called RankGPT in the paper."""

    def __init__(self, model: LanguageModel, settings: RerankSettings | None = None) -> None:
        """Put the parts together; no call is made yet.

        Args:
            model: Orders the candidates.
            settings: Sizes of pool, selection and candidate texts; None takes those of the paper.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
        """
        require_instance("model", model, LanguageModel)
        self._model = model
        self._settings = RerankSettings() if settings is None else settings
        require_instance("settings", self._settings, RerankSettings)

    @property
    def name(self) -> str:
        """``RankGPT``."""
        return "RankGPT"

    def rerank(self, query: str, pool: Sequence[Passage]) -> Selection:
        """Take the first passages of the order the model gives.

        Args:
            query: The question.
            pool: Candidates in the order of the retriever.

        Returns:
            The first passages of the order; places the model left open are filled in the order of the retriever.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the query is blank, or the pool empty or with a passage twice.
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the reply names no candidate.
        """
        require_text("query", query)
        candidates = check_pool(pool, self._settings.pool_size)
        reply = self._model.complete(permutation_request(query, candidates, self._settings.candidate_characters))
        numbers = candidate_numbers([int(number) for number in _IDENTIFIER.findall(reply.text)], len(candidates))
        if not numbers:
            raise ModelReplyError(f"the reply ranks no candidate: {reply.text[:SHOWN_CHARACTERS]!r}")
        chosen = [candidates[number - 1] for number in numbers]
        return Selection(fill_selection(chosen, candidates, self._settings.selection_size), reply.usage)


class CoverageSelector:
    """Passages that cover the information a question needs, called SetR-ZS in the paper."""

    def __init__(self, model: LanguageModel, settings: RerankSettings | None = None) -> None:
        """Put the parts together; no call is made yet.

        Args:
            model: Selects the candidates.
            settings: Sizes of pool, selection and candidate texts; None takes those of the paper.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
        """
        require_instance("model", model, LanguageModel)
        self._model = model
        self._settings = RerankSettings() if settings is None else settings
        require_instance("settings", self._settings, RerankSettings)

    @property
    def name(self) -> str:
        """``SetR-ZS``."""
        return "SetR-ZS"

    def rerank(self, query: str, pool: Sequence[Passage]) -> Selection:
        """Take the first passages the model selects.

        Args:
            query: The question.
            pool: Candidates in the order of the retriever.

        Returns:
            The first selected passages; open places are filled in the order of the retriever, all of them if the model
            selects none.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the query is blank, or the pool empty or with a passage twice.
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the reply is not JSON with a list of numbers ``selected``.
        """
        require_text("query", query)
        candidates = check_pool(pool, self._settings.pool_size)
        reply = self._model.complete(set_selection_request(query, candidates, self._settings.candidate_characters))
        numbers = candidate_numbers(read_selected(reply.text)[1], len(candidates))
        chosen = [candidates[number - 1] for number in numbers]
        return Selection(fill_selection(chosen, candidates, self._settings.selection_size), reply.usage)
