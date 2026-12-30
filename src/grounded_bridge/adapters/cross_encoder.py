"""Relevance scores from a local cross-encoder."""

import importlib.util
import threading
from collections.abc import Sequence
from typing import Any

from grounded_bridge.core.checks import require_items, require_text
from grounded_bridge.core.config import CROSS_ENCODER_NAME
from grounded_bridge.core.errors import ArgumentValueError, MissingResourceError, ModelCallError
from grounded_bridge.core.passages import Passage

__all__ = ["CrossEncoderScorer"]


class CrossEncoderScorer:
    """The supervised reranker of the paper; it is loaded once, on first use, and serves every thread."""

    def __init__(self, model_name: str = CROSS_ENCODER_NAME) -> None:
        """Choose the model.

        Args:
            model_name: Name or directory of a cross-encoder that sentence-transformers can load.

        Raises:
            ArgumentTypeError: If the name is not a string.
            ArgumentValueError: If the name is blank.
            MissingResourceError: If sentence-transformers is not installed.
        """
        self._name = require_text("model_name", model_name)
        if importlib.util.find_spec("sentence_transformers") is None:
            raise MissingResourceError("this model needs the package: pip install 'grounded-bridge[local]'")
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        """Name of the model."""
        return self._name

    def score(self, query: str, passages: Sequence[Passage]) -> list[float]:
        """Score each passage, as its title and its text, against one query.

        Args:
            query: The query.
            passages: The passages, at least one.

        Returns:
            One score per passage, higher is more relevant.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the query is blank or there is no passage.
            ModelCallError: If the model could not be loaded or failed.
        """
        require_text("query", query)
        require_items("passages", passages, Passage)
        if not passages:
            raise ArgumentValueError("passages must hold at least one passage")
        pairs = [(query, f"{passage.title}\n{passage.text}") for passage in passages]
        try:
            with self._lock:  # one model serves every thread
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self._name)
                scores = self._model.predict(pairs, show_progress_bar=False)
        except Exception as error:  # the libraries below raise their own kinds
            raise ModelCallError(f"the scorer {self._name} failed: {error!r}") from error
        return [float(score) for score in scores]
