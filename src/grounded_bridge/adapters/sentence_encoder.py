"""Embeddings of questions and passages from a local sentence-transformers model."""

import importlib.util
import threading
from collections.abc import Sequence
from typing import Any, Final

import numpy as np

from grounded_bridge.core.checks import require_items, require_text
from grounded_bridge.core.config import ENCODER_NAME
from grounded_bridge.core.contracts import Vectors
from grounded_bridge.core.errors import ArgumentValueError, MissingResourceError, ModelCallError
from grounded_bridge.core.passages import Passage

__all__ = ["SentenceEncoder"]

# Our choice: the paper names none; this one of the model card comes closest to its recall.
QUERY_INSTRUCTION: Final = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


class SentenceEncoder:
    """The embedding model of the paper; it is loaded once, on first use, and serves every thread."""

    def __init__(self, model_name: str = ENCODER_NAME) -> None:
        """Choose the model.

        Args:
            model_name: Name or directory of a sentence-transformers model that takes an instruction with a query.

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

    def encode_queries(self, queries: Sequence[str]) -> Vectors:
        """Embed queries behind the instruction for retrieval.

        Args:
            queries: The queries, at least one.

        Returns:
            One row of length 1 per query.

        Raises:
            ArgumentTypeError: If the queries are not a list or tuple of strings.
            ArgumentValueError: If there is no query.
            ModelCallError: If the model could not be loaded or failed.
        """
        require_items("queries", queries, str)
        return self._encode("queries", [f"{QUERY_INSTRUCTION}{query}" for query in queries])

    def encode_passages(self, passages: Sequence[Passage]) -> Vectors:
        """Embed passages, each as its title and its text on two lines.

        Args:
            passages: The passages, at least one.

        Returns:
            One row of length 1 per passage.

        Raises:
            ArgumentTypeError: If the passages are not a list or tuple of passages.
            ArgumentValueError: If there is no passage.
            ModelCallError: If the model could not be loaded or failed.
        """
        require_items("passages", passages, Passage)
        return self._encode("passages", [f"{passage.title}\n{passage.text}" for passage in passages])

    def _encode(self, name: str, texts: list[str]) -> Vectors:
        if not texts:
            raise ArgumentValueError(f"{name} must not be empty")
        try:
            with self._lock:  # one model serves every thread
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self._name)
                vectors = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        except Exception as error:  # the libraries below raise their own kinds
            raise ModelCallError(f"the encoder {self._name} failed: {error!r}") from error
        return np.asarray(vectors, dtype=np.float32)
