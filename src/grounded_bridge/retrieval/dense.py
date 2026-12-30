"""The dense retriever: cosine similarity of embeddings, no graph."""

import hashlib
import json
import tempfile
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from grounded_bridge.core.checks import (
    require_count,
    require_instance,
    require_items,
    require_numbers,
    require_path,
    require_text,
)
from grounded_bridge.core.config import POOL_SIZE
from grounded_bridge.core.contracts import TextEncoder, Vectors
from grounded_bridge.core.errors import ArgumentValueError, IndexFileError, ModelCallError
from grounded_bridge.core.passages import Passage, require_distinct

__all__ = ["DenseRetriever"]


class DenseRetriever:
    """Finds the passages of a corpus whose embeddings are closest to that of a question."""

    def __init__(self, corpus: Sequence[Passage], encoder: TextEncoder, vectors: Vectors | None = None) -> None:
        """Embed a corpus, or take the vectors it was embedded to before.

        Args:
            corpus: The passages.
            encoder: Embeds questions, and the passages if there are no vectors.
            vectors: One row of length 1 per passage, made by the same encoder from this corpus in this order. Nothing
                can check that here: keep them with ``save`` and take them back with ``load``, which do.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the corpus is empty or names a passage twice, or the vectors do not fit it.
            ModelCallError: If the encoder failed.
        """
        require_items("corpus", corpus, Passage)
        require_instance("encoder", encoder, TextEncoder)
        if not corpus:
            raise ArgumentValueError("corpus must hold at least one passage")
        require_distinct("corpus", corpus)
        self._corpus = tuple(corpus)
        self._encoder = encoder
        self._vectors = encoder.encode_passages(self._corpus) if vectors is None else vectors
        require_numbers("vectors", self._vectors)
        if self._vectors.ndim != 2 or len(self._vectors) != len(self._corpus) or not np.isfinite(self._vectors).all():
            raise ArgumentValueError(
                f"vectors must be one finite row for each of {len(self._corpus)} passages, got {self._vectors.shape}"
            )

    @property
    def vectors(self) -> Vectors:
        """The embeddings of the corpus, to be kept and handed in again."""
        return self._vectors

    def save(self, path: str | Path) -> None:
        """Write the embeddings with the names of what they were made from, once they are complete.

        Args:
            path: The file to write.

        Raises:
            ArgumentTypeError: If the path is neither a string nor a path.
            IndexFileError: If the file cannot be written.
        """
        target = require_path("path", path)
        try:
            with tempfile.TemporaryDirectory(dir=target.parent) as folder:  # so that nobody reads half a file
                complete = Path(folder) / target.name
                with complete.open("wb") as file:
                    np.savez(file, vectors=self._vectors, made_from=np.array(_made_from(self._corpus, self._encoder)))
                complete.replace(target)
        except OSError as error:
            raise IndexFileError(f"the embeddings cannot be written to {target}: {error}") from error

    @classmethod
    def load(cls, path: str | Path, corpus: Sequence[Passage], encoder: TextEncoder) -> "DenseRetriever":
        """Open a retriever over embeddings that ``save`` wrote.

        Args:
            path: The file to read.
            corpus: The passages that were embedded, in the same order.
            encoder: The encoder that embedded them.

        Returns:
            A retriever that answers like the saved one.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the embeddings are of another corpus, another order or another encoder.
            IndexFileError: If the file is missing or damaged.
        """
        source = require_path("path", path)
        require_items("corpus", corpus, Passage)
        require_instance("encoder", encoder, TextEncoder)
        try:
            with np.load(source) as kept:
                vectors, made_from = kept["vectors"], str(kept["made_from"])
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
            raise IndexFileError(f"no embeddings can be read from {source}: {error}") from error
        if made_from != _made_from(corpus, encoder):
            raise ArgumentValueError(f"the embeddings in {source} are of another corpus, order or encoder")
        return cls(corpus, encoder, vectors)

    def search(self, questions: Sequence[str], pool_size: int = POOL_SIZE) -> list[tuple[Passage, ...]]:
        """Return the closest passages of every question, closest first.

        Args:
            questions: The questions, at least one.
            pool_size: Passages to return for each.

        Returns:
            One pool per question; equal similarities stay in the order of the corpus.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If there is no question, one is blank, or the size is below 1.
            ModelCallError: If the encoder failed.
        """
        require_items("questions", questions, str)
        if not questions:
            raise ArgumentValueError("questions must hold at least one question")
        for question in questions:
            require_text("questions", question)
        require_count("pool_size", pool_size)
        queries = self._encoder.encode_queries(questions)
        if queries.shape != (len(questions), self._vectors.shape[1]):
            raise ArgumentValueError(
                f"vectors have {self._vectors.shape[1]} columns, the encoder {self._encoder.name} gave {queries.shape}"
            )
        if not np.isfinite(queries).all():
            raise ModelCallError(f"the encoder {self._encoder.name} gave numbers that are not finite")
        return [self._closest(query, pool_size) for query in queries]

    def _closest(self, query: Vectors, pool_size: int) -> tuple[Passage, ...]:
        order = np.argsort(-(self._vectors @ query), kind="stable")[:pool_size]
        return tuple(self._corpus[place] for place in order)


def _made_from(corpus: Sequence[Passage], encoder: TextEncoder) -> str:
    lines = [encoder.name, *([passage.passage_id, passage.title, passage.text] for passage in corpus)]
    return hashlib.sha256(json.dumps(lines).encode()).hexdigest()
