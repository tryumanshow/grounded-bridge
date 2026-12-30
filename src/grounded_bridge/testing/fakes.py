"""Stand-ins that need no network and no model, for tests and examples."""

import re
import zlib
from collections.abc import Callable, Mapping, Sequence
from typing import Final

import numpy as np

from grounded_bridge.core.checks import require_instance, require_items
from grounded_bridge.core.contracts import Mention, ModelReply, ModelRequest, TokenUsage, Vectors
from grounded_bridge.core.errors import ModelCallError
from grounded_bridge.core.passages import Passage

__all__ = ["PhraseTagger", "ScriptedModel", "WordEncoder", "WordScorer"]

# Enough that two words of a test hardly ever share a place.
_DIMENSIONS: Final = 1024


class ScriptedModel:
    """Answers with prepared texts and keeps what it was asked.

    Attributes:
        requests: Every request so far, in order.
    """

    def __init__(self, replies: Sequence[str] | Callable[[ModelRequest], str], name: str = "scripted") -> None:
        """Prepare the answers.

        Args:
            replies: Texts to give one after the other, or a function that answers a request.
            name: Name of the model.
        """
        if not callable(replies):
            require_items("replies", replies, str)
        require_instance("name", name, str)
        self._replies = replies if callable(replies) else iter(list(replies))
        self._name = name
        self.requests: list[ModelRequest] = []

    @property
    def name(self) -> str:
        """Name of the model."""
        return self._name

    def complete(self, request: ModelRequest) -> ModelReply:
        """Give the next answer; it costs one token per word read and written, and one call.

        Args:
            request: The request.

        Returns:
            The answer.

        Raises:
            ModelCallError: If the prepared answers have run out.
        """
        require_instance("request", request, ModelRequest)
        self.requests.append(request)
        if callable(self._replies):
            text = self._replies(request)
        else:
            answer = next(self._replies, None)
            if answer is None:
                raise ModelCallError(f"{self._name} has no answer left")
            text = answer
        return ModelReply(text, TokenUsage(len(request.prompt.split()), len(text.split()), 1))


class PhraseTagger:
    """Finds the phrases it was told, wherever they occur as whole words, whatever their case."""

    def __init__(self, labels: Mapping[str, str], name: str = "phrases") -> None:
        """Take the phrases.

        Args:
            labels: The type of every phrase, such as ``{"Shirley Temple": "PERSON"}``.
            name: Name of the tagger.
        """
        require_instance("labels", labels, Mapping)
        require_items("labels", (*labels.keys(), *labels.values()), str)
        require_instance("name", name, str)
        self._labels = {phrase.lower(): label for phrase, label in labels.items()}
        longest_first = sorted(self._labels, key=len, reverse=True)
        self._pattern = re.compile(rf"\b(?:{'|'.join(map(re.escape, longest_first))})(?!\w)", re.IGNORECASE)
        self._name = name

    @property
    def name(self) -> str:
        """Name of the tagger."""
        return self._name

    def tag(self, texts: Sequence[str]) -> list[list[Mention]]:
        """Find the phrases of texts.

        Args:
            texts: The texts.

        Returns:
            The mentions of every text, in the order they occur, as they are written there.
        """
        require_items("texts", texts, str)
        if not self._labels:
            return [[] for _ in texts]
        return [
            [Mention(found.group(), self._labels[found.group().lower()]) for found in self._pattern.finditer(text)]
            for text in texts
        ]


class WordScorer:
    """Scores a passage by the number of different words it shares with the query."""

    @property
    def name(self) -> str:
        """``shared words``."""
        return "shared words"

    def score(self, query: str, passages: Sequence[Passage]) -> list[float]:
        """Count the shared words of title and text.

        Args:
            query: The query.
            passages: The passages.

        Returns:
            One count per passage.
        """
        require_instance("query", query, str)
        require_items("passages", passages, Passage)
        asked = _words(query)
        return [float(len(asked & _words(f"{passage.title} {passage.text}"))) for passage in passages]


class WordEncoder:
    """Embeds texts so that those that share words are close; a text without words gets a fixed row."""

    @property
    def name(self) -> str:
        """``hashed words``."""
        return "hashed words"

    def encode_queries(self, queries: Sequence[str]) -> Vectors:
        """Embed queries, one row of length 1 per query.

        Args:
            queries: The queries.

        Returns:
            The rows.
        """
        require_items("queries", queries, str)
        return _embed(queries)

    def encode_passages(self, passages: Sequence[Passage]) -> Vectors:
        """Embed the title and text of passages, one row of length 1 per passage.

        Args:
            passages: The passages.

        Returns:
            The rows.
        """
        require_items("passages", passages, Passage)
        return _embed([f"{passage.title} {passage.text}" for passage in passages])


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _embed(texts: Sequence[str]) -> Vectors:
    rows = np.zeros((len(texts), _DIMENSIONS), dtype=np.float32)
    for row, text in zip(rows, texts, strict=True):
        for word in _words(text) or {""}:
            row[zlib.crc32(word.encode()) % _DIMENSIONS] += 1
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)
