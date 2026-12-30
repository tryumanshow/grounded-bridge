"""What the package asks of the models it is given, and what a reranker offers."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from grounded_bridge.core.checks import (
    require_count,
    require_instance,
    require_items,
    require_temperature,
    require_text,
)
from grounded_bridge.core.config import MAX_REPLY_TOKENS, TEMPERATURE
from grounded_bridge.core.errors import ArgumentValueError
from grounded_bridge.core.passages import Passage

__all__ = [
    "EntityTagger",
    "LanguageModel",
    "Mention",
    "ModelReply",
    "ModelRequest",
    "RelevanceScorer",
    "Reranker",
    "Selection",
    "TextEncoder",
    "TokenUsage",
    "Vectors",
]

type Vectors = NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Tokens that calls of a language model read and wrote.

    Attributes:
        input_tokens: Tokens read.
        output_tokens: Tokens written.
        calls: Number of calls.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def __post_init__(self) -> None:
        """Refuse counts that cannot be.

        Raises:
            ArgumentTypeError: If a field is not a whole number.
            ArgumentValueError: If a count is negative.
        """
        for name in ("input_tokens", "output_tokens", "calls"):
            require_count(name, getattr(self, name), minimum=0)

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        """Add up two usages."""
        return TokenUsage(
            self.input_tokens + other.input_tokens, self.output_tokens + other.output_tokens, self.calls + other.calls
        )


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """One question to a language model.

    Attributes:
        system: The system message.
        prompt: The user message.
        reply_schema: JSON schema that the reply must follow; None asks for plain text.
        examples: Earlier turns to show, each a user message and the answer to it.
        max_tokens: Most tokens that the reply may have.
        temperature: Sampling temperature, for models that take one.
    """

    system: str
    prompt: str
    reply_schema: Mapping[str, object] | None = None
    examples: tuple[tuple[str, str], ...] = ()
    max_tokens: int = MAX_REPLY_TOKENS
    temperature: float = TEMPERATURE

    def __post_init__(self) -> None:
        """Refuse a request that no model could answer.

        Raises:
            ArgumentTypeError: If a field is of the wrong type.
            ArgumentValueError: If a message is blank or a number out of range.
        """
        require_text("system", self.system)
        require_text("prompt", self.prompt)
        if self.reply_schema is not None:
            require_instance("reply_schema", self.reply_schema, Mapping)
        require_items("examples", self.examples, tuple)
        for turn in self.examples:
            require_items("examples", turn, str)
            if len(turn) != 2:
                raise ArgumentValueError(f"examples must hold pairs of a message and its answer, got {len(turn)} texts")
        require_count("max_tokens", self.max_tokens)
        require_temperature("temperature", self.temperature)


@dataclass(frozen=True, slots=True)
class ModelReply:
    """The text a model answered with, and what it cost."""

    text: str
    usage: TokenUsage

    def __post_init__(self) -> None:
        """Refuse parts of the wrong type.

        Raises:
            ArgumentTypeError: If a field is of the wrong type.
        """
        require_instance("text", self.text, str)
        require_instance("usage", self.usage, TokenUsage)


@dataclass(frozen=True, slots=True)
class Mention:
    """A named entity as a tagger found it.

    Attributes:
        text: The words of the mention.
        label: Its type, in the names of OntoNotes, for example ``PERSON``.
    """

    text: str
    label: str

    def __post_init__(self) -> None:
        """Refuse parts of the wrong type.

        Raises:
            ArgumentTypeError: If a field is not a string.
        """
        require_instance("text", self.text, str)
        require_instance("label", self.label, str)


@dataclass(frozen=True, slots=True)
class Selection:
    """The passages a reranker chose for the reader, best first, and what choosing them cost."""

    passages: tuple[Passage, ...]
    usage: TokenUsage


@runtime_checkable
class LanguageModel(Protocol):
    """A model that answers a request with text."""

    @property
    def name(self) -> str:
        """Name of the model, as recorded with results."""
        ...

    def complete(self, request: ModelRequest) -> ModelReply:
        """Answer one request.

        Args:
            request: The messages and the form of the reply.

        Returns:
            The complete reply.

        Raises:
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the reply was cut off or empty.
        """
        ...


@runtime_checkable
class EntityTagger(Protocol):
    """A named-entity tagger."""

    @property
    def name(self) -> str:
        """Name of the tagger with its version. It has to change whenever the tagger finds other entities, since a saved
        index is refused only if this name differs.
        """
        ...

    def tag(self, texts: Sequence[str]) -> list[list[Mention]]:
        """Find the entities of texts.

        Args:
            texts: The texts, at least one.

        Returns:
            The mentions of every text, in the order they occur.

        Raises:
            ModelCallError: If the tagger failed.
        """
        ...


@runtime_checkable
class RelevanceScorer(Protocol):
    """A model that scores how relevant a passage is to a query, one pair at a time."""

    @property
    def name(self) -> str:
        """Name of the model, as recorded with results."""
        ...

    def score(self, query: str, passages: Sequence[Passage]) -> list[float]:
        """Score passages against one query.

        Args:
            query: The query.
            passages: The passages, at least one.

        Returns:
            One score per passage, higher is more relevant.

        Raises:
            ModelCallError: If the model failed.
        """
        ...


@runtime_checkable
class TextEncoder(Protocol):
    """An embedding model with one space for queries and passages."""

    @property
    def name(self) -> str:
        """Name of the encoder; vectors of another one are not comparable."""
        ...

    def encode_queries(self, queries: Sequence[str]) -> Vectors:
        """Embed queries, one row of length 1 per query.

        Raises:
            ModelCallError: If the encoder failed.
        """
        ...

    def encode_passages(self, passages: Sequence[Passage]) -> Vectors:
        """Embed passages, one row of length 1 per passage.

        Raises:
            ModelCallError: If the encoder failed.
        """
        ...


@runtime_checkable
class Reranker(Protocol):
    """Chooses passages for the reader from the pool of any retriever."""

    @property
    def name(self) -> str:
        """Name of the method, as recorded with results."""
        ...

    def rerank(self, query: str, pool: Sequence[Passage]) -> Selection:
        """Choose passages from a pool without adding to it.

        Args:
            query: The question.
            pool: Candidates in the order of the retriever.

        Returns:
            The chosen passages in reading order.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the query is blank, or the pool empty or with a passage twice.
            ModelCallError: If a model failed, refused, or could not be reached.
            ModelReplyError: If a model did not answer in the asked form.
        """
        ...
