"""Passages and the ordered pools that rerankers read."""

from collections.abc import Sequence
from dataclasses import dataclass

from grounded_bridge.core.checks import require_count, require_instance, require_items, require_text
from grounded_bridge.core.errors import ArgumentValueError

__all__ = ["Passage", "check_pool"]


@dataclass(frozen=True, slots=True)
class Passage:
    """One passage of a corpus.

    Attributes:
        passage_id: Name of the passage, unique in its corpus.
        title: Title of the document it is from; may be empty.
        text: The text itself.
    """

    passage_id: str
    title: str
    text: str

    def __post_init__(self) -> None:
        """Refuse a passage without a name or text.

        Raises:
            ArgumentTypeError: If a field is not a string.
            ArgumentValueError: If the id or the text is blank.
        """
        require_text("passage_id", self.passage_id)
        require_instance("title", self.title, str)
        require_text("text", self.text)


def check_pool(pool: Sequence[Passage], pool_size: int) -> tuple[Passage, ...]:
    """Return the first candidates of a retriever, in its order.

    Args:
        pool: Candidates, best first.
        pool_size: Most candidates to keep.

    Returns:
        At most ``pool_size`` passages.

    Raises:
        ArgumentTypeError: If the pool is not a sequence of passages, or the size no whole number.
        ArgumentValueError: If the pool is empty or names a passage twice, or the size is below 1.
    """
    require_items("pool", pool, Passage)
    if not pool:
        raise ArgumentValueError("pool must hold at least one passage")
    require_count("pool_size", pool_size)
    require_distinct("pool", pool)
    return tuple(pool[:pool_size])


def require_pools(name: str, pools: Sequence[Sequence[Passage]]) -> None:
    """Refuse anything but a sequence of sequences of passages; for the modules of this package only.

    Args:
        name: Name of the argument for the message.
        pools: One sequence of passages per question.

    Raises:
        ArgumentTypeError: If one is something else.
    """
    require_items(name, pools, Sequence)
    for place, pool in enumerate(pools):
        require_items(f"{name}[{place}]", pool, Passage)


def require_distinct(name: str, passages: Sequence[Passage]) -> None:
    """Refuse passages that use one id twice; for the modules of this package only.

    Args:
        name: Name of the argument for the message.
        passages: The passages.

    Raises:
        ArgumentValueError: If an id occurs twice.
    """
    seen: set[str] = set()
    for passage in passages:
        if passage.passage_id in seen:
            raise ArgumentValueError(f"{name} holds the passage {passage.passage_id!r} twice")
        seen.add(passage.passage_id)
