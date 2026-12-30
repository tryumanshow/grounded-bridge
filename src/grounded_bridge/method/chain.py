"""The reasoning chain a model emits in one call, and what it cites."""

import re
from dataclasses import dataclass
from typing import Final

from grounded_bridge.core.checks import require_count, require_instance, require_items
from grounded_bridge.core.config import SHOWN_CHARACTERS
from grounded_bridge.core.errors import ModelReplyError
from grounded_bridge.prompts.selection_prompts import candidate_numbers, read_selected

__all__ = ["BridgeChain", "parse_chain"]

# Paper §4.2 and Appendix F.1: a hop cites its passage as `[8]`. Our choice: `[8, 12]` names two.
_CITATION: Final = re.compile(r"\[\s*(\d{1,9}(?:\s*,\s*\d{1,9})*)\s*\]")
# Our choice: the mark `h1: [8] ->` is no part of what the hop says.
_HOP_MARK: Final = re.compile(r"^\s*(?:h(?:op)?\s*\d+\s*[:.])?\s*(?:\[[\d\s,]*\][\s,]*)*(?:->|\u2192)?", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class BridgeChain:
    """A chain of hops, each citing the candidate it was read from.

    Attributes:
        hops: The hops as the model wrote them, such as ``h1: [8] -> designer = Ralph Rapson``.
        selected: The candidate numbers the model proposed directly.
    """

    hops: tuple[str, ...]
    selected: tuple[int, ...]

    def __post_init__(self) -> None:
        """Refuse hops that are not text and a proposal that is not numbers.

        Raises:
            ArgumentTypeError: If a field is of the wrong type.
        """
        require_items("hops", self.hops, str)
        require_items("selected", self.selected, int)

    def cited_numbers(self, pool_size: int) -> tuple[int, ...]:
        """Return the numbers cited anywhere in the chain, in its order, each once.

        Args:
            pool_size: Number of candidates; other numbers are dropped.

        Returns:
            Numbers from 1 to ``pool_size``.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the pool is empty.
        """
        require_count("pool_size", pool_size)
        cited = [int(number) for hop in self.hops for found in _CITATION.findall(hop) for number in found.split(",")]
        return candidate_numbers(cited, pool_size)

    def base_numbers(self, pool_size: int, selection_size: int) -> tuple[int, ...]:
        """Return the base set: the cited numbers, or the first proposed ones if the chain cites none.

        Args:
            pool_size: Number of candidates; other numbers are dropped.
            selection_size: Most numbers to take from the proposal.

        Returns:
            Numbers from 1 to ``pool_size``; empty if the model neither cited nor proposed a candidate.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the pool is empty or the selection has no place.
        """
        require_count("selection_size", selection_size)
        return self.cited_numbers(pool_size) or candidate_numbers(self.selected, pool_size)[:selection_size]

    def statements(self) -> tuple[str, ...]:
        """Return the words of every hop without its number and citation mark, blank hops left out."""
        statements = (_HOP_MARK.sub("", hop).strip() for hop in self.hops)
        return tuple(statement for statement in statements if statement)


def parse_chain(reply: str) -> BridgeChain:
    """Read the JSON reply of the bridge prompt.

    Args:
        reply: The text of the reply.

    Returns:
        The chain and the proposal.

    Raises:
        ArgumentTypeError: If the reply is not a string.
        ModelReplyError: If the reply is not JSON with a list of strings ``chain`` and a list of numbers ``selected``.
    """
    require_instance("reply", reply, str)
    content, selected = read_selected(reply)
    hops = content.get("chain")
    if not isinstance(hops, list) or any(not isinstance(hop, str) for hop in hops):
        raise ModelReplyError(f"the reply has no list of texts `chain`: {reply[:SHOWN_CHARACTERS]!r}")
    return BridgeChain(tuple(hops), selected)
