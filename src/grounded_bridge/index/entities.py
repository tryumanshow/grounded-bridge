"""Which mentions count as entities, and the form in which they are compared."""

import re
from collections.abc import Sequence
from typing import Final

from grounded_bridge.core.checks import require_instance, require_items
from grounded_bridge.core.config import ENTITY_TYPES, MIN_ENTITY_CHARACTERS
from grounded_bridge.core.contracts import EntityTagger, Mention
from grounded_bridge.core.errors import ModelCallError

__all__ = ["keep_entities", "normalize_entity"]

_MONTHS: Final = "january|february|march|april|may|june|july|august|september|october|november|december"
# Our choice: the paper drops dates without a pattern; digits with separators and months count as one.
_DATE_PATTERN: Final = re.compile(rf"\d[\d\s,./-]*|[\d\s,./-]*(?:{_MONTHS})[\d\s,./-]*")


def normalize_entity(text: str) -> str:
    """Return the form in which entities of a chain and of the corpus are compared.

    Args:
        text: The words of a mention.

    Returns:
        Lowercase text with single spaces; no linking and no coreference.

    Raises:
        ArgumentTypeError: If the text is not a string.
    """
    require_instance("text", text, str)
    return " ".join(text.lower().split())


def tag_all(tagger: EntityTagger, texts: Sequence[str]) -> Sequence[Sequence[Mention]]:
    """Return what a tagger finds, one answer for each text; for the modules of this package only.

    Args:
        tagger: Finds the names.
        texts: What it reads.

    Returns:
        The mentions of every text, in their order.

    Raises:
        ModelCallError: If the tagger failed or left out an answer.
    """
    mentions = tagger.tag(texts)
    if len(mentions) != len(texts):
        raise ModelCallError(f"the tagger {tagger.name} read {len(texts)} texts and answered for {len(mentions)}")
    return mentions


def keep_entities(mentions: Sequence[Mention]) -> frozenset[str]:
    """Return the normalized entities of the ten types that are long enough and no dates.

    Args:
        mentions: What a tagger found.

    Returns:
        Each entity once.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
    """
    require_items("mentions", mentions, Mention)
    found = {normalize_entity(mention.text) for mention in mentions if mention.label in ENTITY_TYPES}
    return frozenset(
        entity for entity in found if len(entity) >= MIN_ENTITY_CHARACTERS and not _DATE_PATTERN.fullmatch(entity)
    )
