"""Stage 2 and the final selection: hash lookups only, no language model and no graph."""

from collections.abc import Collection, Sequence
from itertools import islice

from grounded_bridge.core.checks import (
    require_count,
    require_instance,
    require_items,
    require_members,
    require_optional_count,
)
from grounded_bridge.core.passages import Passage
from grounded_bridge.index.entity_index import EntityIndex

__all__ = ["fill_selection", "gate_bridges", "grounded_passages"]


def gate_bridges(entities: Collection[str], index: EntityIndex, max_document_frequency: int | None) -> frozenset[str]:
    """Keep the entities that occur in the corpus, but in few passages (the specificity gate).

    Args:
        entities: Entities of the chain.
        index: Entities of the whole corpus.
        max_document_frequency: Largest document frequency; 0 keeps nothing, None removes the bound.

    Returns:
        The entities whose document frequency is at least 1 and at most the bound.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the bound is negative.
    """
    require_members("entities", entities, str)
    require_instance("index", index, EntityIndex)
    require_optional_count("max_document_frequency", max_document_frequency, minimum=0)
    bound = len(index) if max_document_frequency is None else max_document_frequency
    return frozenset(entity for entity in entities if 1 <= index.document_frequency(entity) <= bound)


def grounded_passages(
    pool: Sequence[Passage], base: Collection[Passage], bridges: Collection[str], index: EntityIndex, max_inserted: int
) -> tuple[Passage, ...]:
    """Find the first passages of the pool, outside the base set, that hold a gated bridge.

    Args:
        pool: Candidates in the order of the retriever.
        base: Passages that are chosen already.
        bridges: Entities that passed the gate.
        index: Entities of the whole corpus.
        max_inserted: Most passages to return.

    Returns:
        Passages in the order of the retriever.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If ``max_inserted`` is negative, or the index does not hold a passage of the pool.
    """
    require_items("pool", pool, Passage)
    require_members("base", base, Passage)
    require_members("bridges", bridges, str)
    require_instance("index", index, EntityIndex)
    require_count("max_inserted", max_inserted, minimum=0)
    taken = {passage.passage_id for passage in base}
    wanted = frozenset(bridges)
    holding = (
        passage
        for passage in pool
        if passage.passage_id not in taken and not wanted.isdisjoint(index.entities_of(passage.passage_id))
    )
    return tuple(islice(holding, max_inserted))


def fill_selection(chosen: Sequence[Passage], pool: Sequence[Passage], selection_size: int) -> tuple[Passage, ...]:
    """Cut the chosen passages to the size of the selection, or fill it up in the order of the retriever.

    Args:
        chosen: Passages in reading order; one that comes twice counts once, at its first place.
        pool: Candidates in the order of the retriever.
        selection_size: Passages to return.

    Returns:
        ``selection_size`` different passages, or the whole pool if it is smaller.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the size is below 1.
    """
    require_items("chosen", chosen, Passage)
    require_items("pool", pool, Passage)
    require_count("selection_size", selection_size)
    in_order = {passage.passage_id: passage for passage in (*chosen, *pool)}
    return tuple(in_order.values())[:selection_size]
