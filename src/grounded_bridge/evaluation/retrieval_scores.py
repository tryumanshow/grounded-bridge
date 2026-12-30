"""Scores of a selection: recall, complete support, where lost gold went, and what grounding changed."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from grounded_bridge.core.checks import require_count, require_items, require_members
from grounded_bridge.core.config import POOL_SIZE, SELECTION_SIZE
from grounded_bridge.core.errors import ArgumentValueError
from grounded_bridge.core.passages import Passage, require_pools

__all__ = [
    "GoldAccount",
    "GroundingEffect",
    "account_for_gold",
    "complete_support",
    "grounding_effect",
    "mean_gold_found",
    "reachable_recall",
    "recall",
]


def recall(selected: Sequence[Passage], gold_ids: Collection[str]) -> float:
    """Return the fraction of the gold passages of a question that were selected.

    Args:
        selected: The passages given to the reader; five of them make this recall@5.
        gold_ids: Names of the gold passages.

    Returns:
        A number from 0 to 1.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no gold passage.
    """
    _require_gold(gold_ids)
    require_items("selected", selected, Passage)
    return len(_names(selected) & set(gold_ids)) / len(set(gold_ids))


def complete_support(selected: Sequence[Passage], gold_ids: Collection[str]) -> bool:
    """Tell whether every gold passage of a question was selected.

    Args:
        selected: The passages given to the reader.
        gold_ids: Names of the gold passages.

    Returns:
        True if none is missing.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no gold passage.
    """
    _require_gold(gold_ids)
    require_items("selected", selected, Passage)
    return set(gold_ids) <= _names(selected)


def reachable_recall(
    pool: Sequence[Passage],
    gold_ids: Collection[str],
    selection_size: int = SELECTION_SIZE,
    pool_size: int = POOL_SIZE,
) -> float:
    """Return the recall of the best selection that any reranker could make from a pool.

    Args:
        pool: Candidates in the order of the retriever.
        gold_ids: Names of the gold passages.
        selection_size: Passages that a selection may hold.
        pool_size: First passages of the pool that a reranker sees.

    Returns:
        A number from 0 to 1.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no gold passage or a size is below 1.
    """
    _require_gold(gold_ids)
    require_items("pool", pool, Passage)
    offered = _names(pool[: require_count("pool_size", pool_size)]) & set(gold_ids)
    return min(len(offered), require_count("selection_size", selection_size)) / len(set(gold_ids))


def mean_gold_found(selections: Sequence[Sequence[Passage]], gold_ids: Sequence[Collection[str]]) -> float:
    """Return how many gold passages a selection holds on average; the paper compares it before and after a reranker.

    Args:
        selections: The selection of every question.
        gold_ids: The gold passages of every question.

    Returns:
        The mean number.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no question, a question has no gold, or the two differ in length.
    """
    require_pools("selections", selections)
    require_items("gold_ids", gold_ids, Collection)
    if not selections or len(selections) != len(gold_ids):
        raise ArgumentValueError(
            f"gold_ids must hold one for each of {len(selections)} selections, got {len(gold_ids)}"
        )
    for wanted in gold_ids:
        _require_gold(wanted)
    found = [len(_names(selected) & set(wanted)) for selected, wanted in zip(selections, gold_ids, strict=True)]
    return sum(found) / len(found)


@dataclass(frozen=True, slots=True)
class GoldAccount:
    """Where the gold passages of many questions ended up, as fractions.

    Attributes:
        selected: Gold that was selected, of all gold.
        missed_outside_pool: Missed gold that was not in the pool, of the missed gold; 0 if none was missed.
        missed_in_pool: Missed gold that was in the pool, of the missed gold; 0 if none was missed.
        questions_all_in_pool: Questions whose every gold passage was in the pool, of all questions.
    """

    selected: float
    missed_outside_pool: float
    missed_in_pool: float
    questions_all_in_pool: float


def account_for_gold(
    selections: Sequence[Sequence[Passage]],
    pools: Sequence[Sequence[Passage]],
    gold_ids: Sequence[Collection[str]],
    pool_size: int = POOL_SIZE,
) -> GoldAccount:
    """Count every gold passage once: selected, outside the pool, or in the pool but dropped.

    Args:
        selections: The selection of every question.
        pools: The pool of every question.
        gold_ids: The gold passages of every question.
        pool_size: First passages of a pool that the reranker saw; gold after them counts as outside.

    Returns:
        The fractions.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no question, a question has no gold, the three differ in length, or the size
            is below 1.
    """
    require_pools("selections", selections)
    require_pools("pools", pools)
    require_items("gold_ids", gold_ids, Collection)
    require_count("pool_size", pool_size)
    if not selections or not len(selections) == len(pools) == len(gold_ids):
        raise ArgumentValueError(
            f"selections, pools and gold_ids must be as long as each other and not empty, got {len(selections)}, "
            f"{len(pools)} and {len(gold_ids)}"
        )
    gold = in_selection = missed_in_pool = complete_pools = 0
    for selected, pool, wanted in zip(selections, pools, gold_ids, strict=True):
        _require_gold(wanted)
        chosen, offered, asked = _names(selected), _names(pool[:pool_size]), set(wanted)
        gold += len(asked)
        in_selection += len(asked & chosen)
        missed_in_pool += len((asked & offered) - chosen)
        complete_pools += asked <= offered
    missed = gold - in_selection
    in_pool = missed_in_pool / missed if missed else 0.0
    outside = (missed - missed_in_pool) / missed if missed else 0.0
    return GoldAccount(in_selection / gold, outside, in_pool, complete_pools / len(selections))


@dataclass(frozen=True, slots=True)
class GroundingEffect:
    """What the second stage changed over many questions.

    Attributes:
        fires: Questions whose selection holds other passages; a new order alone does not count.
        gained: Questions with a gold passage more; one that also lost another counts in both.
        lost: Questions with a gold passage less.
        net_gold: Gold passages gained less those lost.
    """

    fires: int
    gained: int
    lost: int
    net_gold: int


def grounding_effect(
    before: Sequence[Sequence[Passage]], after: Sequence[Sequence[Passage]], gold_ids: Sequence[Collection[str]]
) -> GroundingEffect:
    """Compare the selections without and with grounding.

    Args:
        before: The selection of the first stage alone, for every question.
        after: The selection with the second stage.
        gold_ids: The gold passages of every question.

    Returns:
        The counts.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the three differ in length.
    """
    require_pools("before", before)
    require_pools("after", after)
    require_items("gold_ids", gold_ids, Collection)
    for wanted in gold_ids:
        require_members("gold_ids", wanted, str)
    if not len(before) == len(after) == len(gold_ids):
        raise ArgumentValueError(
            f"before, after and gold_ids must be as long as each other, got {len(before)}, {len(after)} and "
            f"{len(gold_ids)}"
        )
    fires = gained = lost = net_gold = 0
    for first, second, wanted in zip(before, after, gold_ids, strict=True):
        without, with_it, asked = _names(first), _names(second), set(wanted)
        fires += without != with_it
        new, gone = asked & (with_it - without), asked & (without - with_it)
        gained += bool(new)
        lost += bool(gone)
        net_gold += len(new) - len(gone)
    return GroundingEffect(fires, gained, lost, net_gold)


def _names(passages: Sequence[Passage]) -> set[str]:
    return {passage.passage_id for passage in passages}


def _require_gold(gold_ids: Collection[str]) -> None:
    require_members("gold_ids", gold_ids, str)
    if not gold_ids:
        raise ArgumentValueError("gold_ids must hold at least one passage")
