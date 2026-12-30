"""Why relevance misses the bridge: how deep gold sits in a pool, and how that goes with the words it shares."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean, median
from typing import Final

from grounded_bridge.core.checks import require_count, require_instance
from grounded_bridge.core.config import POOL_SIZE, SELECTION_SIZE
from grounded_bridge.core.errors import ArgumentValueError
from grounded_bridge.core.passages import Passage
from grounded_bridge.evaluation.questions import BenchmarkQuestion, require_pairs
from grounded_bridge.evaluation.retrieval_scores import recall

__all__ = ["HopPosition", "PoolDiagnosis", "diagnose_pools", "hop_positions", "lexical_overlap"]

# Paper §3: content words have at least 3 characters.
_MIN_WORD_CHARACTERS: Final = 3
# A spread this small is the rounding of equal numbers.
_NO_SPREAD: Final = 1e-12
# Authors' code: the paper prints no stopword list; its numbers were made with this one.
_STOPWORDS: Final = frozenset(
    re.findall(
        r"[a-z]+",
        """
the a an of to in on at and or for with by from as is are was were be been being this that these those it its his
her their they them he she who whom which what when where how why does do did has have had will would can could may
might not no
""",
    )
)


def lexical_overlap(question: str, passage: str) -> float:
    """Return the Jaccard similarity of the content words of a question and a passage.

    Args:
        question: The question.
        passage: The passage.

    Returns:
        Shared words over all words, both in lowercase, without stopwords and words under three characters; 0 if
        neither has a content word.

    Raises:
        ArgumentTypeError: If an argument is not a string.
    """
    require_instance("question", question, str)
    require_instance("passage", passage, str)
    asked, told = _content_words(question), _content_words(passage)
    return len(asked & told) / len(asked | told) if asked | told else 0.0


@dataclass(frozen=True, slots=True)
class PoolDiagnosis:
    """How the gold passages of many questions sit in their pools.

    Attributes:
        selection_gap: Mean recall of the whole pool less mean recall of its first passages.
        ranked_below: Gold in the pool but below the first passages, of the gold in the pool.
        overlap_rank_correlation: Pearson correlation of lexical overlap and rank over the gold in the pools; 0 if
            either does not vary.
        low_overlap_median_rank: Median rank of the third of the gold with the least overlap; gold that ties with the
            last of them counts too.
        high_overlap_median_rank: The same for the third with the most overlap.
    """

    selection_gap: float
    ranked_below: float
    overlap_rank_correlation: float
    low_overlap_median_rank: float
    high_overlap_median_rank: float


def diagnose_pools(
    questions: Sequence[BenchmarkQuestion], pools: Sequence[Sequence[Passage]], selection_size: int = SELECTION_SIZE
) -> PoolDiagnosis:
    """Measure the three signs of a selection failure that need no model.

    Args:
        questions: The questions.
        pools: The pool of every question in the order of the retriever; its first 50
            passages count, and a rank is a position among them from 1.
        selection_size: Number of first passages.

    Returns:
        The measurements.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If there is no question, the two differ in length, or no gold is in any pool.
    """
    require_pairs(questions, pools)
    require_count("selection_size", selection_size)
    pools = [question.under_gold_names(pool) for question, pool in zip(questions, pools, strict=True)]
    gold = sorted(
        (lexical_overlap(question.text, f"{passage.title} {passage.text}"), rank)
        for question, pool in zip(questions, pools, strict=True)
        for rank, passage in enumerate(pool[:POOL_SIZE], start=1)
        if passage.passage_id in question.gold_ids
    )
    if not gold:
        raise ArgumentValueError("pools hold no gold passage")
    overlaps, ranks = [overlap for overlap, _ in gold], [rank for _, rank in gold]
    # Our choice: the paper names no edges; the groups are the lowest and the highest third, ties included.
    third = max(1, len(gold) // 3)
    gaps = [
        recall(pool[:POOL_SIZE], question.gold_ids) - recall(pool[:selection_size], question.gold_ids)
        for question, pool in zip(questions, pools, strict=True)
    ]
    return PoolDiagnosis(
        selection_gap=fmean(gaps),
        ranked_below=sum(rank > selection_size for rank in ranks) / len(ranks),
        overlap_rank_correlation=_pearson(overlaps, ranks),
        low_overlap_median_rank=median(rank for overlap, rank in gold if overlap <= overlaps[third - 1]),
        high_overlap_median_rank=median(rank for overlap, rank in gold if overlap >= overlaps[-third]),
    )


@dataclass(frozen=True, slots=True)
class HopPosition:
    """Where the gold passage of one step sits over many questions.

    Attributes:
        top_rate: Questions whose passage is among the first passages, of all questions with this annotation.
        median_rank: Median rank among the questions whose passage is in the pool; None if it never is.
    """

    top_rate: float
    median_rank: float | None


def hop_positions(
    questions: Sequence[BenchmarkQuestion], pools: Sequence[Sequence[Passage]], selection_size: int = SELECTION_SIZE
) -> tuple[HopPosition, HopPosition]:
    """Compare the passage of the first step with that of the last.

    Args:
        questions: The questions; those without at least two steps with a passage are left out.
        pools: The pool of every question in the order of the retriever; its first 50 passages count.
        selection_size: Number of first passages.

    Returns:
        The first step, then the last.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the two differ in length or no question has two steps.
    """
    require_pairs(questions, pools)
    require_count("selection_size", selection_size)
    first, last = [], []
    for question, pool in zip(questions, pools, strict=True):
        if len(question.hops) < 2 or question.hops[0].gold_id is None or question.hops[-1].gold_id is None:
            continue
        named = question.under_gold_names(pool[:POOL_SIZE])
        ranks = {passage.passage_id: rank for rank, passage in enumerate(named, start=1)}
        first.append(ranks.get(question.hops[0].gold_id))
        last.append(ranks.get(question.hops[-1].gold_id))
    if not first:
        raise ArgumentValueError("questions hold none with two steps that name their passages")
    return _position(first, selection_size), _position(last, selection_size)


def _content_words(text: str) -> set[str]:
    words = re.findall(r"[^\W_]+", text.lower())
    return {word for word in words if len(word) >= _MIN_WORD_CHARACTERS and word not in _STOPWORDS}


def _pearson(first: Sequence[float], second: Sequence[float]) -> float:
    mean_one, mean_other = fmean(first), fmean(second)
    centred = [(one - mean_one, other - mean_other) for one, other in zip(first, second, strict=True)]
    spread = math.sqrt(sum(one * one for one, _ in centred)) * math.sqrt(sum(other * other for _, other in centred))
    return sum(one * other for one, other in centred) / spread if spread > _NO_SPREAD else 0.0


def _position(ranks: Sequence[int | None], selection_size: int) -> HopPosition:
    in_pool = [rank for rank in ranks if rank is not None]
    top_rate = sum(rank <= selection_size for rank in in_pool) / len(ranks)
    return HopPosition(top_rate, float(median(in_pool)) if in_pool else None)
