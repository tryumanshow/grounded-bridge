"""The causal probe: tell a relevance model the bridge, or a like one of another question, and rank again."""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from grounded_bridge.baselines.relevance import order_by_scores, utility_scores
from grounded_bridge.core.checks import require_count, require_instance, require_items
from grounded_bridge.core.config import SELECTION_SIZE
from grounded_bridge.core.contracts import EntityTagger, RelevanceScorer
from grounded_bridge.core.errors import ArgumentValueError
from grounded_bridge.core.passages import Passage
from grounded_bridge.evaluation.diagnosis import HopPosition, hop_positions
from grounded_bridge.evaluation.questions import BenchmarkQuestion, require_pairs
from grounded_bridge.index.entities import normalize_entity, tag_all
from grounded_bridge.index.entity_index import EntityIndex

__all__ = ["ProbeArm", "ProbeResult", "control_bridges", "probe_bridges"]


@dataclass(frozen=True, slots=True)
class _Look:
    """What a control has in common with the bridges it stands for; lengths and frequencies from low to high."""

    number: int
    labels: Counter[str]
    characters: tuple[int, ...]
    rarity: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ProbeArm:
    """Where the passages of the last and the first step rank under one form of the query."""

    last_hop: HopPosition
    first_hop: HopPosition


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """The three forms of the query over the same questions.

    Attributes:
        questions: Number of questions that qualified.
        original: The question alone.
        oracle: The question and its annotated bridges.
        control: The question and the bridges of a like question.
    """

    questions: int
    original: ProbeArm
    oracle: ProbeArm
    control: ProbeArm


def control_bridges(
    questions: Sequence[BenchmarkQuestion], index: EntityIndex, tagger: EntityTagger
) -> list[tuple[str, ...]]:
    """Find for every question the bridges of the other question that are most like its own.

    Args:
        questions: At least two questions with bridges.
        index: Entities of the corpus, for how rare a bridge is.
        tagger: Tells the type of a bridge.

    Returns:
        The bridges of another question, closest in number, entity types, length and document frequency; never the
        same words as the own ones.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If a question has no bridge, or no other question has different ones.
    """
    require_items("questions", questions, BenchmarkQuestion)
    require_instance("index", index, EntityIndex)
    require_instance("tagger", tagger, EntityTagger)
    if len(questions) < 2 or not all(question.bridges for question in questions):
        raise ArgumentValueError("questions must hold at least two, each with a bridge")
    looks = _describe([question.bridges for question in questions], index, tagger)
    controls = []
    for question, look in zip(questions, looks, strict=True):
        own = {normalize_entity(bridge) for bridge in question.bridges}
        others = [
            (_distance(look, other_look), place)
            for place, (other, other_look) in enumerate(zip(questions, looks, strict=True))
            if own.isdisjoint(map(normalize_entity, other.bridges))
        ]
        if not others:
            raise ArgumentValueError(f"questions hold none with other bridges than {question.question_id}")
        controls.append(questions[min(others)[1]].bridges)
    return controls


def probe_bridges(
    questions: Sequence[BenchmarkQuestion],
    pools: Sequence[Sequence[Passage]],
    scorer: RelevanceScorer,
    index: EntityIndex,
    tagger: EntityTagger,
    selection_size: int = SELECTION_SIZE,
) -> ProbeResult:
    """Score each pool three times and compare where the gold of the last and the first step lands.

    Args:
        questions: The questions; those count that have two steps, a bridge, and the passage of the last step in
            the pool.
        pools: The pool of every question in the order of the retriever.
        scorer: The relevance model.
        index: Entities of the corpus.
        tagger: Tells the type of a bridge.
        selection_size: Number of first passages.

    Returns:
        The positions under the three queries.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the two differ in length or fewer than two questions qualify.
        ModelCallError: If a model failed.
    """
    require_pairs(questions, pools)
    require_instance("scorer", scorer, RelevanceScorer)
    require_count("selection_size", selection_size)
    qualified = [(asked, pool) for asked, pool in zip(questions, pools, strict=True) if _qualifies(asked, pool)]
    if len(qualified) < 2:
        raise ArgumentValueError(f"questions hold {len(qualified)} that qualify for the probe, but it takes two")
    asked = [question for question, _ in qualified]
    told: dict[str, list[tuple[str, ...]]] = {
        "original": [() for _ in asked],
        "oracle": [question.bridges for question in asked],
        "control": control_bridges(asked, index, tagger),
    }
    arms = {}
    for arm, bridges in told.items():
        ranked = [
            order_by_scores(pool, utility_scores(scorer, question.text, added, pool))
            for (question, pool), added in zip(qualified, bridges, strict=True)
        ]
        first, last = hop_positions(asked, ranked, selection_size)
        arms[arm] = ProbeArm(last, first)
    return ProbeResult(len(asked), arms["original"], arms["oracle"], arms["control"])


def _qualifies(question: BenchmarkQuestion, pool: Sequence[Passage]) -> bool:
    if not question.bridges or question.hops[0].gold_id is None:
        return False
    return question.hops[-1].gold_id in {passage.passage_id for passage in question.under_gold_names(pool)}


def _describe(bridges: Sequence[Sequence[str]], index: EntityIndex, tagger: EntityTagger) -> list[_Look]:
    names = list(dict.fromkeys(name for group in bridges for name in group))
    labels = {
        name: mentions[0].label if mentions else ""
        for name, mentions in zip(names, tag_all(tagger, names), strict=True)
    }
    return [
        _Look(
            number=len(group),
            labels=Counter(labels[name] for name in group),
            characters=tuple(sorted(map(len, group))),
            rarity=tuple(sorted(math.log1p(index.document_frequency(name)) for name in group)),
        )
        for group in bridges
    ]


def _distance(own: _Look, other: _Look) -> tuple[int, int, float, float]:
    return (
        abs(own.number - other.number),
        ((own.labels - other.labels) + (other.labels - own.labels)).total(),
        _apart(own.characters, other.characters),
        _apart(own.rarity, other.rarity),
    )


def _apart(own: Sequence[float], other: Sequence[float]) -> float:
    return sum(abs(mine - theirs) for mine, theirs in zip_longest(own, other, fillvalue=0))
