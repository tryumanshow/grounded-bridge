"""Inputs for the spec tests of relevance scores, pool diagnosis and significance."""

import re

import numpy as np


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def passage(name, text, title=""):
    from grounded_bridge.core.passages import Passage

    return Passage(passage_id=name, title=title, text=text)


def filler_pool(size):
    return [passage(f"p{i}", f"filler{i} padding{i}") for i in range(1, size + 1)]


def settings(pool_size=50, selection_size=5):
    from grounded_bridge.core.config import RerankSettings

    return RerankSettings(
        pool_size=pool_size,
        selection_size=selection_size,
        max_document_frequency=5,
        max_inserted=1,
        candidate_characters=200,
    )


class SharedWords:
    """Scores a passage by the words it shares with the query and keeps what it was asked."""

    name = "shared words of the spec"

    def __init__(self):
        self.asked = []

    def score(self, query, passages):
        self.asked += [(query, p.passage_id) for p in passages]
        return [float(len(words(query) & words(p.text))) for p in passages]


class FixedScores(SharedWords):
    """Gives every passage the score prepared for its name."""

    def __init__(self, scores):
        super().__init__()
        self.scores = scores

    def score(self, query, passages):
        self.asked += [(query, p.passage_id) for p in passages]
        return [self.scores[p.passage_id] for p in passages]


def overlap_of(shared):
    """Jaccard of ten question words and ten gold words that have ``shared`` words in common."""
    return shared / (20 - shared)


def diagnosis_case(name, golds, size=50, kind=""):
    """Build a question of ten words and its pool from (shared words, rank) of every gold passage.

    A rank of None leaves the gold passage out of the pool.
    """
    from grounded_bridge.evaluation.questions import BenchmarkQuestion

    asked = [f"{name}asks{i}" for i in range(10)]
    pool = [passage(f"{name}-{i}", f"filler{i} padding{i}") for i in range(1, size + 1)]
    gold_ids = []
    for number, (shared, rank) in enumerate(golds):
        other = [f"{name}gold{number}n{i}" for i in range(10 - shared)]
        gold = passage(f"{name}-gold{number}", " ".join(asked[:shared] + other))
        gold_ids.append(gold.passage_id)
        if rank is not None:
            pool[rank - 1] = gold
    question = BenchmarkQuestion(
        question_id=name,
        text=" ".join(asked),
        answers=("answer",),
        gold_ids=frozenset(gold_ids),
        kind=kind,
    )
    return question, pool


def diagnose(cases, **options):
    from grounded_bridge.evaluation.diagnosis import diagnose_pools

    return diagnose_pools([q for q, _ in cases], [pool for _, pool in cases], **options)


def paired_scores(z, count=400):
    """Two score lists whose mean difference lies ``z`` standard errors above zero."""
    noise = np.linspace(-1.0, 1.0, count)
    second = np.tile([0.0, 1.0], count // 2)
    first = second + noise + z * noise.std() / np.sqrt(count)
    return first.tolist(), second.tolist()
