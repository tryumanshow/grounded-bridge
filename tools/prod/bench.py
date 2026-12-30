"""Time what the package adds to one model call: choosing 5 of 50 passages, and building the index they need.

The model and the tagger are stand-ins that answer at once, so the times are those of this code alone.

Usage: python tools/prod/bench.py
"""

import json
import statistics
import time

from grounded_bridge import EntityIndex, GroundedBridgeReranker, Passage
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

CORPUS_SIZE = 20_000
POOL_SIZE = 50
QUESTIONS = 500
# No target in the paper: far below the second or more that the model call itself takes.
TARGET_P95_MS = 50.0


def make_corpus() -> tuple[list[Passage], PhraseTagger]:
    """Passages of about 80 words that name two people each, and a tagger that knows the people."""
    names = [f"Person{number} Quill" for number in range(CORPUS_SIZE)]
    filler = "a sentence about nothing that is as long as those of the encyclopedia are " * 5
    corpus = [
        Passage(str(place), name, f"{name} was the teacher of {names[(place + 1) % CORPUS_SIZE]}. {filler}")
        for place, name in enumerate(names)
    ]
    return corpus, PhraseTagger(dict.fromkeys(names[:POOL_SIZE], "PERSON"))


def main() -> None:
    """Build, rerank, and report."""
    corpus, tagger = make_corpus()
    started = time.perf_counter()
    index = EntityIndex.build(corpus, tagger)
    index_seconds = time.perf_counter() - started
    model = ScriptedModel(lambda _: '{"chain": ["h1: [3] -> Person3 Quill"], "selected": [3]}')
    reranker = GroundedBridgeReranker(model, index, tagger)
    pool = corpus[:POOL_SIZE]
    times = []
    for _ in range(QUESTIONS):
        started = time.perf_counter()
        reranker.rerank("Who taught the pupil of Person2 Quill?", pool)
        times.append((time.perf_counter() - started) * 1000)
    p95 = statistics.quantiles(times, n=20)[-1]
    evidence = {"corpus": CORPUS_SIZE, "pool": POOL_SIZE, "questions": QUESTIONS, "index_seconds": index_seconds}
    evidence |= {"p50_ms": statistics.median(times), "p95_ms": p95, "target_missed": int(p95 > TARGET_P95_MS)}
    print("EVIDENCE " + json.dumps(evidence))


if __name__ == "__main__":
    main()
