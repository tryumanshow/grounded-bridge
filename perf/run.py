"""Load for the profiler: read the entities of a small corpus, then rerank questions of MuSiQue from their pools.

PERF_MODEL chooses the model: `fake` answers at once with a fixed chain, `claude` asks the Claude API, and
`claude-code` the command line of your own subscription, for personal research only.

Usage: PERF_MODEL=fake python perf/run.py ../data/musique.json
"""

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from grounded_bridge import EntityIndex, GroundedBridgeReranker
from grounded_bridge.adapters.claude_code_model import ClaudeCodeModel
from grounded_bridge.adapters.claude_model import ClaudeModel
from grounded_bridge.adapters.spacy_tagger import SpacyTagger
from grounded_bridge.core.contracts import LanguageModel, Mention, ModelReply, ModelRequest
from grounded_bridge.evaluation.questions import load_pools, load_wikipedia_benchmark
from grounded_bridge.testing.fakes import ScriptedModel

QUESTIONS = 20
MODEL_NAME = "claude-haiku-5-5"
FIXED_REPLY = '{"chain": ["h1: [1] -> the city is Rome", "h2: [2] -> Leonardo da Vinci"], "selected": [1, 2]}'


class Spans:
    """Adds up the time spent in the parts that this package waits for."""

    def __init__(self) -> None:
        """Start with nothing."""
        self.found: dict[str, dict[str, float]] = defaultdict(lambda: {"total_ms": 0.0, "count": 0})

    def add(self, name: str, started: float) -> None:
        """Count one stretch that began at `started`."""
        self.found[name]["total_ms"] += (time.perf_counter() - started) * 1000
        self.found[name]["count"] += 1


class TimedModel:
    """A model whose calls are timed."""

    def __init__(self, model: LanguageModel, spans: Spans) -> None:
        """Wrap a model."""
        self._model, self._spans = model, spans

    @property
    def name(self) -> str:
        """Name of the model."""
        return self._model.name

    def complete(self, request: ModelRequest) -> ModelReply:
        """Ask and time it."""
        started = time.perf_counter()
        reply = self._model.complete(request)
        self._spans.add("model", started)
        return reply


class TimedTagger:
    """The tagger of the package, timed."""

    def __init__(self, spans: Spans) -> None:
        """Load the tagger."""
        self._tagger, self._spans = SpacyTagger(), spans

    @property
    def name(self) -> str:
        """Name of the tagger."""
        return self._tagger.name

    def tag(self, texts: Sequence[str]) -> list[list[Mention]]:
        """Tag and time it."""
        started = time.perf_counter()
        found = self._tagger.tag(texts)
        self._spans.add("tagger", started)
        return found


def open_model() -> LanguageModel:
    """Set up the model that PERF_MODEL names."""
    chosen = os.environ.get("PERF_MODEL", "fake")
    if chosen == "fake":
        return ScriptedModel(lambda _: FIXED_REPLY)
    return ClaudeCodeModel(MODEL_NAME) if chosen == "claude-code" else ClaudeModel(MODEL_NAME)


def main() -> None:
    """Run the load and print where the time went and a digest of what was selected."""
    file = Path(sys.argv[1])
    benchmark = load_wikipedia_benchmark(file, file.with_name(f"{file.stem}_corpus.json"))
    kept = load_pools(file.with_name(f"{file.stem}_pools.json"), benchmark.corpus)
    questions = benchmark.questions[:QUESTIONS]
    pools = [kept[question.question_id] for question in questions]
    corpus = list({passage.passage_id: passage for pool in pools for passage in pool}.values())
    spans = Spans()
    started = time.perf_counter()
    tagger = TimedTagger(spans)
    reranker = GroundedBridgeReranker(TimedModel(open_model(), spans), EntityIndex.build(corpus, tagger), tagger)
    selected = [
        [passage.passage_id for passage in reranker.rerank(question.text, pool).passages]
        for question, pool in zip(questions, pools, strict=True)
    ]
    spans.add("total", started)
    digest = hashlib.sha256(json.dumps(selected).encode()).hexdigest()
    calls = {"model": int(spans.found["model"]["count"])}
    print("PERF " + json.dumps({"result_digest": digest, "calls": calls, "spans": spans.found, "root": "total"}))


if __name__ == "__main__":
    main()
