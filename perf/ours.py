"""The same made-up chains as ``diff/perf_official.py`` through this package, prompt and reply parsing included.

Usage: python perf/ours.py perf/cases
"""

import json
import runpy
import sys
from pathlib import Path

from grounded_bridge import EntityIndex, GroundedBridgeReranker, Passage
from grounded_bridge.adapters.spacy_tagger import SpacyTagger
from grounded_bridge.testing.fakes import ScriptedModel


def main() -> None:
    """Rerank every question and print how many there were."""
    case = runpy.run_path(str(Path(sys.argv[1]) / "made_up_chains.py"))["make"]()
    tagger = SpacyTagger()
    index = EntityIndex(case["entities"], tagger.name)
    replies = [json.dumps({"chain": asked["chain"], "selected": asked["selected"]}) for asked in case["questions"]]
    reranker = GroundedBridgeReranker(ScriptedModel(replies), index, tagger)
    chosen = [
        reranker.rerank(asked["question"], [Passage(name, name, "A made-up passage.") for name in asked["pool"]])
        for asked in case["questions"]
    ]
    first = [passage.passage_id for passage in chosen[0].passages]
    print(json.dumps({"questions": len(chosen), "first": first}))


if __name__ == "__main__":
    main()
