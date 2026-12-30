"""Find the 50 candidates of every question with the dense retriever of the paper, once, for repro/compare.py.

Usage: python repro/pools.py ../data/musique.json [MORE.json ...]

Every question file NAME.json of the HippoRAG line has its corpus beside it as NAME_corpus.json. Writes NAME_pools.json,
and keeps the vectors of the corpus in NAME_vectors.npz. Needs the extra `local`, and no language model.
Other retrievers (PropRAG, HippoRAG2, HopRAG) run in their own projects: write what they return with `save_pools` of
grounded_bridge.evaluation.questions to NAME_RETRIEVER.json, and name it with `compare.py --pools RETRIEVER`.
"""

import json
import sys
from pathlib import Path
from statistics import fmean

from grounded_bridge.adapters.sentence_encoder import SentenceEncoder
from grounded_bridge.evaluation.questions import load_wikipedia_benchmark, save_pools
from grounded_bridge.evaluation.retrieval_scores import complete_support, recall
from grounded_bridge.retrieval.dense import DenseRetriever


def main(files: list[Path]) -> None:
    """Write the pools of every data set."""
    encoder = SentenceEncoder()
    for file in files:
        benchmark = load_wikipedia_benchmark(file, file.with_name(f"{file.stem}_corpus.json"))
        kept = file.with_name(f"{file.stem}_vectors.npz")
        if kept.exists():
            retriever = DenseRetriever.load(kept, benchmark.corpus, encoder)
        else:
            retriever = DenseRetriever(benchmark.corpus, encoder)
            retriever.save(kept)
        pools = retriever.search([question.text for question in benchmark.questions])
        found = {question.question_id: pool for question, pool in zip(benchmark.questions, pools, strict=True)}
        save_pools(file.with_name(f"{file.stem}_pools.json"), benchmark.corpus, found)
        asked = benchmark.questions
        named = [question.under_gold_names(pool) for question, pool in zip(asked, pools, strict=True)]
        first = fmean(recall(pool[:5], question.gold_ids) for question, pool in zip(asked, named, strict=True))
        whole = fmean(complete_support(pool, question.gold_ids) for question, pool in zip(asked, named, strict=True))
        print(json.dumps({"data": file.stem, "recall_at_5": first, "complete_pools": whole}), flush=True)


if __name__ == "__main__":
    main([Path(name) for name in sys.argv[1:]])
