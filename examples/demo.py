"""Show what the reranker does with one question. Needs no key and no network: the model's reply is a fixed text.

Usage: python examples/demo.py
"""

from grounded_bridge import Passage, RerankSettings, open_reranker
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

QUESTION = "In which town was the director of The Silver Harbor born?"
POOL = [
    Passage("film", "The Silver Harbor", "The Silver Harbor is a 1962 drama directed by Ada Quill."),
    Passage("town", "Silver Harbor, Maine", "Silver Harbor is a town where many directors were born."),
    Passage("song", "Harbor of Silver", "Harbor of Silver is a song about a town."),
    Passage("person", "Ada Quill", "Ada Quill (1921-1999) was born in Port Ellis."),
]
REPLY = '{"chain": ["h1: [1] -> director = Ada Quill"], "selected": [1]}'


def main() -> None:
    """Rerank and print the evidence."""
    tagger = PhraseTagger({"Ada Quill": "PERSON"})
    reranker = open_reranker(POOL, None, ScriptedModel([REPLY]), tagger, RerankSettings(selection_size=2))
    found = reranker.rerank(QUESTION, POOL)
    print(f"Question: {QUESTION}")
    print(f"The retriever's first two:  {', '.join(passage.title for passage in POOL[:2])}")
    print(f"The model's chain:          {'; '.join(found.chain.hops)}")
    print(f"Bridge found in the corpus: {', '.join(sorted(found.bridges))}")
    print(f"Selected:                   {', '.join(passage.title for passage in found.passages)}")


if __name__ == "__main__":
    main()
