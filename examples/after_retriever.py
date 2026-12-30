"""Put the reranker right after your own retriever. Needs the extra `spacy` and your login of the `claude` command."""

import logging

from grounded_bridge import Passage, open_reranker
from grounded_bridge.adapters.claude_code_model import ClaudeCodeModel
from grounded_bridge.core.errors import GroundedBridgeError

# Every passage that your retriever can return, each with an id of its own.
CORPUS = [
    Passage("1", "Lothair II", "Lothair II was a son of Emperor Lothair I and Ermengarde of Tours."),
    Passage("2", "Aachen", "Aachen was a residence of the Carolingian kings."),
    Passage("3", "Tours", "Ermengarde of Tours died on 20 March 851."),
]


def search(question: str) -> list[Passage]:
    """Your own retriever goes here. It returns what it found, best first; about 50 passages work well."""
    return CORPUS


# Open it once, when your program starts. The file keeps the index of names for the next start.
reranker = open_reranker(CORPUS, index_file="passages.index", model=ClaudeCodeModel("claude-haiku-5-5"))


def find(question: str) -> list[Passage]:
    """Return the five passages to put into the prompt."""
    found = search(question)
    try:
        return list(reranker.rerank(question, found).passages)
    except GroundedBridgeError:
        logging.exception("no reranking for this question")
        return found[:5]


if __name__ == "__main__":
    for passage in find("When did Lothair II's mother die?"):
        print(passage.title)
