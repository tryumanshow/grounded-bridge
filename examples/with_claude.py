"""Rerank with Claude and the real tagger. Needs the extras `anthropic` and `spacy`.

Usage: python examples/with_claude.py [claude-code]

With `claude-code` it asks through the `claude` command and your own sign-in. Without, it calls the paid API and needs
ANTHROPIC_API_KEY.
"""

import sys

from grounded_bridge import Passage, open_reranker
from grounded_bridge.adapters.claude_code_model import ClaudeCodeModel

# Stands for the passages that your retriever found, best first; in use, about 50 of them.
FOUND = [
    Passage("1", "Lothair II", "Lothair II was a son of Emperor Lothair I and Ermengarde of Tours."),
    Passage("2", "Aachen", "Aachen was a residence of the Carolingian kings."),
    Passage("3", "Tours", "Ermengarde of Tours died on 20 March 851."),
]


def main() -> None:
    """Ask one question; the first argument is the corpus, whose entities the look-up reads."""
    model = ClaudeCodeModel() if sys.argv[1:] == ["claude-code"] else None
    reranker = open_reranker(FOUND, model=model)
    result = reranker.rerank("When did Lothair II's mother die?", FOUND)
    print([passage.title for passage in result.passages])
    print(sorted(result.bridges))


if __name__ == "__main__":
    main()
