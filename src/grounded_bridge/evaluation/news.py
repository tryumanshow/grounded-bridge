"""The news benchmark MultiHop-RAG: articles in chunks, and questions whose evidence is spread over them."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from grounded_bridge.core.checks import require_count, require_instance, require_path
from grounded_bridge.core.errors import DatasetError
from grounded_bridge.core.passages import Passage
from grounded_bridge.evaluation.questions import Benchmark, BenchmarkQuestion, read_records

__all__ = ["chunk_article", "load_news_benchmark"]

# Paper §5: articles are cut into chunks of 256 words, sentence by sentence.
CHUNK_WORDS: Final = 256
# Authors' code: a sentence ends at a full stop, exclamation or question mark before a space.
_SENTENCE_END: Final = re.compile(r"(?<=[.!?])\s+")
_WITHOUT_ANSWER: Final = "null_query"


def chunk_article(text: str, chunk_words: int = CHUNK_WORDS) -> tuple[str, ...]:
    """Split an article into chunks of whole sentences.

    Args:
        text: The article.
        chunk_words: A chunk is closed once it has this many words.

    Returns:
        Chunks without overlap, in the order of the article; none for an article without words.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the size is below 1.
    """
    require_instance("text", text, str)
    require_count("chunk_words", chunk_words)
    chunks: list[str] = []
    sentences: list[str] = []
    words = 0
    for sentence in filter(None, map(str.strip, _SENTENCE_END.split(text))):
        sentences.append(sentence)
        words += len(sentence.split())
        if words >= chunk_words:
            chunks.append(" ".join(sentences))
            sentences, words = [], 0
    if sentences:
        chunks.append(" ".join(sentences))
    return tuple(chunks)


def load_news_benchmark(questions_file: str | Path, articles_file: str | Path) -> Benchmark:
    """Read MultiHop-RAG and leave out the questions without an answer in the articles.

    Args:
        questions_file: The published ``MultiHopRAG.json``.
        articles_file: The published ``corpus.json``.

    Returns:
        Chunks as the corpus; the gold passages of a question are the chunks that hold its evidence facts, and its
        kind is ``inference``, ``comparison`` or ``temporal``.

    Raises:
        ArgumentTypeError: If a path is neither a string nor a path.
        DatasetError: If a file is missing or not in this form.
    """
    questions_path = require_path("questions_file", questions_file)
    articles_path = require_path("articles_file", articles_file)
    corpus: list[Passage] = []
    chunks_of: dict[str, list[Passage]] = {}
    for place, article in enumerate(read_records(articles_path, "title", "url", "body")):
        chunks = [
            Passage(f"{place}-{number}", str(article["title"]), text)
            for number, text in enumerate(chunk_article(str(article["body"])))
        ]
        corpus += chunks
        chunks_of[str(article["url"])] = chunks
    records = read_records(questions_path, "query", "answer", "question_type", "evidence_list")
    questions = [
        _read_question(record, str(place), chunks_of)
        for place, record in enumerate(records)
        if record["question_type"] != _WITHOUT_ANSWER
    ]
    return Benchmark(tuple(corpus), tuple(questions))


def _read_question(
    record: Mapping[str, Any], name: str, chunks_of: Mapping[str, Sequence[Passage]]
) -> BenchmarkQuestion:
    gold: set[str] = set()
    try:
        for evidence in record["evidence_list"]:
            holding = _chunks_with(str(evidence["fact"]), chunks_of.get(str(evidence["url"]), ()))
            if not holding:
                raise DatasetError(f"question {name}: no article holds its evidence {evidence['fact']!r}")
            gold |= holding
        kind = str(record["question_type"]).removesuffix("_query")
        return BenchmarkQuestion(name, str(record["query"]), (str(record["answer"]),), frozenset(gold), kind)
    except (KeyError, TypeError, ValueError) as error:
        raise DatasetError(f"question {name} is not in the form of the news benchmark: {error!r}") from error


def _chunks_with(fact: str, chunks: Sequence[Passage]) -> set[str]:
    """Return the chunks that a fact lies in; more than one if it goes over their border or is said again."""
    wanted = "".join(fact.split())
    texts = ["".join(chunk.text.split()) for chunk in chunks]
    article = "".join(texts)
    starts = [place for place in range(len(article)) if wanted and article.startswith(wanted, place)]
    holding: set[str] = set()
    begin = 0
    for chunk, text in zip(chunks, texts, strict=True):
        if any(begin < start + len(wanted) and start < begin + len(text) for start in starts):
            holding.add(chunk.passage_id)
        begin += len(text)
    return holding
