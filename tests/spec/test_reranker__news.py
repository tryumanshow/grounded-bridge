"""Spec tests of the news benchmark: chunks of whole sentences and the type of a question."""

import json

import pytest


def sentence(words, name):
    """One sentence of `words` words that starts with a capital letter and ends in a full stop."""
    return " ".join([f"Story{name}", *["word"] * (words - 2), "ends."])


@pytest.mark.parametrize(
    ("lengths", "expected"),
    [
        ([], []),
        ([10], [10]),
        ([128, 128, 20], [256, 20]),
        ([255, 10, 20], [265, 20]),
        ([100] * 7, [300, 300, 100]),
        ([400, 30], [400, 30]),
    ],
    ids=["empty", "short", "exactly-256", "one-word-short", "several", "long-sentence"],
)
def test_chunk_closes_at_256_words(lengths, expected):
    """Our reading of §5: whole sentences are added until a chunk has at least 256 words."""
    from grounded_bridge.evaluation.news import chunk_article

    sentences = [sentence(words, name) for name, words in enumerate(lengths)]
    text = " ".join(sentences)
    chunks = chunk_article(text)
    assert [len(chunk.split()) for chunk in chunks] == expected
    assert " ".join(chunks).split() == text.split()
    assert all(chunk.split()[-1] == "ends." for chunk in chunks)


def test_chunk_length_is_an_argument():
    # §5 "sentence-based 256-word chunks"
    from grounded_bridge.evaluation.news import chunk_article

    text = " ".join(sentence(5, name) for name in range(4))
    assert [len(chunk.split()) for chunk in chunk_article(text, chunk_words=10)] == [10, 10]
    with pytest.raises(ValueError, match="chunk_words"):
        chunk_article(text, chunk_words=0)


def write_news(folder, kinds):
    article = {
        "title": "Storm hits the coast",
        "author": "A. Writer",
        "source": "The Daily",
        "published_at": "2023-10-01T00:00:00+00:00",
        "category": "news",
        "url": "https://example.com/storm",
        "body": " ".join(sentence(200, name) for name in range(3)),
    }
    evidence = {key: article[key] for key in article if key != "body"} | {"fact": sentence(200, 2)}
    questions = [
        {
            "query": f"Question number {number}?",
            "answer": "Yes",
            "question_type": kind,
            "evidence_list": [] if kind == "null_query" else [evidence],
        }
        for number, kind in enumerate(kinds)
    ]
    questions_file = folder / "MultiHopRAG.json"
    articles_file = folder / "corpus.json"
    questions_file.write_text(json.dumps(questions), encoding="utf-8")
    articles_file.write_text(json.dumps([article]), encoding="utf-8")
    return questions_file, articles_file


def test_every_chunk_carries_article_title(tmp_path):
    """Our reading of §5: a chunk carries the title of its article."""
    from grounded_bridge.evaluation.news import load_news_benchmark

    corpus = load_news_benchmark(*write_news(tmp_path, ["inference_query"])).corpus
    assert [len(passage.text.split()) for passage in corpus] == [400, 200]
    assert [passage.title for passage in corpus] == ["Storm hits the coast"] * 2
    assert len({passage.passage_id for passage in corpus}) == 2


def test_question_keeps_its_annotated_type(tmp_path):
    # Appendix I "each query as inference, comparison, or temporal"
    from grounded_bridge.evaluation.news import load_news_benchmark

    kinds = ["temporal_query", "inference_query", "null_query", "comparison_query"]
    questions = load_news_benchmark(*write_news(tmp_path, kinds)).questions
    assert [(question.text, question.kind) for question in questions] == [
        ("Question number 0?", "temporal"),
        ("Question number 1?", "inference"),
        ("Question number 3?", "comparison"),
    ]


@pytest.mark.parametrize(
    ("kind", "count", "recall"),
    [("inference", 2, 0.75), ("comparison", 1, 0.0), ("temporal", 1, 1.0), (None, 4, 0.625)],
)
def test_summary_covers_one_type(kind, count, recall):
    # Appendix I "MultiHop-RAG by question type"
    from grounded_bridge.core.contracts import TokenUsage
    from grounded_bridge.evaluation.benchmark import QuestionResult, summarize

    usage = TokenUsage(input_tokens=1, output_tokens=1, calls=1)
    rows = [("inference", 1.0), ("comparison", 0.0), ("inference", 0.5), ("temporal", 1.0)]
    results = [
        QuestionResult(
            question_id=f"q{number}",
            kind=row_kind,
            selected=(),
            recall=value,
            complete=value == 1.0,
            rerank_usage=usage,
            answer=None,
            f1=None,
            exact=None,
            reader_usage=TokenUsage(input_tokens=0, output_tokens=0, calls=0),
        )
        for number, (row_kind, value) in enumerate(rows)
    ]
    summary = summarize(results, kind)
    assert summary.questions == count
    assert summary.recall == pytest.approx(recall)
