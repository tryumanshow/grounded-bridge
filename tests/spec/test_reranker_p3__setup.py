"""Specification of what every method shares: the encoder and the gold passages."""

import inspect
import json

import pytest


def test_encoder_is_the_one_of_the_paper():
    """§5 "the e5 embedder multilingual-e5large-instruct" (the hyphen is lost at a line end)."""
    from grounded_bridge.adapters.sentence_encoder import SentenceEncoder
    from grounded_bridge.core.config import ENCODER_NAME

    assert ENCODER_NAME == "intfloat/multilingual-e5-large-instruct"
    assert inspect.signature(SentenceEncoder).parameters["model_name"].default == ENCODER_NAME


def test_retrievers_share_one_encoder_and_its_vectors():
    """§5 "shared by every retriever, so differences come from the method".

    Questions and passages go through the encoder that is given.
    """
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.retrieval.dense import DenseRetriever
    from grounded_bridge.testing.fakes import WordEncoder

    class Recorder:
        name = "recorder"

        def __init__(self):
            self.queries, self.passages = [], []

        def encode_queries(self, queries):
            self.queries.extend(queries)
            return WordEncoder().encode_queries(queries)

        def encode_passages(self, passages):
            self.passages.extend(passages)
            return WordEncoder().encode_passages(passages)

    corpus = [
        Passage("a", "Harbour", "Ships wait at the quay."),
        Passage("b", "Orchard", "Apples ripen in autumn."),
    ]
    encoder = Recorder()
    first = DenseRetriever(corpus, encoder)
    second = DenseRetriever(corpus, encoder, first.vectors)
    for retriever in (first, second):
        [pool] = retriever.search(["apples ripen in autumn"], 2)
        assert [passage.passage_id for passage in pool] == ["b", "a"]
    assert encoder.passages == corpus
    assert encoder.queries == ["apples ripen in autumn"] * 2


TEXTS = {
    "Kiss and Tell": "A film starring Shirley Temple.",
    "Shirley Temple": "She served as Chief of Protocol.",
    "Orchard": "Apples ripen in autumn.",
}


def musique_question():
    """Return a question in the form of MuSiQue."""
    paragraphs = [
        {"idx": n, "title": title, "paragraph_text": text, "is_supporting": title != "Orchard"}
        for n, (title, text) in enumerate(TEXTS.items())
    ]
    steps = [
        {"id": 1, "question": "Who starred?", "answer": "Shirley Temple", "paragraph_support_idx": 0},
        {"id": 2, "question": "Which post?", "answer": "Chief", "paragraph_support_idx": 1},
    ]
    return {
        "id": "2hop__1_2",
        "paragraphs": paragraphs,
        "question": "Which post did the star hold?",
        "question_decomposition": steps,
        "answer": "Chief",
        "answer_aliases": [],
        "answerable": True,
    }


def titled_question(**extra):
    """Return a question in the form of HotpotQA, which 2WikiMultiHopQA extends."""
    return {
        "_id": "5a8b",
        "question": "Which post did the star hold?",
        "answer": "Chief",
        "type": "bridge",
        "supporting_facts": [["Kiss and Tell", 0], ["Shirley Temple", 0]],
        "context": [[title, [text]] for title, text in TEXTS.items()],
        **extra,
    }


def two_wiki_question():
    """Return a question in the form of 2WikiMultiHopQA."""
    facts = [["Kiss and Tell", "star", "Shirley Temple"], ["Shirley Temple", "post", "Chief"]]
    return titled_question(type="compositional", evidences=facts)


def write_wikipedia(folder, question, titles):
    """Write the two files of a benchmark; return their paths."""
    questions, corpus = folder / "questions.json", folder / "corpus.json"
    questions.write_text(json.dumps([question]), encoding="utf-8")
    rows = [{"title": title, "text": TEXTS[title]} for title in titles]
    corpus.write_text(json.dumps(rows), encoding="utf-8")
    return questions, corpus


@pytest.mark.parametrize("make_question", [musique_question, titled_question, two_wiki_question])
def test_gold_is_what_the_dataset_marks_as_supporting(tmp_path, make_question):
    """§5 "annotated supporting passages": the distractor of the question is no gold."""
    from grounded_bridge.evaluation.questions import load_wikipedia_benchmark

    files = write_wikipedia(tmp_path, make_question(), ["Orchard", "Shirley Temple", "Kiss and Tell"])
    benchmark = load_wikipedia_benchmark(*files)
    [question] = benchmark.questions
    gold = {p.title for p in benchmark.corpus if p.passage_id in question.gold_ids}
    assert gold == {"Kiss and Tell", "Shirley Temple"}
    assert len(question.gold_ids) == 2


def test_supporting_passage_missing_from_the_corpus_is_an_error(tmp_path):
    """§5 "annotated supporting passages" have to be in the corpus to be found."""
    from grounded_bridge.core.errors import DatasetError
    from grounded_bridge.evaluation.questions import load_wikipedia_benchmark

    files = write_wikipedia(tmp_path, musique_question(), ["Orchard", "Kiss and Tell"])
    with pytest.raises(DatasetError):
        load_wikipedia_benchmark(*files)


def sentence(article, number):
    """Return a sentence of ten words that occurs once."""
    return f"Report {article}{number} says that the council met again on schedule."


@pytest.mark.parametrize(
    ("facts", "chunks"),
    [
        ([("A", 3), ("B", 30)], 2),
        ([("A", 3), ("A", 30)], 2),
        ([("A", 3), ("A", 5)], 1),
        ([("A", 25), ("A", 26)], 2),
    ],
    ids=["two articles", "two chunks of one", "one chunk", "both sides of the cut"],
)
def test_news_gold_is_the_chunks_with_the_evidence_facts(tmp_path, facts, chunks):
    """§5 "the chunks containing the evidence facts".

    A chunk closes with the sentence that reaches 256 words, here the 26th (our reading of §5).
    """
    from grounded_bridge.evaluation.news import load_news_benchmark

    def about(article):
        return {
            "title": f"News {article}",
            "author": "Staff",
            "source": "Daily",
            "published_at": "2023-10-01T00:00:00+00:00",
            "category": "business",
            "url": f"https://example.org/{article}",
        }

    articles = [{**about(name), "body": " ".join(sentence(name, n) for n in range(40))} for name in "ABC"]
    evidence = [{**about(name), "fact": sentence(name, n)} for name, n in facts]
    question = {
        "query": "Which council met?",
        "answer": "The town council",
        "question_type": "inference_query",
        "evidence_list": evidence,
    }
    questions_file, articles_file = tmp_path / "MultiHopRAG.json", tmp_path / "corpus.json"
    questions_file.write_text(json.dumps([question]), encoding="utf-8")
    articles_file.write_text(json.dumps(articles), encoding="utf-8")

    benchmark = load_news_benchmark(questions_file, articles_file)
    [loaded] = benchmark.questions
    wanted = [sentence(name, n) for name, n in facts]
    holding = {p.passage_id for p in benchmark.corpus if any(fact in p.text for fact in wanted)}
    assert loaded.gold_ids == holding
    assert len(holding) == chunks
    assert len(benchmark.corpus) == 6
