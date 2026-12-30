"""The files of the benchmarks."""

import json
from pathlib import Path

import pytest

from grounded_bridge.baselines.retriever_order import RetrieverOrder
from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError, DatasetError
from grounded_bridge.evaluation.benchmark import evaluate_reranker
from grounded_bridge.evaluation.diagnosis import diagnose_pools, hop_positions
from grounded_bridge.evaluation.news import chunk_article, load_news_benchmark
from grounded_bridge.evaluation.questions import Benchmark, BenchmarkQuestion, Hop, load_wikipedia_benchmark

CORPUS = [{"title": "Lothair II", "text": "A king. A son."}, {"title": "Ermengarde (queen)", "text": "She died."}]


def load(folder: Path, record: dict[str, object], corpus: object = CORPUS) -> Benchmark:
    (folder / "questions.json").write_text(json.dumps([record]))
    (folder / "corpus.json").write_text(json.dumps(corpus))
    return load_wikipedia_benchmark(folder / "questions.json", str(folder / "corpus.json"))


def test_musique(tmp_path: Path) -> None:
    record = {
        "id": "2hop__1",
        "question": "When did his mother die?",
        "answer": "851",
        "answer_aliases": ["in 851", "851"],
        "paragraphs": [
            {"idx": 0, "title": "Lothair II", "paragraph_text": "A king. A son.", "is_supporting": True},
            {"idx": 1, "title": "Other", "paragraph_text": "Not in the corpus.", "is_supporting": False},
            {"idx": 2, "title": "Ermengarde (queen)", "paragraph_text": "She died.", "is_supporting": True},
        ],
        "question_decomposition": [
            {"answer": "Ermengarde", "paragraph_support_idx": 0},
            {"answer": "851", "paragraph_support_idx": 2},
        ],
    }
    (question,) = load(tmp_path, record).questions
    assert question.gold_ids == {"0", "1"}
    assert question.answers == ("851", "in 851")
    assert question.hops == (Hop("Ermengarde", "0"), Hop("851", "1"))
    assert question.bridges == ("Ermengarde",)


@pytest.mark.parametrize(("kind", "hops"), [("compositional", 2), ("comparison", 0)])
def test_two_wiki(tmp_path: Path, kind: str, hops: int) -> None:
    record = {
        "_id": "q",
        "type": kind,
        "question": "When?",
        "answer": "851",
        "context": [["Lothair II", ["A king.", " A son."]], ["Ermengarde (queen)", ["She died."]], ["X", ["y"]]],
        "supporting_facts": [["Lothair II", 0], ["Lothair II", 1], ["Ermengarde (queen)", 0]],
        "evidences": [["Lothair Ii", "mother", "Ermengarde"], ["Ermengarde", "date of death", "851"]],
    }
    (question,) = load(tmp_path, record).questions
    assert (question.gold_ids, question.kind, len(question.hops)) == ({"0", "1"}, kind, hops)
    assert question.hops[-1:] == ((Hop("851", "1"),) if hops else ())


@pytest.mark.parametrize(
    ("answer", "expected"),
    [({"reference": ["a", "b"]}, ("a", "b")), ({"obj": "a", "possible_answers": '["a", "c"]'}, ("a", "c"))],
)
def test_single_hop(tmp_path: Path, answer: dict[str, object], expected: tuple[str, ...]) -> None:
    contexts = [
        {"title": "Lothair II", "text": "A king. A son.", "is_supporting": True},
        {"title": "X", "text": "y", "is_supporting": False},
    ]
    (question,) = load(tmp_path, {"question": "Who?", "contexts": contexts} | answer).questions
    assert (question.gold_ids, question.answers, question.question_id) == ({"0"}, expected, "0")


def test_files_that_do_not_fit_are_named(tmp_path: Path) -> None:
    lost = {"question": "Who?", "answer": "a", "contexts": [{"title": "Z", "text": "z", "is_supporting": True}]}
    with pytest.raises(DatasetError, match="question 0"):
        load(tmp_path, lost)
    with pytest.raises(DatasetError, match="has no text"):
        load(tmp_path, lost, [{"title": "Z"}])
    with pytest.raises(DatasetError, match="no benchmark"):
        load_wikipedia_benchmark(tmp_path / "questions.json", tmp_path / "none.json")
    with pytest.raises(ArgumentTypeError):
        load_wikipedia_benchmark(3, tmp_path)  # type: ignore[arg-type]


def test_supporting_title_without_text_is_an_error(tmp_path: Path) -> None:
    asked = {"question": "Who?", "answer": "a", "supporting_facts": [["A", 0], ["B", 0]], "context": [["A", ["a"]]]}
    with pytest.raises(DatasetError, match="'B'"):
        load(tmp_path, asked, [{"title": "A", "text": "a"}, {"title": "B", "text": "b"}])


def test_corpus_passage_without_text_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="without text"):
        load(tmp_path, {"question": "Who?", "answer": "a", "contexts": []}, [{"title": "A", "text": " "}])


def test_chunks_close_once_they_are_long_enough() -> None:
    assert chunk_article("One two. Three four five.\nSix! Seven eight", 3) == (
        "One two. Three four five.",
        "Six! Seven eight",
    )
    assert chunk_article("One two three four.", 2) == ("One two three four.",)


def news(folder: Path, fact: str, kind: str = "temporal_query") -> Benchmark:
    body = " ".join(["word"] * 255 + ["ends."]) + " The second part begins. It goes on."
    article = {"title": "T", "url": "u", "body": body}
    asked = {"query": "Q?", "answer": "Yes", "question_type": kind, "evidence_list": [{"fact": fact, "url": "u"}]}
    (folder / "articles.json").write_text(json.dumps([article]))
    nothing = asked | {"question_type": "null_query", "evidence_list": []}
    (folder / "asked.json").write_text(json.dumps([nothing, asked]))
    return load_news_benchmark(folder / "asked.json", folder / "articles.json")


def test_news(tmp_path: Path) -> None:
    benchmark = news(tmp_path, "The second  part begins.")
    assert [passage.passage_id for passage in benchmark.corpus] == ["0-0", "0-1"]
    (question,) = benchmark.questions
    assert (question.kind, question.gold_ids, question.question_id) == ("temporal", {"0-1"}, "1")
    assert news(tmp_path, "word ends. The second").questions[0].gold_ids == {"0-0", "0-1"}
    with pytest.raises(DatasetError, match="question 1"):
        news(tmp_path, "Nobody wrote this.")
    asked = json.loads((tmp_path / "asked.json").read_text())
    for wrong in ([{"url": "u"}], None, []):
        asked[1]["evidence_list"] = wrong
        (tmp_path / "asked.json").write_text(json.dumps(asked))
        with pytest.raises(DatasetError, match="question 1"):
            load_news_benchmark(tmp_path / "asked.json", tmp_path / "articles.json")


def test_fact_that_is_said_twice_marks_both_chunks(tmp_path: Path) -> None:
    said = "Alpha arrived. " + "word " * 254 + "end. "
    article = {"title": "T", "url": "u", "body": said + said}
    asked = {"query": "Q?", "answer": "Alpha", "question_type": "inference_query"}
    asked["evidence_list"] = [{"fact": "Alpha arrived.", "url": "u"}]  # type: ignore[assignment]
    (tmp_path / "articles.json").write_text(json.dumps([article]))
    (tmp_path / "asked.json").write_text(json.dumps([asked]))
    benchmark = load_news_benchmark(tmp_path / "asked.json", tmp_path / "articles.json")
    assert benchmark.questions[0].gold_ids == {"0-0", "0-1"}


def test_either_copy_of_a_gold_passage_counts_as_the_gold_one(tmp_path: Path) -> None:
    other = {"title": "Z", "text": "z"}
    copies = [CORPUS[0], other, {"title": "Lothair II", "text": "A king.  A son."}]
    asked = {
        "question": "Who?",
        "answer": "a",
        "paragraphs": [
            {"idx": 0, "title": "Lothair II", "paragraph_text": "A king. A son."},
            {"idx": 1, "title": "Z", "paragraph_text": "z"},
        ],
        "question_decomposition": [
            {"answer": "b", "paragraph_support_idx": 0},
            {"answer": "a", "paragraph_support_idx": 1},
        ],
    }
    benchmark = load(tmp_path, asked, copies)
    first, middle, last = benchmark.corpus
    (question,) = benchmark.questions
    assert len(question.gold_ids) == 2
    for chosen in ([first, middle], [last, middle], [first, middle, last], [last, middle, first]):
        (result,) = evaluate_reranker(RetrieverOrder(), [question], [chosen])
        assert (result.recall, result.complete) == (1, True)
        assert result.selected == tuple(chosen)  # what was chosen keeps its own name
        assert diagnose_pools([question], [chosen]).selection_gap == 0
        assert hop_positions([question], [chosen])[0].median_rank == 1  # the better placed copy
    (result,) = evaluate_reranker(RetrieverOrder(), [question], [[first, last]])
    assert (result.recall, result.complete) == (0.5, False)  # two copies are one passage


def test_gold_copies_are_pairs_of_a_copy_and_a_gold_passage() -> None:
    for copies in ((("a",),), (("a", 1),), (("a", "b"),)):
        with pytest.raises((ArgumentTypeError, ArgumentValueError), match="gold_copies"):
            BenchmarkQuestion("q", "Who?", ("x",), frozenset({"g"}), gold_copies=copies)  # type: ignore[arg-type]
