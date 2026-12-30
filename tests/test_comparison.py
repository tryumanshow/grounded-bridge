"""The comparison of the paper's methods, put together by the package."""

import pytest

from grounded_bridge.app.assembly import open_index
from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError, ModelReplyError
from grounded_bridge.core.passages import Passage
from grounded_bridge.evaluation.comparison import evaluate_methods, paper_methods
from grounded_bridge.evaluation.interleaved import InterleavedSearch, rerank_trace
from grounded_bridge.evaluation.questions import BenchmarkQuestion
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel, WordScorer

POOL = [Passage(f"p{number}", f"Title {number}", f"Text {number} of Ada Quill.") for number in range(60)]
TAGGER = PhraseTagger({"Ada Quill": "PERSON"})
QUESTIONS = [
    BenchmarkQuestion(question_id=name, text=f"Who is {name}?", answers=("Ada",), gold_ids=frozenset({"p1"}))
    for name in ("one", "two", "three")
]


def reply(request: object) -> str:
    text = str(request)
    if "Who is two?" in text and "information requirements" in text:
        return "no list"
    if "information requirements" in text:
        return '{"selected": [2]}'
    if "[2] >" in text:
        return "[2] > [1]"
    return '{"chain": ["h1: [2] -> Ada Quill"], "selected": [2]}'


def test_all_methods_are_set_up_and_the_scorer_adds_one() -> None:
    index = open_index(POOL, None, TAGGER)
    names = ["none", "rankgpt", "setr", "gb-core", "gbr"]
    assert list(paper_methods(ScriptedModel(reply), index, TAGGER)) == names
    assert set(paper_methods(ScriptedModel(reply), index, TAGGER, WordScorer())) == {*names, "cross-encoder"}
    found = paper_methods(ScriptedModel(reply), index, TAGGER)
    assert (found["gb-core"].name, found["gbr"].name) == ("GB-core", "GBR")
    assert list(paper_methods(ScriptedModel(reply))) == ["none", "rankgpt", "setr"]
    with pytest.raises(ArgumentValueError):
        paper_methods(ScriptedModel(reply), index)
    with pytest.raises(ArgumentTypeError):
        paper_methods(ScriptedModel(reply), index, TAGGER, settings=3)  # type: ignore[arg-type]


def test_means_are_over_questions_that_every_method_answered() -> None:
    methods = paper_methods(ScriptedModel(reply), open_index(POOL, None, TAGGER), TAGGER)
    chosen = {name: methods[name] for name in ("none", "setr", "gbr")}
    seen: list[str] = []
    missed: list[tuple[str, type]] = []
    results = evaluate_methods(
        chosen,
        QUESTIONS,
        [POOL[:50]] * 3,
        on_result=lambda name, _: seen.append(name),
        on_unanswered=lambda name, error: missed.append((name, type(error))),
    )
    assert {name: [row.question_id for row in rows] for name, rows in results.items()} == {
        name: ["one", "three"] for name in chosen
    }
    assert (len(seen), missed) == (8, [("setr", ModelReplyError)])


def test_no_method_is_refused() -> None:
    with pytest.raises(ArgumentValueError):
        evaluate_methods({}, QUESTIONS, [POOL[:50]] * 3)


def test_selection_after_the_loop_reads_the_whole_pool() -> None:
    model = ScriptedModel(["So the answer is Ada.", '{"chain": ["h1: [60] -> nobody"], "selected": [60]}'])
    trace = InterleavedSearch(model, lambda _: POOL).run("Who?")
    selection = rerank_trace(trace, "Who?", model, open_index(POOL, None, TAGGER), TAGGER)
    assert selection.passages[0] == POOL[59]
