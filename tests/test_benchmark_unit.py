"""Running methods over questions, comparing them, and the probe that tells the bridge."""

import json
from collections.abc import Sequence
from threading import Barrier

import pytest

from grounded_bridge import Passage, RerankSettings
from grounded_bridge.baselines.model_choice import CoverageSelector
from grounded_bridge.baselines.retriever_order import RetrieverOrder
from grounded_bridge.core.contracts import Mention, Selection, TokenUsage
from grounded_bridge.core.errors import (
    ArgumentTypeError,
    ArgumentValueError,
    ModelCallError,
    ModelRefusalError,
    ModelReplyError,
)
from grounded_bridge.evaluation.benchmark import QuestionResult, compare_methods, evaluate_reranker, summarize
from grounded_bridge.evaluation.bridge_probe import control_bridges, probe_bridges
from grounded_bridge.evaluation.diagnosis import HopPosition
from grounded_bridge.evaluation.interleaved import InterleavedSearch
from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop
from grounded_bridge.evaluation.reader import Reader
from grounded_bridge.index.entity_index import EntityIndex
from grounded_bridge.method.chain import parse_chain
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

POOL = [Passage(name, "", f"text {name}") for name in "abcdefg"]


def question(name: str, gold: str, kind: str = "k") -> BenchmarkQuestion:
    return BenchmarkQuestion(name, f"question {name}", ("June 1982",), frozenset(gold), kind)


def test_every_question_counts_once() -> None:
    questions = [question("q1", "ab"), question("q2", "az", "other")]
    reader = Reader(ScriptedModel(["Thought: x\nAnswer: 1982", "Answer: June 1982."]))
    reported: list[QuestionResult] = []
    results = evaluate_reranker(RetrieverOrder(), questions, [POOL, POOL], reader, on_result=reported.append)
    assert results == reported
    assert [(result.recall, result.complete, result.exact) for result in results] == [(1, True, 0), (0.5, False, 1)]
    whole = summarize(results)
    assert (whole.questions, whole.recall, whole.complete_support) == (2, 0.75, 0.5)
    assert whole.f1 == pytest.approx((2 / 3 + 1) / 2)
    assert whole.rerank_tokens == TokenUsage()
    assert whole.reader_tokens.calls == 2
    assert summarize(results, "other").recall == 0.5
    with pytest.raises(ArgumentValueError, match="kind"):
        summarize(results, "none")


def test_methods_are_compared_question_by_question() -> None:
    questions = [question(f"q{number}", "a") for number in range(20)]
    first = evaluate_reranker(RetrieverOrder(), questions, [POOL] * 20)
    second = evaluate_reranker(RetrieverOrder(), questions, [POOL[1:]] * 20)
    compared = compare_methods(first, second)
    assert list(compared) == ["recall"]
    assert (compared["recall"].verdict, compared["recall"].difference) == ("win", 1)
    with pytest.raises(ArgumentValueError, match="same questions"):
        compare_methods(first, second[::-1])


class Failing:
    name = "failing"

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.together = Barrier(2, timeout=10)

    def rerank(self, query: str, pool: Sequence[Passage]) -> Selection:
        self.asked.append(query)
        if len(self.asked) <= 2:
            self.together.wait()
        if query == "question q0":
            raise ModelCallError("limit reached")
        return Selection(tuple(pool[:5]), TokenUsage())


def test_prod_failure_keeps_what_is_finished_and_starts_nothing_new() -> None:
    questions = [question(f"q{number}", "a") for number in range(50)]
    method, reported = Failing(), list[QuestionResult]()
    with pytest.raises(ModelCallError, match=r"questions q0: limit reached"):
        evaluate_reranker(method, questions, [POOL] * 50, workers=2, on_result=reported.append)
    assert "q1" in {result.question_id for result in reported}
    assert len(reported) == len(method.asked) - 1


def test_prod_one_reply_out_of_form_does_not_stop_the_others() -> None:
    questions = [question(f"q{number}", "a") for number in range(4)]
    reported: list[QuestionResult] = []
    reader = Reader(ScriptedModel(["Answer: 1", "no", "Answer: 3", "no"]))
    with pytest.raises(ModelReplyError, match=r"questions q1, q3: "):
        evaluate_reranker(RetrieverOrder(), questions, [POOL] * 4, reader, on_result=reported.append)
    assert [result.question_id for result in reported] == ["q0", "q2"]


def test_prod_one_refused_question_does_not_stop_the_others() -> None:
    questions = [question(f"q{number}", "a") for number in range(50)]
    reported: list[QuestionResult] = []

    class Refusing(RetrieverOrder):
        def rerank(self, query: str, pool: Sequence[Passage]) -> Selection:
            if query == "question q0":
                raise ModelRefusalError("no")
            return super().rerank(query, pool)

    with pytest.raises(ModelRefusalError, match=r"questions q0: no"):
        evaluate_reranker(Refusing(), questions, [POOL] * 50, on_result=reported.append)
    assert len(reported) == 49


def test_prod_no_further_call_is_paid_for_when_results_cannot_be_kept() -> None:
    model = ScriptedModel(lambda _: "Answer: 1")

    def full_disk(_: QuestionResult) -> None:
        raise OSError("no space left")

    questions = [question(f"q{number}", "a") for number in range(2000)]
    with pytest.raises(OSError, match="no space left"):
        evaluate_reranker(RetrieverOrder(), questions, [POOL] * 2000, Reader(model), on_result=full_disk)
    assert len(model.requests) < 2000


def test_evaluation_names_what_is_wrong() -> None:
    with pytest.raises(ArgumentValueError, match="pools"):
        evaluate_reranker(RetrieverOrder(), [question("q", "a")], [])
    with pytest.raises(ArgumentTypeError, match="reranker"):
        evaluate_reranker("GBR", [question("q", "a")], [POOL])  # type: ignore[arg-type]
    with pytest.raises(ArgumentValueError, match="workers"):
        evaluate_reranker(RetrieverOrder(), [question("q", "a")], [POOL], workers=0)


def test_reader_can_be_given_the_chain_alone() -> None:
    chain = parse_chain(json.dumps({"chain": ["h1: [1] -> Castricum", "h2: [2] -> 1982"], "selected": [1, 2]}))
    model = ScriptedModel(["Answer: **1982**"])
    assert Reader(model).answer_from_chain("When?", chain).text == "1982"
    assert "Castricum" in model.requests[0].prompt
    assert "text a" not in model.requests[0].prompt


def test_loop_searches_with_every_thought_until_it_is_sure() -> None:
    found = {"Who?": POOL[:2], "It is b.": [POOL[1], POOL[2]]}
    model = ScriptedModel(["It is b.", "So the answer is: c."])
    trace = InterleavedSearch(model, found.__getitem__).run("Who?")
    assert trace.pool == tuple(POOL[:3])
    assert trace.thoughts == ("It is b.", "So the answer is: c.")
    assert trace.usage.calls == 2
    assert "text c" in model.requests[1].prompt


def test_everything_the_loop_found_reaches_the_reranker() -> None:
    first = [Passage(f"p{number}", "", "text") for number in range(50)]
    late = Passage("late", "", "the late one")
    found = {"Who?": first, "It is b.": [late]}
    trace = InterleavedSearch(ScriptedModel(["It is b.", "So the answer is: c."]), found.__getitem__).run("Who?")
    model = ScriptedModel(['{"selected": [51]}'])
    settings = RerankSettings(pool_size=len(trace.pool))
    assert CoverageSelector(model, settings).rerank("Who?", trace.pool).passages[0] == late
    assert "the late one" in model.requests[0].prompt


def test_reader_asks_for_the_answer_alone_when_told_to() -> None:
    model = ScriptedModel(["Answer: 1982"] * 2)
    assert Reader(model, explain=False).answer("When?", POOL[:1]).text == "1982"
    Reader(model).answer("When?", POOL[:1])
    short, whole = model.requests
    assert "Thought" not in short.system + short.prompt + "".join(map("".join, short.examples))
    assert short.examples[0][1] == "Answer: 1862."
    assert whole.prompt == f"{short.prompt}\nThought: "


def test_tagger_that_skips_a_bridge_is_an_error() -> None:
    class Short(PhraseTagger):
        def tag(self, texts: Sequence[str]) -> list[list[Mention]]:
            return super().tag(texts)[:-1]

    questions = [probed("1", "Castricum"), probed("2", "Oslo")]
    with pytest.raises(ModelCallError, match="read 2 texts and answered for 1"):
        control_bridges(questions, EntityIndex({"a": []}, "short"), Short({}, "short"))


def probed(name: str, bridge: str, gold: str = "ab") -> BenchmarkQuestion:
    return BenchmarkQuestion(name, name, ("x",), frozenset(gold), "", (Hop(bridge, gold[0]), Hop("x", gold[1])))


TAGGER = PhraseTagger({"Castricum": "GPE", "Honolulu!": "GPE", "Mr Bobson": "PERSON", "Oslo": "GPE"})


def test_control_is_like_the_bridge_but_never_the_bridge() -> None:
    index = EntityIndex({"a": ["castricum"], "b": ["mr bobson"]}, TAGGER.name)
    questions = [probed("1", "Castricum"), probed("2", "Mr Bobson"), probed("3", "Oslo"), probed("4", "castricum")]
    assert control_bridges(questions, index, TAGGER)[0] == ("Oslo",)
    with pytest.raises(ArgumentValueError, match="other bridges"):
        control_bridges(questions[::3], index, TAGGER)
    with pytest.raises(ArgumentValueError, match="each with a bridge"):
        control_bridges([questions[0], question("5", "a")], index, TAGGER)


class WordScorer:
    """Scores a passage by the words it shares with the query."""

    name = "words"

    def score(self, query: str, passages: Sequence[Passage]) -> list[float]:
        return [float(len(set(query.split()) & set(passage.text.split()))) for passage in passages]


def test_only_the_true_bridge_lifts_the_last_step() -> None:
    first, noise = Passage("a", "", "where red"), Passage("n", "", "where red red")
    pools = [
        [first, noise, Passage("b", "", "Castricum North")],
        [first, noise, Passage("b", "", "Oslo East")],
        [first, noise],
    ]
    questions = [
        BenchmarkQuestion(str(number), "where", ("x",), frozenset("ab"), "", (Hop(bridge, "a"), Hop("x", "b")))
        for number, bridge in enumerate(["Castricum North", "Oslo East", "Bergen"])
    ]
    result = probe_bridges(questions, pools, WordScorer(), EntityIndex({"a": []}, TAGGER.name), TAGGER, 2)
    assert result.questions == 2
    assert result.original.last_hop == result.control.last_hop == HopPosition(0, 3)
    assert result.oracle.last_hop == HopPosition(1, 1)
    assert result.original.first_hop == HopPosition(1, 1)
    assert result.oracle.first_hop == HopPosition(1, 2)
    with pytest.raises(ArgumentValueError, match="qualify"):
        probe_bridges(questions[1:], pools[1:], WordScorer(), EntityIndex({"a": []}, TAGGER.name), TAGGER)
    with pytest.raises(ArgumentValueError, match="pools"):
        probe_bridges(questions, pools[1:], WordScorer(), EntityIndex({"a": []}, TAGGER.name), TAGGER)
