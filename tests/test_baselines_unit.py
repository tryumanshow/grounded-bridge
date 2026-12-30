"""The rerankers of the comparison, and the dense retriever."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from grounded_bridge import Passage, RerankSettings
from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
from grounded_bridge.baselines.relevance import RelevanceReranker, relevance_scores, utility_scores
from grounded_bridge.baselines.retriever_order import RetrieverOrder
from grounded_bridge.core.contracts import Reranker, Vectors
from grounded_bridge.core.errors import (
    ArgumentTypeError,
    ArgumentValueError,
    IndexFileError,
    ModelCallError,
    ModelReplyError,
)
from grounded_bridge.retrieval.dense import DenseRetriever
from grounded_bridge.testing.fakes import ScriptedModel, WordEncoder, WordScorer

COLOURS = ["red", "blue", "red", "green", "blue", "red"]
POOL = [Passage(f"p{number}", f"t{number}", text) for number, text in enumerate(COLOURS, 1)]
SMALL = RerankSettings(pool_size=6, selection_size=3)


def names(passages: tuple[Passage, ...]) -> list[str]:
    return [passage.passage_id for passage in passages]


def test_base_takes_the_first_passages() -> None:
    assert names(RetrieverOrder(SMALL).rerank("blue", POOL).passages) == ["p1", "p2", "p3"]


def test_highest_scores_first_and_ties_in_pool_order() -> None:
    selection = RelevanceReranker(WordScorer(), SMALL).rerank("blue", POOL)
    assert names(selection.passages) == ["p2", "p5", "p1"]
    assert selection.usage.calls == 0


def test_bridge_changes_the_scores() -> None:
    assert utility_scores(WordScorer(), "blue", ["Green"], POOL) == (0, 1, 0, 1, 1, 0)
    assert names(RelevanceReranker(WordScorer(), SMALL).rerank("blue", POOL, ["green"]).passages) == ["p2", "p4", "p5"]


@pytest.mark.parametrize("scores", [[1.0], [float("nan")] * 6])
def test_wrong_scores_are_an_error(scores: list[float]) -> None:
    class Broken(WordScorer):
        def score(self, query: str, passages: object) -> list[float]:
            return scores

    with pytest.raises(ModelCallError):
        relevance_scores(Broken(), "blue", POOL)


def test_permutation_is_cut_and_filled() -> None:
    model = ScriptedModel(["[4] > [2] > [4] > [9]"])
    assert names(ListwiseReranker(model, SMALL).rerank("blue", POOL).passages) == ["p4", "p2", "p1"]


def test_reply_that_ranks_nothing_is_an_error() -> None:
    with pytest.raises(ModelReplyError):
        ListwiseReranker(ScriptedModel(["I cannot rank these."]), SMALL).rerank("blue", POOL)


def test_first_selected_are_taken() -> None:
    model = ScriptedModel(['{"selected": [6, 5, 4, 3]}', '{"selected": []}'])
    selector = CoverageSelector(model, SMALL)
    assert names(selector.rerank("blue", POOL).passages) == ["p6", "p5", "p4"]
    assert names(selector.rerank("blue", POOL).passages) == ["p1", "p2", "p3"]


def test_all_rerankers_share_the_contract() -> None:
    model = ScriptedModel([])
    methods = [RetrieverOrder(), RelevanceReranker(WordScorer()), ListwiseReranker(model), CoverageSelector(model)]
    assert all(isinstance(method, Reranker) for method in methods)
    assert [method.name for method in methods] == ["base", "shared words", "RankGPT", "SetR-ZS"]


def test_dense_returns_the_closest_first() -> None:
    retriever = DenseRetriever(POOL, WordEncoder())
    assert names(retriever.search(["green", "blue"], 2)[0])[0] == "p4"
    assert names(retriever.search(["blue"], 2)[0]) == ["p2", "p5"]
    again = DenseRetriever(POOL, WordEncoder(), retriever.vectors)
    assert again.search(["red"], 6) == retriever.search(["red"], 6)


def test_vectors_must_fit() -> None:
    with pytest.raises(ArgumentValueError, match="vectors"):
        DenseRetriever(POOL, WordEncoder(), np.ones((5, 4), dtype=np.float32))
    with pytest.raises(ArgumentTypeError, match="vectors"):
        DenseRetriever(POOL, WordEncoder(), [[1.0]])  # type: ignore[arg-type]
    with pytest.raises(ArgumentValueError, match="columns"):
        DenseRetriever(POOL, WordEncoder(), np.ones((6, 4), dtype=np.float32)).search(["blue"])
    with pytest.raises(ArgumentValueError, match="questions"):
        DenseRetriever(POOL, WordEncoder()).search([])


def test_every_bridge_is_appended() -> None:
    asked: list[str] = []

    class Recorder:
        name = "recorder"

        def score(self, query: str, passages: Sequence[Passage]) -> list[float]:
            asked.append(query)
            return [0.0] * len(passages)

    utility_scores(Recorder(), "Where was Jerome born?", ["Rome", "Jerome"], POOL)
    RelevanceReranker(Recorder()).rerank("Where was Jerome born?", POOL, ["Rome", "Rome"])
    assert asked == ["Where was Jerome born? Rome Jerome", "Where was Jerome born? Rome Rome"]


def test_long_permutation_has_room() -> None:
    pool = [Passage(str(number), "", "text") for number in range(400)]
    model = ScriptedModel(["[1]"] * 2)
    ListwiseReranker(model, RerankSettings(pool_size=400)).rerank("blue", pool)
    ListwiseReranker(model).rerank("blue", pool)
    assert [request.max_tokens for request in model.requests] == [3200, 1024]


class OtherEncoder(WordEncoder):
    @property
    def name(self) -> str:
        return "other"


def test_kept_vectors_answer_the_same_and_only_for_their_corpus(tmp_path: Path) -> None:
    file = tmp_path / "vectors"
    retriever = DenseRetriever(POOL, WordEncoder())
    retriever.save(file)
    assert DenseRetriever.load(file, POOL, WordEncoder()).search(["blue"]) == retriever.search(["blue"])
    with pytest.raises(ArgumentValueError, match="another corpus"):
        DenseRetriever.load(file, POOL[::-1], WordEncoder())
    with pytest.raises(ArgumentValueError, match="encoder"):
        DenseRetriever.load(file, POOL, OtherEncoder())
    file.write_bytes(file.read_bytes()[:100])
    with pytest.raises(IndexFileError, match="no embeddings"):
        DenseRetriever.load(file, POOL, WordEncoder())
    with pytest.raises(IndexFileError, match="cannot be written"):
        retriever.save(tmp_path / "none" / "vectors")
    assert [entry.name for entry in tmp_path.iterdir()] == ["vectors"]


def test_question_without_numbers_finds_nothing() -> None:
    class Broken(WordEncoder):
        def encode_queries(self, questions: Sequence[str]) -> Vectors:
            return super().encode_queries(questions) * np.float32("nan")

    with pytest.raises(ModelCallError, match="finite"):
        DenseRetriever(POOL, Broken()).search(["blue"])
