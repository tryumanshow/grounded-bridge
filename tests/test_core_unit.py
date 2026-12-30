"""The checks, settings, passages and requests of the core unit."""

import pytest

from grounded_bridge import Passage, RerankSettings
from grounded_bridge.core.contracts import ModelReply, ModelRequest, TokenUsage
from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError
from grounded_bridge.core.passages import check_pool


def test_defaults_are_those_of_the_paper() -> None:
    assert RerankSettings() == RerankSettings(50, 5, 5, 1, 200)


@pytest.mark.parametrize(
    ("field", "wrong", "kind"),
    [
        ("pool_size", 0, ArgumentValueError),
        ("pool_size", True, ArgumentTypeError),
        ("max_inserted", -1, ArgumentValueError),
        ("max_document_frequency", 2.5, ArgumentTypeError),
        ("candidate_characters", 0, ArgumentValueError),
    ],
)
def test_settings_name_the_wrong_field(field: str, wrong: object, kind: type[Exception]) -> None:
    with pytest.raises(kind, match=field):
        RerankSettings(**{field: wrong})  # type: ignore[arg-type]


def test_gate_can_be_closed_or_without_bound() -> None:
    assert RerankSettings(max_document_frequency=0).max_document_frequency == 0
    assert RerankSettings(max_document_frequency=None).max_document_frequency is None


def test_pool_keeps_the_first_candidates_in_order() -> None:
    passages = [Passage(str(number), "", "text") for number in range(4)]
    assert check_pool(passages, 3) == tuple(passages[:3])
    assert check_pool(passages, 9) == tuple(passages)


def test_pool_refuses_what_is_no_pool() -> None:
    passage = Passage("a", "", "text")
    with pytest.raises(ArgumentValueError, match="'a' twice"):
        check_pool([passage, Passage("a", "other", "words")], 5)
    with pytest.raises(ArgumentValueError, match="at least one"):
        check_pool([], 5)
    with pytest.raises(ArgumentTypeError, match=r"pool\[1\]"):
        check_pool([passage, "b"], 5)  # type: ignore[list-item]


def test_passage_names_the_wrong_field() -> None:
    with pytest.raises(ArgumentTypeError, match="title"):
        Passage("a", None, "text")  # type: ignore[arg-type]
    with pytest.raises(ArgumentValueError, match="text"):
        Passage("a", "title", " ")


def test_request_asks_for_greedy_decoding() -> None:
    assert ModelRequest("system", "prompt").temperature == 0


@pytest.mark.parametrize("examples", [("ab",), (("only one",),), ((1, 2),)])
def test_request_refuses_examples_that_are_no_pairs(examples: tuple[object, ...]) -> None:
    with pytest.raises((ArgumentTypeError, ArgumentValueError), match="examples"):
        ModelRequest("system", "prompt", examples=examples)  # type: ignore[arg-type]


def test_usage_adds_up() -> None:
    assert TokenUsage(3, 2, 1) + TokenUsage(4, 1, 1) == TokenUsage(7, 3, 2)
    with pytest.raises(ArgumentValueError, match="output_tokens"):
        TokenUsage(1, -1)
    with pytest.raises(ArgumentTypeError, match="usage"):
        ModelReply("text", None)  # type: ignore[arg-type]
