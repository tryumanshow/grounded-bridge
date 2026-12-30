"""The prompts, and the reading of their replies."""

import pytest

from grounded_bridge import Passage
from grounded_bridge.core.errors import ModelReplyError
from grounded_bridge.prompts.reader_prompts import next_hop_request, read_request
from grounded_bridge.prompts.selection_prompts import (
    bridge_request,
    candidate_block,
    candidate_numbers,
    permutation_request,
    read_selected,
    set_selection_request,
)

POOL = [Passage("a", "Castricum", "A town\nin  North Holland."), Passage("b", "", "x" * 300)]


def test_candidates_are_one_numbered_line_each() -> None:
    first, second = candidate_block(POOL, 200).split("\n")
    assert first == "[1] Castricum: A town in North Holland."
    assert second == "[2] " + "x" * 200
    assert candidate_block(POOL, None).endswith("x" * 300)


def test_all_prompts_show_the_same_candidates() -> None:
    block = candidate_block(POOL, 200)
    for make in (bridge_request, permutation_request, set_selection_request):
        request = make("Who {was} it?", POOL, 200)
        assert block in request.prompt
        assert "Who {was} it?" in request.prompt


def test_bridge_prompt_asks_for_chain_and_proposal() -> None:
    request = bridge_request("Who?", POOL, 200)
    assert request.prompt.startswith("Question: Who?\n")
    assert request.reply_schema is not None
    assert request.reply_schema["required"] == ["chain", "selected"]


def test_permutation_prompt_counts_the_pool() -> None:
    assert "Rank the 2 passages above" in permutation_request("Who?", POOL, 200).prompt


def test_reader_sees_one_example_and_whole_passages() -> None:
    request = read_request("Who?", POOL)
    assert len(request.examples) == 1
    assert request.examples[0][1].endswith("Answer: 1862.")
    assert "x" * 300 in request.prompt
    assert request.prompt.endswith("Question: Who?\nThought: ")
    assert "$$" not in request.examples[0][0]


def test_next_hop_prompt_shows_the_thoughts() -> None:
    assert "Thoughts so far: none" in next_hop_request("Who?", POOL, []).prompt
    assert "Thoughts so far: One. Two." in next_hop_request("Who?", POOL, ["One.", "Two."]).prompt


@pytest.mark.parametrize(
    "reply", ["", "[1, 2]", "no", '{"selected": 3}', '{"selected": ["1"]}', '{"selected": [true]}']
)
def test_reply_without_numbers_is_an_error(reply: str) -> None:
    with pytest.raises(ModelReplyError):
        read_selected(reply)


def test_numbers_outside_the_pool_and_repeats_are_dropped() -> None:
    assert read_selected('```json\n{"selected": [3, 1]}\n```')[1] == (3, 1)
    assert candidate_numbers([3, 0, 1, 3, 51, -2], 50) == (3, 1)


def test_bridge_prompt_asks_for_as_many_passages_as_are_selected() -> None:
    assert "used across ALL hops (up to 3), then" in bridge_request("Who?", POOL, 200, 3).prompt
    assert bridge_request("Who?", POOL, 200) == bridge_request("Who?", POOL, 200, 5)
