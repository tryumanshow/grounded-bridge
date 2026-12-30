"""Spec: the two baselines that let a language model choose, RankGPT and SetR-ZS."""

import pytest
from helpers_model_choice import (
    QUESTION,
    everything,
    flat,
    ids,
    line,
    make_pool,
    make_settings,
    names,
    permutation,
    selected,
)

LISTWISE = "ListwiseReranker"
COVERAGE = "CoverageSelector"


def run(kind, replies, pool, settings=None):
    """Rerank a pool with one baseline; return the selection and the requests it made."""
    from grounded_bridge.baselines import model_choice
    from grounded_bridge.testing.fakes import ScriptedModel

    model = ScriptedModel(replies)
    selection = getattr(model_choice, kind)(model, settings).rerank(QUESTION, pool)
    return selection, model.requests


@pytest.mark.parametrize(("size", "read"), [(50, 50), (49, 49), (51, 50), (60, 50), (1, 1)])
def test_one_context_holds_the_whole_pool(size, read):
    """§5 "reads all 50 candidates in one context": one call, no sliding window."""
    selection, requests = run(LISTWISE, [permutation(range(read, 0, -1))], make_pool(size))
    assert len(requests) == 1
    lines = [text.strip() for text in requests[0].prompt.splitlines()]
    assert [text for text in lines if text.startswith("[") and "Town" in text] == [
        line(number) for number in range(1, read + 1)
    ]
    assert selection.usage.calls == 1
    assert names(selection.passages) == ids(*range(read, max(read - 5, 0), -1))


def test_cost_is_that_of_the_one_reply():
    """§5 "and emits a permutation": the usage is what the scripted model reports for it."""
    from grounded_bridge.testing.fakes import ScriptedModel

    reply = permutation(range(50, 0, -1))
    selection, requests = run(LISTWISE, [reply], make_pool(50))
    assert selection.usage == ScriptedModel([reply]).complete(requests[0]).usage
    assert selection.usage.output_tokens > 0


def test_same_budget_as_the_other_reranker():
    """§5 "same single-context budget": both baselines show the same candidates in one call."""
    pool = make_pool(60)
    _, listwise = run(LISTWISE, [permutation(range(1, 51))], pool)
    _, coverage = run(COVERAGE, [selected([1, 2, 3, 4, 5])], pool)
    assert len(listwise) == len(coverage) == 1
    for number in range(1, 51):
        assert line(number) in listwise[0].prompt
        assert line(number) in coverage[0].prompt
    assert "Town 51:" not in listwise[0].prompt + coverage[0].prompt


def test_prompt_is_the_verbatim_one():
    """Appendix F.2 "uses the verbatim RankGPT permutation prompt"."""
    _, requests = run(LISTWISE, [permutation(range(1, 51))], make_pool(50))
    request = requests[0]
    assert flat(request.system) == (
        "You are RankGPT, an intelligent assistant that can rank passages based on their relevancy to the query."
    )
    prompt = flat(request.prompt)
    parts = [
        "I will provide you with 50 passages",
        f"Rank the passages based on their relevance to query: {QUESTION}",
        line(1),
        line(50),
        "Rank the 50 passages above",
        "The output format should be [] > [], e.g., [1] > [2].",
        "Only response the ranking results, do not say any word or explain.",
    ]
    places = [prompt.find(part) for part in parts]
    assert -1 not in places
    assert places == sorted(places)


def test_single_window_is_zero_shot_plain_text():
    """Appendix F.2 "over the single 50-passage window": no examples, temperature 0, no JSON asked."""
    _, requests = run(LISTWISE, [permutation(range(1, 51))], make_pool(50))
    assert len(requests) == 1
    assert requests[0].examples == ()
    assert requests[0].temperature == 0
    assert requests[0].reply_schema is None


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (permutation([41, 7, 50, 1, 23, 2, 3, *range(4, 7)]), (41, 7, 50, 1, 23)),
        (permutation([9, 8, 7, 6, 5]), (9, 8, 7, 6, 5)),
        (permutation([9, 8, 7, 6, 5, 4]), (9, 8, 7, 6, 5)),
        ("[4]>[3]>[2]>[1]>[10]", (4, 3, 2, 1, 10)),
    ],
    ids=["whole", "exactly-five", "six", "no-spaces"],
)
def test_first_five_of_the_permutation(reply, expected):
    """Appendix F.2 "We take the top-5 of the returned permutation", in its order."""
    selection, _ = run(LISTWISE, [reply], make_pool(50))
    assert names(selection.passages) == ids(*expected)


@pytest.mark.parametrize(
    ("numbers", "expected"),
    [
        ([4, 2], (4, 2, 1, 3, 5)),
        ([9, 8, 7, 6], (9, 8, 7, 6, 1)),
        ([99, 0, 51, 3], (3, 1, 2, 4, 5)),
        ([3, 3, 2, 3], (3, 2, 1, 4, 5)),
    ],
    ids=["two", "four", "outside-the-pool", "repeated"],
)
def test_missing_places_follow_the_retriever(numbers, expected):
    """Our reading of Appendix F.2: fewer than five usable numbers are filled in the order of the pool."""
    selection, _ = run(LISTWISE, [permutation(numbers)], make_pool(50))
    assert names(selection.passages) == ids(*expected)


@pytest.mark.parametrize("kind", [LISTWISE, COVERAGE])
@pytest.mark.parametrize("size", [1, 4, 5])
def test_small_pool_gives_all_it_has(kind, size):
    """Our reading of Appendix F.2: places are filled from the pool, never beyond it."""
    reply = permutation([size]) if kind == LISTWISE else selected([size])
    selection, _ = run(kind, [reply], make_pool(size))
    assert names(selection.passages) == ids(size, *range(1, size))


@pytest.mark.parametrize("kind", [LISTWISE, COVERAGE])
@pytest.mark.parametrize("wanted", [1, 3, 7])
def test_selection_size_is_a_setting(kind, wanted):
    """Appendix F.2 "take the top-5 of the" ranking, Appendix F.3 "take its first five": five is the default."""
    numbers = [12, 11, 10, 9, 8, 7, 6, 5]
    reply = permutation(numbers) if kind == LISTWISE else selected(numbers)
    selection, _ = run(kind, [reply], make_pool(20), make_settings(selection_size=wanted))
    assert names(selection.passages) == ids(*numbers[:wanted])


@pytest.mark.parametrize("reply", ["", "I cannot rank these passages."], ids=["empty", "prose"])
def test_reply_without_a_permutation_is_an_error(reply):
    """Appendix F.2 "We take the top-5 of the returned permutation": without one it is an error."""
    from grounded_bridge.core.errors import ModelReplyError

    with pytest.raises(ModelReplyError):
        run(LISTWISE, [reply], make_pool(10))


def test_runs_zero_shot_on_the_given_backbone():
    """§5 "zero-shot on the same backbone": one call, no examples, temperature 0."""
    selection, requests = run(COVERAGE, [selected([3, 1, 2, 5, 4])], make_pool(50))
    assert len(requests) == 1
    assert requests[0].examples == ()
    assert requests[0].temperature == 0
    assert selection.usage.calls == 1
    assert selection.usage.output_tokens > 0


@pytest.mark.parametrize(("size", "read"), [(1, 1), (50, 50), (51, 50)])
def test_reads_the_shared_candidates(size, read):
    """§5 "within our shared candidate scaffold": the first 50 of the pool, one per line."""
    _, requests = run(COVERAGE, [selected([1])], make_pool(size))
    lines = [text.strip() for text in requests[0].prompt.splitlines()]
    assert [text for text in lines if text.startswith("[") and "Town" in text] == [
        line(number) for number in range(1, read + 1)
    ]


def test_choice_is_that_of_the_model_handed_in():
    """§8 "our withinsetup reimplementation, not the released model": any model can answer."""
    from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
    from grounded_bridge.testing.fakes import ScriptedModel

    pool = make_pool(10)
    first = ScriptedModel([selected([10, 9, 8, 7, 6])], name="first")
    second = ScriptedModel([selected([1, 3, 5, 7, 9])], name="second")
    assert names(CoverageSelector(first).rerank(QUESTION, pool).passages) == ids(10, 9, 8, 7, 6)
    assert names(CoverageSelector(second).rerank(QUESTION, pool).passages) == ids(1, 3, 5, 7, 9)
    assert first.requests == second.requests
    name = CoverageSelector(first).name
    assert name.strip()
    assert name not in ("SetR", ListwiseReranker(first).name)


def test_instructions_are_verbatim():
    """Appendix F.3 "instructions verbatim, zero-shot on our backbone", as printed in Appendix F.3."""
    from grounded_bridge.prompts.selection_prompts import set_selection_request

    request = set_selection_request(QUESTION, make_pool(50), 200)
    assert flat(request.system) == (
        "You are RankLLM, an intelligent assistant that can rank and select passages "
        "based on their relevancy to the query."
    )
    prompt = flat(request.prompt)
    parts = [
        line(1),
        line(50),
        f"Query: {QUESTION}",
        "Step 1. Please list up the information requirements to answer the query.",
        "Step 2. for each requirement in Step 1, find the passages that has the information of the requirement.",
        "Step 3. Choose the passages that mostly covers clear and diverse informations to answer the query.",
        "Number of passages is unlimited.",
    ]
    places = [prompt.find(part) for part in parts]
    assert -1 not in places
    assert places == sorted(places)


def test_scaffold_is_shared_by_all_methods():
    """Appendix F.3 "candidate scaffold shared by all our LLM methods": the same block in each prompt."""
    from grounded_bridge.prompts import selection_prompts

    pool = make_pool(50)
    block = selection_prompts.candidate_block(pool, 200)
    assert [text.strip() for text in block.strip().splitlines()] == [line(n) for n in range(1, 51)]
    for build in ("bridge_request", "permutation_request", "set_selection_request"):
        assert block.strip() in getattr(selection_prompts, build)(QUESTION, pool, 200).prompt


@pytest.mark.parametrize("cue", ["bridge", "chain", "multi-hop", "hop", "intermediate"])
def test_no_bridge_cue(cue):
    """Appendix F.3 "all our LLM methods (no bridge cue)": no word about an intermediate entity."""
    _, requests = run(COVERAGE, [selected([1])], make_pool(50))
    assert cue not in everything(requests[0]).lower()


@pytest.mark.parametrize(
    "reply",
    [
        '{"selected":[8,2,6,1,9]}',
        '{ "selected": [8, 2, 6, 1, 9] }\n',
        '```json\n{"selected":[8,2,6,1,9]}\n```',
        'Step 1. The place of Castricum.\n{"selected":[8,2,6,1,9]}',
    ],
    ids=["as-printed", "spaced", "code-block", "after-the-steps"],
)
def test_reads_the_field_selected(reply):
    """Appendix F.3 "The model returns {"selected":[n,...]}": its numbers name the passages."""
    selection, _ = run(COVERAGE, [reply], make_pool(10))
    assert names(selection.passages) == ids(8, 2, 6, 1, 9)


def test_request_asks_for_that_json():
    """Our reading of Appendix F.3: the prompt ends with the sentence, and the schema names the field."""
    _, requests = run(COVERAGE, [selected([1])], make_pool(10))
    assert flat(requests[0].prompt).endswith('Respond only with JSON {"selected":[n,...]}.')
    assert requests[0].reply_schema is not None
    assert "selected" in str(requests[0].reply_schema)


@pytest.mark.parametrize(
    ("numbers", "expected"),
    [
        ([0, 4, 11, 3, -1, 2, 99, 1, 10], (4, 3, 2, 1, 10)),
        ([7, 7, 3, 7, 3, 9, 8, 6], (7, 3, 9, 8, 6)),
        ([10, 1, 9, 2, 8], (10, 1, 9, 2, 8)),
    ],
    ids=["outside-the-pool", "repeated", "first-and-last"],
)
def test_unusable_numbers_are_dropped(numbers, expected):
    """Our reading of Appendix F.1: a number outside the pool is dropped, a repeated one kept once."""
    selection, _ = run(COVERAGE, [selected(numbers)], make_pool(10))
    assert names(selection.passages) == ids(*expected)


@pytest.mark.parametrize(
    "reply",
    ["", "Passages 1 and 2.", '{"selected":[1,2', '{"chosen":[1,2]}', '{"selected":"1"}', '{"selected":null}', "[1,2]"],
    ids=["empty", "prose", "cut-off", "other-field", "text", "null", "bare-list"],
)
def test_reply_without_the_json_is_an_error(reply):
    """Our reading of Appendix F.1: it raises instead of silently returning the order of the retriever."""
    from grounded_bridge.core.errors import ModelReplyError

    with pytest.raises(ModelReplyError):
        run(COVERAGE, [reply], make_pool(10))


@pytest.mark.parametrize("count", [5, 6, 50])
def test_first_five_of_the_set(count):
    """Appendix F.3 "and we take its first five", in the order of the reply."""
    numbers = list(range(50, 50 - count, -1))
    selection, _ = run(COVERAGE, [selected(numbers)], make_pool(50))
    assert names(selection.passages) == ids(50, 49, 48, 47, 46)


@pytest.mark.parametrize(
    ("numbers", "expected"),
    [
        ([], (1, 2, 3, 4, 5)),
        ([3], (3, 1, 2, 4, 5)),
        ([9, 8, 7, 1], (9, 8, 7, 1, 2)),
        ([99, 3, 3], (3, 1, 2, 4, 5)),
    ],
    ids=["none", "one", "four", "one-usable"],
)
def test_missing_places_of_a_selection_follow_the_retriever(numbers, expected):
    """Our reading of Appendix F.2: fewer than five usable numbers are filled in the order of the pool."""
    selection, _ = run(COVERAGE, [selected(numbers)], make_pool(10))
    assert names(selection.passages) == ids(*expected)
