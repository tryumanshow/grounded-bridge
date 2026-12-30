"""Spec of the prompts of Appendix F: Grounded Bridge, RankGPT and SetR-ZS."""

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

QUERY = "Who was in charge of the place where Castricum is located?"
METHODS = ("bridge", "permutation", "set_selection")

BRIDGE_SYSTEM = (
    "You select a SET of passages that TOGETHER provide all evidence to answer a MULTI-HOP question. "
    "Answering requires chaining facts ACROSS passages: one passage gives an intermediate entity/fact, and "
    "ANOTHER passage-which may NOT contain the question's keywords-provides the next step about that "
    "intermediate entity. Your job is COVERAGE: pick passages that cover EVERY reasoning step."
)
PREAMBLE = (
    "Solve this as a CHAIN over the candidates "
    "(do NOT use outside knowledge; read values only from the candidate texts):"
)
STEPS = (
    "1. Decompose the question into ordered hops. "
    "2. For the FIRST hop, find the candidate that answers it; write its number AND the intermediate "
    "ENTITY/VALUE you READ FROM that candidate. "
    "3. For the NEXT hop, USE that intermediate entity to find the candidate that continues the chain-it may "
    "NOT contain the question's keywords; match on the intermediate entity instead. "
    "4. Continue hop by hop until the final answer is supported."
)
REPLY_FORM = (
    "Select the candidate numbers used across ALL hops (up to 5), then respond only with JSON "
    '{"chain":["h1: [n] -> ...", "h2: [n] -> ..."], "selected":[n,...]}.'
)
RANK_SYSTEM = "You are RankGPT, an intelligent assistant that can rank passages based on their relevancy to the query."
RANK_HEAD = (
    "I will provide you with 50 passages, each indicated by number identifier []. "
    "Rank the passages based on their relevance to query: "
)
RANK_TAIL = (
    "Rank the 50 passages above based on their relevance to the search query. The passages should be listed in "
    "descending order using identifiers. The most relevant passages should be listed first. The output format "
    "should be [] > [], e.g., [1] > [2]. Only response the ranking results, do not say any word or explain."
)
SET_SYSTEM = (
    "You are RankLLM, an intelligent assistant that can rank and select passages based on their relevancy to the query."
)
SET_STEPS = (
    "Step 1. Please list up the information requirements to answer the query. "
    "Step 2. for each requirement in Step 1, find the passages that has the information of the requirement. "
    "Step 3. Choose the passages that mostly covers clear and diverse informations to answer the query. "
    "Number of passages is unlimited."
)
SET_REPLY_FORM = 'Respond only with JSON {"selected":[n,...]}.'


def plain(text):
    """Undo typesetting: one kind of dash and quote, single spaces."""
    for curly, straight in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(curly, straight)
    text = " ".join(text.split())
    return re.sub(r" ?(?:\u2014|\u2013|---|--) ?| - ", "-", text)


def without_examples(text):
    return re.sub(r" ?\(e\.g\.[^)]*\)", "", plain(text))


def make_pool(size, text="Text of passage {}."):
    from grounded_bridge.core.passages import Passage

    return [Passage(f"p{n}", f"Title {n}", text.format(n)) for n in range(1, size + 1)]


def request_of(method, query, pool, characters=200):
    from grounded_bridge.prompts import selection_prompts

    return getattr(selection_prompts, f"{method}_request")(query, pool, characters)


def block_of(pool, characters=200):
    from grounded_bridge.prompts.selection_prompts import candidate_block

    return candidate_block(pool, characters).strip()


def reranker_of(method, model, pool, settings=None):
    from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import PhraseTagger

    if method == "permutation":
        return ListwiseReranker(model, settings)
    if method == "set_selection":
        return CoverageSelector(model, settings)
    tagger = PhraseTagger({"North Holland": "GPE"})
    index = EntityIndex({passage.passage_id: () for passage in pool}, tagger.name)
    return GroundedBridgeReranker(model, index, tagger, settings)


def scripted_reply(request):
    if "RankGPT" in request.system:
        return "[2] > [1]"
    if "RankLLM" in request.system:
        return '{"selected":[2,1]}'
    return '{"chain":["h1: [2] -> North Holland", "h2: [1] -> Johan Remkes"], "selected":[2,1]}'


# --- the candidate block


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("size", [1, 2, 50])
def test_every_prompt_holds_the_same_block_once(method, size):
    """Appendix F "render the candidate block {candidates} identically"."""
    pool = make_pool(size, "Long text {} " + "x" * 300)
    assert request_of(method, QUERY, pool).prompt.count(block_of(pool)) == 1


def test_methods_send_one_model_the_same_first_fifty():
    """Appendix F "All LLM methods share the backbone and render the candidate block"."""
    from grounded_bridge.testing.fakes import ScriptedModel

    pool = make_pool(51, "Text {} " + "y" * 300)
    model = ScriptedModel(scripted_reply)
    for method in METHODS:
        chosen = reranker_of(method, model, pool).rerank(QUERY, pool)
        assert chosen.passages[:2] == (pool[1], pool[0])
        assert chosen.usage.calls == 1
    assert len(model.requests) == 3
    for request in model.requests:
        numbered = [line for line in request.prompt.splitlines() if re.match(r"\[\d+\] Title", line)]
        assert numbered == block_of(pool[:50]).splitlines()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("query", "size"), [("", 3), ("  \n", 3), (QUERY, 0)], ids=["empty", "blank", "no-pool"])
def test_nothing_to_ask_is_refused_before_the_call(method, query, size):
    """Appendix F "All LLM methods share the backbone", and each refuses these."""
    from grounded_bridge.core.errors import ArgumentValueError
    from grounded_bridge.testing.fakes import ScriptedModel

    model = ScriptedModel(scripted_reply)
    reranker = reranker_of(method, model, make_pool(3))
    with pytest.raises(ArgumentValueError):
        reranker.rerank(query, make_pool(size))
    assert not model.requests


@pytest.mark.parametrize("size", [1, 3, 50])
def test_one_numbered_line_per_passage(size):
    """Appendix F "one passage per line as [i] title: text"; numbers start at 1 (our reading)."""
    lines = block_of(make_pool(size)).splitlines()
    assert lines == [f"[{n}] Title {n}: Text of passage {n}." for n in range(1, size + 1)]


@pytest.mark.parametrize(
    ("length", "characters", "shown"),
    [(199, 200, 199), (200, 200, 200), (201, 200, 200), (900, 200, 200), (900, 7, 7), (900, None, 900)],
)
def test_text_is_cut_and_title_stays_whole(length, characters, shown):
    """Appendix F: the text is cut to its first characters, titles stay whole (our reading of Appendix F and Table 6)."""
    from grounded_bridge.core.passages import Passage

    title = "T" * 300
    text = ("abcdefghij" * 90)[:length]
    assert block_of([Passage("p", title, text)], characters) == f"[1] {title}: {text[:shown]}"


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("characters", "shown"), [("default", 200), (12, 12), (None, 500)])
def test_length_is_a_setting_with_default_200(method, characters, shown):
    """Appendix F: the first 200 characters, and the length is a setting (our reading of Appendix F and Table 6)."""
    from grounded_bridge.core.config import RerankSettings
    from grounded_bridge.testing.fakes import ScriptedModel

    pool = make_pool(2, "z" * 500)
    settings = None
    if characters != "default":
        settings = RerankSettings(
            pool_size=50,
            selection_size=5,
            max_document_frequency=5,
            max_inserted=2,
            candidate_characters=characters,
        )
    model = ScriptedModel(scripted_reply)
    reranker_of(method, model, pool, settings).rerank(QUERY, pool)
    assert re.findall(r"Title \d: (z+)", model.requests[0].prompt) == ["z" * shown] * 2


@pytest.mark.parametrize("broken", ["one\ntwo", "one\r\ntwo", "one\n\ntwo"])
def test_line_breaks_inside_a_passage_do_not_break_its_line(broken):
    """Appendix F "one passage per line"."""
    from grounded_bridge.core.passages import Passage

    lines = block_of([Passage("a", broken, broken), Passage("b", "Next", "last")]).splitlines()
    assert len(lines) == 2
    assert lines[0].split() == ["[1]", "one", "two:", "one", "two"]
    assert lines[1] == "[2] Next: last"


def test_passage_without_title_keeps_number_and_text():
    """Appendix F "one passage per line", also when its title is empty."""
    from grounded_bridge.core.passages import Passage

    line = block_of([Passage("a", "", "Only text.")])
    assert line.startswith("[1] ")
    assert line.endswith("Only text.")
    assert len(line.splitlines()) == 1


WORDS = st.text(alphabet="abcXYZ019{}[]%", min_size=1, max_size=30)


@given(rows=st.lists(st.tuples(WORDS, WORDS), min_size=1, max_size=12), characters=st.integers(1, 40))
def test_prop_lines_are_the_pool_in_order(rows, characters):
    """Appendix F "one passage per line", for any titles and texts."""
    from grounded_bridge.core.passages import Passage

    pool = [Passage(str(place), title, text) for place, (title, text) in enumerate(rows)]
    expected = [f"[{n}] {title}: {text[:characters]}" for n, (title, text) in enumerate(rows, start=1)]
    assert block_of(pool, characters).splitlines() == expected


# --- what holds for every prompt


@pytest.mark.parametrize(
    ("method", "system"),
    [("bridge", BRIDGE_SYSTEM), ("permutation", RANK_SYSTEM), ("set_selection", SET_SYSTEM)],
)
def test_prompt_is_the_printed_one_and_nothing_else(method, system):
    """Appendix F "prompt below, verbatim up to typesetting"."""
    pool = make_pool(50)
    block = plain(block_of(pool))
    printed = {
        "bridge": f"Question: {QUERY} {block} {PREAMBLE} {STEPS} {REPLY_FORM}",
        "permutation": f"{RANK_HEAD}{QUERY} {block} {RANK_TAIL}",
        "set_selection": f"{block} Query: {QUERY} {SET_STEPS} {SET_REPLY_FORM}",
    }
    request = request_of(method, QUERY, pool)
    assert plain(request.system) == system
    # a full stop after the question of RankGPT is typesetting
    assert without_examples(request.prompt).replace(f"{QUERY}. ", f"{QUERY} ") == printed[method]
    assert request.examples == ()
    assert request.temperature == 0


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "query", ["What is {q} in {candidates}?", "Is 100% of {0} {{x}} \\1 %s?", "카스트리큄은 어디?"]
)
def test_question_and_passages_go_in_as_they_are(method, query):
    """Appendix F "prompt below, verbatim up to typesetting", also of what is filled in."""
    from grounded_bridge.core.passages import Passage

    pool = [Passage("a", "{q}", "{candidates} and {query} %s \\2"), Passage("b", "B", "{}")]
    prompt = request_of(method, query, pool).prompt
    assert prompt.count(query) == 1
    assert "[1] {q}: {candidates} and {query} %s \\2\n[2] B: {}" in prompt


# --- F.1 Grounded Bridge


@pytest.mark.parametrize("size", [1, 50])
def test_only_the_bridge_prompt_binds_values_to_the_pool(size):
    """Appendix F.1 "read values only from the candidate texts"; the baselines get no such cue."""
    pool = make_pool(size)
    rule = "do NOT use outside knowledge; read values only from the candidate texts"
    prompt = plain(request_of("bridge", QUERY, pool).prompt)
    assert prompt.count(rule) == 1
    assert prompt.index(rule) > prompt.index(f"[{size}] Title {size}:")
    for method in ("permutation", "set_selection"):
        assert "outside knowledge" not in request_of(method, QUERY, pool).prompt


@pytest.mark.parametrize("size", [1, 50])
def test_bridge_system_message(size):
    """Appendix F.1 "You select a SET of passages that TOGETHER"."""
    assert plain(request_of("bridge", QUERY, make_pool(size)).system) == BRIDGE_SYSTEM


def test_question_then_candidates_then_preamble():
    """Appendix F.1 "read values only from the candidate texts" closes the preamble."""
    pool = make_pool(3)
    prompt = plain(request_of("bridge", QUERY, pool).prompt)
    assert prompt.startswith(f"Question: {QUERY} {plain(block_of(pool))} {PREAMBLE} 1. Decompose")


def test_numbered_instructions():
    """Appendix F.1 "Decompose the question into ordered hops"."""
    prompt = request_of("bridge", QUERY, make_pool(3)).prompt
    assert f"{PREAMBLE} {STEPS} Select the candidate numbers" in without_examples(prompt)


@pytest.mark.parametrize(
    ("before", "example"),
    [
        ("you READ FROM that candidate", "h1: [8] -> designer = Ralph Rapson"),
        ("match on the intermediate entity instead", "h2: [23] -> Ralph Rapson died in Minneapolis"),
    ],
)
def test_inline_examples_follow_their_step(before, example):
    """Appendix F.1 "write its number AND the intermediate ENTITY/VALUE", with the printed example."""
    prompt = plain(request_of("bridge", QUERY, make_pool(3)).prompt)
    assert re.search(re.escape(before) + r" \(e\.g\.,? [\"'`]?" + re.escape(example), prompt)


def test_prompt_asks_for_up_to_five():
    """Appendix F.1 "Select the candidate numbers used across ALL hops (up to 5)"."""
    prompt = plain(request_of("bridge", QUERY, make_pool(50)).prompt)
    assert prompt.count("Select the candidate numbers used across ALL hops (up to 5),") == 1
    assert re.findall(r"up to (\d+)", prompt) == ["5"]


def test_prompt_ends_with_the_reply_form():
    """Appendix F.1 "Select the candidate numbers used across ALL hops", then the form of the reply."""
    request = request_of("bridge", QUERY, make_pool(3))
    assert plain(request.prompt).endswith(REPLY_FORM)
    schema = request.reply_schema
    assert schema is None or set(schema["properties"]) == {"chain", "selected"}


def test_reply_in_the_printed_form_is_read():
    """Appendix F.1 "respond only with JSON {"chain":["h1: [n] -> ..."", with the reply of Appendix H."""
    from grounded_bridge.method.chain import parse_chain

    hops = ("h1: [1] -> North Holland (Castricum is in North Holland)", "h2: [41] -> Johan Remkes")
    chain = parse_chain(f'{{"chain":["{hops[0]}", "{hops[1]}"], "selected":[1,41]}}')
    assert chain.hops == hops
    assert chain.selected == (1, 41)
    assert chain.cited_numbers(50) == (1, 41)


# --- F.2 RankGPT


def test_permutation_system_message():
    """Appendix F.2 "RankGPT, an intelligent assistant that can rank passages"."""
    assert plain(request_of("permutation", QUERY, make_pool(50)).system) == RANK_SYSTEM


def test_permutation_user_message():
    """Appendix F.2: the parts left out with dots are the published text (our reading of Appendix F.2)."""
    pool = make_pool(50)
    request = request_of("permutation", QUERY, pool)
    prompt = plain(request.prompt)
    head, block, tail = prompt.partition(plain(block_of(pool)))
    assert block
    assert head.strip().removesuffix(".") == RANK_HEAD + QUERY
    assert tail.strip() == RANK_TAIL
    assert prompt.count(QUERY) == 1


def test_ranking_is_asked_as_text_not_json():
    """Appendix F.2 "Only response the ranking results"."""
    request = request_of("permutation", QUERY, make_pool(50))
    assert request.reply_schema is None
    assert "JSON" not in request.prompt


# --- F.3 SetR-ZS


def test_set_selection_system_message():
    """Appendix F.3 "RankLLM, an intelligent assistant that can rank and select passages"."""
    assert plain(request_of("set_selection", QUERY, make_pool(50)).system) == SET_SYSTEM


@pytest.mark.parametrize("size", [1, 50])
def test_candidates_then_query_then_three_steps(size):
    """Appendix F.3 "Please list up the information requirements to answer the query"."""
    pool = make_pool(size)
    prompt = plain(request_of("set_selection", QUERY, pool).prompt)
    assert prompt.startswith(f"{plain(block_of(pool))} Query: {QUERY} {SET_STEPS}")


def test_prompt_ends_with_the_sentence_on_json():
    """Appendix F.3: the prompt ends with the sentence that asks for JSON (our reading of Appendix F.3)."""
    request = request_of("set_selection", QUERY, make_pool(3))
    assert plain(request.prompt).endswith(f"Number of passages is unlimited. {SET_REPLY_FORM}")
    schema = request.reply_schema
    assert schema is None or set(schema["properties"]) == {"requirements", "selected"}
