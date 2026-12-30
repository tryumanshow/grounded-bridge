"""What the scores are taken of: chains, entities, selections and the questions of PopQA."""

import json

import pytest
from helpers_retrieval_scores import ids, ranked, reply, rerank


@pytest.mark.parametrize(
    ("size", "cited", "expected"),
    [
        (8, [7, 3], ["7", "3", "1", "2", "4"]),
        (8, [5, 4, 3, 2, 1], ["5", "4", "3", "2", "1"]),
        (8, [6, 5, 4, 3, 2, 1], ["6", "5", "4", "3", "2"]),
        (5, [2], ["2", "1", "3", "4", "5"]),
        (3, [2], ["2", "1", "3"]),
    ],
    ids=["filled", "exactly five", "more than five", "pool of five", "pool below five"],
)
def test_selection_is_ordered_and_has_five(size, cited, expected):
    # "We select an ordered subset"
    chain = [f"h{hop}: [{number}] -> something" for hop, number in enumerate(cited, 1)]
    pool = ranked(size)
    chosen = rerank(pool, reply(chain, cited)).passages
    assert ids(chosen) == expected
    assert set(chosen) <= set(pool)


@pytest.mark.parametrize(
    "text",
    ["1984", "1999-05-12", "12/05/1999", "December", "May 2012", "12 July 1944", "July 4, 1776"],
)
def test_date_patterns_are_dropped(text):
    # "and discarding date patterns", our reading of §4.2
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.index.entities import keep_entities

    kept = keep_entities([Mention(text, "ORG"), Mention("Shirley Temple", "PERSON")])
    assert kept == {"shirley temple"}


@pytest.mark.parametrize("text", ["June Carter", "Apollo 13", "2001 A Space Odyssey", "Augusta"])
def test_names_with_a_month_or_a_number_stay(text):
    # "discarding date patterns" takes only digits, or a month with numbers: our reading of §4.2
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.index.entities import keep_entities

    assert keep_entities([Mention(text, "WORK_OF_ART")]) == {text.lower()}


@pytest.mark.parametrize("text", ["Shirley Temple", "SHIRLEY TEMPLE", "shirley temple"])
def test_surface_forms_are_lowercased(text):
    # "surface forms are lowercasenormalized"
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.index.entities import keep_entities, normalize_entity

    assert normalize_entity(text) == "shirley temple"
    assert keep_entities([Mention(text, "PERSON")]) == {"shirley temple"}


def test_forms_of_one_person_are_not_linked():
    # "with no entity linking or coreference resolution"
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.index.entities import keep_entities

    names = ["Shirley Temple", "Shirley Temple Black", "Temple"]
    kept = keep_entities([Mention(name, "PERSON") for name in names])
    assert kept == {"shirley temple", "shirley temple black", "temple"}


def test_index_matches_case_but_not_pronouns():
    # "no entity linking or coreference resolution"
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.testing.fakes import PhraseTagger

    corpus = [
        Passage("a", "Film", "Shirley Temple played Corliss Archer."),
        Passage("b", "Office", "SHIRLEY TEMPLE served as Chief of Protocol."),
        Passage("c", "Later", "She served as an ambassador."),
    ]
    index = EntityIndex.build(corpus, PhraseTagger({"Shirley Temple": "PERSON"}))
    assert index.document_frequency("shirley temple") == 2
    assert index.entities_of("b") == {"shirley temple"}
    assert index.entities_of("c") == frozenset()


def test_base_is_what_the_chain_cites():
    # "The base set is B=cit(τ )", in the order of the chain: our reading of §4.2 and Appendix F.1
    from grounded_bridge.method.chain import parse_chain

    chain = parse_chain(reply(["h1: [7] -> one", "h2: [3] -> two"], [9, 3, 8]))
    assert chain.cited_numbers(50) == (7, 3)
    assert chain.base_numbers(50, 5) == (7, 3)


@pytest.mark.parametrize("chain", [[], ["h1: nobody is named"]], ids=["no hop", "no number"])
@pytest.mark.parametrize(
    ("selected", "base"),
    [([9, 8, 7, 6, 5, 4], (9, 8, 7, 6, 5)), ([8, 6, 4, 9, 7], (8, 6, 4, 9, 7)), ([7, 2], (7, 2))],
    ids=["six", "five", "two"],
)
def test_without_citation_the_proposed_five_are_the_base(chain, selected, base):
    # "fall back to the top-5 that M proposes directly", our reading of §4.2 and Appendix F.1
    from grounded_bridge.method.chain import parse_chain

    parsed = parse_chain(reply(chain, selected))
    assert parsed.cited_numbers(50) == ()
    assert parsed.base_numbers(50, 5) == base


def test_fallback_reaches_the_selection():
    # "selection rather than the retriever’s relevance order"
    chosen = rerank(ranked(10), reply(["h1: nobody is named"], [9, 8, 7, 6, 5, 4])).passages
    assert ids(chosen) == ["9", "8", "7", "6", "5"]


def test_popqa_has_1000_single_hop_questions_and_8676_passages(tmp_path):
    # "PopQA single-hop 1 1,000 8,676"; made-up rows in the file form of the HippoRAG line
    from grounded_bridge.evaluation.questions import load_wikipedia_benchmark

    corpus = [{"title": f"Page {n}", "text": f"Fact number {n}."} for n in range(8676)]
    questions = [
        {
            "id": n,
            "subj": f"Page {n}",
            "prop": "occupation",
            "obj": f"job {n}",
            "s_aliases": "[]",
            "o_aliases": "[]",
            "s_wiki_title": f"Page {n}",
            "o_wiki_title": f"job {n}",
            "question": f"What is the occupation of Page {n}?",
            "possible_answers": json.dumps([f"job {n}"]),
            "paragraphs": [
                {**corpus[n], "is_supporting": True},
                {**corpus[n + 1], "is_supporting": False},
            ],
        }
        for n in range(1000)
    ]
    questions_file, corpus_file = tmp_path / "popqa.json", tmp_path / "popqa_corpus.json"
    questions_file.write_text(json.dumps(questions), encoding="utf-8")
    corpus_file.write_text(json.dumps(corpus), encoding="utf-8")
    benchmark = load_wikipedia_benchmark(questions_file, corpus_file)
    assert (len(benchmark.questions), len(benchmark.corpus)) == (1000, 8676)
    assert all(question.bridges == () for question in benchmark.questions)
    titles = {passage.passage_id: passage.title for passage in benchmark.corpus}
    for number, question in enumerate(benchmark.questions):
        assert [titles[gold] for gold in question.gold_ids] == [f"Page {number}"]


def test_chain_strings_and_numbers_are_read():
    # "reads the cited passage numbers and the chain string from the returned JSON"
    from grounded_bridge.method.chain import parse_chain

    hops = ("h1: [8] -> designer = Ralph Rapson", "h2: [23] -> Ralph Rapson died in Minneapolis")
    chain = parse_chain(reply(hops, [8, 23]))
    assert chain.hops == hops
    assert chain.selected == (8, 23)
    assert chain.cited_numbers(50) == (8, 23)


@pytest.mark.parametrize("in_chain", [True, False], ids=["chain", "selected"])
@pytest.mark.parametrize(
    ("numbers", "kept"),
    [
        ([50, 1], (50, 1)),
        ([51, 2], (2,)),
        ([0, 2], (2,)),
        ([4, 2, 4], (4, 2)),
    ],
    ids=["last and first", "past the pool", "zero", "repeated"],
)
def test_unusable_numbers_are_dropped(in_chain, numbers, kept):
    # "reads the cited passage numbers", our reading of Appendix F.1
    from grounded_bridge.method.chain import parse_chain

    hops = [f"h{hop}: [{number}] -> thing" for hop, number in enumerate(numbers, 1)]
    text = reply(hops, [9]) if in_chain else reply(["h1: nobody is named"], numbers)
    assert parse_chain(text).base_numbers(50, 5) == kept


@pytest.mark.parametrize(
    "text",
    ["The answer is in [1] and [2].", "[1] > [2]", '{"selected": [1, 2]}', '{"chain": ["h1: [1]'],
    ids=["prose", "permutation", "no chain", "cut off"],
)
def test_reply_without_the_json_is_an_error(text):
    # "from the returned JSON", our reading of Appendix F.1: never the order of the retriever instead
    from grounded_bridge.core.errors import ModelReplyError

    with pytest.raises(ModelReplyError):
        rerank(ranked(8), text)


def test_chain_cites_rank_41():
    # "citing the rank-41 pool passage about the provincial commissioner", our reading of Appendix F
    from grounded_bridge.core.passages import Passage

    pool = list(ranked(50))
    pool[0] = Passage("1", "Castricum", "Castricum is a town in North Holland.")
    pool[40] = Passage("41", "Commissioner", "Johan Remkes was the provincial commissioner.")
    hops = [
        "h1: [1] -> North Holland (Castricum is in North Holland)",
        "h2: [41] -> Johan Remkes",
    ]
    labels = {"North Holland": "GPE", "Johan Remkes": "PERSON"}
    selection = rerank(pool, reply(hops, [1, 41]), labels)
    assert ids(selection.passages) == ["1", "41", "2", "3", "4"]
    assert selection.chain.cited_numbers(50) == (1, 41)
    assert selection.chain.statements() == (
        "North Holland (Castricum is in North Holland)",
        "Johan Remkes",
    )
    assert selection.bridges == {"north holland", "johan remkes"}


def test_the_same_rank_is_outside_a_pool_of_forty():
    # "citing the rank-41 pool passage", our reading of Appendix F: [40] is the last of forty
    from grounded_bridge.method.chain import parse_chain

    chain = parse_chain(reply(["h1: [40] -> North Holland", "h2: [41] -> Johan Remkes"], [40]))
    assert chain.cited_numbers(40) == (40,)
