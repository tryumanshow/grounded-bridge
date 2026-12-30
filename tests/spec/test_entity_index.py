"""Spec of the corpus entity index: what it holds, what it counts, and that it outlives its process."""

import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import pytest
from helpers_entity_index import (
    CHAIN_REPLY,
    EXPECTED,
    LABELS,
    QUESTION,
    RecordingTagger,
    castricum_corpus,
    ids,
    observed,
    rerank,
)
from hypothesis import given, settings
from hypothesis import strategies as st

ENTITY = st.text(alphabet="abcdé한", min_size=4, max_size=7)
CORPUS_ENTITIES = st.dictionaries(
    st.text(alphabet="abc1é/-", min_size=1, max_size=6), st.lists(ENTITY, max_size=5), min_size=1, max_size=12
)


def build(corpus, labels):
    from grounded_bridge.index.entity_index import EntityIndex

    return EntityIndex.build(corpus, RecordingTagger(labels))


# §4.3: the index


def test_index_maps_each_passage_to_its_entities():
    """§4.3 "mapping each corpus passage to its set of entities from the vocabulary E"."""
    index = build(castricum_corpus(), LABELS)
    assert index.entities_of("castricum") == frozenset({"north holland"})
    assert index.entities_of("remkes") == frozenset({"north holland", "johan remkes"})
    assert index.entities_of("filler1") == frozenset()
    assert len(index) == 7
    assert index.tagger_name == "phrases"


def test_index_reads_title_full_stop_and_text():
    """Our reading of §4.3: the index reads the title, a full stop, and the text of a passage."""
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.index.entity_index import EntityIndex

    tagger = RecordingTagger({"North Holland": "GPE", "Johan Remkes": "PERSON"})
    index = EntityIndex.build([Passage("p", "Johan Remkes", "He governed North Holland")], tagger)
    assert len(tagger.texts) == 1
    assert re.fullmatch(r"Johan Remkes\.\s*He governed North Holland", tagger.texts[0].strip())
    assert index.entities_of("p") == frozenset({"johan remkes", "north holland"})


def test_passage_without_title_is_indexed_by_its_text():
    """§4.3 "mapping each corpus passage to its set of entities"; a title may be empty."""
    from grounded_bridge.core.passages import Passage

    index = build([Passage("p", "", "He governed North Holland")], LABELS)
    assert index.entities_of("p") == frozenset({"north holland"})


@pytest.mark.parametrize(
    ("phrase", "label", "kept"),
    [
        *[
            ("Blue Harbor", label, True)
            for label in ["PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "FAC", "EVENT", "NORP", "PRODUCT", "LAW"]
        ],
        *[("Blue Harbor", label, False) for label in ["DATE", "CARDINAL", "MONEY", "LANGUAGE"]],
        ("Oslo", "GPE", True),
        ("Rio", "GPE", False),
        ("May 1999", "EVENT", False),
    ],
)
def test_index_keeps_the_mentions_stage_1_keeps(phrase, label, kept):
    """§4.3 "using the same tagger and normalization as Stage 1"."""
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.index.entities import keep_entities

    index = build([Passage("p", "Notes", f"We saw {phrase} there.")], {phrase: label})
    assert index.entities_of("p") == (frozenset({phrase.lower()}) if kept else frozenset())
    assert index.entities_of("p") == keep_entities([Mention(phrase, label)])


def test_chain_and_corpus_entities_match_whatever_their_case():
    """§4.3 "so chain and corpus entities match by surface form"."""
    corpus = castricum_corpus()
    tagger = RecordingTagger(LABELS)
    selection = rerank(build(corpus, LABELS), tagger, corpus)
    # the gold passage writes NORTH HOLLAND, the chain North Holland
    assert ids(selection.inserted) == ["remkes"]
    assert ids(selection.passages) == ["castricum", "remkes", "filler1", "filler2", "filler3"]


def test_index_of_another_tagger_is_refused():
    """§4.3 "using the same tagger and normalization as Stage 1"."""
    from grounded_bridge.core.errors import ArgumentValueError
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import ScriptedModel

    index = build(castricum_corpus(), LABELS)
    with pytest.raises(ArgumentValueError):
        GroundedBridgeReranker(ScriptedModel([CHAIN_REPLY]), index, RecordingTagger(LABELS, "another"))


def test_corpus_that_names_a_passage_twice_is_refused():
    """§4.3 "mapping each corpus passage to its set": two passages of one name have no single set."""
    from grounded_bridge.core.errors import ArgumentValueError

    corpus = castricum_corpus()
    with pytest.raises(ArgumentValueError):
        build([*corpus, corpus[0]], LABELS)


@pytest.mark.parametrize("wrong", ["corpus", "tagger"])
def test_build_names_the_argument_of_the_wrong_type(wrong):
    """§4.3 "we build a corpus named-entity index": from passages and a tagger, nothing else."""
    from grounded_bridge.core.errors import ArgumentTypeError
    from grounded_bridge.index.entity_index import EntityIndex

    arguments = {"corpus": castricum_corpus(), "tagger": RecordingTagger(LABELS)}
    arguments[wrong] = ["just text"] if wrong == "corpus" else object()
    with pytest.raises(ArgumentTypeError, match=wrong):
        EntityIndex.build(**arguments)


# §4.3: the global document frequency


@settings(max_examples=60, deadline=None)
@given(entities=CORPUS_ENTITIES)
def test_prop_frequency_counts_passages_that_hold_the_entity(entities):
    """§4.3 "the global document frequency df(e)": the number of passages p with e in phi(p)."""
    from grounded_bridge.index.entity_index import EntityIndex

    index = EntityIndex(entities, "phrases")
    expected = Counter(name for names in entities.values() for name in set(names))
    assert {name: index.document_frequency(name) for name in expected} == dict(expected)
    assert all(index.entities_of(key) == frozenset(names) for key, names in entities.items())
    assert len(index) == len(entities)
    # longer than any entity drawn, so in no passage
    assert index.document_frequency("abcdabcdabcd") == 0


def test_repeated_mentions_in_one_passage_count_once():
    """§4.3 "global document frequency df(e)": documents are counted, not mentions."""
    from grounded_bridge.core.passages import Passage

    corpus = [
        Passage("a", "North Holland", "North Holland is flat. NORTH HOLLAND is green."),
        Passage("b", "Towns", "Castricum is in North Holland."),
    ]
    assert build(corpus, LABELS).document_frequency("north holland") == 2


def test_frequency_is_independent_of_the_retriever():
    """§4.3 "global document frequency": neither pools nor the order of passages change a count."""
    corpus = castricum_corpus()
    index = build(corpus, LABELS)
    backwards = build(corpus[::-1], LABELS)
    for pool in (corpus, corpus[:2], corpus[::-1]):
        rerank(index, RecordingTagger(LABELS), pool)
        for name in ("north holland", "johan remkes"):
            assert index.document_frequency(name) == backwards.document_frequency(name)
    assert index.document_frequency("north holland") == 2
    assert index.document_frequency("johan remkes") == 1


# §4.3: the gate looks at the corpus, not at the pool


@pytest.mark.parametrize(
    ("in_pool", "outside", "passes"),
    [(1, 5, False), (1, 4, True), (5, 0, True), (6, 0, False)],
    ids=["rare in pool only", "at the bound", "common in pool only", "common in both"],
)
def test_gate_uses_corpus_frequency_not_pool_frequency(in_pool, outside, passes):
    """§4.3 "keyed to the global document frequency, not the pool frequency"."""
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.method.grounding import gate_bridges

    first = Passage("first", "Notes", "The town lies in the west.")
    fillers = [Passage(f"filler{n}", "Garden", f"Tulip bed number {n}.") for n in range(1, 6)]
    holders = [Passage(f"holder{n}", "Travel", f"Trip {n} went to France.") for n in range(in_pool + outside)]
    pool = [first, *fillers, *holders[:in_pool]]
    labels = {"France": "GPE"}
    index = build([first, *fillers, *holders], labels)

    assert gate_bridges({"france"}, index, 5) == (frozenset({"france"}) if passes else frozenset())
    reply = '{"chain":["h1: [1] -> France"], "selected":[1]}'
    selection = rerank(index, RecordingTagger(labels), pool, reply)
    assert ids(selection.inserted) == (["holder0"] if passes else [])
    expected = ["first", "holder0", "filler1", "filler2", "filler3"] if passes else ids(pool[:5])
    assert ids(selection.passages) == expected


# Table 3: MuSiQue


def test_musique_sized_benchmark_is_read_and_indexed(tmp_path):
    """Table 3 "multi-hop 2–4 1,000 11,656": hops, questions and passages of MuSiQue."""
    from grounded_bridge.evaluation.questions import load_wikipedia_benchmark

    corpus = [{"title": f"Page {n}", "text": f"Fact {n} is on this page."} for n in range(11_656)]
    for place in (0, 5_000, 11_655):
        corpus[place]["text"] = f"Fact {place} is about North Holland."
    questions = []
    for number in range(1_000):
        hops = 2 + number % 3
        pages = range(number * 4, number * 4 + hops)
        questions.append(
            {
                "id": f"{hops}hop__{number}",
                "question": f"What does chain {number} end in?",
                "answer": f"answer {hops}",
                "answer_aliases": [],
                "answerable": True,
                "paragraphs": [
                    {
                        "idx": idx,
                        "title": corpus[page]["title"],
                        "paragraph_text": corpus[page]["text"],
                        "is_supporting": True,
                    }
                    for idx, page in enumerate(pages)
                ],
                "question_decomposition": [
                    {"id": idx, "question": f"step {idx}", "answer": f"answer {idx + 1}", "paragraph_support_idx": idx}
                    for idx in range(hops)
                ],
            }
        )
    questions_file, corpus_file = tmp_path / "musique.json", tmp_path / "musique_corpus.json"
    questions_file.write_text(json.dumps(questions), encoding="utf-8")
    corpus_file.write_text(json.dumps(corpus), encoding="utf-8")

    benchmark = load_wikipedia_benchmark(questions_file, corpus_file)
    assert len(benchmark.questions) == 1_000
    assert len(benchmark.corpus) == 11_656
    assert [len(question.hops) for question in benchmark.questions[:3]] == [2, 3, 4]
    assert {len(question.hops) for question in benchmark.questions} == {2, 3, 4}
    assert all(len(question.gold_ids) == len(question.hops) for question in benchmark.questions)
    assert benchmark.questions[2].bridges == ("answer 1", "answer 2", "answer 3")

    index = build(benchmark.corpus, LABELS)
    assert len(index) == 11_656
    assert index.document_frequency("north holland") == 3
    assert index.entities_of(benchmark.corpus[-1].passage_id) == frozenset({"north holland"})


# §4.3: one pass, reused


def test_corpus_is_tagged_once_and_reused_across_retrievers():
    """§4.3 "pass over the corpus, reused across retrievers"."""
    from grounded_bridge.index.entity_index import EntityIndex

    corpus = castricum_corpus()
    tagger = RecordingTagger(LABELS)
    index = EntityIndex.build(corpus, tagger)
    assert len(tagger.texts) == len(corpus)
    for passage in corpus:
        assert sum(passage.text in text for text in tagger.texts) == 1

    tagger.texts.clear()
    dense, graph = corpus, [corpus[0], corpus[6], *corpus[1:6]]
    assert ids(rerank(index, tagger, dense).passages)[:2] == ["castricum", "remkes"]
    assert ids(rerank(index, tagger, graph).passages)[:2] == ["castricum", "remkes"]
    # only the chains are read now, no passage again
    assert tagger.texts
    assert not [text for text in tagger.texts for passage in corpus if passage.text in text]


# §5: examples in the prompts


@pytest.mark.parametrize(
    ("module", "method", "reply"),
    [
        ("method.reranker", "GroundedBridgeReranker", CHAIN_REPLY),
        ("baselines.model_choice", "ListwiseReranker", "[1] > [2]"),
        ("baselines.model_choice", "CoverageSelector", '{"selected":[1,2]}'),
    ],
)
def test_rerankers_are_asked_without_examples(module, method, reply):
    """§5 "rerankers zero-shot; the reader uses a fixed one-shot"."""
    from importlib import import_module

    from grounded_bridge.testing.fakes import ScriptedModel

    corpus = castricum_corpus()
    model = ScriptedModel([reply])
    grounding = (build(corpus, LABELS), RecordingTagger(LABELS)) if method == "GroundedBridgeReranker" else ()
    reranker = getattr(import_module(f"grounded_bridge.{module}"), method)(model, *grounding)
    reranker.rerank(QUESTION, corpus)
    assert [request.examples for request in model.requests] == [()]


def test_reader_shows_the_same_single_worked_example_every_time():
    """§5 "the reader uses a fixed one-shot chain-of-thought demonstration"; our reading of §5."""
    from grounded_bridge.evaluation.reader import Reader
    from grounded_bridge.testing.fakes import ScriptedModel

    corpus = castricum_corpus()
    model = ScriptedModel(["He led the province.\nAnswer: Johan Remkes"] * 2)
    reader = Reader(model)
    reader.answer(QUESTION, corpus[:5])
    reader.answer("When do tulips flower?", corpus[1:3])
    first, second = model.requests
    assert len(first.examples) == 1
    assert first.examples == second.examples
    shown_question, shown_answer = first.examples[0]
    assert QUESTION not in shown_question
    thought, mark, final = shown_answer.rpartition("Answer:")
    assert mark
    assert final.strip()
    # a chain of thought comes before the answer
    assert len(thought.split()) > len(final.split())


def test_reader_sees_selected_passages_whole():
    """Our reading of §5: the reader sees the selected passages whole."""
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.prompts.reader_prompts import read_request

    text = "The province has many towns. " * 100 + "Its last commissioner was Johan Remkes."
    assert text in read_request(QUESTION, [Passage("long", "North Holland", text)]).prompt


# §8: one backbone


def test_embedder_is_e5_and_the_model_of_the_paper_is_named():
    """§8 "one embedder–reader backbone (e5 + Qwen2.5)"."""
    from grounded_bridge.adapters.openai_model import OpenAIModel
    from grounded_bridge.adapters.sentence_encoder import SentenceEncoder
    from grounded_bridge.core.config import ENCODER_NAME, PAPER_MODEL

    assert ENCODER_NAME.endswith("multilingual-e5-large-instruct")
    assert inspect.signature(SentenceEncoder).parameters["model_name"].default == ENCODER_NAME
    assert PAPER_MODEL.endswith("Qwen2.5-14B-Instruct-AWQ")
    # Our reading of §5: it runs through an OpenAI-compatible server
    assert OpenAIModel(PAPER_MODEL, base_url="http://127.0.0.1:9/v1").name == PAPER_MODEL


def test_default_model_is_claude():
    """Our reading of §5: differs from the paper, the default model is Claude."""
    from grounded_bridge.adapters.claude_model import ClaudeModel
    from grounded_bridge.core.config import DEFAULT_CLAUDE_MODEL

    assert DEFAULT_CLAUDE_MODEL.startswith("claude")
    assert inspect.signature(ClaudeModel).parameters["model_name"].default == DEFAULT_CLAUDE_MODEL


def test_one_model_serves_reranker_and_reader():
    """§8 "We fix one embedder–reader backbone"; our reading of §5: both sit behind the same contract."""
    from grounded_bridge.evaluation.reader import Reader
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import ScriptedModel

    corpus = castricum_corpus()
    model = ScriptedModel([CHAIN_REPLY, "He led the province.\nAnswer: Johan Remkes"])
    selection = GroundedBridgeReranker(model, build(corpus, LABELS), RecordingTagger(LABELS)).rerank(QUESTION, corpus)
    assert Reader(model).answer(QUESTION, selection.passages).text == "Johan Remkes"
    assert len(model.requests) == 2


# §8: an absolute bound


@pytest.mark.parametrize("corpus_size", [6, 6_000])
@pytest.mark.parametrize(("frequency", "passes"), [(1, True), (5, True), (6, False)])
def test_bound_is_a_count_whatever_the_corpus_size(corpus_size, frequency, passes):
    """§8 "the absolute df gate may need a relative cutoff": the bound does not grow with the corpus."""
    from grounded_bridge.core.config import RerankSettings
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.grounding import gate_bridges

    held = {f"p{n}": ["north holland"] if n < frequency else [] for n in range(corpus_size)}
    bound = RerankSettings().max_document_frequency
    kept = gate_bridges({"north holland"}, EntityIndex(held, "phrases"), bound)
    assert kept == (frozenset({"north holland"}) if passes else frozenset())


def test_share_of_the_corpus_is_no_bound():
    """§8 "the absolute df gate": a fraction is refused, the bound is a number of passages."""
    from grounded_bridge.core.config import RerankSettings
    from grounded_bridge.core.errors import ArgumentTypeError

    with pytest.raises(ArgumentTypeError, match="max_document_frequency"):
        RerankSettings(max_document_frequency=0.01)


# save and load


@pytest.mark.parametrize("as_path", [str, Path])
def test_loaded_index_answers_and_selects_the_same(tmp_path, as_path):
    """Library use: "the loaded object gives identical results on the same inputs"."""
    from grounded_bridge.index.entity_index import EntityIndex

    file = tmp_path / "corpus.index"
    index = build(castricum_corpus(), LABELS)
    index.save(as_path(file))
    assert file.is_file()
    assert observed(EntityIndex.load(as_path(file))) == observed(index) == EXPECTED


@settings(max_examples=40, deadline=None)
@given(entities=CORPUS_ENTITIES, tagger_name=st.sampled_from(["en_core_web_sm", "태거 é"]))
def test_prop_any_index_survives_the_file(entities, tagger_name):
    """Library use: "can be saved to a file and loaded back"."""
    from grounded_bridge.index.entity_index import EntityIndex

    with tempfile.TemporaryDirectory() as folder:
        EntityIndex(entities, tagger_name).save(Path(folder) / "corpus.index")
        loaded = EntityIndex.load(Path(folder) / "corpus.index")
    assert loaded.tagger_name == tagger_name
    assert len(loaded) == len(entities)
    assert {key: loaded.entities_of(key) for key in entities} == {key: frozenset(v) for key, v in entities.items()}
    counts = Counter(name for names in entities.values() for name in set(names))
    assert {name: loaded.document_frequency(name) for name in counts} == dict(counts)


@pytest.mark.parametrize("damage", ["missing", "empty", "foreign", "cut off"])
def test_file_that_holds_no_index_is_refused(tmp_path, damage):
    """Library use: "can be saved to a file and loaded back": anything else is an error, not an empty index."""
    from grounded_bridge.core.errors import IndexFileError
    from grounded_bridge.index.entity_index import EntityIndex

    file = tmp_path / "corpus.index"
    if damage == "cut off":
        build(castricum_corpus(), LABELS).save(file)
        whole = file.read_bytes()
        file.write_bytes(whole[: len(whole) // 2])
    elif damage != "missing":
        file.write_bytes(b"" if damage == "empty" else b"these are notes, not an index\n")
    with pytest.raises(IndexFileError):
        EntityIndex.load(file)


@pytest.mark.parametrize("action", ["save", "load"])
def test_path_of_the_wrong_type_is_named(action):
    """Library use: "saved to a file and loaded back": the file is given by its path."""
    from grounded_bridge.core.errors import ArgumentTypeError
    from grounded_bridge.index.entity_index import EntityIndex

    call = build(castricum_corpus(), LABELS).save if action == "save" else EntityIndex.load
    with pytest.raises(ArgumentTypeError, match="path"):
        call(3.5)


# another process


def run_fresh(code, file):
    """Run code in a new interpreter that finds the package and the helper of this file."""
    import grounded_bridge

    places = [str(Path(grounded_bridge.__file__).parents[1]), str(Path(__file__).parent)]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(places), "PYTHONHASHSEED": "7"}
    command = [sys.executable, "-c", code, str(file)]
    return subprocess.run(command, capture_output=True, text=True, env=environment, timeout=120, check=False)


LOAD_THERE = """
import json, sys
from helpers_entity_index import observed
from grounded_bridge import EntityIndex
print(json.dumps(observed(EntityIndex.load(sys.argv[1]))))
"""

SAVE_THERE = """
import sys
from helpers_entity_index import LABELS, RecordingTagger, castricum_corpus
from grounded_bridge import EntityIndex
EntityIndex.build(castricum_corpus(), RecordingTagger(LABELS)).save(sys.argv[1])
"""


def test_fresh_process_loads_the_index_with_identical_results(tmp_path):
    """Library use: "loaded and used in a separate, freshly started Python process"."""
    index = build(castricum_corpus(), LABELS)
    index.save(tmp_path / "corpus.index")
    out = run_fresh(LOAD_THERE, tmp_path / "corpus.index")
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == observed(index) == EXPECTED


def test_index_saved_by_a_fresh_process_is_usable_here(tmp_path):
    """Library use: "An object saved by one process can be loaded"."""
    from grounded_bridge.index.entity_index import EntityIndex

    out = run_fresh(SAVE_THERE, tmp_path / "corpus.index")
    assert out.returncode == 0, out.stderr
    assert observed(EntityIndex.load(tmp_path / "corpus.index")) == EXPECTED
