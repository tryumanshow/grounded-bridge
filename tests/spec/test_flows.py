"""Flow tests: from an entrance of the system map to an exit, through public interfaces only."""

import pytest
from helpers_flows import (
    KISS_HOP,
    KISS_LABELS,
    KISS_QUESTION,
    bridge_chain_model,
    bridge_questions,
    chain_reply,
    filler,
    ids,
    kiss_corpus,
    passage,
)

# ---------------------------------------------------------------- checks -> assembly


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("pool_size", 0, "ArgumentValueError"),
        ("pool_size", "50", "ArgumentTypeError"),
        ("selection_size", 0, "ArgumentValueError"),
        ("selection_size", 2.5, "ArgumentTypeError"),
        ("max_document_frequency", -1, "ArgumentValueError"),
        ("max_document_frequency", "5", "ArgumentTypeError"),
        ("max_inserted", -1, "ArgumentValueError"),
        ("max_inserted", None, "ArgumentTypeError"),
        ("candidate_characters", 0, "ArgumentValueError"),
        ("candidate_characters", "200", "ArgumentTypeError"),
    ],
)
def test_flow_checks_assembly_refuses_settings(field, value, error):
    """A setting out of range or of the wrong type is refused with its name."""
    from grounded_bridge import RerankSettings
    from grounded_bridge.core import errors

    with pytest.raises(getattr(errors, error), match=field):
        RerankSettings(**{field: value})


@pytest.mark.parametrize(
    ("argument", "value", "error"),
    [
        ("corpus", ["a text"], "ArgumentTypeError"),
        ("model", "claude", "ArgumentTypeError"),
        ("tagger", "spacy", "ArgumentTypeError"),
        ("settings", {"pool_size": 50}, "ArgumentTypeError"),
        ("query", " ", "ArgumentValueError"),
        ("query", 7, "ArgumentTypeError"),
        ("pool", [], "ArgumentValueError"),
        ("pool", "twice", "ArgumentValueError"),
    ],
)
def test_flow_checks_assembly_refuses_arguments_before_the_call(argument, value, error):
    """A wrong argument is named, and no call of the model is spent on it."""
    from grounded_bridge import open_reranker
    from grounded_bridge.core import errors
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    model = ScriptedModel([chain_reply([KISS_HOP], [7])])
    corpus = kiss_corpus()
    opening = {"corpus": corpus, "model": model, "tagger": PhraseTagger(KISS_LABELS)}
    asking = {"query": KISS_QUESTION, "pool": corpus[:50]}
    if value == "twice":
        value = [corpus[0], corpus[1], corpus[0]]
    (asking if argument in asking else opening)[argument] = value

    with pytest.raises(getattr(errors, error), match=argument):
        open_reranker(**opening).rerank(**asking)
    assert model.requests == []


@pytest.mark.parametrize(
    ("changed", "expected", "inserted"),
    [
        # "Hyperparameters: N =50, k=5, θ=5, a=1": the United States (df 6) stay out
        ({}, ["p7", "p30", "p1", "p2", "p3"], ["p30"]),
        ({"max_document_frequency": 3}, ["p7", "p30", "p1", "p2", "p3"], ["p30"]),
        ({"max_document_frequency": 2}, ["p7", "p1", "p2", "p3", "p4"], []),
        ({"max_document_frequency": 0}, ["p7", "p1", "p2", "p3", "p4"], []),
        ({"max_document_frequency": 6}, ["p7", "p10", "p1", "p2", "p3"], ["p10"]),
        ({"max_document_frequency": None}, ["p7", "p10", "p1", "p2", "p3"], ["p10"]),
        ({"max_inserted": 0}, ["p7", "p1", "p2", "p3", "p4"], []),
        ({"max_inserted": 3}, ["p7", "p30", "p35", "p1", "p2"], ["p30", "p35"]),
        ({"selection_size": 2}, ["p7", "p30"], ["p30"]),
        ({"selection_size": 7}, ["p7", "p30", "p1", "p2", "p3", "p4", "p5"], ["p30"]),
        ({"pool_size": 29}, ["p7", "p1", "p2", "p3", "p4"], []),
        ({"pool_size": 30}, ["p7", "p30", "p1", "p2", "p3"], ["p30"]),
    ],
)
def test_flow_checks_assembly_settings_reach_the_selection(changed, expected, inserted):
    """Kiss and Tell: the chain cites hop 1 only, Stage 2 inserts the query-invisible hop-2 gold.

    B' keeps the order of the chain, is cut at k and "backfilled in retriever order".
    """
    from grounded_bridge import RerankSettings, open_reranker
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    model = ScriptedModel([chain_reply([KISS_HOP], [7])])
    corpus = kiss_corpus()
    settings = RerankSettings(**changed)
    reranker = open_reranker(corpus, model=model, tagger=PhraseTagger(KISS_LABELS), settings=settings)
    # the retriever hands over more than the pool holds
    selection = reranker.rerank(KISS_QUESTION, corpus[:55])

    assert ids(selection.passages) == expected
    assert ids(selection.cited) == ["p7"]
    assert ids(selection.inserted) == inserted
    # "One LLM call per query (Stage 1)"; Stage 2 adds none
    assert len(model.requests) == 1
    assert selection.usage.calls == 1
    # "one passage per line as “[i] title: text”", numbered from 1 (our reading of Appendix F)
    lines = model.requests[0].prompt.splitlines()
    size = changed.get("pool_size", 50)
    last = corpus[size - 1]
    assert f"[{size}] {last.title}: {last.text}" in lines
    assert not any(line.startswith(f"[{size + 1}] ") for line in lines)


# ---------------------------------------------------------------- checks -> significance


@pytest.mark.parametrize(
    ("first_size", "second_size", "difference", "verdict"),
    [(5, 2, 0.5, "win"), (2, 5, -0.5, "loss"), (5, 4, 0.0, "tie"), (1, 4, -1.0, "loss")],
)
def test_flow_checks_significance_selection_size_decides(first_size, second_size, difference, verdict):
    """Gold at ranks 2 and 4: recall is "the per-query fraction of gold passages in the top-5".

    "wins judged at α=.05"; the seed of the bootstrap is 0 (our reading of Appendix G).
    """
    from grounded_bridge import RerankSettings
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.evaluation.benchmark import compare_methods, evaluate_reranker
    from grounded_bridge.evaluation.questions import BenchmarkQuestion

    pools = [[filler(f"q{n}-{rank}") for rank in range(1, 9)] for n in range(12)]
    questions = [
        BenchmarkQuestion(f"q{n}", f"Question {n}?", ("x",), frozenset({f"q{n}-2", f"q{n}-4"})) for n in range(12)
    ]
    runs = []
    for size in (first_size, second_size):
        method = RetrieverOrder(RerankSettings(selection_size=size))
        run = evaluate_reranker(method, questions, pools)
        assert [r.question_id for r in run] == [q.question_id for q in questions]
        assert [ids(r.selected) for r in run] == [ids(pool[:size]) for pool in pools]
        assert all(r.recall == pytest.approx(sum(size >= g for g in (2, 4)) / 2) for r in run)
        assert all(r.complete is (size >= 4) for r in run)
        runs.append(run)

    comparison = compare_methods(*runs)["recall"]
    assert comparison.difference == pytest.approx(difference)
    assert comparison.verdict == verdict
    assert (comparison.p_value < 0.05) is (verdict != "tie")
    assert compare_methods(*runs, seed=0)["recall"] == comparison


@pytest.mark.parametrize(
    ("arguments", "options", "error"),
    [
        (([1.0, 0.0], [1.0]), {}, "ArgumentValueError"),
        (([], []), {}, "ArgumentValueError"),
        (([1.0, float("nan")], [1.0, 0.0]), {}, "ArgumentValueError"),
        ((["1", "0"], [1.0, 0.0]), {}, "ArgumentTypeError"),
        (([1.0, 0.0], [0.0, 0.0]), {"resamples": 0}, "ArgumentValueError"),
        (([1.0, 0.0], [0.0, 0.0]), {"resamples": "many"}, "ArgumentTypeError"),
    ],
)
def test_flow_checks_significance_refuses_scores_that_are_no_pairs(arguments, options, error):
    """The paired bootstrap reads "the per-query metric difference", so scores come in pairs."""
    from grounded_bridge.core import errors
    from grounded_bridge.evaluation.significance import paired_bootstrap

    with pytest.raises(getattr(errors, error)):
        paired_bootstrap(*arguments, **options)


# ---------------------------------------------------------------- checks -> bridge_probe


def probe_world():
    """Two questions the probe can use, one whose last hop is outside the pool, one of one hop.

    Under shared words the first hop scores 4 or more, six distractors 1, the last hop 0; the
    bridge adds 2 to the last hop. So the last hop is 8th of 8, and 2nd once the bridge is appended.
    """
    from grounded_bridge import EntityIndex
    from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop
    from grounded_bridge.testing.fakes import PhraseTagger

    def question(name, text, *hops):
        gold = frozenset(gold_id for _, gold_id in hops)
        steps = tuple(Hop(answer, gold_id) for answer, gold_id in hops)
        return BenchmarkQuestion(name, text, (hops[-1][0],), gold, hops=steps)

    kiss = [passage(f"k{i}", f"Film {i}", "Another film called Kiss") for i in range(6)]
    kiss.insert(1, passage("k-last", "Shirley Temple", "Shirley Temple became protocol chief"))
    kiss.insert(4, passage("k-first", "Kiss and Tell", "the star of Kiss and Tell"))
    beach = [passage(f"c{i}", f"Beach {i}", "Another beach near Castricum") for i in range(6)]
    beach.insert(1, passage("c-last", "Johan Remkes", "Commissioner for North Holland"))
    beach.insert(4, passage("c-first", "Castricum", "Castricum lies in the province"))
    others = [filler(f"o{i}") for i in range(8)]
    outside = passage("o-last", "Montebello", "Montebello belongs to Rockland County")
    questions = [
        question(
            "kiss",
            "which post did the star of Kiss and Tell hold",
            ("Shirley Temple", "k-first"),
            ("Chief of Protocol", "k-last"),
        ),
        question(
            "outside",
            "what county is the birthplace of Erik Hort part of",
            ("Montebello", "o0"),
            ("Rockland County", "o-last"),
        ),
        question(
            "castricum",
            "who was in charge of the place where Castricum lies",
            ("North Holland", "c-first"),
            ("Johan Remkes", "c-last"),
        ),
        question("single", "who wrote it", ("Somebody", "o1")),
    ]
    labels = {"Shirley Temple": "PERSON", "North Holland": "GPE", "Montebello": "GPE"}
    tagger = PhraseTagger(labels)
    index = EntityIndex.build([*kiss, *beach, *others, outside], tagger)
    return questions, [kiss, others, beach, others], index, tagger


@pytest.mark.parametrize(("size", "original", "oracle"), [(1, 0.0, 0.0), (2, 0.0, 1.0), (7, 0.0, 1.0), (8, 1.0, 1.0)])
def test_flow_checks_bridge_probe_bridge_restores_the_last_hop(size, original, oracle):
    """Table 2: the "oracle bridge restores the demoted last-hop gold", the control does not.

    Only questions with "annotated bridge, last-hop gold in the pool" count.
    """
    from grounded_bridge import RerankSettings
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.evaluation.bridge_probe import probe_bridges
    from grounded_bridge.testing.fakes import WordScorer

    questions, pools, index, tagger = probe_world()
    result = probe_bridges(questions, pools, WordScorer(), index, tagger, selection_size=size)

    assert result.questions == 2
    for arm, rate, rank in (
        (result.original, original, 8),
        (result.oracle, oracle, 2),
        (result.control, original, 8),
    ):
        assert arm.last_hop.top_rate == pytest.approx(rate)
        assert arm.last_hop.median_rank == rank
        assert arm.first_hop.top_rate == pytest.approx(1.0)
        assert arm.first_hop.median_rank == 1

    # the baseline that selects with the same scores agrees with the probe
    reranker = RelevanceReranker(WordScorer(), RerankSettings(selection_size=size))
    for number, last in ((0, "k-last"), (2, "c-last")):
        question, pool = questions[number], pools[number]
        plain = reranker.rerank(question.text, pool)
        bridged = reranker.rerank(question.text, pool, bridges=question.bridges)
        assert (last in ids(plain.passages)) is bool(original)
        assert (last in ids(bridged.passages)) is bool(oracle)


def test_flow_checks_bridge_probe_control_is_another_question():
    """ "a control appends another query’s annotated bridges" (our reading of §3)."""
    from grounded_bridge.evaluation.bridge_probe import control_bridges

    questions, _, index, tagger = probe_world()
    pair = [questions[0], questions[2]]
    assert control_bridges(pair, index, tagger) == [("North Holland",), ("Shirley Temple",)]


@pytest.mark.parametrize(("size", "error"), [(0, "ArgumentValueError"), ("5", "ArgumentTypeError")])
def test_flow_checks_bridge_probe_refuses_selection_size(size, error):
    """The probe checks the size of the selection like the settings do."""
    from grounded_bridge.core import errors
    from grounded_bridge.evaluation.bridge_probe import probe_bridges
    from grounded_bridge.testing.fakes import WordScorer

    questions, pools, index, tagger = probe_world()
    with pytest.raises(getattr(errors, error), match="selection_size"):
        probe_bridges(questions, pools, WordScorer(), index, tagger, selection_size=size)


# ---------------------------------------------------------------- reader_prompts -> assembly


def test_flow_reader_prompts_assembly_selects_from_the_enlarged_pool():
    """The sentence of a step is the next query, and GBR selects from the grown pool (our reading of Appendix J).

    The hop-2 passage is only found by the bridge, so it is absent from the first request.
    """
    from grounded_bridge import open_reranker
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    corpus = kiss_corpus()
    hop_one, hop_two = corpus[6], corpus[29]
    first = [corpus[0], hop_one, *corpus[1:5]]
    thought = "The actor who played Corliss Archer is Shirley Temple."
    queries = []

    def search(query):
        queries.append(query)
        return first if query == KISS_QUESTION else [hop_one, hop_two, corpus[0]]

    writer = ScriptedModel([thought, "So the answer is: Chief of Protocol."])
    trace = InterleavedSearch(writer, search, max_steps=6, shown_passages=10).run(KISS_QUESTION)

    assert queries == [KISS_QUESTION, thought]
    assert ids(trace.pool) == ["p1", "p7", "p2", "p3", "p4", "p5", "p30"]
    assert trace.thoughts[0] == thought
    assert trace.usage.calls == len(writer.requests) == 2
    before, after = (request.prompt for request in writer.requests)
    assert KISS_QUESTION in before
    assert KISS_QUESTION in after
    assert hop_one.text in before
    assert hop_two.text not in before
    assert thought not in before
    assert hop_two.text in after
    assert thought in after

    chooser = ScriptedModel([chain_reply(["h1: [2] -> Shirley Temple"], [2])])
    reranker = open_reranker(corpus, model=chooser, tagger=PhraseTagger(KISS_LABELS))
    selection = reranker.rerank(KISS_QUESTION, trace.pool)
    # numbers of the chain are ranks in the enlarged pool, not in the first one
    assert ids(selection.passages) == ["p7", "p30", "p1", "p2", "p3"]
    assert f"[7] {hop_two.title}: {hop_two.text}" in chooser.requests[0].prompt.splitlines()


def test_flow_reader_prompts_assembly_spends_seven_calls():
    """Six steps without an answer and one selection make the "∼7 LLM calls/query" (our reading of Appendix J)."""
    from grounded_bridge import open_reranker
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    corpus = kiss_corpus()
    thoughts = [f"Step {word} leads on." for word in ["one", "two", "three", "four", "five", "six"]]
    # a seventh sentence is ready, so that a loop without a bound shows up in the count
    model = ScriptedModel([*thoughts, "One more step.", "One more step."])
    trace = InterleavedSearch(model, lambda query: corpus[:8]).run(KISS_QUESTION)

    assert trace.thoughts == tuple(thoughts)
    assert ids(trace.pool) == ids(corpus[:8])
    assert len(model.requests) == 6
    assert all(thought in model.requests[-1].prompt for thought in thoughts[:5])

    chooser = ScriptedModel([chain_reply([KISS_HOP], [7])])
    reranker = open_reranker(corpus, model=chooser, tagger=PhraseTagger(KISS_LABELS))
    selection = reranker.rerank(KISS_QUESTION, trace.pool)
    assert (trace.usage + selection.usage).calls == 7
    # p30 holds the bridge but is outside this pool: "never enlarging the candidate set"
    assert ids(selection.passages) == ["p7", "p1", "p2", "p3", "p4"]


# ---------------------------------------------------------------- reader_prompts -> significance


def reader_model(questions, answer_with):
    """A reader that knows the post only if the passage that names it is in its prompt."""
    from grounded_bridge.testing.fakes import ScriptedModel

    def answer(request):
        for question in questions:
            if question.text in request.prompt:
                post = question.answers[0].split()[0]
                known = f"The post was {post}." in request.prompt
                text = answer_with.format(post=post) if known else "unknown"
                return f"Thought: I follow the passages.\nAnswer: {text}"
        raise AssertionError("the question is missing from the request of the reader")

    return ScriptedModel(answer)


def test_flow_reader_prompts_significance_bridge_gold_reaches_the_answer():
    """GBR hands the reader the gold that the order of the retriever leaves at rank 9.

    What the reader needs stands behind character 200, where the candidate block is cut
    (our reading of Appendix F and Table 6), but the reader "sees the selected passages whole" (our reading of §5).
    """
    from grounded_bridge import open_reranker
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.evaluation.benchmark import compare_methods, evaluate_reranker
    from grounded_bridge.evaluation.reader import Reader
    from grounded_bridge.testing.fakes import PhraseTagger

    questions, pools, corpus, bridges = bridge_questions(12, late_evidence=True)
    chooser = bridge_chain_model(questions, bridges)
    reranker = open_reranker(corpus, model=chooser, tagger=PhraseTagger(dict.fromkeys(bridges, "PERSON")))
    reading = reader_model(questions, "{post} of protocol.")
    grounded = evaluate_reranker(reranker, questions, pools, reader=Reader(reading))
    base = evaluate_reranker(RetrieverOrder(), questions, pools, reader=Reader(reading))

    assert all("The post was" not in request.prompt for request in chooser.requests)
    assert len(reading.requests) == 24
    # "a fixed one-shot chain-of-thought demonstration"
    assert all(len(request.examples) == 1 for request in reading.requests)
    for run, scores, calls in ((grounded, (1.0, 1.0, 1.0), 1), (base, (0.5, 0.0, 0.0), 0)):
        for result in run:
            assert (result.recall, result.f1, result.exact) == pytest.approx(scores)
            assert result.rerank_usage.calls == calls
            assert result.reader_usage.calls == 1

    comparisons = compare_methods(grounded, base)
    for metric, difference in (("recall", 0.5), ("f1", 1.0), ("exact", 1.0)):
        assert comparisons[metric].difference == pytest.approx(difference)
        assert comparisons[metric].verdict == "win"
        assert comparisons[metric].p_value < 0.001


def test_flow_reader_prompts_significance_wordy_reader_loses():
    """F1/EM "with standard SQuAD normalization": the article goes, one extra word costs F1 1/7."""
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.evaluation.benchmark import compare_methods, evaluate_reranker
    from grounded_bridge.evaluation.reader import Reader

    questions, pools, _, _ = bridge_questions(12)
    # the retriever has the gold at the top this time
    pools = [[pool[8], pool[1], *pool[2:8]] for pool in pools]
    runs = [
        evaluate_reranker(RetrieverOrder(), questions, pools, reader=Reader(reader_model(questions, words)))
        for words in ("The {post} of protocol office", "The {post} of Protocol")
    ]
    assert [r.f1 for r in runs[0]] == pytest.approx([6 / 7] * 12)
    assert [r.exact for r in runs[0]] == [0.0] * 12
    assert [r.f1 for r in runs[1]] == [r.exact for r in runs[1]] == [1.0] * 12

    comparisons = compare_methods(*runs)
    assert comparisons["f1"].difference == pytest.approx(-1 / 7)
    assert comparisons["exact"].difference == pytest.approx(-1.0)
    assert comparisons["f1"].verdict == comparisons["exact"].verdict == "loss"
    assert comparisons["recall"].difference == 0.0
    assert comparisons["recall"].verdict == "tie"


# ---------------------------------------------------------------- entities -> assembly

# the list of §4.2
TEN_TYPES = [
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "WORK_OF_ART",
    "FAC",
    "EVENT",
    "NORP",
    "PRODUCT",
    "LAW",
]


@pytest.mark.parametrize(
    ("label", "in_chain", "in_passage", "kept"),
    [
        *((label, "Rockland", "Rockland", True) for label in TEN_TYPES),
        ("DATE", "Rockland", "Rockland", False),
        ("CARDINAL", "Rockland", "Rockland", False),
        # "of length ≥ 4 characters"
        ("PERSON", "Hal", "Hal", False),
        ("PERSON", "Hale", "Hale", True),
        # "surface forms are lowercase-normalized"
        ("PERSON", "SHIRLEY TEMPLE", "Shirley Temple", True),
        # "discarding date patterns" (our reading of §4.2)
        ("EVENT", "1945", "1945", False),
        ("EVENT", "1945-06-12", "1945-06-12", False),
        ("EVENT", "June 1945", "June 1945", False),
    ],
)
@pytest.mark.parametrize("place", ["title", "text"])
def test_flow_entities_assembly_only_kept_entities_ground(label, in_chain, in_passage, kept, place):
    """Chain and corpus use "the same tagger and normalization", so they "match by surface form".

    The index reads the title as well as the text (our reading of §4.3).
    """
    from grounded_bridge import EntityIndex, open_reranker
    from grounded_bridge.core.contracts import Mention
    from grounded_bridge.index.entities import keep_entities
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    pool = [filler(f"p{i}") for i in range(1, 11)]
    pool[7] = (
        passage("p8", in_passage, "It is described here.")
        if place == "title"
        else passage("p8", "Plain", f"It speaks of {in_passage} here.")
    )
    tagger = PhraseTagger({in_passage: label})
    expected = frozenset({in_passage.lower()}) if kept else frozenset()

    assert keep_entities([Mention(in_chain, label)]) == expected
    index = EntityIndex.build(pool, tagger)
    assert index.entities_of("p8") == expected
    assert index.document_frequency(in_passage.lower()) == int(kept)

    model = ScriptedModel([chain_reply([f"h1: [2] -> {in_chain}"], [2])])
    selection = open_reranker(pool, model=model, tagger=tagger).rerank("Who is it?", pool)
    assert selection.bridges == expected
    assert ids(selection.inserted) == (["p8"] if kept else [])
    assert ids(selection.passages) == ["p2", *(["p8", "p1", "p3", "p4"] if kept else ["p1", "p3", "p4", "p5"])]


def test_flow_entities_assembly_saved_index_is_reused(tmp_path):
    """Castricum (Appendix H) with "one named-entity pass over the corpus, reused"."""
    from grounded_bridge import EntityIndex, open_reranker
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    labels = {"North Holland": "GPE", "Castricum": "GPE", "Johan Remkes": "PERSON"}

    class CountingTagger(PhraseTagger):
        """Keeps every text it reads."""

        def tag(self, texts):
            read.extend(texts)
            return super().tag(texts)

    read = []
    corpus = [filler(f"p{i}") for i in range(1, 51)]
    corpus[0] = passage("p1", "Castricum", "Castricum is a town in North Holland.")
    corpus[19] = passage("p20", "Provinces", "North Holland has a long coast.")
    corpus[40] = passage("p41", "Commissioner", "Johan Remkes led North Holland.")
    path = tmp_path / "entities.index"
    EntityIndex.build(corpus, CountingTagger(labels)).save(path)
    assert EntityIndex.load(path).document_frequency("north holland") == 3

    hops = [
        "h1: [1] -> North Holland (Castricum is in North Holland)",
        "h2: [41] -> Johan Remkes",
    ]
    question = "Who was in charge of the place where Castricum is located?"
    selections = []
    for index_file in (path, None):
        read.clear()
        model = ScriptedModel([chain_reply(hops, [1, 41])])
        reranker = open_reranker(corpus, index_file=index_file, model=model, tagger=CountingTagger(labels))
        selections.append(reranker.rerank(question, corpus))
        assert any(corpus[0].text in text for text in read) is (index_file is None)

    # the rank-41 passage is promoted by its citation, p20 by the bridge
    assert ids(selections[0].passages) == ["p1", "p41", "p20", "p2", "p3"]
    assert ids(selections[0].cited) == ["p1", "p41"]
    assert selections[0].bridges == {"north holland", "castricum", "johan remkes"}
    assert selections[0] == selections[1]


# ---------------------------------------------------------------- entities -> significance


@pytest.mark.parametrize(("label", "grounds"), [("PERSON", True), ("DATE", False)])
def test_flow_entities_significance_grounding_against_the_closed_gate(label, grounds):
    """Chain to resolve (Table 11): with θ=0 GBR is GB-core; grounding adds the second gold.

    A bridge whose type is not among the ten leaves both runs the same: a tie.
    """
    from grounded_bridge import EntityIndex, GroundedBridgeReranker, RerankSettings
    from grounded_bridge.evaluation.benchmark import compare_methods, evaluate_reranker
    from grounded_bridge.evaluation.retrieval_scores import grounding_effect
    from grounded_bridge.evaluation.significance import sign_test
    from grounded_bridge.testing.fakes import PhraseTagger

    questions, pools, corpus, bridges = bridge_questions(12)
    tagger = PhraseTagger(dict.fromkeys(bridges, label))
    index = EntityIndex.build(corpus, tagger)
    core, full = (
        evaluate_reranker(
            GroundedBridgeReranker(
                bridge_chain_model(questions, bridges),
                index,
                tagger,
                RerankSettings(max_document_frequency=cap),
            ),
            questions,
            pools,
        )
        for cap in (0, 5)
    )
    assert [r.recall for r in core] == pytest.approx([0.5] * 12)
    assert [r.recall for r in full] == pytest.approx([1.0 if grounds else 0.5] * 12)
    assert all(r.complete is grounds for r in full)
    assert all(r.f1 is None and r.answer is None for r in full)

    effect = grounding_effect([r.selected for r in core], [r.selected for r in full], [q.gold_ids for q in questions])
    count = 12 if grounds else 0
    assert (effect.fires, effect.gained, effect.lost, effect.net_gold) == (count, count, 0, count)

    forward = compare_methods(full, core)["recall"]
    backward = compare_methods(core, full)["recall"]
    assert forward.difference == pytest.approx(0.5 if grounds else 0.0)
    assert backward.difference == pytest.approx(-forward.difference)
    assert (forward.verdict, backward.verdict) == (("win", "loss") if grounds else ("tie", "tie"))
    if grounds:
        assert forward.p_value < 0.001
        # two-sided: 2 * 0.5 ** 12
        assert sign_test(effect.gained, effect.lost) == pytest.approx(2 * 0.5**12)
