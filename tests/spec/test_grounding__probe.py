"""The causal probe of the diagnosis: annotated bridges, appended to the query or swapped."""

import json

import pytest
from helpers_grounding import RecordingScorer, ids, make_index, make_tagger, words_of


def make_question(name, bridges, golds, text=None):
    """A question whose steps have the bridges and then a last answer."""
    from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop

    hops = tuple(Hop(answer=a, gold_id=g) for a, g in zip([*bridges, "the end"], golds, strict=True))
    return BenchmarkQuestion(
        question_id=name,
        text=text or f"Question {name}?",
        answers=("the end",),
        gold_ids=frozenset(golds),
        kind="",
        hops=hops,
    )


@pytest.mark.parametrize(
    ("answers", "bridges"),
    [((), ()), (("Rome",), ()), (("Rome", "Nero"), ("Rome",)), (("Rome", "Nero", "Fire"), ("Rome", "Nero"))],
    ids=["no steps", "one step", "two steps", "three steps"],
)
def test_bridges_are_the_answers_before_the_last(answers, bridges):
    """§3 "refers to the previous step’s answer—the bridge": in the order of the steps."""
    from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop

    hops = tuple(Hop(answer=answer, gold_id=None) for answer in answers)
    question = BenchmarkQuestion("q", "Who?", ("Fire",), frozenset({"g"}), "", hops)
    assert question.bridges == bridges


def test_musique_file_gives_ordered_steps(tmp_path):
    """§3 "MuSiQue annotates an ordered decomposition": answers and passages, step by step."""
    from grounded_bridge.evaluation.questions import load_wikipedia_benchmark

    texts = {
        "Provinces": "Johan Remkes was the commissioner of North Holland.",
        "Noise": "Nothing to see.",
        "Castricum": "Castricum is a town in North Holland.",
    }
    corpus = [{"title": title, "text": text} for title, text in texts.items()]
    paragraphs = [
        {"idx": idx, "title": title, "paragraph_text": texts[title], "is_supporting": title != "Noise"}
        for idx, title in enumerate(["Noise", "Provinces", "Castricum"])
    ]
    steps = [
        {"id": 1, "question": "Where is Castricum?", "answer": "North Holland", "paragraph_support_idx": 2},
        {"id": 2, "question": "Who was in charge of #1?", "answer": "Johan Remkes", "paragraph_support_idx": 1},
    ]
    entry = {
        "id": "2hop__1_2",
        "question": "Who was in charge of the place where Castricum is located?",
        "answer": "Johan Remkes",
        "answer_aliases": ["Remkes"],
        "answerable": True,
        "paragraphs": paragraphs,
        "question_decomposition": steps,
    }
    (tmp_path / "musique.json").write_text(json.dumps([entry]), encoding="utf-8")
    (tmp_path / "musique_corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
    benchmark = load_wikipedia_benchmark(tmp_path / "musique.json", tmp_path / "musique_corpus.json")
    named = {passage.title: passage.passage_id for passage in benchmark.corpus}
    (question,) = benchmark.questions
    assert [(hop.answer, hop.gold_id) for hop in question.hops] == [
        ("North Holland", named["Castricum"]),
        ("Johan Remkes", named["Provinces"]),
    ]
    assert question.bridges == ("North Holland",)
    assert question.gold_ids == {named["Castricum"], named["Provinces"]}


def probe_case():
    """Two recoverable questions with twin bridges, and three that the probe leaves out."""
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.evaluation.questions import BenchmarkQuestion

    def pool_of(key, topic, place, bridge):
        first = Passage(f"{key}1", topic, f"{topic} {place} belongs to {bridge}.")
        noise = [Passage(f"{key}{n}", "Notes", f"{place} item.") for n in range(2, 8)]
        return (first, *noise, Passage(f"{key}8", "Life", f"{bridge} became envoy."))

    pool_a = pool_of("a", "Corliss", "harbor", "Shirley Temple")
    pool_b = pool_of("b", "Meridian", "quarry", "Winston Barker")
    pool_c = pool_of("c", "Tundra", "bakery", "Christopher Montgomery Featherstone")
    alone = BenchmarkQuestion("e", "Which bakery?", ("x",), frozenset({"c1"}), "", ())
    questions = [
        make_question("a", ["Shirley Temple"], ["a1", "a8"], "Who runs Corliss harbor?"),
        make_question("c", ["Christopher Montgomery Featherstone"], ["c1", "gone9"], "Who runs Tundra bakery?"),
        make_question("d", [], ["c1"], "Where is Tundra bakery?"),
        alone,
        make_question("b", ["Winston Barker"], ["b1", "b8"], "Who runs Meridian quarry?"),
    ]
    pools = [pool_a, pool_c, pool_c, pool_c, pool_b]
    holders = {
        "shirley temple": ["a1", "a8"],
        "winston barker": ["b1", "b8"],
        "christopher montgomery featherstone": ["c1", "c8"],
    }
    index = make_index((*pool_a, *pool_b, *pool_c), holders)
    tagger = make_tagger("Shirley Temple", "Winston Barker", "Christopher Montgomery Featherstone")
    return questions, pools, index, tagger


def test_oracle_restores_the_last_hop_and_the_control_does_not():
    """§3 "append only the annotated bridge entities to the query" and score again.

    §3 "a control appends another query’s annotated bridges".
    """
    from grounded_bridge.evaluation.bridge_probe import probe_bridges

    questions, pools, index, tagger = probe_case()
    result = probe_bridges(questions, pools, RecordingScorer(), index, tagger)
    assert result.questions == 2
    last = [(arm.last_hop.top_rate, arm.last_hop.median_rank) for arm in arms(result)]
    first = [(arm.first_hop.top_rate, arm.first_hop.median_rank) for arm in arms(result)]
    assert last == [(0.0, 8), (1.0, 2), (0.0, 8)]
    assert first == [(1.0, 1), (1.0, 1), (1.0, 1)]


def arms(result):
    """The arms in the order of Table 2."""
    return [result.original, result.oracle, result.control]


@pytest.mark.parametrize(("size", "hit"), [(1, 0.0), (2, 1.0)])
def test_hits_are_counted_within_the_selection_size(size, hit):
    """§3 "re-score the same pool": the last hop is second under the oracle, so k=2 is the edge."""
    from grounded_bridge.evaluation.bridge_probe import probe_bridges

    questions, pools, index, tagger = probe_case()
    result = probe_bridges(questions, pools, RecordingScorer(), index, tagger, selection_size=size)
    assert result.oracle.last_hop.top_rate == hit
    assert result.oracle.last_hop.median_rank == 2


def test_queries_get_bridges_only_and_the_pool_stays():
    """§3 "re-score the same pool with the same cross-encoder".

    §3 "a control appends another query’s annotated bridges".
    """
    from grounded_bridge.evaluation.bridge_probe import probe_bridges

    questions, pools, index, tagger = probe_case()
    scorer = RecordingScorer()
    probe_bridges(questions, pools, scorer, index, tagger)
    swapped = {"a": "Winston Barker", "b": "Shirley Temple"}
    for question, pool in zip(questions, pools, strict=True):
        if question.question_id not in swapped:
            continue
        calls = [call for call in scorer.calls if call[0].startswith(question.text)]
        tails = [words_of(query[len(question.text) :]) for query, _ in calls]
        wanted = [[], words_of(question.bridges[0]), words_of(swapped[question.question_id])]
        assert sorted(tails) == sorted(wanted)
        assert all(sorted(ids(passages)) == sorted(ids(pool)) for _, passages in calls)


def test_every_bridge_of_a_longer_chain_is_appended_in_order():
    """§3 "append only the annotated bridge entities": both bridges, not the last answer."""
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.evaluation.bridge_probe import probe_bridges

    pool = tuple(Passage(f"p{n}", "Notes", f"Item {n}.") for n in range(1, 5))
    questions = [
        make_question("one", ["Alma Reed", "Oslo Town"], ["p1", "p2", "p3"]),
        make_question("two", ["Nina Holt", "Bern City"], ["p1", "p2", "p4"]),
    ]
    names = ["alma reed", "oslo town", "nina holt", "bern city"]
    index = make_index(pool, {name: ["p1"] for name in names})
    scorer = RecordingScorer()
    probe_bridges(questions, [pool, pool], scorer, index, make_tagger(*names))
    tails = [words_of(q[len("Question one?") :]) for q, _ in scorer.calls if q.startswith("Question one?")]
    assert ["alma", "reed", "oslo", "town"] in tails
    assert not any("end" in tail for tail in tails)


def test_a_pool_is_needed_for_every_question():
    """§3 "re-score the same pool": a question without its pool is refused, not dropped."""
    from grounded_bridge.core.errors import GroundedBridgeError
    from grounded_bridge.evaluation.bridge_probe import probe_bridges

    questions, pools, index, tagger = probe_case()
    with pytest.raises(GroundedBridgeError):
        probe_bridges(questions, pools[:-1], RecordingScorer(), index, tagger)


@pytest.mark.parametrize(
    "decoy",
    [["Oslo"], ["Nina Holt Of The Northern Isles"], ["Bern City"], ["Emil Voss"], ["Nina Holt", "Ivan Kerr"]],
    ids=["shorter", "longer", "other type", "other frequency", "other number"],
)
def test_control_matches_every_property(decoy):
    """§3 "length, entity-type, and corpus-frequency distribution" (our reading).

    The decoy comes first and differs from the true bridge in one property, the twin in none.
    """
    from grounded_bridge.evaluation.bridge_probe import control_bridges
    from grounded_bridge.testing.fakes import PhraseTagger

    corpus = [f"c{n}" for n in range(1, 41)]
    people = ["Alma Reed", "Omar Lund", "Nina Holt", "Ivan Kerr", "Emil Voss", "Oslo"]
    people.append("Nina Holt Of The Northern Isles")
    holders = {name.lower(): corpus[:2] for name in [*people, "Bern City"]} | {"emil voss": corpus}
    labels = dict.fromkeys(people, "PERSON") | {"Bern City": "GPE"}
    if decoy == ["Nina Holt Of The Northern Isles"]:
        del labels["Nina Holt"]
    questions = [
        make_question("true", ["Alma Reed"], ["c1", "c2"]),
        make_question("decoy", decoy, [*corpus[: len(decoy)], "c9"]),
        make_question("twin", ["Omar Lund"], ["c1", "c2"]),
    ]
    tagger = PhraseTagger(labels, name="phrases")
    controls = control_bridges(questions, make_index((), holders, extra=corpus), tagger)
    assert [tuple(control) for control in controls] == [("Omar Lund",), ("Alma Reed",), ("Alma Reed",)]


def test_a_tie_goes_to_the_earlier_question_and_never_to_itself():
    """§3 "another query’s annotated bridges"; ties go to the earlier question (our reading)."""
    from grounded_bridge.evaluation.bridge_probe import control_bridges

    names = ["Alma Reed", "Omar Lund", "Nina Holt"]
    questions = [make_question(name[:4], [name], ["c1", "c2"]) for name in names]
    index = make_index((), {name.lower(): ["c1"] for name in names}, extra=["c1", "c2"])
    controls = control_bridges(questions, index, make_tagger(*names))
    assert [tuple(control) for control in controls] == [("Omar Lund",), ("Alma Reed",), ("Alma Reed",)]
