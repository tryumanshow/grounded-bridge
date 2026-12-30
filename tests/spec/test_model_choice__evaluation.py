"""Spec: the 2Wiki files, the re-scoring variant and the interleaved loop."""

import json

import pytest
from helpers_model_choice import QUESTION, everything, ids, make_pool, names

STOP = "So the answer is: Johan Remkes."


def two_wiki(questions, passages):
    """The rows of a 2WikiMultiHopQA question file and its corpus; every second question has 4 hops."""
    corpus = [{"title": f"Person {n}", "text": f"Person {n} was born in year {n}."} for n in range(passages)]
    rows = []
    start = 0
    for number in range(questions):
        hops = 4 if number % 2 else 2
        gold = corpus[start : start + hops]
        start += hops
        titles = [passage["title"] for passage in gold]
        rows.append(
            {
                "_id": f"wiki{number}",
                "type": "bridge_comparison" if hops == 4 else "compositional",
                "question": f"Which year belongs to case {number}?",
                "context": [[passage["title"], [passage["text"]]] for passage in gold],
                "entity_ids": "_".join(f"Q{number}{hop}" for hop in range(hops)),
                "supporting_facts": [[title, 0] for title in titles],
                "evidences": [
                    [title, "relative", following]
                    for title, following in zip(titles, [*titles[1:], f"year {number}"], strict=True)
                ],
                "answer": f"year {number}",
                "evidences_id": [],
                "answer_id": None,
            }
        )
    return rows, corpus


def write(folder, rows, corpus):
    questions_file = folder / "2wikimultihopqa.json"
    corpus_file = folder / "2wikimultihopqa_corpus.json"
    questions_file.write_text(json.dumps(rows), encoding="utf-8")
    corpus_file.write_text(json.dumps(corpus), encoding="utf-8")
    return questions_file, corpus_file


def test_benchmark_of_the_paper_size_loads_whole(tmp_path):
    """Table 3 "2WikiMultiHopQA multi-hop 2/4 1,000 6,119": hops, questions and passages of Table 3."""
    from grounded_bridge.evaluation.questions import load_wikipedia_benchmark

    rows, corpus = two_wiki(1000, 6119)
    benchmark = load_wikipedia_benchmark(*write(tmp_path, rows, corpus))
    assert len(benchmark.questions) == 1000
    assert len(benchmark.corpus) == 6119
    assert [(passage.title, passage.text) for passage in benchmark.corpus] == [
        (row["title"], row["text"]) for row in corpus
    ]
    assert len(set(names(benchmark.corpus))) == 6119
    assert {len(question.gold_ids) for question in benchmark.questions} == {2, 4}
    titles = {passage.passage_id: passage.title for passage in benchmark.corpus}
    for question, row in zip(benchmark.questions, rows, strict=True):
        assert question.question_id == row["_id"]
        assert question.text == row["question"]
        assert question.answers[0] == row["answer"]
        assert question.kind == row["type"]
        assert {titles[name] for name in question.gold_ids} == {title for title, _ in row["supporting_facts"]}


@pytest.mark.parametrize("damage", ["missing", "no-json", "other-form", "gold-not-in-corpus"])
def test_unusable_files_are_refused(tmp_path, damage):
    """Table 3 "2WikiMultiHopQA multi-hop 2/4": files that are not that benchmark raise DatasetError."""
    from grounded_bridge.core.errors import DatasetError
    from grounded_bridge.evaluation.questions import load_wikipedia_benchmark

    rows, corpus = two_wiki(2, 8)
    questions_file, corpus_file = write(tmp_path, rows, corpus[1:] if damage == "gold-not-in-corpus" else corpus)
    if damage == "missing":
        questions_file = tmp_path / "absent.json"
    elif damage == "no-json":
        questions_file.write_text("no json", encoding="utf-8")
    elif damage == "other-form":
        questions_file.write_text('[{"name": 1}]', encoding="utf-8")
    with pytest.raises(DatasetError):
        load_wikipedia_benchmark(questions_file, corpus_file)


class CountingScorer:
    """Scores a passage by the number in its id and keeps the pairs it was asked for."""

    name = "counting"

    def __init__(self):
        self.pairs = []

    def score(self, query, passages):
        self.pairs += [(query, passage.passage_id) for passage in passages]
        return [float(passage.passage_id[1:]) for passage in passages]


@pytest.mark.parametrize(("size", "scored"), [(50, 50), (60, 50), (49, 49), (1, 1)])
@pytest.mark.parametrize("bridges", [("North Holland",), ("North Holland", "Johan Remkes")])
def test_every_candidate_is_scored_once(size, scored, bridges):
    """Appendix E "with 50 CE inferences per query": one pair per candidate, however many entities."""
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.core.contracts import TokenUsage

    scorer = CountingScorer()
    selection = RelevanceReranker(scorer).rerank(QUESTION, make_pool(size), bridges=bridges)
    assert sorted(name for _, name in scorer.pairs) == sorted(ids(*range(1, scored + 1)))
    queries = {query for query, _ in scorer.pairs}
    assert len(queries) == 1
    query = queries.pop()
    assert query.startswith(QUESTION)
    assert all(bridge in query for bridge in bridges)
    assert names(selection.passages) == ids(*range(scored, max(scored - 5, 0), -1))
    assert selection.usage == TokenUsage()


class Search:
    """A retriever with prepared pools that keeps its queries."""

    def __init__(self, first, later):
        self.first = first
        self.later = later
        self.queries = []
        self.found = []

    def __call__(self, query):
        found = self.later(len(self.queries)) if self.queries else self.first
        self.queries.append(query)
        self.found += found
        return found


def thoughts(count):
    return [f"Step {number} leads to place {number}." for number in range(1, count + 1)]


@pytest.mark.parametrize(("options", "steps"), [({}, 6), ({"max_steps": 1}, 1), ({"max_steps": 2}, 2)])
def test_loop_ends_after_the_last_step(options, steps):
    """Our reading of Appendix J: a model that never answers is asked 6 times, or as often as set."""
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.testing.fakes import ScriptedModel

    passages = make_pool(12)
    search = Search(passages[:2], lambda call: [passages[1 + call]])
    model = ScriptedModel(thoughts(20))
    trace = InterleavedSearch(model, search, **options).run(QUESTION)
    assert len(model.requests) == steps
    assert trace.usage.calls == steps
    assert trace.usage.output_tokens > 0
    assert list(trace.thoughts) == thoughts(steps)
    assert search.queries[:steps] == [QUESTION, *thoughts(steps - 1)]


@pytest.mark.parametrize("step", [1, 3, 6])
def test_loop_stops_at_the_answer(step):
    """Our reading of Appendix J: `So the answer is:` ends the loop and is no query."""
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.testing.fakes import ScriptedModel

    passages = make_pool(12)
    search = Search(passages[:2], lambda call: [passages[1 + call]])
    model = ScriptedModel([*thoughts(step - 1), STOP, *thoughts(9)])
    trace = InterleavedSearch(model, search).run(QUESTION)
    assert len(model.requests) == trace.usage.calls == step
    assert list(trace.thoughts[: step - 1]) == thoughts(step - 1)
    assert search.queries == [QUESTION, *thoughts(step - 1)]
    assert names(trace.pool) == ids(*range(1, step + 2))


def test_new_passages_join_the_pool_once():
    """Our reading of Appendix J: new passages join behind the pool, known ones are not repeated."""
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.testing.fakes import ScriptedModel

    passages = make_pool(5)
    later = {1: [passages[2], passages[0], passages[3]], 2: [passages[1], passages[2]], 3: [passages[4]]}
    search = Search(passages[:2], later.__getitem__)
    trace = InterleavedSearch(ScriptedModel([*thoughts(3), STOP]), search).run(QUESTION)
    assert names(trace.pool) == ids(1, 2, 3, 4, 5)
    assert set(names(search.found)) == set(names(trace.pool))


def test_each_step_sees_what_the_last_one_found():
    """Appendix J "the same backbone writes next-hop queries": it reads the question, thoughts and finds."""
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.testing.fakes import ScriptedModel

    passages = make_pool(5)
    search = Search(passages[:2], lambda call: [passages[1 + call]])
    model = ScriptedModel([*thoughts(3), STOP])
    InterleavedSearch(model, search, shown_passages=20).run(QUESTION)
    for done, request in enumerate(model.requests):
        seen = everything(request)
        assert QUESTION in seen
        assert [thought in seen for thought in thoughts(3)] == [number < done for number in range(3)]
        shown = [passage.text in seen for passage in passages]
        assert shown == [number < done + 2 for number in range(5)]


def test_sentence_finds_the_passage_the_question_does_not():
    """Appendix J "writes next-hop queries, e5 re-retrieves": the sentence is searched as it is."""
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.retrieval.dense import DenseRetriever
    from grounded_bridge.testing.fakes import ScriptedModel, WordEncoder

    corpus = [
        Passage("mill", "Windmill", "Grain becomes flour between two stones."),
        Passage("remkes", "Johan Remkes", "Johan Remkes became commissioner for North Holland."),
        Passage("castricum", "Castricum", "Castricum is located in the province North Holland."),
    ]
    retriever = DenseRetriever(corpus, WordEncoder())
    model = ScriptedModel(["North Holland had commissioner Johan Remkes.", STOP])
    trace = InterleavedSearch(model, lambda query: retriever.search([query], pool_size=1)[0]).run(QUESTION)
    assert names(trace.pool) == ["castricum", "remkes"]


def test_seven_calls_with_the_selection():
    """Our reading of Appendix J: six steps and one selection of GBR from the enlarged pool make seven."""
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    passages = make_pool(12)
    chain = {"chain": ["h1: [1] -> North Holland", "h2: [6] -> Johan Remkes"], "selected": [1, 6]}
    model = ScriptedModel([*thoughts(6), json.dumps(chain)])
    search = Search(passages[:2], lambda call: [passages[1 + call]])
    trace = InterleavedSearch(model, search).run(QUESTION)
    tagger = PhraseTagger({"Nobody Else": "PERSON"})
    reranker = GroundedBridgeReranker(model, EntityIndex.build(passages, tagger), tagger)
    selection = reranker.rerank(QUESTION, trace.pool)
    assert len(model.requests) == 7
    assert (trace.usage + selection.usage).calls == 7
    assert names(selection.passages) == ids(1, 6, 2, 3, 4)
