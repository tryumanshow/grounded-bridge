"""Small worlds for the flow tests, built from the examples of the paper."""

import json

KISS_QUESTION = "What government position was held by the actor who played Corliss Archer in Kiss and Tell?"
KISS_LABELS = {
    "Shirley Temple": "PERSON",
    "Corliss Archer": "PERSON",
    "United States": "GPE",
}
KISS_HOP = "h1: [7] -> Shirley Temple played Corliss Archer in the United States"


def passage(passage_id, title, text):
    from grounded_bridge.core.passages import Passage

    return Passage(passage_id=passage_id, title=title, text=text)


def filler(passage_id):
    return passage(passage_id, f"Note {passage_id}", "Nothing here helps with the question.")


def ids(passages):
    return [p.passage_id for p in passages]


def chain_reply(hops, selected):
    """The JSON that Appendix F.1 asks for."""
    return json.dumps({"chain": hops, "selected": selected})


def kiss_corpus():
    """Sixty passages, p1 to p60; the first 50 are the pool of the retriever in its order.

    Shirley Temple is in p7, p30, p35 (df 3), Corliss Archer in p7, the United States in p10 to p15
    (df 6, above the gate of 5).
    """
    special = {
        7: ("Kiss and Tell", "Shirley Temple plays Corliss Archer in this film."),
        30: ("Protocol", "Shirley Temple served as Chief of Protocol."),
        35: ("Child stars", "Shirley Temple was a child star."),
    }
    special |= {i: (f"State {i}", "It lies in the United States.") for i in range(10, 16)}
    return [passage(f"p{i}", *special[i]) if i in special else filler(f"p{i}") for i in range(1, 61)]


def bridge_questions(count, late_evidence=False):
    """Questions whose second gold passage is at rank 9 and names only the bridge.

    The chain of `bridge_chain_model` cites the first gold passage (rank 2) and never the second.
    Returns questions, pools, the corpus and the names of the bridges.
    """
    from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop

    padding = "This sentence only makes the passage longer. " * 8 if late_evidence else ""
    questions, pools, corpus, bridges = [], [], [], []
    for n in range(count):
        letter = chr(ord("a") + n)
        bridge = f"Shirley {letter * 5}"
        pool = [filler(f"q{n}-{rank}") for rank in range(1, 13)]
        pool[1] = passage(f"q{n}-2", f"Film {letter}", f"{bridge} played the lead in it.")
        pool[8] = passage(f"q{n}-9", f"Offices {letter}", f"{bridge} worked. {padding}The post was post{letter}.")
        questions.append(
            BenchmarkQuestion(
                question_id=f"q{n}",
                text=f"Which post did the lead of film{letter} hold?",
                answers=(f"post{letter} of protocol",),
                gold_ids=frozenset({f"q{n}-2", f"q{n}-9"}),
                hops=(Hop(bridge, f"q{n}-2"), Hop(f"post{letter} of protocol", f"q{n}-9")),
            )
        )
        pools.append(pool)
        corpus.extend(pool)
        bridges.append(bridge)
    return questions, pools, corpus, bridges


def bridge_chain_model(questions, bridges):
    from grounded_bridge.testing.fakes import ScriptedModel

    def answer(request):
        found = [b for q, b in zip(questions, bridges, strict=True) if q.text in request.prompt]
        assert len(found) == 1, "the request must hold exactly the question that is asked"
        return chain_reply([f"h1: [2] -> lead = {found[0]}"], [2])

    return ScriptedModel(answer)
