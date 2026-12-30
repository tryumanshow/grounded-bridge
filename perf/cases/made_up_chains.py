"""Made-up questions for timing the second stage; the same ones on every run and on both sides."""

import random

PEOPLE = ("Ada Lovelace", "Marie Curie", "Alan Turing", "Grace Hopper", "Emmy Noether", "Isaac Newton", "Jane Austen")
PLACES = ("Paris", "Vienna", "Lisbon", "Nairobi", "Kyoto", "Toronto", "Warsaw", "Dublin", "Lima", "Cairo", "Oslo")
PASSAGES = 2000
QUESTIONS = 200
POOL = 50
OTHER_NAMES = 1500


def make() -> dict:
    """Return the entities of a corpus, and questions with a pool, a chain and the proposed places."""
    draw = random.Random(7)
    known = [name.lower() for name in (*PEOPLE, *PLACES)]
    other = [f"name-{number}" for number in range(OTHER_NAMES)]
    entities = {f"p{number}": draw.sample(other, 3) for number in range(PASSAGES)}
    for name in known:  # rare enough to pass the gate
        for passage in draw.sample(sorted(entities), 3):
            entities[passage].append(name)
    questions = []
    for _ in range(QUESTIONS):
        person, colleague = draw.sample(PEOPLE, 2)
        place = draw.choice(PLACES)
        holders = [passage for passage, names in entities.items() if place.lower() in names]
        rest = draw.sample([passage for passage in entities if passage not in holders], POOL - len(holders))
        first, second, third = draw.sample(range(1, POOL // 2), 3)
        questions.append(
            {
                "question": f"Who worked in the city where {person} was born?",
                "pool": rest + holders,
                "chain": [f"h1: [{first}] -> {person} was born in {place}", f"h2: [{second}] -> {colleague}"],
                "selected": [first, second, third],
            }
        )
    return {"entities": entities, "questions": questions}
