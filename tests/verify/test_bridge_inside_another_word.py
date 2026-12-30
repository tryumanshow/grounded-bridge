def test_bridge_inside_another_word_is_still_appended():
    from grounded_bridge.baselines.relevance import utility_scores
    from grounded_bridge.core.passages import Passage

    class Recorder:
        name = "recorder"

        def __init__(self):
            self.queries = []

        def score(self, query, passages):
            self.queries.append(query)
            return [1.0 for _ in passages]

    scorer = Recorder()
    question = "Which car maker did the Oxford graduate found?"
    utility_scores(scorer, question, ["Ford"], [Passage("p1", "Cars", "Henry Ford built cars.")])
    assert scorer.queries[0] != question
    assert scorer.queries[0].split()[-1] == "Ford"
