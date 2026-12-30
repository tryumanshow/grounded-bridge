def test_chain_entity_named_in_query_is_still_appended():
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.core.passages import Passage

    class Recorder:
        name = "recorder"

        def __init__(self):
            self.queries = []

        def score(self, query, passages):
            self.queries.append(query)
            return [float(i) for i, _ in enumerate(passages)]

    query = "Who governed the province where Castricum is located?"
    pool = [Passage(f"p{i}", f"Title {i}", f"Text number {i}.") for i in range(1, 8)]
    scorer = Recorder()
    RelevanceReranker(scorer).rerank(query, pool, bridges=["castricum", "north holland"])
    (asked,) = set(scorer.queries)
    assert asked.startswith(query)
    appended = asked[len(query):].lower()
    assert "north holland" in appended
    assert "castricum" in appended
