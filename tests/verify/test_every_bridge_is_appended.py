def test_appends_every_chain_entity():
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.core.passages import Passage
    class Scorer:
        name = 'recording'
        def __init__(self): self.queries = []
        def score(self, query, passages):
            self.queries.append(query)
            return [1.0 for _ in passages]
    scorer = Scorer()
    pool = [Passage('p1', '', 'Text')]
    RelevanceReranker(scorer).rerank('Where is Oslo?', pool, bridges=['Oslo', 'Oslo'])
    assert scorer.queries == ['Where is Oslo? Oslo Oslo']
