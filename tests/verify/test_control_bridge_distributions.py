def test_matches_bridge_distributions():
    from grounded_bridge.evaluation.bridge_probe import control_bridges
    from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.testing.fakes import PhraseTagger

    def question(key, bridges):
        hops = tuple(Hop(name, 'p0') for name in (*bridges, 'answer'))
        return BenchmarkQuestion(key, key, ('answer',), frozenset({'p0'}), '', hops)

    true = ('Abcd', 'Efghijkl')
    decoy = ('Mnopqr', 'Stuvwx')
    twin = ('Yzab', 'Cdefghij')
    names = (*true, *decoy, *twin)
    index = EntityIndex({'p0': names}, 'phrases')
    tagger = PhraseTagger(dict.fromkeys(names, 'PERSON'), name='phrases')
    questions = [question('true', true), question('decoy', decoy), question('twin', twin)]
    assert control_bridges(questions, index, tagger)[0] == twin
