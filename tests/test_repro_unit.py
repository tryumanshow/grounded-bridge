"""The measurement scripts: what they keep, what they refuse, and which questions they count."""

import json
import sys
from pathlib import Path

import pytest

from grounded_bridge import Passage
from grounded_bridge.core.contracts import ModelRequest
from grounded_bridge.core.errors import DatasetError, ModelRefusalError
from grounded_bridge.evaluation.questions import load_pools, save_pools
from grounded_bridge.testing.fakes import ScriptedModel

sys.path.insert(0, str(Path(__file__).parents[1] / "repro"))

import compare
from kept_replies import KeptReplies


def test_prod_replies_are_kept_and_a_cut_off_line_is_asked_again(tmp_path: Path) -> None:
    file, asked = tmp_path / "replies", [ModelRequest("s", "one"), ModelRequest("s", "two")]
    kept = KeptReplies(ScriptedModel(["1", "2"]), file)
    assert [kept.complete(request).text for request in asked] == ["1", "2"]
    with pytest.raises(SystemExit, match="in use"):
        KeptReplies(ScriptedModel([]), file)
    del kept
    file.write_bytes(file.read_bytes()[:-5])
    again = KeptReplies(ScriptedModel(["again"]), file)
    assert [again.complete(request).text for request in asked] == ["1", "again"]
    assert len(file.read_text().splitlines()) == 2


def test_prod_pools_of_another_corpus_are_refused(tmp_path: Path) -> None:
    corpus = [Passage("0", "", "a"), Passage("1", "", "b")]
    save_pools(tmp_path / "pools", corpus, {"q": corpus[::-1]})
    assert load_pools(tmp_path / "pools", corpus) == {"q": corpus[::-1]}
    with pytest.raises(DatasetError, match="another corpus"):
        load_pools(tmp_path / "pools", [corpus[0], Passage("1", "", "c")])


def test_prod_refused_question_is_left_out_for_every_method(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = [{"title": name, "text": f"text {name}"} for name in "abcdefgh"]
    asked = [
        {"id": f"q{place}", "question": f"Which {place}?", "answer": "x", "contexts": [corpus[place]]}
        for place in (0, 1, 7)
    ]
    data = tmp_path / "toy.json"
    data.write_text(json.dumps(asked))
    (tmp_path / "toy_corpus.json").write_text(json.dumps(corpus))
    passages = [Passage(str(place), row["title"], row["text"]) for place, row in enumerate(corpus)]
    save_pools(tmp_path / "toy_pools.json", passages, {row["id"]: passages for row in asked})  # type: ignore[misc]

    def answer(request: ModelRequest) -> str:
        if "Which 1?" in request.prompt:
            raise ModelRefusalError("no")
        return '{"chain": ["h1: [8] -> x"], "selected": [8]}'

    monkeypatch.setattr(compare, "open_model", lambda _: ScriptedModel(answer))
    monkeypatch.setenv("REPRO_ITEMS", str(tmp_path))
    command = ["compare.py", "--data", str(data), "--replies", str(tmp_path / "replies"), "--methods", "none", "gbr"]
    monkeypatch.setattr(sys, "argv", command)
    for _ in range(2):  # a second run changes nothing
        compare.main()
        evidence = json.loads(capsys.readouterr().out.splitlines()[-1].removeprefix("EVIDENCE "))
        assert (evidence["real_inputs"], evidence["steps_failed"], evidence["questions_left_out"]) == (5, 1, 1)
        assert (evidence["recall_at_5"], evidence["no_rerank_recall_at_5"]) == (1, 0.5)
        effect = [json.loads(line) for line in (tmp_path / "effect.jsonl").read_text().splitlines()]
        assert effect == [
            {"id": "toy/q0", "metric": 1, "baseline": 1},
            {"id": "toy/q7", "metric": 1, "baseline": 0},
        ]
    kept = [json.loads(line) for line in (tmp_path / "toy-retriever-recall.jsonl").read_text().splitlines()]
    assert kept == [{"id": "q0", "value": 1}, {"id": "q1", "value": 1}, {"id": "q7", "value": 0}]
    monkeypatch.setenv("REPRO_ONLY", '["toy-none-recall"]')
    compare.main()
    assert '"gbr"' not in capsys.readouterr().out  # only what was named is measured
    monkeypatch.setenv("REPRO_ONLY", '["toy-retriever-recall"]')
    compare.main()
    assert '"real_inputs": 0' in capsys.readouterr().out
