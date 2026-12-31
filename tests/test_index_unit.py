"""Entities and their index."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from grounded_bridge import EntityIndex, Passage
from grounded_bridge.core.contracts import Mention
from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError, IndexFileError, ModelCallError
from grounded_bridge.index.entities import keep_entities
from grounded_bridge.index.entity_index import INDEX_FORMAT
from grounded_bridge.testing.fakes import PhraseTagger

TAGGER = PhraseTagger({"North Holland": "GPE", "Johan Remkes": "PERSON", "1998": "DATE"})
CORPUS = [
    Passage("a", "Castricum", "A town in north holland."),
    Passage("b", "North Holland", "Johan Remkes led North Holland."),
    Passage("c", "Other", "Nothing."),
]


@pytest.mark.parametrize("text", ["1998", "12/05/1998", "May", "July 4, 1990", "4 July", "2001-02", "Ann"])
def test_dates_and_short_names_are_no_entities(text: str) -> None:
    assert keep_entities([Mention(text, "EVENT")]) == frozenset()


@pytest.mark.parametrize("text", ["May Allmendinger", "March Madness", "1984 Olympics"])
def test_names_that_only_begin_like_dates_stay(text: str) -> None:
    assert keep_entities([Mention(text, "EVENT")]) == {text.lower()}


def test_only_the_ten_types_count() -> None:
    assert keep_entities([Mention("twenty", "CARDINAL"), Mention("Ralph  Rapson", "PERSON")]) == {"ralph rapson"}


def test_title_counts_and_a_passage_counts_once() -> None:
    index = EntityIndex.build(CORPUS, TAGGER)
    assert index.entities_of("b") == {"north holland", "johan remkes"}
    assert index.document_frequency("North  HOLLAND") == 2
    assert index.document_frequency("nobody") == 0
    assert len(index) == 3


COUNTED = {"PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT", "WORK_OF_ART", "LAW"}
NOT_COUNTED = {"LANGUAGE", "DATE", "TIME", "PERCENT", "MONEY", "QUANTITY", "ORDINAL", "CARDINAL"}
NAMES = ["Al", "Ann", "Anna", "Ångström  LAB", "U.S.A.", "O'Neill-Smith", "The Beatles", "May", "5 May 1998", "1984"]


def test_new_rules_for_names_need_a_new_index_format() -> None:
    """A file of older rules is read without an error and answers differently, so only its format number can tell.

    If this fails, raise INDEX_FORMAT and write the new number, types and names here.
    """
    kept = {label: keep_entities([Mention(name, label) for name in NAMES]) for label in COUNTED | NOT_COUNTED}
    assert INDEX_FORMAT == 1
    assert {label for label, names in kept.items() if names} == COUNTED
    assert frozenset().union(*kept.values()) == {"anna", "o'neill-smith", "the beatles", "u.s.a.", "ångström lab"}
    index = EntityIndex.build([Passage("title", "North Holland", "x"), Passage("text", " ", "North Holland")], TAGGER)
    assert index.document_frequency("north holland") == 2  # both are read


def test_saved_index_answers_the_same(tmp_path: Path) -> None:
    index, path = EntityIndex.build(CORPUS, TAGGER), tmp_path / "index.json"
    index.save(path)
    again = EntityIndex.load(str(path))
    assert again.tagger_name == TAGGER.name
    assert [again.entities_of(passage.passage_id) for passage in CORPUS] == [
        index.entities_of(passage.passage_id) for passage in CORPUS
    ]
    assert again.document_frequency("north holland") == 2
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    "content", ["", "[]", '{"format": 0}', '{"format": 1}', '{"format": 1, "tagger": "t", "entities": {}}']
)
def test_damaged_index_is_refused(tmp_path: Path, content: str) -> None:
    path = tmp_path / "index.json"
    path.write_text(content)
    with pytest.raises(IndexFileError):
        EntityIndex.load(path)


def test_failed_save_leaves_the_old_index(tmp_path: Path) -> None:
    with pytest.raises(IndexFileError):
        EntityIndex.build(CORPUS, TAGGER).save(tmp_path / "missing" / "index.json")
    with pytest.raises(IndexFileError):
        EntityIndex.build(CORPUS, TAGGER).save(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_file_is_plain_json(tmp_path: Path) -> None:
    EntityIndex.build(CORPUS, TAGGER).save(tmp_path / "index.json")
    assert json.loads((tmp_path / "index.json").read_text())["entities"]["c"] == []


def test_index_names_what_is_wrong() -> None:
    index = EntityIndex.build(CORPUS, TAGGER)
    with pytest.raises(ArgumentValueError, match="'z'"):
        index.entities_of("z")
    with pytest.raises(ArgumentTypeError, match="entity"):
        index.document_frequency(3)  # type: ignore[arg-type]
    with pytest.raises(ArgumentTypeError, match="tagger"):
        EntityIndex.build(CORPUS, None)  # type: ignore[arg-type]
    with pytest.raises(ArgumentValueError, match="twice"):
        EntityIndex.build([*CORPUS, CORPUS[0]], TAGGER)


def test_tagger_that_skips_a_passage_is_an_error() -> None:
    class Forgetful(PhraseTagger):
        def tag(self, texts: object) -> list[list[Mention]]:
            return [[]]

    with pytest.raises(ModelCallError, match="answered for 1"):
        EntityIndex.build(CORPUS, Forgetful({"a": "GPE"}))


def test_readers_see_one_whole_index_while_others_write_it(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    indexes = [
        EntityIndex({f"p{number}": [f"name {letter}"] for number in range(3000)}, letter) for letter in ("one", "two")
    ]
    indexes[0].save(path)
    with ThreadPoolExecutor(8) as executor:
        writers = [executor.submit(indexes[turn % 2].save, path) for turn in range(20)]
        readers = [executor.submit(EntityIndex.load, path) for _ in range(20)]
        for writer in writers:
            writer.result()
        for reader in readers:
            index = reader.result()
            assert index.document_frequency(f"name {index.tagger_name}") == len(index) == 3000
    assert [file.name for file in tmp_path.iterdir()] == ["index.json"]


def test_entities_are_read_once_and_never_letter_by_letter() -> None:
    assert EntityIndex({"a": (name for name in ["Castricum"])}, "t").entities_of("a") == {"castricum"}
    with pytest.raises(ArgumentTypeError, match="entities of a"):
        EntityIndex({"a": "castricum"}, "t")
