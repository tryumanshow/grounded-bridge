"""Questions with their answers and the passages that support them, and the files of the Wikipedia benchmarks."""

import hashlib
import json
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from grounded_bridge.core.checks import require_instance, require_items, require_path, require_text
from grounded_bridge.core.errors import ArgumentValueError, DatasetError
from grounded_bridge.core.passages import Passage, require_pools

__all__ = ["Benchmark", "BenchmarkQuestion", "Hop", "load_pools", "load_wikipedia_benchmark", "save_pools"]


@dataclass(frozen=True, slots=True)
class Hop:
    """One step of an annotated decomposition.

    Attributes:
        answer: The answer of the step; the bridge, unless it is the last step.
        gold_id: Name of the passage that supports the step; None if the benchmark does not say.
    """

    answer: str
    gold_id: str | None = None

    def __post_init__(self) -> None:
        """Refuse a step whose fields are not text.

        Raises:
            ArgumentTypeError: If a field is of the wrong type.
        """
        require_instance("answer", self.answer, str)
        if self.gold_id is not None:
            require_instance("gold_id", self.gold_id, str)


@dataclass(frozen=True, slots=True)
class BenchmarkQuestion:
    """One question of a benchmark.

    Attributes:
        question_id: Name of the question.
        text: The question.
        answers: Accepted answers, the main one first.
        gold_ids: Names of the annotated supporting passages.
        kind: Type of the question as the benchmark names it; empty if it does not.
        hops: The annotated steps in order; empty if the benchmark has none.
        gold_copies: Pairs of a passage of the corpus and the gold passage whose title and text it repeats.
    """

    question_id: str
    text: str
    answers: tuple[str, ...]
    gold_ids: frozenset[str]
    kind: str = ""
    hops: tuple[Hop, ...] = ()
    gold_copies: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Refuse a question that cannot be scored.

        Raises:
            ArgumentTypeError: If a field is of the wrong type.
            ArgumentValueError: If the question is blank, has no answer or no gold passage, or a pair in gold_copies
                does not name a gold passage second.
        """
        require_text("question_id", self.question_id)
        require_text("text", self.text)
        require_items("answers", self.answers, str)
        require_instance("gold_ids", self.gold_ids, frozenset)
        require_items("gold_ids", tuple(self.gold_ids), str)
        require_instance("kind", self.kind, str)
        require_items("hops", self.hops, Hop)
        require_items("gold_copies", self.gold_copies, tuple)
        for pair in self.gold_copies:
            require_items("gold_copies", pair, str)
            if len(pair) != 2 or pair[1] not in self.gold_ids:
                raise ArgumentValueError(f"gold_copies must hold pairs of a copy and a gold passage, got {pair}")
        if not self.answers or not self.gold_ids:
            raise ArgumentValueError(
                f"question {self.question_id} needs an answer in answers and a passage in gold_ids"
            )

    @property
    def bridges(self) -> tuple[str, ...]:
        """The answers of every step but the last; empty for a question of one step."""
        return tuple(hop.answer for hop in self.hops[:-1])

    def under_gold_names(self, passages: Sequence[Passage]) -> tuple[Passage, ...]:
        """Give the first copy of every gold passage the name of the gold one, so that scores count it as found.

        Args:
            passages: A pool or a selection.

        Returns:
            The same passages in the same order; a later copy of a gold passage takes the name that the first had.

        Raises:
            ArgumentTypeError: If the passages are not a list or tuple of passages.
        """
        require_items("passages", passages, Passage)
        gold_of = dict(self.gold_copies)
        renamed: dict[str, str] = {}
        met: set[str] = set()
        for name in (passage.passage_id for passage in passages):
            gold = gold_of.get(name, name)
            if gold not in met and gold != name:
                renamed |= {name: gold, gold: name}
            met.add(gold)
        return tuple(
            replace(passage, passage_id=renamed.get(passage.passage_id, passage.passage_id)) for passage in passages
        )


@dataclass(frozen=True, slots=True)
class Benchmark:
    """A corpus and the questions about it."""

    corpus: tuple[Passage, ...]
    questions: tuple[BenchmarkQuestion, ...]

    def __post_init__(self) -> None:
        """Refuse parts of the wrong type.

        Raises:
            ArgumentTypeError: If a field is of the wrong type.
        """
        require_items("corpus", self.corpus, Passage)
        require_items("questions", self.questions, BenchmarkQuestion)


def load_wikipedia_benchmark(questions_file: str | Path, corpus_file: str | Path) -> Benchmark:
    """Read a benchmark in the files of the HippoRAG line: MuSiQue, HotpotQA, 2WikiMultiHopQA, NQ or PopQA.

    Args:
        questions_file: JSON list of questions with their supporting passages; its form tells the benchmark.
        corpus_file: JSON list of passages with ``title`` and ``text``.

    Returns:
        The benchmark; a passage is named by its position in the corpus file.

    Raises:
        ArgumentTypeError: If a path is neither a string nor a path.
        DatasetError: If a file is missing or not in this form, or a supporting passage is not in the corpus.
    """
    questions_path = require_path("questions_file", questions_file)
    corpus_path = require_path("corpus_file", corpus_file)
    asked = read_records(questions_path, "question")
    records = read_records(corpus_path, "title", "text")
    try:
        corpus = tuple(
            Passage(str(place), str(record["title"]), str(record["text"])) for place, record in enumerate(records)
        )
    except ArgumentValueError as error:
        raise DatasetError(f"{corpus_path} holds a passage without text: {error}") from error
    places: defaultdict[str, list[str]] = defaultdict(list)
    for passage in corpus:
        places[_key(passage.title, passage.text)].append(passage.passage_id)
    questions = tuple(_read_question(record, str(place), places) for place, record in enumerate(asked))
    return Benchmark(corpus, questions)


def save_pools(pools_file: str | Path, corpus: Sequence[Passage], pools: Mapping[str, Sequence[Passage]]) -> None:
    """Keep what a retriever found, so that every method is measured on the same pools and in any process.

    Args:
        pools_file: The file to write; one that is there is replaced once the new one is complete.
        corpus: The passages that were searched.
        pools: The pool of every question by its name, best passage first.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        DatasetError: If the file cannot be written.
    """
    target = require_path("pools_file", pools_file)
    require_items("corpus", corpus, Passage)
    require_instance("pools", pools, Mapping)
    require_pools("pools", list(pools.values()))
    ids = {question_id: [passage.passage_id for passage in pool] for question_id, pool in pools.items()}
    try:
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:  # so that nobody reads half a file
            complete = Path(folder) / target.name
            complete.write_text(json.dumps({"corpus": _fingerprint(corpus), "pools": ids}), encoding="utf-8")
            complete.replace(target)
    except OSError as error:
        raise DatasetError(f"no pools can be written to {target}: {error}") from error


def load_pools(pools_file: str | Path, corpus: Sequence[Passage]) -> dict[str, list[Passage]]:
    """Read the pools that ``save_pools`` kept.

    Args:
        pools_file: The file.
        corpus: The passages that were searched; pools of others are refused, since names of passages can repeat.

    Returns:
        The pool of every question by its name.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        DatasetError: If the file is missing, not in this form, or of another corpus.
    """
    source = require_path("pools_file", pools_file)
    require_items("corpus", corpus, Passage)
    passages = {passage.passage_id: passage for passage in corpus}
    try:
        kept = json.loads(source.read_text(encoding="utf-8"))
        if kept["corpus"] != _fingerprint(corpus):
            raise DatasetError(f"{source} is of another corpus: write it again")
        return {question_id: [passages[name] for name in names] for question_id, names in kept["pools"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise DatasetError(f"no pools can be read from {source}: {error!r}") from error


def require_pairs(questions: Sequence[BenchmarkQuestion], pools: Sequence[Sequence[Passage]]) -> None:
    """Refuse questions without exactly one pool each; for the modules of this package only."""
    require_items("questions", questions, BenchmarkQuestion)
    require_pools("pools", pools)
    if not questions or len(questions) != len(pools):
        raise ArgumentValueError(f"pools must hold one for each question, got {len(pools)} for {len(questions)}")


def read_records(path: Path, *fields: str) -> list[Mapping[str, Any]]:
    """Read a JSON list of objects; for the modules of this package only.

    Args:
        path: The file.
        fields: Names that every object must have.

    Returns:
        The objects.

    Raises:
        DatasetError: If the file is missing, is no such list, or an object lacks a field.
    """
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DatasetError(f"no benchmark can be read from {path}: {error}") from error
    if not isinstance(records, list) or not records:
        raise DatasetError(f"{path} is no list of records")
    for place, record in enumerate(records):
        missing = [name for name in fields if not isinstance(record, dict) or name not in record]
        if missing:
            raise DatasetError(f"record {place} of {path} has no {', '.join(missing)}")
    return records


def _fingerprint(corpus: Sequence[Passage]) -> str:
    lines = [[passage.passage_id, passage.title, passage.text] for passage in corpus]
    return hashlib.sha256(json.dumps(lines).encode()).hexdigest()


def _read_question(record: Mapping[str, Any], place: str, places: Mapping[str, Sequence[str]]) -> BenchmarkQuestion:
    name = str(record.get("id") or record.get("_id") or place)
    try:
        supporting = _supporting_passages(record)
        found = {passage: places[_key(*passage)] for passage in supporting.values()}
        gold = {passage: names[-1] for passage, names in found.items()}
        return BenchmarkQuestion(
            question_id=name,
            text=record["question"],
            answers=_accepted_answers(record),
            gold_ids=frozenset(gold.values()),
            kind=record.get("type", ""),
            hops=_annotated_hops(record, {mark: gold[passage] for mark, passage in supporting.items()}),
            gold_copies=tuple(dict.fromkeys((copy, names[-1]) for names in found.values() for copy in names[:-1])),
        )
    except (KeyError, TypeError, ValueError, IndexError) as error:
        raise DatasetError(
            f"question {name} is not in a known form, or its passage is not in the corpus: {error!r}"
        ) from error


def _supporting_passages(record: Mapping[str, Any]) -> dict[object, tuple[str, str]]:
    """Return title and text of every supporting passage, by the mark that hops use for it."""
    if "supporting_facts" in record:  # HotpotQA and 2WikiMultiHopQA: sentences, named by their title
        texts = {title: " ".join(sentences) for title, sentences in record["context"]}
        return {title: (title, texts[title]) for title, _ in record["supporting_facts"]}
    listed = record["paragraphs"] if "paragraphs" in record else record["contexts"]  # NQ has contexts
    return {
        passage.get("idx", place): (
            passage["title"],
            passage["paragraph_text" if "paragraph_text" in passage else "text"],
        )
        for place, passage in enumerate(listed)
        if passage.get("is_supporting", True)
    }


def _accepted_answers(record: Mapping[str, Any]) -> tuple[str, ...]:
    if "answer" in record:
        main = record["answer"]
        answers = [main] if isinstance(main, str) else list(main)
    elif "reference" in record:
        main = record["reference"]
        answers = [main] if isinstance(main, str) else list(main)
    else:  # PopQA names the object of a fact
        answers = [record["obj"], *_as_list(record.get("possible_answers")), *_as_list(record.get("o_aliases"))]
    return tuple(dict.fromkeys([*answers, *record.get("answer_aliases", [])]))


def _as_list(names: object) -> list[str]:
    """PopQA stores a list as JSON in a string."""
    return list(json.loads(names)) if isinstance(names, str) else list(names or [])  # type: ignore[call-overload]


def _annotated_hops(record: Mapping[str, Any], gold: Mapping[object, str]) -> tuple[Hop, ...]:
    if "question_decomposition" in record:  # MuSiQue
        return tuple(
            Hop(step["answer"], gold.get(step["paragraph_support_idx"])) for step in record["question_decomposition"]
        )
    if record.get("type") in {"compositional", "inference"}:  # 2WikiMultiHopQA: the facts of these types are a chain
        by_name = {_bare_title(str(title)): passage_id for title, passage_id in gold.items()}
        return tuple(Hop(answer, by_name.get(_bare_title(subject))) for subject, _, answer in record["evidences"])
    return ()


def _key(title: str, text: str) -> str:
    """Return what two copies of a passage share, though their files put spaces in other places."""
    return "".join(f"{title}{text}".split())


def _bare_title(title: str) -> str:
    """Return a title without the words in brackets that tell pages of one name apart."""
    return title.split(" (")[0].casefold()
