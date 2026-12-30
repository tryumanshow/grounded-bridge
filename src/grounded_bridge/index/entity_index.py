"""The named-entity index of a corpus: which entities a passage holds, and how many passages hold an entity."""

import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

from grounded_bridge.core.checks import require_instance, require_items, require_path, require_text
from grounded_bridge.core.contracts import EntityTagger
from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError, IndexFileError
from grounded_bridge.core.passages import Passage, require_distinct
from grounded_bridge.index.entities import keep_entities, normalize_entity, tag_all

__all__ = ["EntityIndex"]

# Raised whenever the rules for entities change, since an index of other rules answers differently.
INDEX_FORMAT: Final = 1


class EntityIndex:
    """The entities of every passage of a corpus; built once and shared by every retriever over that corpus."""

    def __init__(
        self, entities: Mapping[str, Iterable[str]], tagger_name: str, corpus_digest: str | None = None
    ) -> None:
        """Take entities that were found before; ``build`` finds them.

        Args:
            entities: The normalized entities of every passage, by passage id.
            tagger_name: Name of the tagger that found them.
            corpus_digest: Fingerprint of the texts that were read, as ``build`` makes it; None if it is not known.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If there is no passage, or a name is blank.
        """
        require_instance("entities", entities, Mapping)
        if not entities:
            raise ArgumentValueError("entities must hold at least one passage")
        kept: dict[str, frozenset[str]] = {}
        for passage_id, names in entities.items():
            require_text("passage_id", passage_id)
            listed = names if isinstance(names, str) or not isinstance(names, Iterable) else tuple(names)
            require_items(f"entities of {passage_id}", listed, str)
            kept[passage_id] = frozenset(normalize_entity(name) for name in listed)
        self._entities = kept
        self._tagger_name = require_text("tagger_name", tagger_name)
        self._corpus_digest = None if corpus_digest is None else require_text("corpus_digest", corpus_digest)
        self._frequencies = Counter(name for names in kept.values() for name in names)

    @classmethod
    def build(cls, corpus: Sequence[Passage], tagger: EntityTagger) -> "EntityIndex":
        """Tag the title and text of every passage of a corpus.

        Args:
            corpus: The whole corpus, not only the passages of one pool.
            tagger: The tagger that will also read the chains.

        Returns:
            The index.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the corpus is empty or names a passage twice.
            ModelCallError: If the tagger failed.
        """
        require_items("corpus", corpus, Passage)
        require_instance("tagger", tagger, EntityTagger)
        if not corpus:
            raise ArgumentValueError("corpus must hold at least one passage")
        require_distinct("corpus", corpus)
        mentions = tag_all(tagger, [_indexed_text(passage) for passage in corpus])
        entities = {passage.passage_id: keep_entities(found) for passage, found in zip(corpus, mentions, strict=True)}
        return cls(entities, tagger.name, _digest(corpus))

    @property
    def tagger_name(self) -> str:
        """Name of the tagger that found the entities."""
        return self._tagger_name

    def __len__(self) -> int:
        """Return the number of passages."""
        return len(self._entities)

    def is_of(self, corpus: Sequence[Passage]) -> bool:
        """Tell whether the index was built from these passages; the order does not matter.

        Args:
            corpus: The passages.

        Returns:
            False if a passage is new, gone or changed. An index of unknown texts is compared by passage ids.

        Raises:
            ArgumentTypeError: If the corpus is not a sequence of passages.
        """
        require_items("corpus", corpus, Passage)
        if self._corpus_digest is not None:
            return self._corpus_digest == _digest(corpus)
        return self._entities.keys() == {passage.passage_id for passage in corpus}

    def entities_of(self, passage_id: str) -> frozenset[str]:
        """Return the entities of a passage.

        Args:
            passage_id: Name of the passage.

        Returns:
            Its normalized entities; may be empty.

        Raises:
            ArgumentTypeError: If the id is not a string.
            ArgumentValueError: If the corpus has no such passage.
        """
        require_instance("passage_id", passage_id, str)
        if passage_id not in self._entities:
            raise ArgumentValueError(f"the index holds no passage {passage_id!r}; build it from the corpus of the pool")
        return self._entities[passage_id]

    def document_frequency(self, entity: str) -> int:
        """Count the passages of the corpus that hold an entity.

        Args:
            entity: An entity; it is normalized first.

        Returns:
            The number of passages, 0 if none holds it.

        Raises:
            ArgumentTypeError: If the entity is not a string.
        """
        require_instance("entity", entity, str)
        return self._frequencies[normalize_entity(entity)]

    def save(self, path: str | Path) -> None:
        """Write the index to a file, replacing one that is there only once the new one is complete.

        Args:
            path: The file to write.

        Raises:
            ArgumentTypeError: If the path is neither a string nor a path.
            IndexFileError: If the file cannot be written.
        """
        target = require_path("path", path)
        content = {
            "format": INDEX_FORMAT,
            "tagger": self._tagger_name,
            "corpus": self._corpus_digest,
            "entities": {passage_id: sorted(names) for passage_id, names in self._entities.items()},
        }
        try:
            with tempfile.TemporaryDirectory(dir=target.parent) as folder:  # so that nobody reads half an index
                complete = Path(folder) / target.name
                complete.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
                complete.replace(target)
        except OSError as error:
            raise IndexFileError(f"the index cannot be written to {target}: {error}") from error

    @classmethod
    def load(cls, path: str | Path) -> "EntityIndex":
        """Read an index that ``save`` wrote.

        Args:
            path: The file to read.

        Returns:
            An index that answers like the saved one.

        Raises:
            ArgumentTypeError: If the path is neither a string nor a path.
            IndexFileError: If the file is missing, damaged, or of another version.
        """
        source = require_path("path", path)
        try:
            content = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise IndexFileError(f"no index can be read from {source}: {error}") from error
        if not isinstance(content, dict) or content.get("format") != INDEX_FORMAT:
            raise IndexFileError(f"{source} is no entity index of format {INDEX_FORMAT}")
        try:
            return cls(content["entities"], content["tagger"], content["corpus"])
        except (KeyError, ArgumentTypeError, ArgumentValueError) as error:
            raise IndexFileError(f"the index in {source} is damaged: {error}") from error


def _indexed_text(passage: Passage) -> str:
    return f"{passage.title}. {passage.text}" if passage.title.strip() else passage.text


def _digest(corpus: Sequence[Passage]) -> str:
    lines = sorted(json.dumps([passage.passage_id, passage.title, passage.text]) for passage in corpus)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()
