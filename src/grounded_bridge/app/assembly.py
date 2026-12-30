"""Puts a reranker together from a corpus, with the models of this package unless others are handed in."""

from collections.abc import Sequence
from pathlib import Path

from grounded_bridge.adapters.claude_model import ClaudeModel
from grounded_bridge.adapters.spacy_tagger import SpacyTagger
from grounded_bridge.core.checks import require_instance, require_items, require_path
from grounded_bridge.core.config import RerankSettings
from grounded_bridge.core.contracts import EntityTagger, LanguageModel
from grounded_bridge.core.errors import ArgumentValueError, IndexFileError
from grounded_bridge.core.passages import Passage
from grounded_bridge.index.entity_index import EntityIndex
from grounded_bridge.method.reranker import GroundedBridgeReranker

__all__ = ["open_index", "open_reranker"]


def open_reranker(
    corpus: Sequence[Passage],
    index_file: str | Path | None = None,
    model: LanguageModel | None = None,
    tagger: EntityTagger | None = None,
    settings: RerankSettings | None = None,
) -> GroundedBridgeReranker:
    """Build a reranker for a corpus, or open the one whose index was saved before.

    Args:
        corpus: The passages that any retriever may return.
        index_file: Where the entity index is kept: read if it is there, else built and written. None keeps it in
            memory.
        model: Writes the chains; None takes Claude through its API.
        tagger: Finds entities; None takes the spaCy pipeline of the paper.
        settings: Hyperparameters; None takes those of the paper.

    Returns:
        The reranker.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the corpus is empty or names a passage twice, or the saved index is of other passages
            or another tagger.
        IndexFileError: If the saved index is damaged or cannot be written.
        MissingResourceError: If a package, a model or a key is missing.
        ModelCallError: If the tagger failed.
    """
    chosen_tagger = SpacyTagger() if tagger is None else tagger
    chosen_model = ClaudeModel() if model is None else model
    require_instance("model", chosen_model, LanguageModel)
    index = open_index(corpus, index_file, chosen_tagger)
    return GroundedBridgeReranker(chosen_model, index, chosen_tagger, settings)


def open_index(corpus: Sequence[Passage], index_file: str | Path | None, tagger: EntityTagger) -> EntityIndex:
    """Build the entity index of a corpus, or read the one that was saved before.

    Args:
        corpus: The passages that any retriever may return.
        index_file: Where the index is kept: read if it is there, else built and written. None keeps it in memory.
        tagger: Finds the entities.

    Returns:
        The index.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the corpus is empty or names a passage twice, or the saved index is of other passages.
        IndexFileError: If the saved index is damaged or cannot be written.
        ModelCallError: If the tagger failed.
    """
    require_items("corpus", corpus, Passage)
    path = None if index_file is None else require_path("index_file", index_file)
    require_instance("tagger", tagger, EntityTagger)
    if path is None:
        return EntityIndex.build(corpus, tagger)
    if path.exists():
        index = EntityIndex.load(path)
        if not index.is_of(corpus):
            raise ArgumentValueError(f"index_file {path} is of other passages than corpus; name another file")
        return index
    if not path.parent.is_dir():  # said before the corpus is read, which takes minutes
        raise IndexFileError(f"index_file {path} cannot be written: its folder is not there")
    index = EntityIndex.build(corpus, tagger)
    index.save(path)
    return index
