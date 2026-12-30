"""Named entities from a spaCy pipeline."""

import importlib.metadata
import importlib.util
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from grounded_bridge.core.checks import require_items, require_text
from grounded_bridge.core.config import SPACY_MODEL
from grounded_bridge.core.contracts import Mention
from grounded_bridge.core.errors import ArgumentValueError, MissingResourceError, ModelCallError

__all__ = ["SpacyTagger"]

# Names need none of these, and without them a corpus is read several times faster.
_UNUSED_COMPONENTS: Final = ["tagger", "parser", "attribute_ruler", "lemmatizer"]


class SpacyTagger:
    """The tagger of the paper; the pipeline is loaded once, on first use, and serves every thread."""

    def __init__(self, model_name: str = SPACY_MODEL) -> None:
        """Choose the pipeline.

        Args:
            model_name: Name of an installed spaCy pipeline with a component ``ner``, or the folder of one.

        Raises:
            ArgumentTypeError: If the name is not a string.
            ArgumentValueError: If the name is blank.
            MissingResourceError: If spaCy or the pipeline is not installed.
        """
        self._model_name = require_text("model_name", model_name)
        if importlib.util.find_spec("spacy") is None:
            raise MissingResourceError("the tagger needs the package: pip install 'grounded-bridge[spacy]'")
        self._name = f"{Path(model_name).name}-{_version_of(model_name)}"
        self._pipeline: Any = None
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        """Name and version of the pipeline, since another version finds other entities."""
        return self._name

    def tag(self, texts: Sequence[str]) -> list[list[Mention]]:
        """Find the entities of texts.

        Args:
            texts: The texts, at least one.

        Returns:
            The mentions of every text, in the order they occur.

        Raises:
            ArgumentTypeError: If the texts are not a list or tuple of strings.
            ArgumentValueError: If there is no text.
            ModelCallError: If the pipeline failed.
        """
        require_items("texts", texts, str)
        if not texts:
            raise ArgumentValueError("texts must hold at least one text")
        try:
            with self._lock:  # one pipeline serves every thread
                if self._pipeline is None:
                    import spacy

                    self._pipeline = spacy.load(self._model_name, exclude=_UNUSED_COMPONENTS)
                return [
                    [Mention(entity.text, entity.label_) for entity in document.ents]
                    for document in self._pipeline.pipe(texts)
                ]
        except Exception as error:  # the libraries below raise their own kinds
            raise ModelCallError(f"the tagger {self._name} failed: {error!r}") from error


def _version_of(model_name: str) -> str:
    folder = Path(model_name)
    try:
        if folder.is_dir():
            return str(json.loads((folder / "meta.json").read_text(encoding="utf-8"))["version"])
        return importlib.metadata.version(model_name)
    except (OSError, ValueError, KeyError, importlib.metadata.PackageNotFoundError) as error:
        raise MissingResourceError(f"the pipeline is missing: python -m spacy download {model_name}") from error
