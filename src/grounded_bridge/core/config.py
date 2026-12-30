"""Constants and settings, each with where its value comes from."""

from dataclasses import dataclass
from typing import Final, Literal, get_args

from grounded_bridge.core.checks import require_count, require_optional_count
from grounded_bridge.core.errors import ArgumentValueError

__all__ = ["RerankSettings"]

# Paper §4.1: the candidate pool holds N=50 passages.
POOL_SIZE: Final = 50
# Paper §4.3 and §5: the reader is given k=5 passages.
SELECTION_SIZE: Final = 5
# Paper §4.3: a bridge entity occurs in at most theta=5 passages of the corpus.
MAX_DOCUMENT_FREQUENCY: Final = 5
# Paper §4.3: grounding inserts at most a=1 passage.
MAX_INSERTED: Final = 1
# Paper §4.2: entities shorter than 4 characters are dropped.
MIN_ENTITY_CHARACTERS: Final = 4
# Paper §4.2: the ten entity types that are kept.
ENTITY_TYPES: Final = frozenset(
    {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "FAC", "EVENT", "NORP", "PRODUCT", "LAW"}
)
# Our choice: the paper gives no length; 200 characters come closest to the input tokens of its Table 6.
CANDIDATE_CHARACTERS: Final = 200
# Paper §5: models run at temperature 0.
TEMPERATURE: Final = 0.0
# Paper §4.2: the tagger that finds the entities of a chain.
SPACY_MODEL: Final = "en_core_web_sm"
# Paper §5: the encoder that every retriever shares.
ENCODER_NAME: Final = "intfloat/multilingual-e5-large-instruct"
# Paper §5: the cross-encoder among the methods compared with.
CROSS_ENCODER_NAME: Final = "BAAI/bge-reranker-large"
# Our choice: this project measures with Claude; the model of the paper needs a large GPU.
DEFAULT_CLAUDE_MODEL: Final = "claude-opus-5-6"
# Paper §5: the model that reranks and reads; it runs behind an OpenAI-compatible server.
PAPER_MODEL: Final = "Qwen/Qwen2.5-14B-Instruct-AWQ"

# Room to spare: a chain takes about 62 tokens and a permutation of 50 about 214 (paper Table 6).
MAX_REPLY_TOKENS: Final = 1024
# Longest wait for one attempt at a model.
REQUEST_TIMEOUT_SECONDS: Final = 60.0
# Starting the command line and answering takes longer than a request.
CLAUDE_CODE_TIMEOUT_SECONDS: Final = 180.0
# Further attempts after a passing failure.
MAX_RETRIES: Final = 3
# How much of a bad reply an error message shows.
SHOWN_CHARACTERS: Final = 200

Fidelity = Literal["paper", "official"]


@dataclass(frozen=True, slots=True)
class RerankSettings:
    """Hyperparameters of Grounded-Bridge Reranking; the defaults are those of the paper for every corpus.

    Attributes:
        pool_size: Most candidates that are read, N.
        selection_size: Passages that are returned, k.
        max_document_frequency: Largest number of corpus passages a bridge may occur in, theta. 0 closes the gate,
            which leaves the first stage alone; None removes the bound.
        max_inserted: Most passages that grounding inserts, a.
        candidate_characters: Characters of each passage text that the model sees; None shows whole passages.
        fidelity: What to follow where the paper and the code of its authors differ, which is one place: a chain that
            cites nothing. ``paper`` starts from the passages that the model proposes, so a grounded one can take a
            free place; ``official`` fills the places in the order of the retriever first, so none is free.
    """

    pool_size: int = POOL_SIZE
    selection_size: int = SELECTION_SIZE
    max_document_frequency: int | None = MAX_DOCUMENT_FREQUENCY
    max_inserted: int = MAX_INSERTED
    candidate_characters: int | None = CANDIDATE_CHARACTERS
    fidelity: Fidelity = "paper"

    def __post_init__(self) -> None:
        """Refuse settings that cannot work.

        Raises:
            ArgumentTypeError: If a field is of the wrong type.
            ArgumentValueError: If a number is out of range.
        """
        require_count("pool_size", self.pool_size)
        require_count("selection_size", self.selection_size)
        # Our choice: zero is allowed and inserts nothing.
        require_count("max_inserted", self.max_inserted, minimum=0)
        # Our choice: zero is allowed and closes the gate.
        require_optional_count("max_document_frequency", self.max_document_frequency, minimum=0)
        require_optional_count("candidate_characters", self.candidate_characters)
        if self.fidelity not in get_args(Fidelity):
            raise ArgumentValueError(f"fidelity must be one of {get_args(Fidelity)}, got {self.fidelity!r}")
