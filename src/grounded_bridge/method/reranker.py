"""Grounded-Bridge Reranking (Algorithm 1)."""

from collections.abc import Sequence
from dataclasses import dataclass

from grounded_bridge.core.checks import require_instance, require_text
from grounded_bridge.core.config import RerankSettings
from grounded_bridge.core.contracts import EntityTagger, LanguageModel, Selection, TokenUsage
from grounded_bridge.core.errors import ArgumentValueError, ModelReplyError
from grounded_bridge.core.passages import Passage, check_pool
from grounded_bridge.index.entities import keep_entities, tag_all
from grounded_bridge.index.entity_index import EntityIndex
from grounded_bridge.method.chain import BridgeChain, parse_chain
from grounded_bridge.method.grounding import fill_selection, gate_bridges, grounded_passages
from grounded_bridge.prompts.selection_prompts import bridge_request

__all__ = ["BridgeSelection", "GroundedBridgeReranker", "Reasoning"]


@dataclass(frozen=True, slots=True)
class Reasoning:
    """What the one call of a language model gave for a question.

    Attributes:
        chain: The chain of hops.
        usage: Tokens of the call.
    """

    chain: BridgeChain
    usage: TokenUsage

    def __post_init__(self) -> None:
        """Refuse parts of the wrong type.

        Raises:
            ArgumentTypeError: If a field is of the wrong type.
        """
        require_instance("chain", self.chain, BridgeChain)
        require_instance("usage", self.usage, TokenUsage)


@dataclass(frozen=True, slots=True)
class BridgeSelection(Selection):
    """A selection with the evidence for it.

    Attributes:
        chain: The chain the model wrote.
        cited: The base set: passages the chain cites, or that the model proposed if it cites none.
        bridges: Entities of the chain that passed the gate.
        inserted: Passages that grounding put after the base set; it is cut off behind a base set that fills all places.
    """

    chain: BridgeChain
    cited: tuple[Passage, ...]
    bridges: frozenset[str]
    inserted: tuple[Passage, ...]


class GroundedBridgeReranker:
    """Recovers the bridge of a multi-hop question in one model call and grounds it in the corpus without another."""

    def __init__(
        self,
        model: LanguageModel,
        index: EntityIndex,
        tagger: EntityTagger,
        settings: RerankSettings | None = None,
    ) -> None:
        """Put the parts together; no call is made yet.

        Args:
            model: Writes the chain.
            index: Entities of the corpus that the pools come from.
            tagger: Reads the entities of a chain; it must be the one that built the index.
            settings: Hyperparameters; None takes those of the paper.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the index was built with another tagger.
        """
        require_instance("model", model, LanguageModel)
        require_instance("index", index, EntityIndex)
        require_instance("tagger", tagger, EntityTagger)
        self._settings = RerankSettings() if settings is None else settings
        require_instance("settings", self._settings, RerankSettings)
        if tagger.name != index.tagger_name:
            raise ArgumentValueError(
                f"index was built with the tagger {index.tagger_name}, not with {tagger.name}: entities would not match"
            )
        self._model = model
        self._index = index
        self._tagger = tagger

    @property
    def name(self) -> str:
        """``GBR``, or ``GB-core`` when the settings close the gate or insert nothing."""
        return "GBR" if self._settings.max_inserted and self._settings.max_document_frequency != 0 else "GB-core"

    def rerank(self, query: str, pool: Sequence[Passage]) -> BridgeSelection:
        """Choose passages for a question from the pool of any retriever.

        Args:
            query: The question.
            pool: Candidates in the order of the retriever.

        Returns:
            The chosen passages in reading order: cited ones in the order of the chain, then the grounded one, then
            the first ones of the retriever.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the query is blank, the pool empty or with a passage twice, or a passage unknown
                to the index.
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the model did not answer in the asked form.
        """
        return self.select(self.reason(query, pool), pool)

    def reason(self, query: str, pool: Sequence[Passage]) -> Reasoning:
        """Run the first stage alone: one call of the language model.

        Args:
            query: The question.
            pool: Candidates in the order of the retriever.

        Returns:
            The chain; ``select`` turns it into a selection.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the query is blank, the pool empty or with a passage twice, or a passage unknown
                to the index.
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the model did not answer in the asked form, or named neither a fact nor a candidate.
        """
        require_text("query", query)
        candidates = check_pool(pool, self._settings.pool_size)
        for passage in candidates:
            self._index.entities_of(passage.passage_id)  # refuses a foreign passage before a call is paid for
        asked = self._settings
        request = bridge_request(query, candidates, asked.candidate_characters, asked.selection_size)
        reply = self._model.complete(request)
        chain = parse_chain(reply.text)
        if not chain.statements() and not chain.base_numbers(len(candidates), asked.selection_size):
            raise ModelReplyError(f"{self._model.name} gave neither a chain nor a candidate")
        return Reasoning(chain, reply.usage)

    def select(
        self, reasoning: Reasoning, pool: Sequence[Passage], settings: RerankSettings | None = None
    ) -> BridgeSelection:
        """Run the second stage and the selection on a chain that is there already; the result is always the same.

        Args:
            reasoning: What ``reason`` gave for the same pool.
            pool: The same candidates in the same order.
            settings: Other hyperparameters, for example another gate; None takes those of the reranker.

        Returns:
            The chosen passages and the evidence for them.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the pool is empty or with a passage twice, or a passage unknown to the index.
            ModelCallError: If the tagger failed.
        """
        require_instance("reasoning", reasoning, Reasoning)
        chosen = self._settings if settings is None else settings
        require_instance("settings", chosen, RerankSettings)
        candidates = check_pool(pool, chosen.pool_size)
        chain = reasoning.chain
        cited = tuple(candidates[number - 1] for number in chain.base_numbers(len(candidates), chosen.selection_size))
        if chosen.fidelity == "official" and not chain.cited_numbers(len(candidates)):
            cited = fill_selection(cited, candidates, chosen.selection_size)  # Authors' code: fill up first
        bridges = gate_bridges(self._entities_of(chain), self._index, chosen.max_document_frequency)
        grounded = grounded_passages(candidates, cited, bridges, self._index, chosen.max_inserted)
        selected = fill_selection((*cited, *grounded), candidates, chosen.selection_size)
        return BridgeSelection(selected, reasoning.usage, chain, cited, bridges, grounded)

    def _entities_of(self, chain: BridgeChain) -> frozenset[str]:
        if not chain.statements():
            return frozenset()
        # Authors' code: the paper does not say how the chain is tagged; all hops go in as one text, marks included.
        (mentions,) = tag_all(self._tagger, [" ".join(chain.hops)])
        return keep_entities(mentions)
