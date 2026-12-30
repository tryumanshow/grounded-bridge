"""Answers a question from the selected passages, and the two ways around a selection."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from grounded_bridge.core.checks import require_instance, require_items, require_text
from grounded_bridge.core.config import SHOWN_CHARACTERS
from grounded_bridge.core.contracts import LanguageModel, TokenUsage
from grounded_bridge.core.errors import ArgumentValueError, ModelReplyError
from grounded_bridge.core.passages import Passage
from grounded_bridge.method.chain import BridgeChain
from grounded_bridge.prompts.reader_prompts import read_request

__all__ = ["Answer", "Reader"]

_ANSWER_MARK: Final = re.compile(r"\banswer\s*:", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Answer:
    """The final answer of a reader, and what it cost."""

    text: str
    usage: TokenUsage


class Reader:
    """Asks a language model with one worked example."""

    def __init__(self, model: LanguageModel, explain: bool = True) -> None:
        """Choose the model; no call is made yet.

        Args:
            model: Answers the questions.
            explain: Whether the model writes a chain of thought before the answer, as in the paper. Claude models may
                take that for a request for their internal reasoning and refuse it; False asks for the answer alone.

        Raises:
            ArgumentTypeError: If the model is of the wrong type.
        """
        require_instance("model", model, LanguageModel)
        require_instance("explain", explain, bool)
        self._model = model
        self._explain = explain

    def answer(self, question: str, passages: Sequence[Passage]) -> Answer:
        """Answer from passages: the selection, or the whole pool.

        Args:
            question: The question.
            passages: What the reader sees, in this order.

        Returns:
            The words after the last ``Answer:`` of the reply.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the question is blank or there is no passage.
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the reply has no answer.
        """
        require_text("question", question)
        require_items("passages", passages, Passage)
        if not passages:
            raise ArgumentValueError("passages must hold at least one passage")
        reply = self._model.complete(read_request(question, passages, self._explain))
        answer = _ANSWER_MARK.split(reply.text)[-1].strip().strip("*").strip()
        if not _ANSWER_MARK.search(reply.text) or not answer:
            raise ModelReplyError(f"the reply gives no answer: {reply.text[-SHOWN_CHARACTERS:]!r}")
        return Answer(answer, reply.usage)

    def answer_from_chain(self, question: str, chain: BridgeChain) -> Answer:
        """Answer from the chain of the first stage alone, without any passage.

        Args:
            question: The question.
            chain: What the first stage wrote.

        Returns:
            The words after the last ``Answer:`` of the reply.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If the question is blank or the chain empty.
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the reply has no answer.
        """
        require_instance("chain", chain, BridgeChain)
        if not any(hop.strip() for hop in chain.hops):
            raise ArgumentValueError("chain must hold at least one hop")
        return self.answer(question, [Passage("chain", "Reasoning chain", "\n".join(chain.hops))])
