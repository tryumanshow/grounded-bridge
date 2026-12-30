"""The prompts of the three rerankers that ask a language model (Appendix F)."""

import json
from collections.abc import Mapping, Sequence
from typing import Any, Final

from grounded_bridge.core.checks import require_count, require_items, require_optional_count, require_text
from grounded_bridge.core.config import MAX_REPLY_TOKENS, SELECTION_SIZE, SHOWN_CHARACTERS
from grounded_bridge.core.contracts import ModelRequest
from grounded_bridge.core.errors import ModelReplyError
from grounded_bridge.core.passages import Passage

__all__ = ["bridge_request", "candidate_block", "permutation_request", "set_selection_request"]

# Paper Appendix F.1: the system message of the method, word for word.
BRIDGE_SYSTEM: Final = (
    "You select a SET of passages that TOGETHER provide all evidence to answer a MULTI-HOP question. Answering "
    "requires chaining facts ACROSS passages: one passage gives an intermediate entity/fact, and ANOTHER "
    "passage\u2014which may NOT contain the question's keywords\u2014provides the next step about that intermediate "
    "entity. Your job is COVERAGE: pick passages that cover EVERY reasoning step."
)
# Paper Appendix F.1: the instructions of the method, word for word; the paper's 5 is the size of the selection.
BRIDGE_INSTRUCTIONS: Final = (
    "Solve this as a CHAIN over the candidates (do NOT use outside knowledge; read values only from the candidate "
    "texts):\n"
    "1. Decompose the question into ordered hops.\n"
    "2. For the FIRST hop, find the candidate that answers it; write its number AND the intermediate ENTITY/VALUE "
    "you READ FROM that candidate (e.g. h1: [8] -> designer = Ralph Rapson).\n"
    "3. For the NEXT hop, USE that intermediate entity to find the candidate that continues the chain\u2014it may NOT "
    "contain the question's keywords; match on the intermediate entity instead (e.g. h2: [23] -> Ralph Rapson died "
    "in Minneapolis).\n"
    "4. Continue hop by hop until the final answer is supported.\n"
    "Select the candidate numbers used across ALL hops (up to {count}), then respond only with JSON "
    '{"chain":["h1: [n] -> ...", "h2: [n] -> ..."], "selected":[n,...]}.'
)
# Paper Appendix F.2: the system message of RankGPT.
PERMUTATION_SYSTEM: Final = (
    "You are RankGPT, an intelligent assistant that can rank passages based on their relevancy to the query."
)
# Paper Appendix F.2; what it leaves out with dots is filled in from the published RankGPT prompt.
PERMUTATION_PROMPT: Final = (
    "I will provide you with {count} passages, each indicated by number identifier []. Rank the passages based on "
    "their relevance to query: {query}\n\n{candidates}\n\n"
    "Rank the {count} passages above based on their relevance to the search query. The passages should be listed in "
    "descending order using identifiers. The most relevant passages should be listed first. The output format should "
    "be [] > [], e.g., [1] > [2]. Only response the ranking results, do not say any word or explain."
)
# Paper Appendix F.3: the system message of SetR-ZS.
SET_SELECTION_SYSTEM: Final = (
    "You are RankLLM, an intelligent assistant that can rank and select passages based on their relevancy to the query."
)
# Paper Appendix F.3; the last sentence is ours and asks for the JSON that the paper describes.
SET_SELECTION_INSTRUCTIONS: Final = (
    "Step 1. Please list up the information requirements to answer the query. Step 2. for each requirement in Step 1, "
    "find the passages that has the information of the requirement. Step 3. Choose the passages that mostly covers "
    "clear and diverse informations to answer the query. Number of passages is unlimited.\n"
    'Respond only with JSON {"selected":[n,...]}.'
)

# ``[123] > `` with room to spare: the paper counts 214 tokens for 50.
_TOKENS_PER_RANK: Final = 8
_NUMBERS: Final = {"type": "array", "items": {"type": "integer"}}
_CHAIN_SCHEMA: Final = {
    "type": "object",
    "properties": {"chain": {"type": "array", "items": {"type": "string"}}, "selected": _NUMBERS},
    "required": ["chain", "selected"],
    "additionalProperties": False,
}
# Our choice: room for the list of Step 1, which a model that does not think first can write nowhere else.
_SELECTED_SCHEMA: Final = {
    "type": "object",
    "properties": {"requirements": {"type": "array", "items": {"type": "string"}}, "selected": _NUMBERS},
    "required": ["requirements", "selected"],
    "additionalProperties": False,
}


def candidate_block(pool: Sequence[Passage], candidate_characters: int | None) -> str:
    """Write a pool as the numbered lines that every language model reranker reads.

    Args:
        pool: Candidates in the order of the retriever.
        candidate_characters: Characters of each text to show; None shows it whole.

    Returns:
        One line ``[i] title: text`` per passage, counted from 1.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If no character is to be shown.
    """
    require_items("pool", pool, Passage)
    require_optional_count("candidate_characters", candidate_characters)
    lines = []
    for number, passage in enumerate(pool, start=1):
        text = " ".join(passage.text.split())[:candidate_characters]
        title = " ".join(passage.title.split())
        lines.append(f"[{number}] {title}: {text}" if title else f"[{number}] {text}")
    return "\n".join(lines)


def bridge_request(
    query: str, pool: Sequence[Passage], candidate_characters: int | None, selection_size: int = SELECTION_SIZE
) -> ModelRequest:
    """Ask for a chain of hops that cites its passages (Stage 1, Appendix F.1).

    Args:
        query: The question.
        pool: Candidates in the order of the retriever.
        candidate_characters: Characters of each text to show; None shows it whole.
        selection_size: Passages to ask for at most.

    Returns:
        A request whose reply is JSON with ``chain``, a list of strings, and ``selected``, a list of numbers.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the query is blank, or no character or no passage is asked for.
    """
    require_text("query", query)
    require_count("selection_size", selection_size)
    instructions = BRIDGE_INSTRUCTIONS.replace("{count}", str(selection_size))
    prompt = f"Question: {query}\n\n{candidate_block(pool, candidate_characters)}\n\n{instructions}"
    return ModelRequest(BRIDGE_SYSTEM, prompt, _CHAIN_SCHEMA)


def permutation_request(query: str, pool: Sequence[Passage], candidate_characters: int | None) -> ModelRequest:
    """Ask for an order of all candidates in one window (RankGPT, Appendix F.2).

    Args:
        query: The question.
        pool: Candidates in the order of the retriever.
        candidate_characters: Characters of each text to show; None shows it whole.

    Returns:
        A request whose reply is plain text such as ``[2] > [1]``.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the query is blank or no character is to be shown.
    """
    require_text("query", query)
    candidates = candidate_block(pool, candidate_characters)
    prompt = PERMUTATION_PROMPT.format(count=len(pool), query=query, candidates=candidates)
    return ModelRequest(PERMUTATION_SYSTEM, prompt, max_tokens=max(MAX_REPLY_TOKENS, _TOKENS_PER_RANK * len(pool)))


def set_selection_request(query: str, pool: Sequence[Passage], candidate_characters: int | None) -> ModelRequest:
    """Ask for the passages that cover the information a question needs (SetR-ZS, Appendix F.3).

    Args:
        query: The question.
        pool: Candidates in the order of the retriever.
        candidate_characters: Characters of each text to show; None shows it whole.

    Returns:
        A request whose reply is JSON with ``requirements``, the list of Step 1, and ``selected``, a list of numbers.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the query is blank or no character is to be shown.
    """
    require_text("query", query)
    prompt = f"{candidate_block(pool, candidate_characters)}\n\nQuery: {query}\n\n{SET_SELECTION_INSTRUCTIONS}"
    return ModelRequest(SET_SELECTION_SYSTEM, prompt, _SELECTED_SCHEMA)


def read_selected(reply: str) -> tuple[Mapping[str, Any], tuple[int, ...]]:
    """Read a JSON reply with the list of numbers ``selected``; for the modules of this package only.

    Args:
        reply: The text of the reply, with or without words around the JSON object.

    Returns:
        The whole object, and the numbers.

    Raises:
        ModelReplyError: If there is no such object, or ``selected`` is no list of whole numbers.
    """
    try:
        content = json.loads(reply[reply.find("{") : reply.rfind("}") + 1])
    except ValueError as error:
        raise ModelReplyError(f"the reply is not JSON: {reply[:SHOWN_CHARACTERS]!r}") from error
    selected = content.get("selected") if isinstance(content, dict) else None
    if not isinstance(selected, list) or any(type(number) is not int for number in selected):
        raise ModelReplyError(f"the reply has no list of numbers `selected`: {reply[:SHOWN_CHARACTERS]!r}")
    return content, tuple(selected)


def candidate_numbers(numbers: Sequence[int], pool_size: int) -> tuple[int, ...]:
    """Drop numbers that name no candidate, and repeated ones; for the modules of this package only.

    Args:
        numbers: Numbers as a model gave them.
        pool_size: Number of candidates.

    Returns:
        Numbers from 1 to ``pool_size``, each at its first place.
    """
    return tuple(dict.fromkeys(number for number in numbers if 1 <= number <= pool_size))
