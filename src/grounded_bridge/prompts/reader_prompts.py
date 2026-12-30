"""The prompts that answer a question, from passages, from a chain, or step by step."""

from collections.abc import Sequence
from typing import Final

from grounded_bridge.core.checks import require_instance, require_items, require_text
from grounded_bridge.core.contracts import ModelRequest
from grounded_bridge.core.passages import Passage

__all__ = ["next_hop_request", "read_request"]

# Our choice: the paper prints no reader prompt; this is the one of HippoRAG (MIT, THIRD_PARTY_NOTICES.md).
READER_SYSTEM: Final = (
    "As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding "
    'questions meticulously. Your response start after "Thought: ", where you will methodically break down the'
    ' reasoning process, illustrating how you arrive at conclusions. Conclude with "Answer: " to present a '
    "concise, definitive response, devoid of additional elaborations."
)
# Our choice: the worked example that belongs to the HippoRAG prompt.
DEMONSTRATION_INPUT: Final = (
    "Wikipedia Title: The Last Horse\n"
    "The Last Horse (Spanish:El último caballo) is a 1950 Spanish comedy film directed by Edgar Neville "
    "starring Fernando Fernán Gómez.\n"
    "Wikipedia Title: Southampton\n"
    "The University of Southampton, which was founded in 1862 and received its Royal Charter as a university "
    "in 1952, has over 22,000 students. The university is ranked in the top 100 research universities in the "
    "world in the Academic Ranking of World Universities 2010. In 2010, the THES - QS World University "
    "Rankings positioned the University of Southampton in the top 80 universities in the world. The university"
    " considers itself one of the top 5 research universities in the UK. The university has a global "
    "reputation for research into engineering sciences, oceanography, chemistry, cancer sciences, sound and "
    "vibration research, computer science and electronics, optoelectronics and textile conservation at the "
    "Textile Conservation Centre (which is due to close in October 2009.) It is also home to the National "
    "Oceanography Centre, Southampton (NOCS), the focus of Natural Environment Research Council-funded marine "
    "research.\n"
    "Wikipedia Title: Stanton Township, Champaign County, Illinois\n"
    "Stanton Township is a township in Champaign County, Illinois, USA. As of the 2010 census, its population "
    "was 505 and it contained 202 housing units.\n"
    "Wikipedia Title: Neville A. Stanton\n"
    "Neville A. Stanton is a British Professor of Human Factors and Ergonomics at the University of "
    "Southampton. Prof Stanton is a Chartered Engineer (C.Eng), Chartered Psychologist (C.Psychol) and "
    "Chartered Ergonomist (C.ErgHF). He has written and edited over a forty books and over three hundered "
    "peer-reviewed journal papers on applications of the subject. Stanton is a Fellow of the British "
    "Psychological Society, a Fellow of The Institute of Ergonomics and Human Factors and a member of the "
    'Institution of Engineering and Technology. He has been published in academic journals including "Nature".'
    " He has also helped organisations design new human-machine interfaces, such as the Adaptive Cruise "
    "Control system for Jaguar Cars.\n"
    "Wikipedia Title: Finding Nemo\n"
    "Finding Nemo Theatrical release poster Directed by Andrew Stanton Produced by Graham Walters Screenplay "
    "by Andrew Stanton Bob Peterson David Reynolds Story by Andrew Stanton Starring Albert Brooks Ellen "
    "DeGeneres Alexander Gould Willem Dafoe Music by Thomas Newman Cinematography Sharon Calahan Jeremy Lasky "
    "Edited by David Ian Salter Production company Walt Disney Pictures Pixar Animation Studios Distributed by"
    " Buena Vista Pictures Distribution Release date May 30, 2003 (2003 - 05 - 30) Running time 100 minutes "
    "Country United States Language English Budget $94 million Box office $940.3 million\n"
    "\n"
    "Question: When was Neville A. Stanton's employer founded?\n"
    "Thought: "
)
# Our choice: the answer of that worked example.
DEMONSTRATION_OUTPUT: Final = (
    "The employer of Neville A. Stanton is University of Southampton. The University of Southampton was "
    "founded in 1862. \n"
    "Answer: 1862."
)
_THOUGHT: Final = "\nThought: "
# Our choice: the same task for models that refuse to write out their reasoning.
SHORT_READER_SYSTEM: Final = (
    "As an advanced reading comprehension assistant, your task is to analyze text passages and corresponding "
    'questions meticulously. Reply with "Answer: " and a concise, definitive response, devoid of additional '
    "elaborations."
)
# Our choice: paper Appendix I describes the loop and prints no prompt.
NEXT_HOP_SYSTEM: Final = (
    "You answer multi-hop questions one step at a time. Read the passages and the thoughts so far, and write only the "
    "next thought: one sentence that states the next fact and names the entity to look up after it. Once the thoughts "
    'and passages give the answer, write "So the answer is: " and the answer instead.'
)


def read_request(question: str, passages: Sequence[Passage], explain: bool = True) -> ModelRequest:
    """Ask for an answer from passages, after one worked example.

    Args:
        question: The question.
        passages: What the reader sees, whole and in this order.
        explain: Whether example and answer hold a chain of thought, as in the paper.

    Returns:
        A request whose reply is plain text that ends with ``Answer: ...``.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the question is blank.
    """
    require_text("question", question)
    require_items("passages", passages, Passage)
    require_instance("explain", explain, bool)
    prompt = f"{_shown(passages)}\n\nQuestion: {question}"
    if explain:
        example = (DEMONSTRATION_INPUT, DEMONSTRATION_OUTPUT)
        return ModelRequest(READER_SYSTEM, f"{prompt}{_THOUGHT}", examples=(example,))
    example = (DEMONSTRATION_INPUT.removesuffix(_THOUGHT), DEMONSTRATION_OUTPUT.splitlines()[-1])
    return ModelRequest(SHORT_READER_SYSTEM, prompt, examples=(example,))


def next_hop_request(question: str, passages: Sequence[Passage], thoughts: Sequence[str]) -> ModelRequest:
    """Ask for the next sentence of reasoning, which becomes the next search query.

    Args:
        question: The question.
        passages: What was found so far.
        thoughts: The sentences written so far.

    Returns:
        A request whose reply is one sentence; the last one starts with ``So the answer is:``.

    Raises:
        ArgumentTypeError: If an argument is of the wrong type.
        ArgumentValueError: If the question is blank.
    """
    require_text("question", question)
    require_items("passages", passages, Passage)
    require_items("thoughts", thoughts, str)
    prompt = (
        f"{_shown(passages)}\n\nQuestion: {question}\nThoughts so far: {' '.join(thoughts) or 'none'}\nNext thought:"
    )
    return ModelRequest(NEXT_HOP_SYSTEM, prompt)


def _shown(passages: Sequence[Passage]) -> str:
    return "\n".join(f"Wikipedia Title: {passage.title}\n{passage.text}" for passage in passages)
