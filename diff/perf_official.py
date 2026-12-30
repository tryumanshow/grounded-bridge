"""Second stage of the authors' code on the made-up chains of perf/cases, for the time that it takes.

Their functions are cut out of ``scripts/suite_qa.py`` as in ``run_official.py``. No model is called.
"""

import json
import re
import runpy
import sys
from collections import Counter
from pathlib import Path

import spacy
from run_official import cut

FUNCTIONS = ("ENT", "_DATE", "norm", "ch_text", "cited", "chain_ents", "fill5", "gbr")


def main() -> None:
    """Rerank every question and print how many there were."""
    case = runpy.run_path(str(Path(sys.argv[1]) / "made_up_chains.py"))["make"]()
    entities = case["entities"]
    space = {
        "re": re,
        "DEGCAP": 5,
        "ADDCAP": 1,
        "nlp": spacy.load("en_core_web_sm", disable=["lemmatizer", "parser"]),
        "pid2ents": entities,
        "df": Counter(name for names in entities.values() for name in set(names)),
        "gbd": {
            number: {
                "chain": question["chain"],
                "gb_top5": [question["pool"][place - 1] for place in question["selected"]],
            }
            for number, question in enumerate(case["questions"])
        },
    }
    cut("scripts/suite_qa.py", space, FUNCTIONS)
    chosen = [space["gbr"](number, question["pool"]) for number, question in enumerate(case["questions"])]
    print(json.dumps({"questions": len(chosen), "first": chosen[0]}))


if __name__ == "__main__":
    main()
