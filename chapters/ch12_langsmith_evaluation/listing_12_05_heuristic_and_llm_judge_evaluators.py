"""Listing 12.5: Heuristic and LLM-judge evaluators"""
import re

from rag.llm import get_llm, strip_think
from rag.prompts import ABSTAIN

def has_citation(outputs: dict) -> bool:
    return bool(re.search(r"\[[^\]]+p\. ?\d+\]",
                          outputs["answer"]))

def abstention_correct(outputs: dict,
                       reference_outputs: dict) -> bool:
    abstained = ABSTAIN.rstrip(".") in outputs["answer"]
    return abstained == reference_outputs["abstain"]

def retrieved_expected_page(outputs: dict,
                            reference_outputs: dict) -> dict:
    expected = set(reference_outputs["pages"])
    if not expected:
        return {"key": "page_hit", "score": None}
    return {"key": "page_hit",
            "score": int(bool(
                expected & set(outputs["pages"])))}

judge_llm = get_llm(temperature=0)

def correctness(inputs: dict, outputs: dict,
                reference_outputs: dict) -> dict:
    if reference_outputs["abstain"]:
        return {"key": "correct", "score": None}
    verdict = judge_llm.invoke(
        "Does the ANSWER state the same facts as the "
        "REFERENCE? "
        "Reply YES or NO. /no_think\n\n"
        f"QUESTION: {inputs['question']}\n"
        f"REFERENCE: {reference_outputs['answer']}\n"
        f"ANSWER: {outputs['answer']}")
    ok = strip_think(verdict.content).upper().startswith("YES")
    return {"key": "correct", "score": int(ok)}
