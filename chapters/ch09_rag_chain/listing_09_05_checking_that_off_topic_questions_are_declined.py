"""Listing 9.5: Checking that off-topic questions are declined"""
from rag.prompts import ABSTAIN

for q in ["Who won the 2018 FIFA World Cup?",
          "What is the boiling point of mercury?"]:
    answer = rag_chain.invoke(q)
    print("OK " if ABSTAIN.rstrip(".") in answer else "FAIL",
          q, "->", answer[:80])
