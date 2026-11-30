"""Listing 3.12: `chat.py`: a terminal chat with memory"""
from langchain_core.messages import (
    AIMessage, HumanMessage, SystemMessage)

from rag.llm import get_llm, strip_think

llm = get_llm(temperature=0.3)
system = SystemMessage("You are a friendly, concise assistant.")
history: list = []
print("Chat with the local model - type 'exit' to quit.")

while True:
    question = input("\nYou: ").strip()
    if question.lower() in {"exit", "quit"}:
        break
    history.append(HumanMessage(question + " /no_think"))
    messages = [system] + history[-10:]
    print("AI: ", end="")
    parts, shown = [], 0
    for chunk in llm.stream(messages):
        parts.append(chunk.content)
        visible = strip_think("".join(parts))
        unfinished = "<think>" in visible
        if unfinished or "<think>".startswith(visible):
            continue
        print(visible[shown:], end="", flush=True)
        shown = len(visible)
    history.append(AIMessage(strip_think("".join(parts))))
    print()
