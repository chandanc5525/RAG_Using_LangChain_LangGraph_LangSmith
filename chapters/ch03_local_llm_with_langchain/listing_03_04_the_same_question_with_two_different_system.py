"""Listing 3.4: The same question with two different system messages"""
from langchain_core.messages import HumanMessage, SystemMessage

question = HumanMessage("What is an embedding? /no_think")
for persona in ["You explain things to a ten-year-old.",
                "You are a precise machine learning lecturer."]:
    reply = llm.invoke([SystemMessage(persona), question])
    print(persona, "\n->", strip_think(reply.content), "\n")
