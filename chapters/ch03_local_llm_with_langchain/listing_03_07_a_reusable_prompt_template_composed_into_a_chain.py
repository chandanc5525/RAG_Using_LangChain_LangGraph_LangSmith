"""Listing 3.7: A reusable prompt template composed into a chain"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

explain = ChatPromptTemplate.from_messages([
    ("system", "You are a patient teacher. Answer in at most "
               "{sentences} sentences for a {audience}."),
    ("human", "Explain {topic}. /no_think"),
])

chain = (explain | llm | StrOutputParser()
         | RunnableLambda(strip_think))

print(chain.invoke({"topic": "chunk overlap",
                    "audience": "beginner programmer",
                    "sentences": 3}))
