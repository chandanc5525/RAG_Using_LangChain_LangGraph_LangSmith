"""Listing 9.6: Condensing follow-up questions using chat history"""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
)

CONDENSE = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the last user question as a standalone "
               "question using the conversation. Output only "
               "the question."),
    MessagesPlaceholder("history"),
    ("human", "{question} /no_think"),
])
condense = (CONDENSE | get_llm(0) | StrOutputParser()
            | RunnableLambda(strip_think))

history: list = []

def chat(question: str) -> str:
    standalone = (condense.invoke({"history": history,
                                   "question": question})
                  if history else question)
    answer = rag_chain.invoke(standalone)
    history.extend([HumanMessage(question), AIMessage(answer)])
    return answer

print(chat("What is RAG-Sequence?"))
print(chat("And how does the token version differ?"))
