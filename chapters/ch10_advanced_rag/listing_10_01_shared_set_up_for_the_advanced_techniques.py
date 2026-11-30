"""Listing 10.1: Shared set-up for the advanced techniques"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from rag.chunking import split_documents
from rag.ingestion import load_documents
from rag.llm import get_llm, strip_think
from rag.vectorstore import get_vectorstore

docs = load_documents("data")
chunks = split_documents(docs)
store = get_vectorstore()
llm = get_llm(temperature=0)

def llm_chain(system: str):
    prompt = ChatPromptTemplate.from_messages(
        [("system", system), ("human", "{input} /no_think")])
    return (prompt | llm | StrOutputParser()
            | RunnableLambda(strip_think))
