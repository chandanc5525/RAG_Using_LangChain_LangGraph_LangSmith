"""Listing 8.5: A self-querying retriever using `qwen3:1.7b`"""
import os
import re

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

load_dotenv()
llm = ChatOpenAI(base_url=os.getenv("BASE_URL"),
                 api_key=os.getenv("API_KEY"),
                 model=os.getenv("MODEL"), temperature=0)

def strip_think(msg) -> str:
    return re.sub(r"<think>.*?</think>", "", msg.content,
                  flags=re.DOTALL).strip()

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Convert the user question into JSON with keys "
     '"query" (search text) and "doc_type" '
     '("pdf", "text" or null). Output only JSON.'),
    ("human", "{question} /no_think"),
])
extract = (prompt | llm | RunnableLambda(strip_think)
           | JsonOutputParser())

ALLOWED = {"pdf", "text"}

def self_query(question: str, k: int = 4):
    try:
        spec = extract.invoke({"question": question})
        query = spec.get("query") or question
        doc_type = spec.get("doc_type")
    except Exception:
        query, doc_type = question, None
    kwargs = {"k": k}
    if doc_type in ALLOWED:
        kwargs.update(filter={"doc_type": doc_type}, fetch_k=50)
    return store.similarity_search(query, **kwargs)

docs = self_query("In the text notes, what is said about "
                  "chunk overlap?")
