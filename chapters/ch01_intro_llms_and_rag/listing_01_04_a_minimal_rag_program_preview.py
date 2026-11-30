"""Listing 1.4: A minimal RAG program (preview)"""
import os

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    DirectoryLoader, TextLoader)
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter)

load_dotenv()
llm = ChatOpenAI(base_url=os.getenv("BASE_URL"),
                 api_key=os.getenv("API_KEY"),
                 model=os.getenv("MODEL"), temperature=0)
embeddings = OpenAIEmbeddings(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY"),
    model="nomic-embed-text", check_embedding_ctx_length=False)

docs = DirectoryLoader("data/text_files", glob="*.txt",
                       loader_cls=TextLoader).load()
chunks = RecursiveCharacterTextSplitter(
    chunk_size=500, chunk_overlap=50,
).split_documents(docs)
store = FAISS.from_documents(chunks, embeddings)

question = "What is the goal of the sample text files?"
found = store.similarity_search(question, k=3)
context = "\n\n".join(d.page_content for d in found)
answer = llm.invoke(
    f"Answer only from this context:\n{context}\n\n"
    f"Question: {question} /no_think")
print(answer.content)
