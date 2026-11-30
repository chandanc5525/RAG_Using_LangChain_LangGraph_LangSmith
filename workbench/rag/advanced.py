"""Advanced RAG techniques (Chapter 10), collected from the chapter listings."""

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

rewrite = llm_chain(
    "Rewrite the user's message as a short search query that "
    "names the key concepts. Output only the query.")

from langchain_core.documents import Document

def rrf(ranked_lists: list[list[Document]], c: int = 60,
        top_n: int = 4) -> list[Document]:
    scores: dict[str, float] = {}
    by_key: dict[str, Document] = {}
    for docs_ in ranked_lists:
        for rank, d in enumerate(docs_, start=1):
            key = d.metadata.get("chunk_id") or d.page_content
            scores[key] = scores.get(key, 0.0) + 1 / (c + rank)
            by_key[key] = d
    best = sorted(scores, key=scores.get, reverse=True)
    return [by_key[k] for k in best[:top_n]]

expand = llm_chain(
    "Write three different search queries that would help "
    "answer the question. One per line, no numbering.")

def multi_query(question: str, k: int = 6) -> list[Document]:
    lines = expand.invoke({"input": question}).splitlines()
    queries = [question] + [l.strip("-* ").strip()
                            for l in lines if l.strip()][:3]
    lists = [store.similarity_search(q, k=k) for q in queries]
    return rrf(lists)

hypothesise = llm_chain(
    "Write a short, factual paragraph that could appear in a "
    "research paper and answers the question.")

def hyde(question: str, k: int = 6) -> list[Document]:
    passage = hypothesise.invoke({"input": question})
    by_hypo = store.similarity_search(passage, k=k)
    by_query = store.similarity_search(question, k=k)
    return rrf([by_hypo, by_query])

from langchain_community.retrievers import BM25Retriever

bm25 = BM25Retriever.from_documents(chunks, k=8)

dense = store.as_retriever(search_kwargs={"k": 8})

def hybrid(question: str, top_n: int = 4) -> list[Document]:
    return rrf([bm25.invoke(question), dense.invoke(question)],
               top_n=top_n)

from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(question: str, candidates: list[Document],
           top_n: int = 4) -> list[Document]:
    pairs = [(question, d.page_content) for d in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, candidates),
                    key=lambda x: float(x[0]), reverse=True)
    for s, d in ranked:
        d.metadata["rerank_score"] = float(s)
    return [d for _, d in ranked[:top_n]]

import re

import numpy as np

from sentence_transformers import SentenceTransformer

encoder = SentenceTransformer("all-MiniLM-L6-v2")

def compress(question: str, docs_: list[Document],
             threshold: float = 0.35) -> list[Document]:
    q = encoder.encode(question, normalize_embeddings=True)
    out = []
    for d in docs_:
        sents = re.split(r"(?<=[.!?])\s+", d.page_content)
        emb = encoder.encode(sents, normalize_embeddings=True)
        keep = [s for s, e in zip(sents, emb)
                if float(np.dot(e, q)) >= threshold]
        if keep:
            out.append(Document(page_content=" ".join(keep),
                                metadata=d.metadata))
    return out

from langchain_community.vectorstores import FAISS

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
)

from rag.models import get_embeddings

parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000, chunk_overlap=0)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400, chunk_overlap=50)

parents = parent_splitter.split_documents(docs)

children = []

for i, p in enumerate(parents):
    for child in child_splitter.split_documents([p]):
        child.metadata["parent_id"] = i
        children.append(child)

child_store = FAISS.from_documents(children, get_embeddings())

def parent_retrieve(question: str, k_children: int = 8,
                    max_parents: int = 3) -> list[Document]:
    hits = child_store.similarity_search(question, k=k_children)
    ids = list(dict.fromkeys(h.metadata["parent_id"]
                             for h in hits))
    return [parents[i] for i in ids[:max_parents]]

from rag.context import build_context

from rag.prompts import RAG_PROMPT

answer_chain = (RAG_PROMPT | llm | StrOutputParser()
                | RunnableLambda(strip_think))

def advanced_rag(question: str) -> dict:
    query = rewrite.invoke({"input": question})
    candidates = hybrid(query, top_n=20)
    top = compress(question, rerank(question, candidates))
    answer = answer_chain.invoke(
        {"context": build_context(top), "question": question})
    return {"answer": answer, "docs": top}

from rag.evaluation import evaluate

judge = llm_chain(
    "You are a strict grader. Reply with exactly one word: "
    "YES if every claim in the ANSWER is supported by the "
    "CONTEXT, otherwise NO.")

def faithful(context: str, answer: str) -> bool:
    verdict = judge.invoke({"input":
        f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"})
    return verdict.strip().upper().startswith("YES")
