# Chapter 1: terminal commands and text files

## Listing 1.1: The three settings that connect the whole book to your local model

```text
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b
```

## Listing 1.2: The shape of a RAG prompt (shortened)

```text
System: Answer using ONLY the context below. Cite each fact
as [file, p. N]. If the context lacks the answer, say so.

Context:
[rag_paper.pdf, p. 3]
We propose two models: RAG-Sequence, which uses the same
retrieved document to generate the complete sequence, and
RAG-Token, which can use a different document per token...
---
[rag_paper.pdf, p. 4] ...

User: What are the two variants of the RAG model?
```

## Listing 1.3: The finished AskMyDocs project

```text
askmydocs/
|-- .env                 your settings (never shared)
|-- app/
|   |-- config.py        reads .env                (Ch. 13)
|   |-- core/            loaders, chunking, embeddings,
|   |                    vector store, prompts, LLM
|   +-- services/
|       +-- rag_service.py  the RAG engine          (Ch. 13)
|-- backend/
|   |-- main.py          FastAPI endpoints          (Ch. 14)
|   +-- schemas.py       request/response models    (Ch. 14)
|-- frontend/
|   +-- streamlit_app.py the chat web page          (Ch. 15)
|-- tests/               automated tests            (Ch. 16)
|-- Dockerfile, docker-compose.yml                  (Ch. 16)
+-- requirements.txt
```
