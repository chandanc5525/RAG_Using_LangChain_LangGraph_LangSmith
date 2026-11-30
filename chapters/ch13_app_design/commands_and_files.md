# Chapter 13: terminal commands and text files

## Listing 13.1: The stream of events for one answer

```text
{"type": "sources", "sources": [{"file_name": "rag.pdf", "page": 3, ...}]}
{"type": "token", "content": "The paper proposes "}
{"type": "token", "content": "RAG-Sequence and RAG-Token"}
{"type": "token", "content": " [rag.pdf, p. 3]."}
{"type": "done"}
```

## Listing 13.2: Creating the AskMyDocs project

```bash
mkdir askmydocs && cd askmydocs
uv init --python 3.12
uv venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
mkdir -p app/core app/services backend frontend tests data
touch app/__init__.py app/core/__init__.py \
      app/services/__init__.py backend/__init__.py tests/__init__.py
uv add -r requirements.txt             # after creating the file below
```

## Listing 13.3: `requirements.txt`

```text
langchain>=1.0
langchain-core>=1.0
langchain-community>=0.4
langchain-openai>=1.0
langchain-text-splitters>=1.0
langgraph>=1.0
langsmith>=0.4
faiss-cpu
pymupdf
sentence-transformers
python-dotenv
fastapi
uvicorn[standard]
python-multipart
streamlit
requests
pytest
httpx
```

## Listing 13.4: `.env.example`: every setting, with the three required ones first

```text
# ---- Required: the local LLM served by Ollama ----
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b

# ---- Optional: everything below has a sensible default ----
TEMPERATURE=0.1
EMBEDDING_PROVIDER=huggingface
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
DATA_DIR=data
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=4
API_URL=http://localhost:8000
```
