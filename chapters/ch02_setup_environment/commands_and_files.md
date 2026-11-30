# Chapter 2: terminal commands and text files

## Listing 2.1: The project's `.env` file

```text
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b
```

## Listing 2.2: A chat-completion request (simplified)

```text
{
  "model": "qwen3:1.7b",
  "temperature": 0.1,
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user",   "content": "What is RAG? /no_think"}
  ]
}
```

## Listing 2.3: The corresponding response (simplified)

```text
{
  "model": "qwen3:1.7b",
  "choices": [{"message": {"role": "assistant",
               "content": "RAG stands for Retrieval-Augmented..."}}],
  "usage": {"prompt_tokens": 24, "completion_tokens": 41}
}
```

## Listing 2.4: Checking the Python version

```bash
python --version          # Windows
python3 --version         # macOS/Linux
```

## Listing 2.5: Installing uv and creating the workbench project

```bash
pip install uv                       # or see docs.astral.sh/uv

mkdir rag-workbench
cd rag-workbench
uv init --python 3.12                # creates pyproject.toml
uv venv                              # creates .venv

# activate the environment
.venv\Scripts\activate               # Windows
source .venv/bin/activate            # macOS/Linux
```

## Listing 2.6: Installing the libraries used in the book

```bash
uv add python-dotenv langchain langchain-core langchain-openai \
       langchain-community langchain-text-splitters \
       langgraph langsmith pymupdf pypdf faiss-cpu chromadb \
       sentence-transformers rank_bm25 matplotlib scikit-learn \
       fastapi "uvicorn[standard]" python-multipart streamlit \
       requests pytest httpx
```

## Listing 2.7: Downloading and checking the models

```bash
ollama pull qwen3:1.7b            # the chat model (~1.4 GB)
ollama pull nomic-embed-text      # an embedding model (~270 MB)
ollama list                       # show installed models
```

## Listing 2.8: Chatting with the model in the terminal

```bash
ollama run qwen3:1.7b
>>> Explain retrieval-augmented generation in one sentence.
```

## Listing 2.9: Calling the endpoint from the terminal (macOS/Linux)

```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen3:1.7b",
       "messages": [{"role": "user",
                     "content": "Say hello. /no_think"}]}'
```

## Listing 2.10: The same test in Windows PowerShell

```bash
$body = '{"model": "qwen3:1.7b", "messages": [{"role": "user", "content": "Say hello. /no_think"}]}'
$url = "http://localhost:11434/v1/chat/completions"
Invoke-RestMethod -Uri $url -Method Post -ContentType "application/json" -Body $body
```

## Listing 2.11: `.env`: your private settings

```text
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b
```

## Listing 2.12: `.env.example`: committed to Git as documentation

```text
BASE_URL=http://localhost:11434/v1
API_KEY=replace-with-your-key-if-needed
MODEL=qwen3:1.7b
```

## Listing 2.13: `.gitignore`: files Git must never commit

```text
.env
.venv/
__pycache__/
vectorstore/
```

## Listing 2.16: Fetching the sample data

```bash
git clone https://github.com/chandanc5525/\
RAG_Using_LangChain_LangGraph_LangSmith.git companion
cp -r companion/DataIngestion_and_Parsing/data ./data
```

## Listing 2.17: The workbench project after setup

```text
rag-workbench/
|-- .env  .env.example  .gitignore
|-- data/
|   |-- pdf_files/    Retrieval-Augmented Generation ... .pdf
|   +-- text_files/   sample_text1.txt  sample_text2.txt
|-- rag/              (created in Part II, one module per chapter)
|-- check_setup.py
+-- pyproject.toml  uv.lock
```
