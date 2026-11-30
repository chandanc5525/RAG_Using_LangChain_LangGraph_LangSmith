# Retrieval-Augmented Generation with LangChain, LangGraph and LangSmith: Book Code

Companion code for the book **Retrieval-Augmented Generation with LangChain, LangGraph and LangSmith:
Building a Complete AI Application with Local Language Models** by Chandan Chaudhari.

Everything runs locally with **`qwen3:1.7b`** served by **Ollama**, and is configured from a `.env` file:

```env
BASE_URL=http://localhost:11434/v1
API_KEY=ollama
MODEL=qwen3:1.7b
```

## Repository layout

```text
.
+-- chapters/          every numbered listing of the book, by chapter
|   +-- chNN_topic/
|       +-- listing_NN_MM_*.py        one file per Python listing
|       +-- chNN_topic.ipynb          all listings of the chapter as a notebook
|       +-- commands_and_files.md     terminal commands and text files of the chapter
+-- workbench/         the `rag/` package built in Parts II and III (Chapters 3-12)
|   +-- rag/           llm, cleaning, ingestion, chunking, embeddings, vector store,
|   |                  retrieval, context, evaluation, prompts, chains, advanced, graphs
|   +-- main.py        command-line RAG assistant
|   +-- check_setup.py checks Python, .env and Ollama
+-- askmydocs/         the complete application of Part IV (Chapters 13-16)
|   +-- app/           config, core modules and RAGService
|   +-- backend/       FastAPI REST API
|   +-- frontend/      Streamlit chat interface
|   +-- tests/         pytest suite (runs without Ollama)
|   +-- scripts/       smoke_check.py for a running deployment
|   +-- Dockerfile, docker-compose.yml
+-- run_listing.py     runs any chapter listing from the right folder
+-- requirements.txt   all packages used anywhere in the book
+-- .env.example       copy to .env
```

## Chapters

| Ch. | Title | Folder | Listings |
|----:|-------|--------|---------:|
| 1 | Large Language Models and Retrieval-Augmented Generation | `chapters/ch01_intro_llms_and_rag/` | 4 |
| 2 | Setting Up Your Development Environment | `chapters/ch02_setup_environment/` | 17 |
| 3 | Talking to a Local LLM with LangChain | `chapters/ch03_local_llm_with_langchain/` | 12 |
| 4 | Loading Documents: Ingestion and Parsing | `chapters/ch04_loading_documents/` | 6 |
| 5 | Splitting Text into Chunks | `chapters/ch05_chunking/` | 8 |
| 6 | Embeddings: Representing Meaning as Vectors | `chapters/ch06_embeddings/` | 7 |
| 7 | Storing Vectors: Vector Databases and Similarity Search | `chapters/ch07_vector_stores/` | 5 |
| 8 | Retrieval Strategies | `chapters/ch08_retrieval_strategies/` | 8 |
| 9 | Building a RAG Pipeline with LangChain | `chapters/ch09_rag_chain/` | 7 |
| 10 | Advanced RAG Techniques | `chapters/ch10_advanced_rag/` | 11 |
| 11 | Stateful RAG Workflows with LangGraph | `chapters/ch11_langgraph_workflows/` | 6 |
| 12 | Observability and Evaluation with LangSmith | `chapters/ch12_langsmith_evaluation/` | 8 |
| 13 | Designing AskMyDocs: From Scripts to an Application | `chapters/ch13_app_design/` | 14 |
| 14 | The Backend: A REST API with FastAPI | `chapters/ch14_fastapi_backend/` | 8 |
| 15 | The Frontend: A Chat Interface with Streamlit | `chapters/ch15_streamlit_frontend/` | 4 |
| 16 | Testing, Running and Deploying AskMyDocs | `chapters/ch16_testing_and_deployment/` | 7 |

## Quick start

```bash
# 1. Environment
pip install uv
uv venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt

# 2. Local model
ollama pull qwen3:1.7b
ollama pull nomic-embed-text                # optional (Chapter 6)

# 3. Configuration
cp .env.example .env                        # Windows: copy .env.example .env
```

### The sample documents

The listings read the sample documents from a folder named `data` (`data/pdf_files` and
`data/text_files`). In this repository they live in `DataIngestion_and_Parsing/data`; copy that
folder into the folder you run the code from, for example:

```bash
cp -r DataIngestion_and_Parsing/data workbench/data    # Chapters 1-12
cp -r DataIngestion_and_Parsing/data askmydocs/data    # Chapters 13-14 examples
```

### Run the workbench (Parts I-III)

```bash
cd workbench
cp ../.env .env
python check_setup.py                       # verify Python, .env and Ollama
python main.py --rebuild "What is RAG-Token?"
```

Run any chapter listing with the helper at the repository root, which switches to the right
folder (`workbench/` for Chapters 1-12, `askmydocs/` for Chapters 13-16) so that the packages,
the `data` folder and `.env` are found:

```bash
python run_listing.py chapters/ch05_chunking/listing_05_01_comparing_splitters_with_summary_statistics.py
```

Or open a chapter notebook, for example `jupyter notebook chapters/ch05_chunking/ch05_chunking.ipynb`,
run the set-up cell first, then the remaining cells from top to bottom. Listings inside a chapter
build on each other, so run them in order.

### Run AskMyDocs (Part IV)

```bash
cd askmydocs
cp ../.env .env
pytest -q                                   # 9 tests, no Ollama needed
uvicorn backend.main:app --port 8000        # terminal 1
streamlit run frontend/streamlit_app.py     # terminal 2  -> http://localhost:8501
python scripts/smoke_check.py               # end-to-end check of the running API
```

With Docker: `docker compose up --build -d`, then `docker compose exec ollama ollama pull qwen3:1.7b`.

## Notes

* Only `BASE_URL`, `API_KEY` and `MODEL` are required; every other setting in `.env.example` has a default.
* Chapter 12 (LangSmith) sends traces to a hosted service when `LANGSMITH_TRACING=true`; leave it
  `false` for confidential documents.
* `langchain-community` prints a deprecation notice in recent releases; the code works with the
  versions it was tested on (LangChain 1.5, LangGraph 1.2, LangSmith 0.16).

**Innovate. Transform. Empower.**
