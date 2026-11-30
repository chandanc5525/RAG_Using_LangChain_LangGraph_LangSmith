# Chapter 14: terminal commands and text files

## Listing 14.6: Starting the API in development mode

```bash
uvicorn backend.main:app --reload --port 8000
```

## Listing 14.7: A complete session with `curl`

```bash
curl localhost:8000/health
curl -F "file=@data/pdf_files/rag_paper.pdf" localhost:8000/documents
curl -F "file=@photo.png" localhost:8000/documents
curl localhost:8000/documents
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "What is RAG-Token?"}'
curl -N -X POST localhost:8000/ask/stream \
     -H "Content-Type: application/json" \
     -d '{"question": "And how is it trained?",
          "history": [{"role": "user", "content": "What is RAG-Token?"},
                      {"role": "assistant", "content": "A RAG variant."}]}'
curl -X DELETE localhost:8000/documents/rag_paper.pdf -w "%{http_code}\n"
```
