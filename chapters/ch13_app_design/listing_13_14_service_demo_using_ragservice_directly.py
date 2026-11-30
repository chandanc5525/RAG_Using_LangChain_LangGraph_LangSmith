"""Listing 13.14: `service_demo.py`: using RAGService directly"""
from pathlib import Path

from app.services.rag_service import RAGService

service = RAGService()
pdf = Path("data/pdf_files/Retrieval-Augmented Generation "
           "for Knowledge-Intensive NLP Tasks.pdf")
print("chunks:", service.ingest(pdf))
print(service.list_documents())

result = service.ask("What are the two RAG variants?")
print(result["answer"])
print([(s["file_name"][:20], s["page"])
       for s in result["sources"]])

history = [{"role": "user",
            "content": "What are the two RAG variants?"},
           {"role": "assistant", "content": result["answer"]}]
for event in service.stream("How do they differ?", history):
    if event["type"] == "token":
        print(event["content"], end="", flush=True)
print()
