"""Listing 12.4: Creating a dataset of questions with references"""
from langsmith import Client

client = Client()
DATASET = "rag-paper-qa"

examples = [
    {"inputs": {"question": "What are the two RAG variants?"},
     "outputs": {"answer": "RAG-Sequence and RAG-Token.",
                 "pages": [3], "abstain": False}},
    {"inputs": {"question": "What generator does RAG use?"},
     "outputs": {"answer": "A pre-trained BART model.",
                 "pages": [3], "abstain": False}},
    {"inputs": {"question": "What is the capital of Peru?"},
     "outputs": {"answer": "", "pages": [], "abstain": True}},
]

if not client.has_dataset(dataset_name=DATASET):
    ds = client.create_dataset(
        DATASET, description="Questions on the RAG paper")
    client.create_examples(dataset_id=ds.id, examples=examples)
