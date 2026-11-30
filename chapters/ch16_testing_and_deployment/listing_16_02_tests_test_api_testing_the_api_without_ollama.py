"""Listing 16.2: `tests/test_api.py`: testing the API without Ollama"""
"""API tests that need neither Ollama nor real documents."""
import json

from fastapi.testclient import TestClient

from backend.main import app, get_service


class FakeService:
    def __init__(self):
        self.docs = {}

    def health(self):
        return {"status": "ok", "model": "fake",
                "llm_reachable": True,
                "documents": len(self.docs)}

    def list_documents(self):
        return self.docs

    def save_upload(self, name, data):
        return name

    def ingest(self, path):
        self.docs[path] = 3
        return 3

    def delete_document(self, name):
        return self.docs.pop(name, None) is not None

    def ask(self, question, history):
        return {"answer": f"echo: {question}", "sources": []}

    def stream(self, question, history):
        yield {"type": "sources", "sources": []}
        yield {"type": "token", "content": "Hello"}
        yield {"type": "done"}


fake = FakeService()
app.dependency_overrides[get_service] = lambda: fake
client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_upload_list_delete():
    r = client.post("/documents",
                    files={"file": ("notes.txt", b"some text")})
    assert r.status_code == 201
    assert r.json() == {"file_name": "notes.txt", "chunks": 3}
    assert client.get("/documents").json()[0]["chunks"] == 3
    url = "/documents/notes.txt"
    assert client.delete(url).status_code == 204
    assert client.delete(url).status_code == 404


def test_rejects_unsupported_type():
    r = client.post("/documents",
                    files={"file": ("image.png", b"\x89PNG")})
    assert r.status_code == 400


def test_ask_validates_and_answers():
    assert client.post("/ask", json={"question": ""}
                       ).status_code == 422
    r = client.post("/ask", json={"question": "Hi?"})
    assert r.json()["answer"] == "echo: Hi?"


def test_stream_returns_ndjson():
    r = client.post("/ask/stream", json={"question": "Hi?"})
    events = [json.loads(l) for l in r.text.splitlines()]
    assert [e["type"] for e in events] == [
        "sources", "token", "done"]
