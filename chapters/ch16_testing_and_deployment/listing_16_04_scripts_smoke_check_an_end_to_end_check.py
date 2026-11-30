"""Listing 16.4: `scripts/smoke_check.py`: an end-to-end check"""
"""End-to-end check of a running AskMyDocs backend.
Run: python scripts/smoke_check.py (API and Ollama running)."""
import json
import os
import sys

import requests
from dotenv import load_dotenv

load_dotenv()
API = os.getenv("API_URL", "http://localhost:8000")
SAMPLE = b"AskMyDocs smoke test. The secret word is pineapple."


def check(name: str, ok: bool) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        sys.exit(1)


health = requests.get(f"{API}/health", timeout=10).json()
check("API is running", health["status"] in {"ok", "degraded"})
check("Ollama is reachable", health["llm_reachable"])

r = requests.post(f"{API}/documents",
                  files={"file": ("smoke.txt", SAMPLE)})
check("upload a text file", r.status_code == 201)

names = [d["file_name"] for d in
         requests.get(f"{API}/documents").json()]
check("file is listed", "smoke.txt" in names)

answer = requests.post(f"{API}/ask", json={
    "question": "What is the secret word?"}).json()
check("answer has sources", len(answer["sources"]) > 0)
print("      answer:", answer["answer"][:70])

events = [json.loads(line) for line in requests.post(
    f"{API}/ask/stream", json={"question": "Secret word?"},
    stream=True).iter_lines() if line]
check("stream ends with done", events[-1]["type"] == "done")

r = requests.delete(f"{API}/documents/smoke.txt")
check("delete the file", r.status_code == 204)
print("All checks passed.")
