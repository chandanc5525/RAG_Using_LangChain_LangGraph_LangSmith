"""Listing 14.8: `api_client.py`: using the API from Python"""
import json
import os

import requests
from dotenv import load_dotenv

load_dotenv()
API = os.getenv("API_URL", "http://localhost:8000")

with open("data/text_files/sample_text1.txt", "rb") as f:
    r = requests.post(f"{API}/documents",
                      files={"file": ("notes.txt", f)})
r.raise_for_status()
print("uploaded:", r.json())

answer = requests.post(f"{API}/ask", json={
    "question": "What is the sample file about?"}).json()
print(answer["answer"])

with requests.post(f"{API}/ask/stream", stream=True, json={
        "question": "Summarise it in one sentence."}) as r:
    for line in r.iter_lines():
        event = json.loads(line)
        if event["type"] == "token":
            print(event["content"], end="", flush=True)
print()
