"""Listing 2.15: `check_setup.py`: verifying the environment"""
"""Check that Python, the .env file and Ollama are ready."""
import os
import sys

import httpx
from dotenv import load_dotenv

REQUIRED = ["BASE_URL", "API_KEY", "MODEL"]


def fail(message: str) -> None:
    print(f"[FAIL] {message}")
    sys.exit(1)


print(f"[ OK ] Python {sys.version.split()[0]}")
if sys.version_info < (3, 12):
    fail("Python 3.12 or newer is required.")

if not load_dotenv():
    fail("No .env file found in the current folder.")
missing = [name for name in REQUIRED if not os.getenv(name)]
if missing:
    fail(f"Missing in .env: {', '.join(missing)}")
base_url, model = os.getenv("BASE_URL"), os.getenv("MODEL")
print(f"[ OK ] .env loaded: BASE_URL={base_url} MODEL={model}")

try:
    reply = httpx.get(f"{base_url}/models", timeout=5)
    reply.raise_for_status()
except httpx.HTTPError as error:
    fail(f"Cannot reach Ollama at {base_url}: {error}")
names = [m["id"] for m in reply.json()["data"]]
print(f"[ OK ] Ollama is running; models: {', '.join(names)}")
if model not in names:
    fail(f"Model {model} not found. Run: ollama pull {model}")

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(base_url=base_url,
                 api_key=os.getenv("API_KEY"), model=model)
answer = llm.invoke("Reply with the single word: ready /no_think")
print(f"[ OK ] Model replied: {answer.content.split()[-1]}")
print("Your environment is ready.")
