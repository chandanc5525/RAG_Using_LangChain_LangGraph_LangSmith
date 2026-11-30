"""Listing 3.11: `rag/llm.py`: the reusable chat-model module"""
"""The local Ollama chat model (Chapter 6)."""
import os
import re

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def get_llm(temperature: float = 0.1) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=os.getenv("BASE_URL",
                           "http://localhost:11434/v1"),
        api_key=os.getenv("API_KEY", "ollama"),
        model=os.getenv("MODEL", "qwen3:1.7b"),
        temperature=temperature,
        max_tokens=1024,
    )


def strip_think(text: str) -> str:
    return THINK.sub("", text).strip()
