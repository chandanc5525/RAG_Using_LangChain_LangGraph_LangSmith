"""Listing 3.3: A helper that removes Qwen3's reasoning"""
import re

THINK = re.compile(r"<think>.*?</think>", re.DOTALL)

def strip_think(text: str) -> str:
    return THINK.sub("", text).strip()

print(strip_think(response.content))
