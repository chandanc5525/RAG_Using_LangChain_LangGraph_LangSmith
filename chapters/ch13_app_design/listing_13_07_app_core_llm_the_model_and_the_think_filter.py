"""Listing 13.7: `app/core/llm.py`: the model and the think filter"""
"""The chat model, plus helpers for Qwen3's <think> blocks."""
import re

from langchain_openai import ChatOpenAI

from app.config import Settings

THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def get_llm(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model=settings.model,
        temperature=settings.temperature,
        max_tokens=1024,
    )


def strip_think(text: str) -> str:
    """Remove a complete <think>...</think> block."""
    return THINK.sub("", text).strip()


class ThinkFilter:
    """Hides a leading <think>...</think> block in a stream."""

    def __init__(self) -> None:
        self.buffer = ""
        self.decided = False
        self.started = False

    def _visible(self, text: str) -> str:
        if not self.started:
            text = text.lstrip()
            self.started = bool(text)
        return text

    def feed(self, piece: str) -> str:
        if self.decided:
            return self._visible(piece)
        self.buffer += piece
        head = self.buffer.lstrip()
        if not head or "<think>".startswith(head):
            return ""
        if head.startswith("<think>"):
            if "</think>" not in self.buffer:
                return ""
            self.decided = True
            return self._visible(
                self.buffer.split("</think>", 1)[1])
        self.decided = True
        return self._visible(self.buffer)

    def flush(self) -> str:
        if self.decided or self.buffer.lstrip().startswith(
                "<think>"):
            return ""
        return self._visible(self.buffer)
