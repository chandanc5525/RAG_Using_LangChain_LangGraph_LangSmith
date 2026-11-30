"""Listing 13.12: `app/services/rag_service.py` (part 3): answering questions"""
    def _standalone(self, question: str,
                    history: list[dict]) -> str:
        if not history:
            return question
        messages = [HumanMessage(m["content"])
                    if m["role"] == "user"
                    else AIMessage(m["content"])
                    for m in history[-6:]]
        rewritten = strip_think(self.condense_chain.invoke(
            {"history": messages, "question": question}))
        return rewritten or question

    def _prepare(self, question: str, history: list[dict]):
        standalone = self._standalone(question, history)
        docs = self.index.search(standalone,
                                 self.settings.top_k)
        inputs = {"context": build_context(docs),
                  "question": standalone}
        return docs, inputs

    def ask(self, question: str,
            history: list[dict] | None = None) -> dict:
        if self.index.is_empty():
            return {"answer": NO_DOCUMENTS, "sources": []}
        docs, inputs = self._prepare(question, history or [])
        answer = strip_think(self.answer_chain.invoke(inputs))
        return {"answer": answer or ABSTAIN,
                "sources": [to_source(d) for d in docs]}

    def stream(self, question: str,
               history: list[dict] | None = None
               ) -> Iterator[dict]:
        if self.index.is_empty():
            yield {"type": "token", "content": NO_DOCUMENTS}
            yield {"type": "done"}
            return
        docs, inputs = self._prepare(question, history or [])
        yield {"type": "sources",
               "sources": [to_source(d) for d in docs]}
        think = ThinkFilter()
        for piece in self.answer_chain.stream(inputs):
            text = think.feed(piece)
            if text:
                yield {"type": "token", "content": text}
        rest = think.flush()
        if rest:
            yield {"type": "token", "content": rest}
        yield {"type": "done"}
