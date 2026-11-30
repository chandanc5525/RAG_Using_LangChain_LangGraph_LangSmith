"""Listing 9.4: Streaming tokens while hiding the reasoning block"""
stream_chain = (
    {"context": retriever | RunnableLambda(build_context),
     "question": RunnablePassthrough()}
    | RAG_PROMPT | get_llm() | StrOutputParser()
)

def stream_answer(question: str) -> None:
    buffer, in_think = "", None
    for piece in stream_chain.stream(question):
        if in_think is False:
            print(piece, end="", flush=True)
            continue
        buffer += piece
        if in_think is None and len(buffer) >= 7:
            in_think = buffer.lstrip().startswith("<think>")
            if not in_think:
                print(buffer, end="", flush=True)
                in_think = False
        elif in_think and "</think>" in buffer:
            print(buffer.split("</think>", 1)[1].lstrip(),
                  end="", flush=True)
            in_think = False
    if in_think is None:
        print(buffer, end="")
    print()

stream_answer("Summarise the main contribution of the paper.")
