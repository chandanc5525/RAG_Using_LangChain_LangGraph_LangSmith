"""Listing 11.4: Corrective RAG with document grading, query rewriting and grounding checks"""
def yes_no(system: str):
    prompt = ChatPromptTemplate.from_messages(
        [("system",
          system + " Reply with one word: YES or NO."),
         ("human", "{input} /no_think")])
    chain = (prompt | llm | StrOutputParser()
             | RunnableLambda(strip_think))
    return lambda text: chain.invoke(
        {"input": text}).strip().upper().startswith("YES")

is_relevant = yes_no("Does the DOCUMENT help answer the "
                     "QUESTION?")
is_grounded = yes_no("Is every claim in the ANSWER supported "
                     "by the DOCUMENTS?")
rewrite = (ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question as a better search query "
               "for a research paper. Output only the query."),
    ("human", "{question} /no_think"),
]) | llm | StrOutputParser() | RunnableLambda(strip_think))

MAX_ATTEMPTS, MAX_GENERATIONS = 2, 2

class CRAGState(TypedDict, total=False):
    question: str
    query: str
    documents: list[Document]
    answer: str
    attempts: int
    generations: int

def c_retrieve(state: CRAGState) -> dict:
    query = state.get("query") or state["question"]
    return {"documents": retriever.invoke(query),
            "attempts": state.get("attempts", 0) + 1}

def grade(state: CRAGState) -> dict:
    keep = [d for d in state["documents"] if is_relevant(
        f"QUESTION: {state['question']}\n\n"
        f"DOCUMENT: {d.page_content[:1500]}")]
    return {"documents": keep}

def c_rewrite(state: CRAGState) -> dict:
    return {"query": rewrite.invoke(
        {"question": state["question"]})}

def c_generate(state: CRAGState) -> dict:
    if not state["documents"]:
        return {"answer": ABSTAIN,
                "generations": MAX_GENERATIONS}
    n = state.get("generations", 0)
    question = state["question"]
    if n > 0:
        question += (" Use only sentences that are directly "
                     "supported by the context.")
    out = generate({**state, "question": question})
    return {**out, "generations": n + 1}

def after_grade(state: CRAGState) -> str:
    if state["documents"] or state["attempts"] >= MAX_ATTEMPTS:
        return "generate"
    return "rewrite"

def after_generate(state: CRAGState) -> str:
    if state["answer"] == ABSTAIN:
        return "end"
    grounded = is_grounded(
        f"DOCUMENTS:\n{build_context(state['documents'])}\n\n"
        f"ANSWER:\n{state['answer']}")
    if grounded or state["generations"] >= MAX_GENERATIONS:
        return "end"
    return "generate"

g = StateGraph(CRAGState)
for name, fn in [("retrieve", c_retrieve),
                 ("grade", grade),
                 ("rewrite", c_rewrite),
                 ("generate", c_generate)]:
    g.add_node(name, fn)
g.add_edge(START, "retrieve")
g.add_edge("retrieve", "grade")
g.add_conditional_edges("grade", after_grade,
                        {"generate": "generate",
                         "rewrite": "rewrite"})
g.add_edge("rewrite", "retrieve")
g.add_conditional_edges("generate", after_generate,
                        {"end": END, "generate": "generate"})
crag_app = g.compile()

result = crag_app.invoke(
    {"question": "How does the model pick which passages "
                 "to read?"},
    config={"recursion_limit": 20})
print(result["answer"], "| attempts:", result["attempts"])
