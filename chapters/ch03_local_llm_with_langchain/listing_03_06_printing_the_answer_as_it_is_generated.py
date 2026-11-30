"""Listing 3.6: Printing the answer as it is generated"""
for chunk in llm.stream("List three uses of RAG. /no_think"):
    print(chunk.content, end="", flush=True)
print()
