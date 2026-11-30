"""Listing 10.2: Rewriting a conversational question into a search query"""
rewrite = llm_chain(
    "Rewrite the user's message as a short search query that "
    "names the key concepts. Output only the query.")

q = ("Hi! I'm new to this paper. Could you tell me how "
     "they actually train the bit that finds documents?")
search_query = rewrite.invoke({"input": q})
print(search_query)
results = store.similarity_search(search_query, k=4)
