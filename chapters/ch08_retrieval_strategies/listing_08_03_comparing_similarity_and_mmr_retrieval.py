"""Listing 8.3: Comparing similarity and MMR retrieval"""
mmr = store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 25, "lambda_mult": 0.6},
)
sim = store.as_retriever(search_kwargs={"k": 5})

q = "What are the advantages of retrieval-augmented models?"
for name, r in [("similarity", sim), ("mmr", mmr)]:
    pages = {d.metadata.get("page") for d in r.invoke(q)}
    print(f"{name:10s} distinct pages: {len(pages)}")
