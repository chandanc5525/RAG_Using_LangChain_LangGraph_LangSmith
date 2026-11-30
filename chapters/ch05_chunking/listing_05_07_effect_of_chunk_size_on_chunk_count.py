"""Listing 5.7: Effect of chunk size on chunk count"""
for size in (300, 500, 800, 1000, 1500):
    s = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=int(size * 0.15))
    n = len(s.split_documents(docs))
    print(f"chunk_size={size:5d} -> {n:4d} chunks")
