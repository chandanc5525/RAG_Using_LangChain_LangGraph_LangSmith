"""Listing 4.6: `inspect_corpus.py`: a quick quality report"""
from collections import Counter

from rag.ingestion import load_documents

docs = load_documents("data")
per_file = Counter(d.metadata["file_name"] for d in docs)
chars = Counter()
for d in docs:
    chars[d.metadata["file_name"]] += len(d.page_content)

print(f"{len(docs)} documents from {len(per_file)} files")
for name, n in per_file.items():
    print(f"  {name[:45]:45s} {n:3d} docs {chars[name]:7d} chars")

by_size = sorted(docs, key=lambda d: len(d.page_content))
for label_, d in [("shortest", by_size[0]),
                  ("longest", by_size[-1])]:
    print(f"\n{label_}: {d.metadata['file_name']} "
          f"page={d.metadata.get('page')} "
          f"({len(d.page_content)} chars)")
    print(d.page_content[:150], "...")
