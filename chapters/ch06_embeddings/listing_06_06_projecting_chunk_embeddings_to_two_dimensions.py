"""Listing 6.6: Projecting chunk embeddings to two dimensions"""
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

points = PCA(n_components=2).fit_transform(matrix)
is_pdf = [c.metadata.get("doc_type") == "pdf" for c in chunks]

plt.figure(figsize=(6, 5))
plt.scatter(points[:, 0], points[:, 1], s=12,
            c=["black" if p else "grey" for p in is_pdf])
plt.title("Chunk embeddings (PCA)")
plt.xlabel("PC 1"); plt.ylabel("PC 2")
plt.tight_layout(); plt.savefig("embeddings_pca.png", dpi=200)
