"""Listing 6.2: Cosine, dot product and Euclidean distance in NumPy"""
import numpy as np

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm)

a, b = emb[0], emb[1]
print("cosine", round(cosine(a, b), 4))
print("dot   ", round(float(a @ b), 4))
print("L2^2  ", round(float(np.sum((a - b) ** 2)), 4))
print("2-2cos", round(2 - 2 * cosine(a, b), 4))
