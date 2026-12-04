import numpy as np

A = np.array([
    [3.0, 1.0, 1.0],
    [-1.0, 3.0, 1.0]
])

# U: (m x m), s: 1D singular values, Vt: (n x n)
U, s, Vt = np.linalg.svd(A, full_matrices=True)

# Right singular vectors matrix V
V = Vt.T

# Full m x n Sigma matrix
Sigma = np.zeros(A.shape, dtype=float)
np.fill_diagonal(Sigma, s)

print("U:\n", U)
print("\nSigma:\n", Sigma)
print("\nV:\n", V)
print("\nVt:\n", Vt)
print("\nReconstructed A:\n", U @ Sigma @ Vt)