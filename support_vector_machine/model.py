"""Support vector machine: binary classification (labels 0 and 1).

Finds the boundary with the widest margin between classes. Kernels allow
curved boundaries by comparing points as if in a higher-dimensional space.

Training solves the dual problem by coordinate ascent: each training point has
a weight alpha in [0, C], updated one at a time. Points left with alpha > 0 are
the support vectors. Adding 1 to the kernel builds in the bias term, which is
simpler than the classic SMO algorithm (it also lightly regularises the bias).
"""

import numpy as np


class SVM:
    def __init__(self, kernel="rbf", C=1.0, gamma=0.5, n_iters=200, tol=1e-4):
        if kernel not in ("linear", "rbf"):
            raise ValueError("kernel must be 'linear' or 'rbf'")
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.n_iters = n_iters
        self.tol = tol

    def _kernel(self, A, B):
        if self.kernel == "linear":
            return A @ B.T + 1
        distances = (A**2).sum(axis=1)[:, None] - 2 * A @ B.T + (B**2).sum(axis=1)
        return np.exp(-self.gamma * distances) + 1

    def fit(self, X, y):
        signs = np.where(y == 1, 1.0, -1.0)
        K = self._kernel(X, X)
        alpha = np.zeros(len(X))
        scores = np.zeros(len(X))

        for _ in range(self.n_iters):
            largest_change = 0.0
            for i in range(len(X)):
                step = (1 - signs[i] * scores[i]) / K[i, i]
                new = np.clip(alpha[i] + step, 0, self.C)
                change = new - alpha[i]
                scores += change * signs[i] * K[i]
                alpha[i] = new
                largest_change = max(largest_change, abs(change))
            if largest_change < self.tol:
                break

        support = alpha > 0
        self.support_vectors = X[support]
        self.coefficients = (alpha * signs)[support]
        return self

    def decision_function(self, X):
        return self._kernel(X, self.support_vectors) @ self.coefficients

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
