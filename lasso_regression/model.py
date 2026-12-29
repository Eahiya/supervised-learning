"""Lasso regression: least squares plus an L1 penalty, alpha * ||w||_1.

Unlike ridge, the L1 penalty sets some weights exactly to zero, so lasso also
performs feature selection. There is no closed form; coordinate descent
optimises one weight at a time while holding the others fixed.
Objective: ||y - Xw||^2 / (2n) + alpha * ||w||_1
"""

import numpy as np


class LassoRegression:
    def __init__(self, alpha=0.1, n_iters=1000, tol=1e-6):
        self.alpha = alpha
        self.n_iters = n_iters
        self.tol = tol

    def fit(self, X, y):
        n_samples, n_features = X.shape
        X_mean, y_mean = X.mean(axis=0), y.mean()
        Xc = X - X_mean
        scale = (Xc**2).sum(axis=0) / n_samples
        self.weights = np.zeros(n_features)
        residual = y - y_mean

        for _ in range(self.n_iters):
            largest_change = 0.0
            for j in range(n_features):
                if scale[j] == 0:  # constant feature carries no information
                    continue
                old = self.weights[j]
                # Correlation of feature j with the residual that excludes j.
                rho = Xc[:, j] @ residual / n_samples + scale[j] * old
                # Soft threshold: small correlations become exactly zero.
                new = np.sign(rho) * max(abs(rho) - self.alpha, 0) / scale[j]
                residual -= Xc[:, j] * (new - old)
                self.weights[j] = new
                largest_change = max(largest_change, abs(new - old))
            if largest_change < self.tol:
                break

        self.bias = y_mean - X_mean @ self.weights
        return self

    def predict(self, X):
        return X @ self.weights + self.bias
