"""Ridge regression: least squares plus an L2 penalty, alpha * ||w||^2.

The penalty shrinks weights towards zero, which reduces overfitting and keeps
the solution stable when features are correlated. Closed-form solution:
    w = (X^T X + alpha * I)^-1 X^T y
"""

import numpy as np


class RidgeRegression:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        # Centring the data keeps the bias out of the penalty.
        X_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - X_mean, y - y_mean
        penalty = self.alpha * np.eye(X.shape[1])
        self.weights = np.linalg.solve(Xc.T @ Xc + penalty, Xc.T @ yc)
        self.bias = y_mean - X_mean @ self.weights
        return self

    def predict(self, X):
        return X @ self.weights + self.bias
