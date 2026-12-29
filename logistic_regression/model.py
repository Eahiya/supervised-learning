"""Logistic regression: binary classification (labels 0 and 1).

A linear score is squashed by the sigmoid into P(y=1 | x). The weights are
found by gradient descent on the log loss. Scale the features first.
"""

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:
    def __init__(self, learning_rate=0.1, n_iters=2000):
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights, self.bias = np.zeros(n_features), 0.0
        for _ in range(self.n_iters):
            error = self.predict_proba(X) - y
            self.weights -= self.learning_rate * X.T @ error / n_samples
            self.bias -= self.learning_rate * error.mean()
        return self

    def predict_proba(self, X):
        """Probability of class 1 for each row."""
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
