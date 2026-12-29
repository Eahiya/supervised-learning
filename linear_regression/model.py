"""Linear regression: fit y = Xw + b by minimising the mean squared error.

Two ways to find the weights:
  "exact" - solve the least-squares problem directly.
  "gd"    - gradient descent: repeatedly step against the gradient.
            Features should be on a similar scale for this to converge well.
"""

import numpy as np


class LinearRegression:
    def __init__(self, method="exact", learning_rate=0.1, n_iters=1000):
        if method not in ("exact", "gd"):
            raise ValueError("method must be 'exact' or 'gd'")
        self.method = method
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    def fit(self, X, y):
        n_samples, n_features = X.shape
        if self.method == "exact":
            # A column of ones lets the solver learn the bias as a weight.
            X_b = np.column_stack([np.ones(n_samples), X])
            solution = np.linalg.lstsq(X_b, y, rcond=None)[0]
            self.bias, self.weights = solution[0], solution[1:]
        else:
            self.weights, self.bias = np.zeros(n_features), 0.0
            for _ in range(self.n_iters):
                error = X @ self.weights + self.bias - y
                self.weights -= self.learning_rate * 2 * X.T @ error / n_samples
                self.bias -= self.learning_rate * 2 * error.mean()
        return self

    def predict(self, X):
        return X @ self.weights + self.bias
