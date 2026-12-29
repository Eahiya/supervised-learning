"""Linear discriminant analysis (LDA) for classification.

Each class is modelled as a Gaussian with its own mean but a covariance matrix
shared by all classes. The shared covariance makes the quadratic terms cancel,
leaving a linear score per class; the highest score wins.
"""

import numpy as np


class LDA:
    def fit(self, X, y):
        self.classes = np.unique(y)
        means = np.array([X[y == c].mean(axis=0) for c in self.classes])
        priors = np.array([np.mean(y == c) for c in self.classes])

        centred = X - means[np.searchsorted(self.classes, y)]
        covariance = centred.T @ centred / len(X)

        # pinv also copes with perfectly correlated features.
        self.weights = means @ np.linalg.pinv(covariance)
        self.bias = -0.5 * (self.weights * means).sum(axis=1) + np.log(priors)
        return self

    def predict(self, X):
        return self.classes[(X @ self.weights.T + self.bias).argmax(axis=1)]
