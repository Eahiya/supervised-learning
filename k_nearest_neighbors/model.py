"""K-nearest neighbours: predict from the k closest training points.

There is no real training step; the model just remembers the data.
Classification takes a majority vote, regression takes the average.
Distances depend on units, so scale the features first.
"""

import numpy as np


class _KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        if self.k > len(X):
            raise ValueError("k cannot exceed the number of training samples")
        self.X, self.y = X, y
        return self

    def _neighbour_targets(self, X):
        # Squared Euclidean distance via (a - b)^2 = a^2 - 2ab + b^2.
        distances = (
            (X**2).sum(axis=1)[:, None] - 2 * X @ self.X.T + (self.X**2).sum(axis=1)
        )
        nearest = np.argsort(distances, axis=1, kind="stable")[:, : self.k]
        return self.y[nearest]


class KNNClassifier(_KNN):
    def predict(self, X):
        targets = self._neighbour_targets(X)
        classes = np.unique(self.y)
        votes = np.array([(targets == c).sum(axis=1) for c in classes])
        return classes[votes.argmax(axis=0)]


class KNNRegressor(_KNN):
    def predict(self, X):
        return self._neighbour_targets(X).mean(axis=1)
