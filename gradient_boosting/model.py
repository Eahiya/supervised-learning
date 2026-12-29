"""Gradient boosting: build trees one after another, each fixing the last.

Every new tree is fitted to the negative gradient of the loss, i.e. what the
current model still gets wrong. For squared error that is y - prediction; for
log loss it is y - probability. A small learning rate limits each correction.

Real libraries (scikit-learn, XGBoost) also refine classifier leaf values with
a second-order step; that is left out here for clarity.
"""

import numpy as np

from decision_tree.model import DecisionTreeRegressor


class _Boosting:
    def __init__(self, n_trees=100, learning_rate=0.1, max_depth=3):
        self.n_trees = n_trees
        self.learning_rate = learning_rate
        self.max_depth = max_depth

    def fit(self, X, y):
        self.start = self._initial_score(y)
        score = np.full(len(X), self.start)
        self.trees = []
        for _ in range(self.n_trees):
            residual = y - self._output(score)
            tree = DecisionTreeRegressor(self.max_depth).fit(X, residual)
            score += self.learning_rate * tree.predict(X)
            self.trees.append(tree)
        return self

    def _score(self, X):
        return self.start + self.learning_rate * sum(t.predict(X) for t in self.trees)


class GradientBoostingRegressor(_Boosting):
    def _initial_score(self, y):
        return y.mean()

    def _output(self, score):
        return score

    def predict(self, X):
        return self._score(X)


class GradientBoostingClassifier(_Boosting):
    """Binary classification with labels 0 and 1."""

    def __init__(self, n_trees=100, learning_rate=0.5, max_depth=3):
        super().__init__(n_trees, learning_rate, max_depth)

    def _initial_score(self, y):
        p = np.clip(y.mean(), 1e-10, 1 - 1e-10)
        return np.log(p / (1 - p))

    def _output(self, score):
        return 1 / (1 + np.exp(-score))

    def predict(self, X):
        return (self._score(X) >= 0).astype(int)
