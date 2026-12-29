"""Decision trees (CART) for classification and regression.

The tree repeatedly picks the feature and threshold whose split leaves the
purest groups. Regression minimises squared error; classification minimises
Gini impurity. With one-hot labels those are the same formula, so both share
one implementation. A leaf stores the mean target: class probabilities for
classification, the average value for regression.
"""

import numpy as np


class _Tree:
    def __init__(self, max_depth=5, min_samples_split=2, max_features=None, rng=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features  # features tried per split (None = all)
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def _best_split(self, X, T):
        """Return (feature, threshold) of the best split, or None."""
        n_samples, n_features = X.shape
        features = np.arange(n_features)
        if self.max_features is not None and self.max_features < n_features:
            features = self.rng.choice(n_features, self.max_features, replace=False)

        n_left = np.arange(1, n_samples)
        total = T.sum(axis=0)
        # Minimising squared error equals maximising sum(group_sum^2 / size).
        best_score = (total**2).sum() / n_samples + 1e-9
        best = None
        for feature in features:
            order = np.argsort(X[:, feature], kind="stable")
            values = X[order, feature]
            left = np.cumsum(T[order], axis=0)[:-1]
            right = total - left
            score = (left**2).sum(axis=1) / n_left
            score += (right**2).sum(axis=1) / (n_samples - n_left)
            score[values[1:] == values[:-1]] = -np.inf  # cannot split equal values
            i = score.argmax()
            if score[i] > best_score:
                best_score = score[i]
                # Split halfway between neighbours, unless rounding lands on
                # the right-hand value, which would leave that side empty.
                middle = (values[i] + values[i + 1]) / 2
                best = feature, middle if middle < values[i + 1] else values[i]
        return best

    def _grow(self, X, T, depth):
        node = {"value": T.mean(axis=0)}
        if depth >= self.max_depth or len(X) < self.min_samples_split:
            return node
        split = self._best_split(X, T)
        if split is None:
            return node
        node["feature"], node["threshold"] = split
        mask = X[:, node["feature"]] <= node["threshold"]
        node["left"] = self._grow(X[mask], T[mask], depth + 1)
        node["right"] = self._grow(X[~mask], T[~mask], depth + 1)
        return node

    def _leaf_value(self, x):
        node = self.root
        while "feature" in node:
            side = "left" if x[node["feature"]] <= node["threshold"] else "right"
            node = node[side]
        return node["value"]

    def _leaf_values(self, X):
        return np.array([self._leaf_value(x) for x in X])


class DecisionTreeClassifier(_Tree):
    def fit(self, X, y):
        self.classes = np.unique(y)
        one_hot = (y[:, None] == self.classes).astype(float)
        self.root = self._grow(X, one_hot, depth=0)
        return self

    def predict(self, X):
        return self.classes[self._leaf_values(X).argmax(axis=1)]


class DecisionTreeRegressor(_Tree):
    def fit(self, X, y):
        self.root = self._grow(X, y[:, None].astype(float), depth=0)
        return self

    def predict(self, X):
        return self._leaf_values(X)[:, 0]
