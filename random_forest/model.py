"""Random forest: many decorrelated decision trees that vote (bagging).

Each tree sees a bootstrap sample (rows drawn with replacement) and only a
random subset of features at each split. The trees make different mistakes,
so combining them reduces overfitting.
"""

import numpy as np

from decision_tree.model import DecisionTreeClassifier, DecisionTreeRegressor


class _Forest:
    def __init__(self, n_trees=50, max_depth=10, max_features=None, seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features
        self.seed = seed

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        max_features = self.max_features or self._default_max_features(X.shape[1])
        self.trees = []
        for _ in range(self.n_trees):
            rows = rng.integers(0, len(X), len(X))
            tree = self.tree_class(self.max_depth, max_features=max_features, rng=rng)
            self.trees.append(tree.fit(X[rows], y[rows]))
        return self

    def _tree_predictions(self, X):
        return np.array([tree.predict(X) for tree in self.trees])


class RandomForestClassifier(_Forest):
    tree_class = DecisionTreeClassifier

    @staticmethod
    def _default_max_features(n_features):
        return max(1, int(np.sqrt(n_features)))

    def predict(self, X):
        predictions = self._tree_predictions(X)
        classes = np.unique(predictions)
        votes = np.array([(predictions == c).sum(axis=0) for c in classes])
        return classes[votes.argmax(axis=0)]


class RandomForestRegressor(_Forest):
    tree_class = DecisionTreeRegressor

    @staticmethod
    def _default_max_features(n_features):
        return max(1, n_features // 3)

    def predict(self, X):
        return self._tree_predictions(X).mean(axis=0)
