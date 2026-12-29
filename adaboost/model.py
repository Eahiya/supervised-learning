"""AdaBoost: binary classification (labels 0 and 1) by boosting stumps.

A stump is a one-question decision tree. Stumps are trained in sequence; after
each, misclassified samples gain weight so the next stump focuses on them.
The final prediction is a vote weighted by each stump's accuracy.
"""

import numpy as np


def _fit_stump(X, signs, weights):
    """Return (error, feature, threshold, polarity) of the best stump."""
    best = (np.inf, None, None, None)
    for feature in range(X.shape[1]):
        order = np.argsort(X[:, feature], kind="stable")
        values = X[order, feature]
        # Weighted error of predicting +1 when x > threshold, for a threshold
        # at each sorted value: positives on the left and negatives on the
        # right are the mistakes.
        signed = (weights * signs)[order]
        errors = weights[signs == -1].sum() + np.cumsum(signed)
        # Only the last of a run of equal values is a usable threshold.
        usable = np.append(values[1:] != values[:-1], True)
        for polarity, error in ((1, errors), (-1, 1 - errors)):
            error = np.where(usable, error, np.inf)
            i = error.argmin()
            if error[i] < best[0]:
                best = (error[i], feature, values[i], polarity)
    return best


class AdaBoostClassifier:
    def __init__(self, n_stumps=50):
        self.n_stumps = n_stumps

    def fit(self, X, y):
        signs = np.where(y == 1, 1.0, -1.0)
        weights = np.full(len(X), 1 / len(X))
        self.stumps = []
        for _ in range(self.n_stumps):
            error, *stump = _fit_stump(X, signs, weights)
            error = np.clip(error, 1e-10, 1 - 1e-10)
            if error >= 0.5:  # no better than guessing
                break
            importance = 0.5 * np.log((1 - error) / error)
            self.stumps.append((importance, *stump))
            weights *= np.exp(-importance * signs * self._stump_predict(X, *stump))
            weights /= weights.sum()
        return self

    @staticmethod
    def _stump_predict(X, feature, threshold, polarity):
        return np.where(X[:, feature] > threshold, polarity, -polarity)

    def predict(self, X):
        score = np.zeros(len(X))
        for importance, *stump in self.stumps:
            score += importance * self._stump_predict(X, *stump)
        return (score >= 0).astype(int)
