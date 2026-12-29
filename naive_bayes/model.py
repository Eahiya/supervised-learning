"""Gaussian naive Bayes: classification with Bayes' theorem.

P(class | x) is proportional to P(class) * P(x | class). The "naive" part is
assuming features are independent within a class, so P(x | class) is a product
of one-dimensional Gaussians. Logs turn the product into a stable sum.
"""

import numpy as np


class GaussianNaiveBayes:
    def fit(self, X, y):
        self.classes = np.unique(y)
        self.log_priors = np.log([np.mean(y == c) for c in self.classes])
        self.means = np.array([X[y == c].mean(axis=0) for c in self.classes])
        self.variances = np.array([X[y == c].var(axis=0) for c in self.classes])
        # Avoid dividing by zero when a feature is constant within a class.
        self.variances += 1e-9 * X.var(axis=0).max()
        return self

    def predict(self, X):
        diff = X[:, None, :] - self.means  # (samples, classes, features)
        log_likelihood = -0.5 * (
            np.log(2 * np.pi * self.variances) + diff**2 / self.variances
        ).sum(axis=2)
        return self.classes[(self.log_priors + log_likelihood).argmax(axis=1)]
