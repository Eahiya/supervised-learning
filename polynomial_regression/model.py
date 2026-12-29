"""Polynomial regression: linear regression on powers of the input.

The curve is non-linear in x, but still linear in the weights, so after
expanding x into [x, x^2, ..., x^degree] ordinary least squares applies.
Each feature is expanded separately (no cross terms such as x1 * x2).
"""

import numpy as np

from linear_regression.model import LinearRegression


class PolynomialRegression:
    def __init__(self, degree=2):
        self.degree = degree

    def _expand(self, X):
        return np.hstack([X**p for p in range(1, self.degree + 1)])

    def fit(self, X, y):
        self.regression = LinearRegression().fit(self._expand(X), y)
        return self

    def predict(self, X):
        return self.regression.predict(self._expand(X))
