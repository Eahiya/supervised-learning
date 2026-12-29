"""Run from the project root: python -m polynomial_regression.example"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from polynomial_regression.model import PolynomialRegression


def main():
    rng = np.random.default_rng(42)
    X = rng.uniform(-3, 3, (200, 1))
    y = 0.5 * X[:, 0] ** 3 - X[:, 0] ** 2 + 2 + rng.normal(0, 1, 200)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    ours = PolynomialRegression(degree=3).fit(X_train, y_train)
    reference = make_pipeline(PolynomialFeatures(3), LinearRegression())
    reference.fit(X_train, y_train)
    line = LinearRegression().fit(X_train, y_train)
    print("Regression, R^2 on test data (synthetic cubic)")
    print(f"  from scratch:  {r2_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn:  {r2_score(y_test, reference.predict(X_test)):.3f}")
    print(f"  straight line: {r2_score(y_test, line.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
