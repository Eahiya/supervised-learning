"""Run from the project root: python -m ridge_regression.example"""

import sklearn.linear_model
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ridge_regression.model import RidgeRegression


def main():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    ours = RidgeRegression(alpha=1.0).fit(X_train, y_train)
    reference = sklearn.linear_model.Ridge(alpha=1.0).fit(X_train, y_train)
    print("Regression, R^2 on test data (diabetes)")
    print(f"  from scratch: {r2_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {r2_score(y_test, reference.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
