"""Run from the project root: python -m random_forest.example"""

import sklearn.ensemble
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

from random_forest.model import RandomForestClassifier, RandomForestRegressor


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    ours = RandomForestClassifier(n_trees=50).fit(X_train, y_train)
    reference = sklearn.ensemble.RandomForestClassifier(
        n_estimators=50, random_state=0
    ).fit(X_train, y_train)
    print("Classification, accuracy on test data (breast_cancer)")
    print(f"  from scratch: {accuracy_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {accuracy_score(y_test, reference.predict(X_test)):.3f}")

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    ours = RandomForestRegressor(n_trees=50).fit(X_train, y_train)
    reference = sklearn.ensemble.RandomForestRegressor(
        n_estimators=50, random_state=0
    ).fit(X_train, y_train)
    print("Regression, R^2 on test data (diabetes)")
    print(f"  from scratch: {r2_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {r2_score(y_test, reference.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
