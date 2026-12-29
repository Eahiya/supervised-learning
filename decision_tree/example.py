"""Run from the project root: python -m decision_tree.example"""

import sklearn.tree
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

from decision_tree.model import DecisionTreeClassifier, DecisionTreeRegressor


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    ours = DecisionTreeClassifier(max_depth=4).fit(X_train, y_train)
    reference = sklearn.tree.DecisionTreeClassifier(max_depth=4, random_state=0).fit(
        X_train, y_train
    )
    print("Classification, accuracy on test data (breast_cancer)")
    print(f"  from scratch: {accuracy_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {accuracy_score(y_test, reference.predict(X_test)):.3f}")

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    ours = DecisionTreeRegressor(max_depth=3).fit(X_train, y_train)
    reference = sklearn.tree.DecisionTreeRegressor(max_depth=3, random_state=0).fit(
        X_train, y_train
    )
    print("Regression, R^2 on test data (diabetes)")
    print(f"  from scratch: {r2_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {r2_score(y_test, reference.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
