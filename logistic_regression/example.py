"""Run from the project root: python -m logistic_regression.example"""

import sklearn.linear_model
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from logistic_regression.model import LogisticRegression


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    ours = LogisticRegression().fit(X_train, y_train)
    reference = sklearn.linear_model.LogisticRegression().fit(X_train, y_train)
    print("Classification, accuracy on test data (breast_cancer)")
    print(f"  from scratch: {accuracy_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {accuracy_score(y_test, reference.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
