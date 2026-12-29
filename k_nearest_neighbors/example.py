"""Run from the project root: python -m k_nearest_neighbors.example"""

import sklearn.neighbors
from sklearn.datasets import load_diabetes, load_wine
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from k_nearest_neighbors.model import KNNClassifier, KNNRegressor


def main():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    ours = KNNClassifier(k=5).fit(X_train, y_train)
    reference = sklearn.neighbors.KNeighborsClassifier(n_neighbors=5).fit(
        X_train, y_train
    )
    print("Classification, accuracy on test data (wine)")
    print(f"  from scratch: {accuracy_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {accuracy_score(y_test, reference.predict(X_test)):.3f}")

    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    ours = KNNRegressor(k=5).fit(X_train, y_train)
    reference = sklearn.neighbors.KNeighborsRegressor(n_neighbors=5).fit(
        X_train, y_train
    )
    print("Regression, R^2 on test data (diabetes)")
    print(f"  from scratch: {r2_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {r2_score(y_test, reference.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
