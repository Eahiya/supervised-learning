"""Run from the project root: python -m neural_network.example"""

import sklearn.neural_network
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from neural_network.model import NeuralNetworkClassifier


def main():
    X, y = load_digits(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    ours = NeuralNetworkClassifier(hidden=32).fit(X_train, y_train)
    reference = sklearn.neural_network.MLPClassifier(
        hidden_layer_sizes=(32,), max_iter=500, random_state=0
    ).fit(X_train, y_train)
    print("Classification, accuracy on test data (digits)")
    print(f"  from scratch: {accuracy_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {accuracy_score(y_test, reference.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
