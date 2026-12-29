"""Run from the project root: python -m naive_bayes.example"""

import sklearn.naive_bayes
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from naive_bayes.model import GaussianNaiveBayes


def main():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    ours = GaussianNaiveBayes().fit(X_train, y_train)
    reference = sklearn.naive_bayes.GaussianNB().fit(X_train, y_train)
    print("Classification, accuracy on test data (wine)")
    print(f"  from scratch: {accuracy_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {accuracy_score(y_test, reference.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
