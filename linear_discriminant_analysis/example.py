"""Run from the project root: python -m linear_discriminant_analysis.example"""

import sklearn.discriminant_analysis
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from linear_discriminant_analysis.model import LDA


def main():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    ours = LDA().fit(X_train, y_train)
    reference = sklearn.discriminant_analysis.LinearDiscriminantAnalysis().fit(
        X_train, y_train
    )
    print("Classification, accuracy on test data (wine)")
    print(f"  from scratch: {accuracy_score(y_test, ours.predict(X_test)):.3f}")
    print(f"  scikit-learn: {accuracy_score(y_test, reference.predict(X_test)):.3f}")


if __name__ == "__main__":
    main()
