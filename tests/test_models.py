"""Check each from-scratch model against scikit-learn. Run: python -m pytest"""

import numpy as np
import pytest
from sklearn import (
    datasets,
    discriminant_analysis,
    ensemble,
    linear_model,
    neighbors,
    svm,
    tree,
)
from sklearn import naive_bayes as sk_naive_bayes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from adaboost.model import AdaBoostClassifier
from decision_tree.model import DecisionTreeClassifier, DecisionTreeRegressor
from gradient_boosting.model import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from k_nearest_neighbors.model import KNNClassifier, KNNRegressor
from lasso_regression.model import LassoRegression
from linear_discriminant_analysis.model import LDA
from linear_regression.model import LinearRegression
from logistic_regression.model import LogisticRegression
from naive_bayes.model import GaussianNaiveBayes
from neural_network.model import NeuralNetworkClassifier
from polynomial_regression.model import PolynomialRegression
from random_forest.model import RandomForestClassifier, RandomForestRegressor
from ridge_regression.model import RidgeRegression
from support_vector_machine.model import SVM


def load(name):
    X, y = getattr(datasets, f"load_{name}")(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1)
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), scaler.transform(X_test), y_train, y_test


# These have a unique solution, so predictions must match scikit-learn's.
@pytest.mark.parametrize(
    "ours, reference",
    [
        (LinearRegression(), linear_model.LinearRegression()),
        (LinearRegression("gd", 0.1, 20000), linear_model.LinearRegression()),
        (RidgeRegression(5.0), linear_model.Ridge(5.0)),
        (LassoRegression(1.0), linear_model.Lasso(1.0, tol=1e-8)),
        (KNNRegressor(5), neighbors.KNeighborsRegressor(5)),
        (DecisionTreeRegressor(3), tree.DecisionTreeRegressor(max_depth=3)),
        (
            GradientBoostingRegressor(20),
            ensemble.GradientBoostingRegressor(n_estimators=20, random_state=0),
        ),
    ],
)
def test_regressor_matches_sklearn(ours, reference):
    X_train, _, y_train, _ = load("diabetes")
    ours.fit(X_train, y_train)
    reference.fit(X_train, y_train)
    # Training rows: trees may place thresholds differently between samples.
    np.testing.assert_allclose(
        ours.predict(X_train), reference.predict(X_train), rtol=1e-2
    )


@pytest.mark.parametrize(
    "ours, reference",
    [
        (GaussianNaiveBayes(), sk_naive_bayes.GaussianNB()),
        (LDA(), discriminant_analysis.LinearDiscriminantAnalysis()),
        (KNNClassifier(5), neighbors.KNeighborsClassifier(5)),
    ],
)
def test_classifier_matches_sklearn(ours, reference):
    X_train, X_test, y_train, _ = load("wine")
    ours.fit(X_train, y_train)
    reference.fit(X_train, y_train)
    np.testing.assert_array_equal(ours.predict(X_test), reference.predict(X_test))


# These differ from scikit-learn in detail, so compare quality instead.
@pytest.mark.parametrize(
    "ours, reference",
    [
        (LogisticRegression(), linear_model.LogisticRegression()),
        (SVM("rbf", gamma=0.03), svm.SVC(gamma=0.03)),
        (SVM("linear", C=0.1), svm.SVC(kernel="linear", C=0.1)),
        (
            DecisionTreeClassifier(4),
            tree.DecisionTreeClassifier(max_depth=4, random_state=0),
        ),
        (
            RandomForestClassifier(30),
            ensemble.RandomForestClassifier(30, random_state=0),
        ),
        (AdaBoostClassifier(), ensemble.AdaBoostClassifier(random_state=0)),
        (
            GradientBoostingClassifier(),
            ensemble.GradientBoostingClassifier(random_state=0),
        ),
    ],
)
def test_classifier_accuracy_close_to_sklearn(ours, reference):
    X_train, X_test, y_train, y_test = load("breast_cancer")
    accuracy = np.mean(ours.fit(X_train, y_train).predict(X_test) == y_test)
    assert accuracy >= reference.fit(X_train, y_train).score(X_test, y_test) - 0.03


def test_random_forest_regressor_beats_single_tree():
    X_train, X_test, y_train, y_test = load("diabetes")

    def mse(model):
        return np.mean((model.fit(X_train, y_train).predict(X_test) - y_test) ** 2)

    assert mse(RandomForestRegressor(30)) < mse(DecisionTreeRegressor(10))


def test_neural_network_reads_digits():
    X_train, X_test, y_train, y_test = load("digits")
    model = NeuralNetworkClassifier().fit(X_train, y_train)
    assert np.mean(model.predict(X_test) == y_test) > 0.94


def test_polynomial_recovers_curve():
    X = np.linspace(-2, 2, 50)[:, None]
    y = 3 * X[:, 0] ** 2 - X[:, 0] + 1
    model = PolynomialRegression(2).fit(X, y)
    np.testing.assert_allclose(model.predict(X), y, atol=1e-8)


def test_lasso_drops_useless_features():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = 4 * X[:, 0] + rng.normal(0, 0.1, 200)
    weights = LassoRegression(0.1).fit(X, y).weights
    assert weights[0] > 3.5 and np.all(weights[1:] == 0)
