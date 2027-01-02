# Supervised Learning from Scratch

Fourteen classic supervised learning algorithms implemented in NumPy, each
compared with its scikit-learn equivalent on the same data.

The code is written for learning: every model is short, self-explanatory and
follows the same `fit` / `predict` interface, so you can read the algorithm
itself without working through a library's internals.

This is the first part of a series:
**Supervised Learning** ·
[Unsupervised Learning](https://github.com/Eahiya/unsupervised-learning) ·
[Reinforcement Learning](https://github.com/Eahiya/reinforcement-learning) ·
[Deep Learning](https://github.com/Eahiya/deep-learning) ·
[Natural Language Processing](https://github.com/Eahiya/naturallanguage-processing) ·
[Computer Vision](https://github.com/Eahiya/computer-vision) ·
[Recommender Systems](https://github.com/Eahiya/recommender-systems)

## Contents

- [Getting started](#getting-started)
- [Usage](#usage)
- [Algorithms](#algorithms)
- [Results](#results)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [License](#license)

## Getting started

You need Python 3 and pip. The project was developed with Python 3.13,
NumPy 2.6 and scikit-learn 1.10.

```bash
git clone https://github.com/Eahiya/supervised-learning.git
cd supervised-learning
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The models need only NumPy. scikit-learn supplies the datasets and the
reference models, and pytest runs the tests.

## Usage

Run all commands from the project root.

Run one algorithm's example, replacing the folder name as needed:

```bash
python -m decision_tree.example
```

Run every example:

```bash
python run_all.py
```

Use a model in your own code:

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from k_nearest_neighbors.model import KNNClassifier

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

# This model compares distances, so put all features on the same scale.
scaler = StandardScaler().fit(X_train)
X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

model = KNNClassifier(k=5).fit(X_train, y_train)
accuracy = (model.predict(X_test) == y_test).mean()
print(f"Accuracy: {accuracy:.3f}")
```

Inputs are NumPy arrays: `X` has shape `(n_samples, n_features)` and `y` has
shape `(n_samples,)`.

## Algorithms

Each group is listed in a sensible order for learning. "Binary" models expect
the labels 0 and 1.

### Linear models

| Algorithm | Task | How it is trained | Main parameters |
|---|---|---|---|
| [Linear regression](linear_regression/model.py) | Regression | Least squares or gradient descent | `method`, `learning_rate`, `n_iters` |
| [Polynomial regression](polynomial_regression/model.py) | Regression | Least squares on powers of the input | `degree` |
| [Ridge regression](ridge_regression/model.py) | Regression | Closed form with an L2 penalty | `alpha` |
| [Lasso regression](lasso_regression/model.py) | Regression | Coordinate descent with an L1 penalty | `alpha`, `n_iters`, `tol` |
| [Logistic regression](logistic_regression/model.py) | Binary classification | Gradient descent on the log loss | `learning_rate`, `n_iters` |

### Probabilistic models

| Algorithm | Task | How it is trained | Main parameters |
|---|---|---|---|
| [Gaussian naive Bayes](naive_bayes/model.py) | Classification | Mean and variance of each feature per class | None |
| [Linear discriminant analysis](linear_discriminant_analysis/model.py) | Classification | Class means and a shared covariance matrix | None |

### Distance and margin models

| Algorithm | Task | How it is trained | Main parameters |
|---|---|---|---|
| [K-nearest neighbours](k_nearest_neighbors/model.py) | Classification, regression | Stores the training data | `k` |
| [Support vector machine](support_vector_machine/model.py) | Binary classification | Coordinate ascent on the dual problem | `kernel`, `C`, `gamma` |

### Trees and ensembles

| Algorithm | Task | How it is trained | Main parameters |
|---|---|---|---|
| [Decision tree](decision_tree/model.py) | Classification, regression | Greedy splits on Gini impurity or squared error | `max_depth`, `min_samples_split` |
| [Random forest](random_forest/model.py) | Classification, regression | Trees on bootstrap samples and random features | `n_trees`, `max_depth`, `max_features` |
| [AdaBoost](adaboost/model.py) | Binary classification | Reweighted decision stumps | `n_stumps` |
| [Gradient boosting](gradient_boosting/model.py) | Binary classification, regression | Trees fitted to the errors of earlier trees | `n_trees`, `learning_rate`, `max_depth` |

### Neural networks

| Algorithm | Task | How it is trained | Main parameters |
|---|---|---|---|
| [Multi-layer perceptron](neural_network/model.py) | Classification | Backpropagation with mini-batch gradient descent | `hidden`, `learning_rate`, `epochs`, `batch_size` |

## Results

These are the scores printed by `python run_all.py`, measured on a held-out 20%
of each dataset. They come from a single split, so small differences between
the two columns are not meaningful. Scores may also vary slightly between
library versions.

### Classification (accuracy)

| Algorithm | Dataset | From scratch | scikit-learn |
|---|---|---:|---:|
| Logistic regression | Breast cancer | 0.965 | 0.982 |
| Support vector machine (RBF) | Breast cancer | 0.982 | 0.982 |
| Decision tree | Breast cancer | 0.947 | 0.947 |
| Random forest | Breast cancer | 0.947 | 0.956 |
| AdaBoost | Breast cancer | 0.956 | 0.956 |
| Gradient boosting | Breast cancer | 0.939 | 0.956 |
| K-nearest neighbours | Wine | 0.972 | 0.972 |
| Gaussian naive Bayes | Wine | 0.972 | 0.972 |
| Linear discriminant analysis | Wine | 0.944 | 0.944 |
| Neural network | Digits | 0.975 | 0.978 |

### Regression (R²)

| Algorithm | Dataset | From scratch | scikit-learn |
|---|---|---:|---:|
| Linear regression | Diabetes | 0.453 | 0.453 |
| Ridge regression | Diabetes | 0.454 | 0.454 |
| Lasso regression | Diabetes | 0.467 | 0.467 |
| K-nearest neighbours | Diabetes | 0.425 | 0.425 |
| Decision tree | Diabetes | 0.310 | 0.329 |
| Random forest | Diabetes | 0.467 | 0.433 |
| Gradient boosting | Diabetes | 0.465 | 0.465 |
| Polynomial regression | Synthetic cubic | 0.973 | 0.973 |

The diabetes dataset is noisy, which is why every model scores modestly on it.

## Project structure

```text
supervised-learning/
├── linear_regression/      One folder per algorithm, all laid out like this
│   ├── model.py            The algorithm, with a short explanation at the top
│   └── example.py          Trains it and compares it with scikit-learn
├── ...
├── tests/
│   └── test_models.py      Checks for every model
├── run_all.py              Runs every example
└── requirements.txt
```

Some models build on others: polynomial regression uses linear regression, and
random forest and gradient boosting use the decision tree.

## Testing

```bash
python -m pytest
```

- Models with a well-defined solution, such as ridge regression and naive
  Bayes, must reproduce scikit-learn's predictions.
- Classifiers that differ in detail, such as random forest and the SVM, must
  come within 3 percentage points of scikit-learn's accuracy.
- Other tests check specific behaviour, such as lasso removing irrelevant
  features.

## Limitations

- The code favours clarity over speed. Use scikit-learn or a similar library
  for production work.
- Logistic regression, the SVM, AdaBoost and the gradient boosting classifier
  support two classes only.
- Inputs are not validated, and missing values and categorical features are not
  handled.
- Scale the features (for example with `StandardScaler`) before using logistic
  regression, K-nearest neighbours, the SVM, the neural network, ridge, lasso
  or linear regression with gradient descent.

## License

Released under the [MIT License](LICENSE).
