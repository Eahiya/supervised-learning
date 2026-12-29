# Supervised Learning

The classic supervised learning algorithms, each written from scratch in NumPy
and compared with scikit-learn on the same data.

Every folder has the same two files:

- `model.py`: the algorithm, with a short explanation at the top
- `example.py`: trains it on a dataset and prints its score next to scikit-learn's

## Setup

```bash
pip install -r requirements.txt
```

## Run

Run these from the project root:

```bash
python -m linear_regression.example   # one algorithm
python run_all.py                     # all of them
python -m pytest                      # tests
```

## Algorithms

They are listed in a sensible order for learning.

| Folder | Predicts | Idea |
|---|---|---|
| `linear_regression` | numbers | Fit a straight line or plane |
| `polynomial_regression` | numbers | Fit a curve using powers of the input |
| `ridge_regression` | numbers | Linear, with weights shrunk (L2) |
| `lasso_regression` | numbers | Linear, with useless weights set to zero (L1) |
| `logistic_regression` | 2 classes | Turn a linear score into a probability |
| `k_nearest_neighbors` | classes or numbers | Copy the closest known examples |
| `naive_bayes` | classes | Bayes' theorem with independent features |
| `linear_discriminant_analysis` | classes | Gaussian classes with shared covariance |
| `support_vector_machine` | 2 classes | Widest margin, with kernels for curves |
| `decision_tree` | classes or numbers | A sequence of yes/no questions |
| `random_forest` | classes or numbers | Many randomised trees that vote |
| `adaboost` | 2 classes | Weak rules, each focusing on past mistakes |
| `gradient_boosting` | 2 classes or numbers | Trees that correct earlier trees |
| `neural_network` | classes | One hidden layer trained by backpropagation |

"2 classes" models expect labels 0 and 1. The code favours readability over
speed, so use scikit-learn for real work.
