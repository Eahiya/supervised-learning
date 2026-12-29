"""Neural network (multi-layer perceptron) for classification.

One hidden ReLU layer followed by softmax, which turns scores into class
probabilities. Backpropagation applies the chain rule to get the gradient of
the cross-entropy loss, and mini-batch gradient descent updates the weights.
Scale the features first.
"""

import numpy as np


class NeuralNetworkClassifier:
    def __init__(self, hidden=32, learning_rate=0.1, epochs=100, batch_size=32, seed=0):
        self.hidden = hidden
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def _forward(self, X):
        hidden = np.maximum(0, X @ self.W1 + self.b1)
        scores = hidden @ self.W2 + self.b2
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return hidden, exp / exp.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.classes = np.unique(y)
        one_hot = (y[:, None] == self.classes).astype(float)
        n_samples, n_in = X.shape
        n_out = len(self.classes)

        # He initialisation keeps ReLU activations at a sensible scale.
        self.W1 = rng.normal(0, np.sqrt(2 / n_in), (n_in, self.hidden))
        self.W2 = rng.normal(0, np.sqrt(2 / self.hidden), (self.hidden, n_out))
        self.b1, self.b2 = np.zeros(self.hidden), np.zeros(n_out)

        for _ in range(self.epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                batch = order[start : start + self.batch_size]
                hidden, probabilities = self._forward(X[batch])

                # Backward pass: output layer first, then the hidden layer.
                d_out = (probabilities - one_hot[batch]) / len(batch)
                d_hidden = (d_out @ self.W2.T) * (hidden > 0)

                self.W2 -= self.learning_rate * hidden.T @ d_out
                self.b2 -= self.learning_rate * d_out.sum(axis=0)
                self.W1 -= self.learning_rate * X[batch].T @ d_hidden
                self.b1 -= self.learning_rate * d_hidden.sum(axis=0)
        return self

    def predict(self, X):
        return self.classes[self._forward(X)[1].argmax(axis=1)]
