"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Task 7: k-NN classifier written from scratch.

@author: Group D01 (four-person team)
@date:   04/12/2026
"""

import math
from collections import Counter


class KNN:
    """k-nearest neighbours classifier, using only the Python standard library."""

    def __init__(self, k=3, metric="euclidean"):
        """k = how many neighbours vote, metric = 'euclidean' or 'manhattan'."""
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        """Stores the training rows and their letters. k-NN has no real training step."""
        self.X_train = X
        self.y_train = y
        self.classes_ = sorted(set(y))
        return self

    def _distance(self, a, b):
        """Distance between two rows (Euclidean or Manhattan)."""
        if self.metric == "manhattan":
            return sum(abs(p - q) for p, q in zip(a, b))
        return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))

    def _neighbours(self, x):
        """Returns the k closest training rows to x as (distance, letter) pairs."""
        # distance from x to every training row, sorted, keep the k closest
        dists = [(self._distance(x, t), label)
                 for t, label in zip(self.X_train, self.y_train)]
        dists.sort(key=lambda d: d[0])
        return dists[:self.k]

    def predict_one(self, x):
        """Majority vote of the k neighbours for one row."""
        nb = self._neighbours(x)
        votes = Counter(label for _, label in nb)
        top = max(votes.values())
        tied = [c for c, v in votes.items() if v == top]
        if len(tied) == 1:
            return tied[0]
        # tie-break: the letter whose neighbours are closest overall
        return min(tied, key=lambda c: sum(d for d, l in nb if l == c))

    def predict(self, X):
        """Predicts a letter for every row in X."""
        return [self.predict_one(x) for x in X]

    def predict_proba(self, X):
        """For each row, the share of the k votes each letter got."""
        # share of the k neighbours that vote for each letter (needed for ROC AUC)
        out = []
        for x in X:
            votes = Counter(l for _, l in self._neighbours(x))
            out.append([votes.get(c, 0) / self.k for c in self.classes_])
        return out


if __name__ == "__main__":
    X = [[0, 0], [0, 1], [5, 5], [5, 6]]
    y = ["A", "A", "B", "B"]
    model = KNN(k=3).fit(X, y)
    print(model.predict([[0, 0.5], [5, 5.5]]))  # expect ['A', 'B']
