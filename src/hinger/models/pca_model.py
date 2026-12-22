"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Task 7: wraps a classifier so PCA is fitted on the training data only.

@author: Group D01 (four-person team)
@date:   04/12/2026
"""

from sklearn.decomposition import PCA


class PCAModel:
    """PCA followed by a classifier, so PCA only ever learns from the rows given to fit()."""

    def __init__(self, model, n_components, seed=42):
        """model = any classifier with fit/predict, n_components = how many PCA components to keep."""
        self.pca = PCA(n_components=n_components, random_state=seed)
        self.model = model

    def fit(self, X, y):
        """Fits PCA on X, then trains the classifier on the reduced rows."""
        self.model.fit(self.pca.fit_transform(X).tolist(), y)
        return self

    def predict(self, X):
        """Reduces X with the fitted PCA, then predicts the letters."""
        return self.model.predict(self.pca.transform(X).tolist())

    def predict_proba(self, X):
        """Reduces X with the fitted PCA, then returns the class probabilities."""
        return self.model.predict_proba(self.pca.transform(X).tolist())

    @property
    def classes_(self):
        """The letters the classifier knows (needed for ROC AUC)."""
        return self.model.classes_


if __name__ == "__main__":
    # small self-test: two clear groups in 3D, reduced to 2 components
    from hinger.models.knn import KNN
    X = [[0, 0, 0], [0, 1, 0], [5, 5, 5], [5, 6, 5]]
    y = ["A", "A", "B", "B"]
    model = PCAModel(KNN(k=3), n_components=2).fit(X, y)
    print(model.predict([[0, 0.5, 0], [5, 5.5, 5]]))  # expect ['A', 'B']
