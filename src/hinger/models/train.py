"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Task 7: trains, tunes and tests k-NN, Decision Tree and SVM, with and without PCA.

@author: Group D01 (four-person team)
@date:   04/12/2026
"""

import csv
import itertools
import os
import pickle
import statistics
import sys
import warnings
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from hinger.models.knn import KNN
from hinger.models.pca_model import PCAModel


warnings.filterwarnings("ignore", category=FutureWarning)

# Use cw_data_norm.csv for the real results. To compare with the un-normalised
# data, change DATA_PATH to "data/csv/cw_data_clean.csv" for one run
DATA_PATH = "data/csv/cw_data_norm.csv"
OUTPUT_DIR = "outputs"
PLOT_DIR = "outputs/plots"
SEED = 42

# The 60 features: x, y, z of landmarks 1 to 20. The wrist (landmark 0) is always
# (0, 0, 0) after normalising, so it is left out. sample_id, target and label are
# not features (label is the answer as a number, so it would give a fake 100%).
FEATURES = [f"{axis}_{i}" for i in range(1, 21) for axis in "xyz"]

# (name, number of PCA components). None means no PCA, so all 60 features are used.
RUNS = [("full60", None), ("pca8", 8)]

# Two or more settings to tune for each classifier
GRIDS = {
    "kNN": (lambda **p: KNN(**p),
            {"k": [1, 3, 5, 7, 9], "metric": ["euclidean", "manhattan"]}),
    "Decision Tree": (lambda **p: DecisionTreeClassifier(random_state=SEED, **p),
                      {"criterion": ["gini", "entropy"],
                       "max_features": [None, "sqrt", 0.5],
                       "max_depth": [None, 10]}),
    "SVM": (lambda **p: SVC(probability=True, random_state=SEED, **p),
            {"C": [1000, 10000, 100000], "gamma": [0.001, 0.003, 0.01, 0.03]}),
}


def load_data(path=DATA_PATH):
    """Reads the CSV and returns X (the 60 features per photo) and y (the letters)."""
    df = pd.read_csv(path)
    y = df["target"].tolist()  # the letters
    X = df[FEATURES].values.tolist()  # the 60 numbers per photo
    assert len(X[0]) == 60, "expected 60 features"
    return X, y


def split_data(X, y, test_size=0.2, seed=SEED):
    """Stratified 80/20 train/test split, so every letter is in both parts."""
    return train_test_split(X, y, test_size=test_size,
                            stratify=y, random_state=seed)


def with_pca(builder, n_components):
    """Return a builder whose models do PCA first, then the classifier.
    The PCA is part of the model, so every fit() learns it from its own training
    rows only: inside each CV fold, and again on the whole training set.
    The test rows never reach the PCA's fit."""
    if n_components is None:
        return builder

    def build(**params):
        """Makes a new PCA + classifier model with these settings."""
        return PCAModel(builder(**params), n_components, seed=SEED)
    return build


def cv_score(make_model, X_train, y_train, seed=SEED):
    """5-fold cross-validation accuracy for any model with fit() and predict()."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    accs = []
    for tr, va in folds.split(X_train, y_train):
        model = make_model()  # a fresh model for every fold
        model.fit([X_train[i] for i in tr], [y_train[i] for i in tr])
        pred = model.predict([X_train[i] for i in va])
        correct = sum(p == y_train[i] for p, i in zip(pred, va))
        accs.append(correct / len(va))
    return statistics.mean(accs), statistics.pstdev(accs)


def tune(builder, grid, X_train, y_train):
    """Try every combination of settings in the grid and score each with 5-fold CV."""
    names = list(grid)
    results = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(names, values))
        mean, std = cv_score(lambda: builder(**params), X_train, y_train)
        results.append((params, mean, std))
    return results


def evaluate(model, X_test, y_test):
    """Same scores for every classifier. Needs predict() and predict_proba()."""
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "macro_recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba, multi_class="ovr", average="macro",
                                 labels=list(model.classes_)),
    }


def save_model(model, path):
    """Saves a trained model with pickle."""
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path="models/svm_model.pkl"):
    """Loads a saved model."""
    with open(path, "rb") as f:
        return pickle.load(f)


# plots

def plot_class_distribution(y, path):
    """Bar chart of how many photos each letter has."""
    counts = Counter(y)
    letters = sorted(counts)
    plt.figure(figsize=(10, 4))
    plt.bar(letters, [counts[l] for l in letters])
    plt.xlabel("Letter")
    plt.ylabel("Number of photos")
    plt.title("Class distribution")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_baseline_vs_best(summary, path, title="Baseline vs best configuration"):
    """Bar chart of CV accuracy with default vs tuned settings for each classifier."""
    names = list(summary)
    x = list(range(len(names)))
    plt.figure(figsize=(7, 4))
    plt.bar([i - 0.2 for i in x], [summary[n]["base"] for n in names], 0.4,
            label="Baseline (defaults)")
    plt.bar([i + 0.2 for i in x], [summary[n]["best"] for n in names], 0.4,
            label="Best (tuned)")
    plt.xticks(x, names)
    plt.ylabel("5-fold CV accuracy")
    plt.ylim(0, 1)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_svm_heatmap(results, grid, path, title="SVM: 5-fold CV accuracy"):
    """Heatmap of SVM CV accuracy for every C and gamma."""
    Cs, gammas = grid["C"], grid["gamma"]
    scores = {(p["C"], p["gamma"]): m for p, m, s in results}
    matrix = [[scores[(c, g)] for g in gammas] for c in Cs]
    plt.figure(figsize=(6, 4))
    plt.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
    plt.xticks(range(len(gammas)), gammas)
    plt.yticks(range(len(Cs)), Cs)
    for i in range(len(Cs)):
        for j in range(len(gammas)):
            colour = "black" if matrix[i][j] > 0.6 else "white"
            plt.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", color=colour)
    plt.xlabel("gamma")
    plt.ylabel("C")
    plt.title(title)
    plt.colorbar(label="accuracy")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_confusion(model, X_test, y_test, name, path):
    """Saves the confusion matrix of a model on the test set."""
    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(
        y_test, model.predict(X_test), labels=sorted(set(y_test)),
        ax=ax, colorbar=False)
    ax.set_title(f"{name}: confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# one full run

def run_one(data_name, mode, n_components, X_train, X_test, y_train, y_test):
    """Tune, test once and save every classifier for one setting (60 features or PCA)."""
    tag = f"{data_name}_{mode}"
    out_dir = os.path.join(PLOT_DIR, tag)
    os.makedirs(out_dir, exist_ok=True)
    print("\n" + "=" * 60)
    print(f"RUN: {tag}  ({'all 60 features' if n_components is None else f'PCA, {n_components} components'})")
    print("=" * 60)

    rows = []  # every tuning result, saved to a file
    summary = {}  # baseline and best score per classifier
    all_results = {}
    final = {}  # best CV and test scores per classifier, for the comparison at the end
    for name, (base_builder, grid) in GRIDS.items():
        builder = with_pca(base_builder, n_components)
        base_mean, base_std = cv_score(lambda: builder(), X_train, y_train)
        results = tune(builder, grid, X_train, y_train)
        best_params, best_mean, best_std = max(results, key=lambda r: r[1])
        print(f"\n{name}")
        print(f"  baseline (defaults): {base_mean:.3f} (+/- {base_std:.3f})")
        print(f"  best: {best_params} -> {best_mean:.3f} (+/- {best_std:.3f})")
        summary[name] = {"base": base_mean, "best": best_mean}
        all_results[name] = results
        rows.append([name, "baseline", base_mean, base_std])
        for params, mean, std in results:
            rows.append([name, str(params), mean, std])

        # retrain on the whole training set, test once, save
        model = builder(**best_params).fit(X_train, y_train)
        train_scores = evaluate(model, X_train, y_train)  # Task 7(d): whole training set
        scores = evaluate(model, X_test, y_test)  # Task 7(f): test set, used once
        print("  train: " + ", ".join(f"{k} {v:.3f}" for k, v in train_scores.items()))
        print("  test:  " + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
        rows.append([name, "BEST retrained, whole training set", train_scores["accuracy"], ""])
        rows.append([name, "BEST retrained, test set", scores["accuracy"], ""])
        model_file = f"{OUTPUT_DIR}/{name.replace(' ', '_').lower()}_model_{tag}.pkl"
        save_model(model, model_file)
        plot_confusion(model, X_test, y_test, f"{name} ({mode})",
                       os.path.join(out_dir, f"confusion_{name.replace(' ', '_').lower()}.png"))
        final[name] = {"cv": best_mean, "train": train_scores["accuracy"],
                       "test": scores["accuracy"],
                       "f1": scores["macro_f1"], "file": model_file}

    plot_baseline_vs_best(summary, os.path.join(out_dir, "baseline_vs_best.png"),
                          f"Baseline vs best ({mode})")
    plot_svm_heatmap(all_results["SVM"], GRIDS["SVM"][1],
                     os.path.join(out_dir, "svm_heatmap.png"), f"SVM: 5-fold CV accuracy ({mode})")

    with open(f"{OUTPUT_DIR}/tuning_results_{tag}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "settings", "cv_mean", "cv_std"])
        writer.writerows(rows)
    return final


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    data_name = os.path.splitext(os.path.basename(data_path))[0].replace("cw_data_", "")
    os.makedirs(PLOT_DIR, exist_ok=True)
    X, y = load_data(data_path)
    # split once, before any PCA, so both runs use the same train/test rows
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(data_path, "->", len(X), "rows,", len(X[0]), "features")
    print(len(X_train), "train rows,", len(X_test), "test rows")
    plot_class_distribution(y, os.path.join(PLOT_DIR, f"class_distribution_{data_name}.png"))

    comparison = {}
    for mode, n_components in RUNS:
        comparison[mode] = run_one(data_name, mode, n_components,
                                   X_train, X_test, y_train, y_test)

    # summary: pick 60 features or PCA by the CV score, not the test score
    print("\n" + "=" * 60)
    print(f"SUMMARY ({data_name})")
    print("=" * 60)
    for name in GRIDS:
        for mode, _ in RUNS:
            r = comparison[mode][name]
            print(f"{name:14s} {mode:7s} CV {r['cv']:.3f}   train acc {r['train']:.3f}   "
                  f"test acc {r['test']:.3f}   macro-F1 {r['f1']:.3f}")
    best_mode = max((m for m, _ in RUNS), key=lambda m: comparison[m]["SVM"]["cv"])
    print(f"\nSVM with the higher CV score: {best_mode}")
    print(f"For the game, copy {comparison[best_mode]['SVM']['file']} to models/svm_model.pkl")
    print("\nsaved models, tuning_results_*.csv and plots in outputs/")
