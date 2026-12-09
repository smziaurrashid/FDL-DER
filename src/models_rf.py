"""Random-forest detectors: per-client local models and the centralized model.

7-class event-location objective. A small depth/min-leaf grid is tuned on the
validation split (selected by macro-F1), then frozen. Probabilities are returned
in canonical class order 0..6 regardless of which classes appear in train.
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

N_CLASSES = 7


def proba_full(clf, X) -> np.ndarray:
    p = clf.predict_proba(X)
    full = np.zeros((X.shape[0], N_CLASSES))
    for j, c in enumerate(clf.classes_):
        full[:, int(c)] = p[:, j]
    return full


def _fit_one(X, y, cfg, seed, depth, leaf):
    rf = cfg["models"]["rf"]
    clf = RandomForestClassifier(
        n_estimators=rf["n_estimators"], max_depth=depth, min_samples_leaf=leaf,
        class_weight=rf["class_weight"], random_state=seed, n_jobs=-1)
    clf.fit(X, y)
    return clf


def train_rf(Xtr, ytr, Xval, yval, cfg, seed):
    """Grid-tune depth/min-leaf on validation macro-F1, refit frozen best."""
    rf = cfg["models"]["rf"]
    best, best_f1, best_cfg = None, -1.0, None
    for depth in rf["depth_grid"]:
        for leaf in rf["min_leaf_grid"]:
            clf = _fit_one(Xtr, ytr, cfg, seed, depth, leaf)
            f1 = f1_score(yval, clf.predict(Xval), average="macro", labels=list(range(N_CLASSES)), zero_division=0)
            if f1 > best_f1:
                best, best_f1, best_cfg = clf, f1, {"max_depth": depth, "min_samples_leaf": leaf}
    return best, {"val_macro_f1": float(best_f1), **best_cfg}
