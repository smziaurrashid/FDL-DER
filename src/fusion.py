"""Feature-distributed ensemble fusion of per-client 7-class scores.

Configurations:
  - uniform soft voting
  - class-reliability-weighted HARD voting (weighted one-hot indicator)
  - class-reliability-weighted SOFT voting (proposed)

Reliability weight r_ic = validation per-class recall of client i, class c
(= TP_ic / (TP_ic + FN_ic)). Zero-support classes fall back to uniform; if all
weights are zero the fusion falls back to uniform; a no-client case abstains.
Weighted-hard uses a weighted one-hot indicator (NOT scalar * class-id).
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import recall_score

N_CLASSES = 7


def reliability_weights(val_pred_by_client: dict, yval: np.ndarray) -> dict:
    """r[area] = np.array(7) of per-class recall on validation."""
    r = {}
    for area, pred in val_pred_by_client.items():
        rec = recall_score(yval, pred, labels=list(range(N_CLASSES)),
                           average=None, zero_division=0)
        r[area] = np.asarray(rec, dtype=float)
    return r


class NoClientsAvailable(RuntimeError):
    """Raised when fusion is called with zero available clients (caller abstains)."""


def _require(probas: dict):
    if not probas:
        raise NoClientsAvailable("no available clients to fuse; caller must abstain")


def uniform_soft(probas: dict) -> np.ndarray:
    _require(probas)
    arrs = list(probas.values())
    return np.mean(arrs, axis=0)


def weighted_soft(probas: dict, r: dict) -> np.ndarray:
    _require(probas)
    areas = list(probas.keys())
    n = probas[areas[0]].shape[0]
    out = np.zeros((n, N_CLASSES))
    for c in range(N_CLASSES):
        num = np.zeros(n); den = 0.0
        for a in areas:
            w = r[a][c]
            num += w * probas[a][:, c]
            den += w
        out[:, c] = num / den if den > 0 else np.mean([probas[a][:, c] for a in areas], axis=0)
    s = out.sum(axis=1, keepdims=True)
    out = np.where(s > 0, out / s, 1.0 / N_CLASSES)
    return out


def weighted_hard(probas: dict, r: dict) -> np.ndarray:
    """Class-reliability-weighted HARD voting with the SAME per-class denominator
    as weighted-soft (v4.2 fix). For class c:
        s_c = sum_i r_ic * 1[argmax(p_i)=c] / sum_i r_ic
    Zero per-class denominator -> unweighted mean indicator among available clients.
    Then normalize s over classes (uniform fallback if the row sums to zero).
    """
    _require(probas)
    areas = list(probas.keys())
    n = probas[areas[0]].shape[0]
    votes = {a: probas[a].argmax(axis=1) for a in areas}
    out = np.zeros((n, N_CLASSES))
    for c in range(N_CLASSES):
        num = np.zeros(n)
        den = 0.0
        ind_stack = []
        for a in areas:
            ind = (votes[a] == c).astype(float)
            ind_stack.append(ind)
            num += r[a][c] * ind
            den += r[a][c]
        out[:, c] = num / den if den > 0 else np.mean(ind_stack, axis=0)
    s = out.sum(axis=1, keepdims=True)
    out = np.where(s > 0, out / np.where(s > 0, s, 1.0), 1.0 / N_CLASSES)
    return out


def fuse(name: str, probas: dict, r: dict | None) -> np.ndarray:
    if name == "uniform_soft":
        return uniform_soft(probas)
    if name == "weighted_soft":
        return weighted_soft(probas, r)
    if name == "weighted_hard":
        return weighted_hard(probas, r)
    raise ValueError(name)
