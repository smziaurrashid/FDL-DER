"""Detection, calibration and episode-level metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, confusion_matrix)

N_CLASSES = 7
LABELS = list(range(N_CLASSES))


def _loc(c):
    return 0 if c == 0 else ((c - 1) % 3) + 1


def detection_metrics(y_true, proba) -> dict:
    y_true = np.asarray(y_true)
    y_pred = proba.argmax(1)
    # derive binary and location from sums of (normalized) joint scores
    p_attack = proba[:, 1:].sum(1)
    bin_pred = (p_attack >= 0.5).astype(int)
    bin_true = (y_true != 0).astype(int)
    loc_true = np.array([_loc(c) for c in y_true])
    loc_pred = np.array([_loc(c) for c in y_pred])
    onehot = np.eye(N_CLASSES)[y_true]
    m = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "binary_accuracy": float(accuracy_score(bin_true, bin_pred)),
        "binary_false_alarm": float(((bin_pred == 1) & (bin_true == 0)).sum() / max(1, (bin_true == 0).sum())),
        "binary_miss_rate": float(((bin_pred == 0) & (bin_true == 1)).sum() / max(1, (bin_true == 1).sum())),
        "location_accuracy": float(accuracy_score(loc_true, loc_pred)),
        "brier": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "per_class_recall": recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0).tolist(),
        "per_class_precision": precision_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0).tolist(),
        "class_support": [int((y_true == c).sum()) for c in LABELS],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }
    return m


def episode_detection(meta: pd.DataFrame, y_pred: np.ndarray) -> dict:
    """Episode detection rate and mean detection delay (attacked episodes)."""
    df = meta.copy()
    df["pred"] = y_pred
    rates, delays, missed = [], [], 0
    n_attacked = 0
    for eid, g in df.groupby("episode_id", sort=False):
        if g["cls_episode"].iloc[0] == 0:
            continue
        n_attacked += 1
        sched = g[g["scheduled"]]
        if len(sched) == 0:
            continue
        onset = sched["time_index"].min()
        detected = sched[sched["pred"] != 0]
        if len(detected) > 0:
            rates.append(1)
            delays.append(int(detected["time_index"].min() - onset))
        else:
            rates.append(0); missed += 1
    return {
        "n_attacked_episodes": int(n_attacked),
        "episode_detection_rate": float(np.mean(rates)) if rates else 0.0,
        "mean_detection_delay_min": float(np.mean(delays)) if delays else None,
        "missed_episodes": int(missed),
    }


def _node_matrix(df):
    """Stack the per-tick node_pu list column into (T, N) array, time-ordered."""
    df = df.sort_values("time_index")
    return np.vstack([np.asarray(x, dtype=float) for x in df["node_pu"].to_list()])


def physical_metrics(traj, clean, ep, cfg, valid_mask=None) -> dict:
    """Feeder-wide post-dispatch metrics vs matched clean.

    valid_mask: fixed topology-derived boolean over node order (preferred). Phases
    are NOT dropped by a voltage threshold, so undervoltage/de-energized phases
    remain counted. If None, a node is considered present when energized in the
    clean reference at any time (>0.05 p.u.), not by an instantaneous 0.5 cutoff.

    Reports whole-episode, disturbance-window and post-disturbance deviation; a
    clean-reference recovery (|Vt-Vc| within tolerance) with explicit non-recovery;
    a band recovery; pre-existing vs attack-attributable violations; and pre-onset
    unnecessary-intervention effect.
    """
    band_lo, band_hi = cfg["rams"]["study_band"]
    tol = cfg["rams"]["recovery_tolerance_pu"]
    verify = cfg["rams"]["recovery_verify_min"]
    onset = ep.clean_min
    dwin_end = ep.clean_min + ep.disturb_min
    Vt, Vc = _node_matrix(traj), _node_matrix(clean)
    T = min(len(Vt), len(Vc))
    Vt, Vc = Vt[:T], Vc[:T]
    N = Vt.shape[1]
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)[:N]
        valid = np.broadcast_to(vm, (T, N))
    else:
        present = (Vc > 0.05).any(axis=0)                 # energized in clean reference
        valid = np.broadcast_to(present, (T, N))

    absdev = np.where(valid, np.abs(Vt - Vc), np.nan)
    def _mean(sl):
        s = absdev[sl]
        return float(np.nanmean(s)) if s.size and np.isfinite(s).any() else 0.0
    def _max(sl):
        s = absdev[sl]
        return float(np.nanmax(s)) if s.size and np.isfinite(s).any() else 0.0

    out_t = valid & ((Vt < band_lo) | (Vt > band_hi))
    out_c = valid & ((Vc < band_lo) | (Vc > band_hi))
    attack_attributable = out_t & (~out_c)
    excess = np.where(out_t, np.maximum(band_lo - Vt, 0) + np.maximum(Vt - band_hi, 0), 0.0)

    # clean-reference recovery: |Vt-Vc| within tol across valid phases, sustained
    within = np.where(valid, np.abs(Vt - Vc) <= tol, True).all(axis=1)
    rec_clean, run = None, 0
    for t in range(onset, T):
        run = run + 1 if within[t] else 0
        if run >= verify:
            rec_clean = (t - verify + 1) - onset
            break
    # band recovery (all valid phases back in band), sustained
    allin = ~np.any(out_t, axis=1)
    rec_band, run = None, 0
    for t in range(onset, T):
        run = run + 1 if allin[t] else 0
        if run >= verify:
            rec_band = (t - verify + 1) - onset
            break

    # discriminative recovery classification (audit fix): recovery is only
    # meaningful if a MATERIAL excursion occurred. material = post-onset peak
    # deviation above 2x the recovery tolerance AND an attack-attributable violation.
    material_tol = max(2.0 * tol, 0.005)
    post_peak = _max(slice(onset, T))
    attributable_min = int(np.any(attack_attributable, axis=1).sum())
    had_material = (post_peak > material_tol) or (attributable_min > 0)
    if T - onset < verify:
        recovery_class = "invalid"
    elif not had_material:
        recovery_class = "no_material_excursion"     # nothing to recover from
    elif rec_clean is not None:
        recovery_class = "recovered"
    else:
        recovery_class = "not_recovered"

    return {
        "mean_abs_dev_from_clean": _mean(slice(onset, T)),       # post-disturbance (primary)
        "max_abs_dev_from_clean": _max(slice(onset, T)),
        "recovery_class": recovery_class,
        "had_material_excursion": bool(had_material),
        "mean_dev_whole_episode": _mean(slice(0, T)),
        "mean_dev_disturbance_window": _mean(slice(onset, dwin_end)),
        "pre_onset_intervention_dev": _mean(slice(0, onset)),    # unnecessary pre-onset effect
        "violation_minutes": int(np.any(out_t, axis=1).sum()),
        "pre_existing_violation_minutes": int(np.any(out_c, axis=1).sum()),
        "attack_attributable_violation_minutes": int(np.any(attack_attributable, axis=1).sum()),
        "bus_phase_minutes": int(out_t.sum()),
        "excess_deviation_integral": float(excess.sum()),
        "recovery_time_min_clean_ref": rec_clean,
        "recovered_clean_ref": rec_clean is not None,
        "recovery_time_min_band": rec_band,
        "recovered_band": rec_band is not None,
        "episode_length_min": int(T),
        "n_valid_phases": int(valid[0].sum()),
    }


def payload_bytes() -> dict:
    """Inference activation payloads (dtype float32)."""
    return {
        "splitnn_cut_activations_bytes_per_client": 6 * 4,   # 6 float32 = 24 B
        "rf_soft_scores_bytes_per_client": 7 * 4,            # 7 float32 = 28 B
        "rf_hard_vote_bytes_per_client": 4,                  # 1 int32 class id
        "note": "inference only; SplitNN training additionally communicates "
                "forward+backward (gradient) payloads, not counted here.",
    }
