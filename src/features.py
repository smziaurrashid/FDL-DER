"""Causal feature construction (v4.2) — ONE shared stateful builder for both
offline dataset generation and online RAMS, eliminating the v4 train/online
mismatches (post-dispatch vs pre-dispatch SOC; applied-command vs measured-power
lag; divergent rolling-SD/initialization).

Decision-time contract: features use only information available at minute t
(pre-dispatch reported voltage, pre-dispatch received command, pre-dispatch SOC)
plus the PRIOR MEASURED response (measured terminal power at t-1). No post-decision
quantity enters the features. Temporal features are within-episode only.

Eight features per client (24 centralized):
  rep_v, recv, measp_lag1, soc, d_rep_v, d_recv, roll_mean_rep_v, roll_std_rep_v
Rolling window = trailing 5 samples incl. current, min_periods=1, SD ddof=0 (both paths).
"""
from __future__ import annotations
from collections import deque
import numpy as np
import pandas as pd

from .loads import AREAS

FEATURES_PER_CLIENT = ["rep_v", "recv", "measp_lag1", "soc",
                       "d_rep_v", "d_recv", "roll_mean_rep_v", "roll_std_rep_v"]
ROLL = 5

# raw decision-time observables the builder consumes (the observable allowlist)
RAW_INPUTS = ["rep_v", "recv", "soc_pre", "measp_prev"]


class FeatureBuilder:
    """Stateful per-area causal feature builder. Reset at every episode boundary."""

    def __init__(self, areas=AREAS, roll=ROLL):
        self.areas = list(areas)
        self.roll = roll
        self.reset()

    def reset(self):
        self._win = {a: deque(maxlen=self.roll) for a in self.areas}
        self._prev_rep = {a: None for a in self.areas}
        self._prev_recv = {a: None for a in self.areas}
        self._t = {a: 0 for a in self.areas}

    def step(self, area: str, rep_v: float, recv: float,
             soc_pre: float, measp_prev: float):
        """Advance one minute for `area`; returns (feature_vector, is_warmup)."""
        w = self._win[area]
        w.append(float(rep_v))
        pr, prc = self._prev_rep[area], self._prev_recv[area]
        warmup = (self._t[area] == 0)
        d_rep = 0.0 if pr is None else float(rep_v) - pr
        d_recv = 0.0 if prc is None else float(recv) - prc
        arr = np.asarray(w, dtype=float)
        roll_mean = float(arr.mean())
        roll_std = float(arr.std(ddof=0))          # ddof=0; single-sample -> 0.0
        self._prev_rep[area] = float(rep_v)
        self._prev_recv[area] = float(recv)
        self._t[area] += 1
        vec = np.array([float(rep_v), float(recv), float(measp_prev), float(soc_pre),
                        d_rep, d_recv, roll_mean, roll_std], dtype=float)
        return vec, warmup


def _episode_block(g: pd.DataFrame, fb: FeatureBuilder) -> pd.DataFrame:
    """Offline features for one episode via the shared builder (all areas)."""
    g = g.sort_values("time_index")
    fb.reset()
    cols = {}
    warm = None
    for a in AREAS:
        rows = []
        wflags = []
        for _, r in g.iterrows():
            vec, wu = fb.step(a, r[f"rep_v_{a}"], r[f"recv_{a}"],
                              r[f"soc_pre_{a}"], r[f"measp_prev_{a}"])
            rows.append(vec); wflags.append(wu)
        blk = pd.DataFrame(rows, columns=[f"{a}__{f}" for f in FEATURES_PER_CLIENT])
        for c in blk.columns:
            cols[c] = blk[c].to_numpy()
        warm = np.array(wflags)
    out = pd.DataFrame(cols)
    out["warmup"] = warm
    out.index = g.index
    return out


def build_features(traj: pd.DataFrame, cfg: dict) -> dict:
    """Build per-client features for the ATTACKED variant via the shared builder."""
    df = traj[traj["variant"] == "attacked"].copy()
    fb = FeatureBuilder()
    blocks, meta = [], []
    for eid, g in df.groupby("episode_id", sort=False):
        blk = _episode_block(g, fb)
        blocks.append(blk)
        meta.append(g[["episode_id", "time_index", "label", "cls_episode",
                       "area_t", "channel_t", "waveform", "severity",
                       "scheduled", "effective", "load_source", "source_day",
                       "converged"]])
    feat = pd.concat(blocks).reset_index(drop=True)
    meta = pd.concat(meta).reset_index(drop=True)
    meta["warmup"] = feat["warmup"].to_numpy()

    client = {a: feat[[f"{a}__{f}" for f in FEATURES_PER_CLIENT]].reset_index(drop=True)
              for a in AREAS}
    X_central = pd.concat([client[a] for a in AREAS], axis=1)
    return {
        "client": client,
        "central": X_central,
        "meta": meta,
        "y": meta["label"].to_numpy(),
        "cols_per_client": {a: [f"{a}__{f}" for f in FEATURES_PER_CLIENT] for a in AREAS},
        "feature_schema": {
            "clients": AREAS,
            "features_per_client": FEATURES_PER_CLIENT,
            "observable_raw_allowlist": RAW_INPUTS,
            "rolling_window": ROLL, "rolling_min_periods": 1, "rolling_sd_ddof": 0,
            "lag_convention": "measp_lag1 = measured terminal power at t-1 (not applied setpoint)",
            "soc_convention": "pre-dispatch SOC at t",
            "warmup": "t=0 flagged; d_rep_v/d_recv=0, measp_prev initialized 0.0",
            "excluded_privileged": ["phys_v_*", "issued_*", "scheduled", "effective",
                                     "cls_episode", "label", "vmin_*", "vmax_*",
                                     "soc_post", "measp (current)", "other-client columns"],
            "key": ["episode_id", "time_index"],
            "shared_builder": "src.features.FeatureBuilder (same code offline+online)",
        },
    }
