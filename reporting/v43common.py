"""Shared paths/loaders for the v4.3 reporting release.
READS frozen v4.2 artifacts; never writes into v4.2."""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

import os
ROOT = Path(os.environ.get("FDLDER_ROOT", Path(__file__).resolve().parents[1]))
V42 = ROOT
V43 = ROOT
OUT42 = V42 / "outputs_pub"
AREAS = ["A1", "A2", "A3"]
N_CLASSES = 7
SEEDS = [42, 43, 44]
sys.path.insert(0, str(V42))   # reuse frozen v4.2 source modules unchanged


def load_cfg():
    from src.provenance import load_config
    import os
    cwd = os.getcwd(); os.chdir(V42)
    try:
        cfg = load_config()
    finally:
        os.chdir(cwd)
    return cfg


def load_features():
    client = {a: pd.read_parquet(OUT42 / f"data/client_{a}.parquet") for a in AREAS}
    central = pd.read_parquet(OUT42 / "data/central_features.parquet")
    labels = pd.read_parquet(OUT42 / "data/labels.parquet")
    splits = pd.read_parquet(OUT42 / "data/splits.parquet")
    return client, central, labels, splits


def load_models(seed):
    import joblib, torch
    from src.splitnn import SplitNN, LocalEncoder, GlobalHead
    import torch.nn as nn
    md = OUT42 / f"models/seed{seed}"
    cfg = load_cfg()
    local = {a: joblib.load(md / f"local_rf_{a}.joblib") for a in AREAS}
    for a in AREAS:
        local[a].n_jobs = 1
    central = joblib.load(md / "central_rf.joblib")
    central.n_jobs = 1
    r = {a: np.array(v) for a, v in json.loads((md / "reliability_weights.json").read_text()).items()}
    sd = torch.load(md / "splitnn.pt", weights_only=False)
    snn = SplitNN(AREAS, cfg, seed)
    c = snn.cfg
    snn.encoders = nn.ModuleDict({a: LocalEncoder(8, c["local_hidden"], c["cut_dim"]) for a in AREAS})
    snn.head = GlobalHead(c["cut_dim"], c["global_hidden"], N_CLASSES)
    snn.head.load_state_dict(sd["head"])
    for a in AREAS:
        snn.encoders[a].load_state_dict(sd["encoders"][a])
    snn.mean_, snn.std_ = sd["scaler_mean"], sd["scaler_std"]
    snn.best_epoch = sd.get("best_epoch")
    return local, central, r, snn
