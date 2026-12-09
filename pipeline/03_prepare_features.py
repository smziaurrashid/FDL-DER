#!/usr/bin/env python3
"""Stage 3 - causal feature preparation (standalone, idempotent).

Rebuilds the per-client causal feature matrices and the common schema from the
raw telemetry produced in Stage 2, so feature engineering can be reproduced and
audited independently. Enforces the observable allowlist and writes the
feature schema. (Stage 2 also emits these so the minimal 00->01->02->04 path
runs; this stage re-derives them and verifies the leakage invariants.)
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.provenance import load_config, RunManifest, write_json
from src import features
from src.loads import AREAS


def main():
    cfg = load_config()
    man = RunManifest("03_prepare_features", cfg)
    root = Path(cfg["_root"]); out = root / cfg["paths"]["outputs"]

    att = pd.read_parquet(out / "data/telemetry.parquet")
    # Stage 2 QC gate already removed nonconverged matched groups; enforce here too
    assert int((~att["converged"]).sum()) == 0, "Stage 3 saw nonconverged rows (QC breach)"
    feat = features.build_features(att, cfg)

    # observable-allowlist assertion: no privileged column leaks into features
    forbidden = [c for a in AREAS for c in
                 (f"phys_v_{a}", f"vmin_{a}", f"vmax_{a}")]
    cols = set(feat["central"].columns)
    leaked = [c for c in forbidden if c in cols]
    assert not leaked, f"privileged columns leaked into features: {leaked}"
    assert "label" not in cols and "scheduled" not in cols and "effective" not in cols

    for a, dfc in feat["client"].items():
        dfc.to_parquet(out / f"data/client_{a}.parquet", index=False)
    feat["central"].to_parquet(out / "data/central_features.parquet", index=False)
    feat["meta"].to_parquet(out / "data/labels.parquet", index=False)
    write_json(out / "data/feature_schema.json", feat["feature_schema"])

    man.note(f"feature dims per client={len(features.FEATURES_PER_CLIENT)}, "
             f"central={feat['central'].shape[1]}, rows={len(feat['central'])}")
    man.note(f"observable allowlist enforced; no privileged leakage")
    man.add_output("central_features", out / "data/central_features.parquet")
    man.finish("complete")
    print("Stage 3 OK: features rebuilt, no leakage. "
          f"per-client dim={len(features.FEATURES_PER_CLIENT)}, "
          f"central dim={feat['central'].shape[1]}")


if __name__ == "__main__":
    main()
