"""v4.3 R01 - full 7-class test prediction scores + individual local-model predictions.
Reloads FROZEN v4.2 models (no retraining), re-scores the TEST partition, exports full
score_0..6 for every config INCLUDING each local client, and verifies that the shared
configs reproduce v4.2's saved argmax/p_attack exactly."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, AREAS, N_CLASSES, SEEDS, load_features, load_models
sys.path.insert(0, str(V42))
from src import models_rf, fusion

OUT = V43 / "outputs"; OUT.mkdir(exist_ok=True)


def main():
    client, central, labels, splits = load_features()
    Xc = {a: client[a].to_numpy() for a in AREAS}
    Xcen = central.to_numpy()
    y = labels["label"].to_numpy()
    meta = splits
    test_mask = splits["split"].astype(str).str.endswith("test").to_numpy()
    doms = {d: ((splits["split"] == d).to_numpy()) for d in sorted(splits["split"].unique()) if str(d).endswith("_test")}
    doms["eulp_test"] = (splits["split"] == "test").to_numpy()

    rows = []
    for seed in SEEDS:
        local, cen, r, snn = load_models(seed)
        for dom, dm in doms.items():
            if dm.sum() == 0:
                continue
            md = meta[dm].reset_index(drop=True)
            yt = y[dm]
            loc = {a: models_rf.proba_full(local[a], Xc[a][dm]) for a in AREAS}
            cfg_proba = {
                "centralized_rf": models_rf.proba_full(cen, Xcen[dm]),
                "uniform_soft": fusion.fuse("uniform_soft", loc, r),
                "weighted_hard": fusion.fuse("weighted_hard", loc, r),
                "weighted_soft": fusion.fuse("weighted_soft", loc, r),
                "splitnn_avgpool": snn.predict_proba({a: Xc[a][dm] for a in AREAS}),
            }
            for a in AREAS:                       # individual local-model predictions
                cfg_proba[f"local_{a}"] = loc[a]
            cfg_proba["local_only_mean"] = np.mean([loc[a] for a in AREAS], axis=0)
            for cname, P in cfg_proba.items():
                pred = P.argmax(1); patt = P[:, 1:].sum(1)
                base = pd.DataFrame({"episode_id": md["episode_id"], "time_index": md["time_index"],
                                     "label": yt, "cls_episode": md["cls_episode"],
                                     "source_day": md["source_day"], "seed": seed,
                                     "config": cname, "domain": dom, "pred": pred, "p_attack": patt})
                for cc in range(N_CLASSES):
                    base[f"score_{cc}"] = P[:, cc]
                rows.append(base)
    full = pd.concat(rows, ignore_index=True)
    full.to_parquet(OUT / "test_prediction_scores_full.parquet", index=False)

    # individual local predictions as a dedicated export too
    full[full.config.str.startswith("local_")].to_parquet(
        OUT / "local_model_test_predictions.parquet", index=False)

    # --- consistency check vs v4.2 all_predictions.parquet (shared configs) ---
    v42 = pd.read_parquet(OUT42 / "predictions/all_predictions.parquet")
    shared = ["centralized_rf", "uniform_soft", "weighted_hard", "weighted_soft", "splitnn_avgpool"]
    a = full[full.config.isin(shared)].sort_values(["seed", "config", "domain", "episode_id", "time_index"]).reset_index(drop=True)
    b = v42.sort_values(["seed", "config", "domain", "episode_id", "time_index"]).reset_index(drop=True)
    key = ["seed", "config", "domain", "episode_id", "time_index"]
    m = a.merge(b, on=key, suffixes=("_v43", "_v42"))
    pred_match = float((m["pred_v43"] == m["pred_v42"]).mean())
    patt_max = float(np.abs(m["p_attack_v43"] - m["p_attack_v42"]).max())
    report = {"rows_exported": int(len(full)), "configs": sorted(full.config.unique().tolist()),
              "domains": sorted(full.domain.unique().tolist()),
              "consistency_vs_v42": {"n_compared": int(len(m)),
                                     "argmax_match_rate": pred_match,
                                     "max_abs_p_attack_diff": patt_max,
                                     "reproduced_exactly": bool(pred_match == 1.0 and patt_max < 1e-9)}}
    (OUT / "r01_export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
