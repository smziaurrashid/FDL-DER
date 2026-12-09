"""v4.3 R09 - manuscript-ready methodology tables (dataset, preprocessing, feature, split,
hyperparameters) + seed/gate selection history + raw-vs-bounded OPSD interpretation.
All from frozen v4.2 artifacts; lightweight."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, AREAS, SEEDS, load_cfg
TAB = V43 / "tables"; DOC = V43 / "docs"; DOC.mkdir(exist_ok=True)
cfg = load_cfg()


def main():
    splits = pd.read_parquet(OUT42 / "data/splits.parquet")
    labels = splits  # has label + split + load_source + source_day

    # --- split / dataset table ---
    rows = []
    for (ls, sp), g in splits.groupby(["load_source", "split"]):
        rows.append({"load_source": ls, "split": sp, "episodes": g.episode_id.nunique(),
                     "source_days": g.source_day.nunique(), "rows": len(g),
                     "attack_rows": int((g.label != 0).sum())})
    pd.DataFrame(rows).sort_values(["load_source", "split"]).to_csv(TAB / "m_dataset_split.csv", index=False)

    # --- class distribution (test) ---
    t = splits[splits.split.astype(str).str.endswith("test")]
    cd = t.groupby(["load_source", "label"]).size().unstack(fill_value=0)
    cd.to_csv(TAB / "m_class_distribution_test.csv")

    # --- feature table ---
    fs = json.loads((OUT42 / "data/feature_schema.json").read_text())
    (TAB / "m_feature_schema.json").write_text(json.dumps(fs, indent=2))

    # --- RF selected hyperparameters per seed/model (the fitted winners) ---
    hp = []
    for s in SEEDS:
        mc = json.loads((OUT42 / f"models/seed{s}/model_config.json").read_text())
        for a in AREAS:
            hp.append({"seed": s, "model": f"local_{a}", **mc["local"][a]})
        hp.append({"seed": s, "model": "central", **mc["central"]})
        hp.append({"seed": s, "model": "splitnn", "best_epoch": mc.get("splitnn_best_epoch")})
    pd.DataFrame(hp).to_csv(TAB / "m_selected_hyperparameters.csv", index=False)

    # --- detector seed-selection history (validation macro-F1 per seed) ---
    sel = []
    for s in SEEDS:
        v = pd.read_parquet(OUT42 / f"models/seed{s}/validation_scores.parquet")
        pred = v[[f"score_{c}" for c in range(7)]].to_numpy().argmax(1)
        sel.append({"seed": s, "val_macro_f1_weighted_soft": round(f1_score(v.label, pred, labels=list(range(7)), average="macro", zero_division=0), 4)})
    seldf = pd.DataFrame(sel); seldf["selected"] = seldf.val_macro_f1_weighted_soft == seldf.val_macro_f1_weighted_soft.max()
    seldf.to_csv(TAB / "m_detector_seed_selection.csv", index=False)

    # --- gate-selection trial history (24 offline trials + closed-loop shortlist) ---
    if (OUT42 / "tables/gate_selection_results.csv").exists():
        pd.read_csv(OUT42 / "tables/gate_selection_results.csv").to_csv(TAB / "m_gate_offline_trials.csv", index=False)
    if (OUT42 / "tables/gate_closed_loop_shortlist.csv").exists():
        pd.read_csv(OUT42 / "tables/gate_closed_loop_shortlist.csv").to_csv(TAB / "m_gate_closedloop_shortlist.csv", index=False)

    # --- raw vs bounded OPSD interpretation ---
    det = pd.read_csv(OUT42 / "tables/cross_domain_detection.csv")
    mit = pd.read_csv(OUT42 / "tables/cross_domain_mitigation.csv")
    ws = det[det.config == "weighted_soft"].set_index("domain")["macro_f1_mean"]
    al = mit[mit.policy == "always_local"].set_index("domain")["dev_reduction_pct"]
    opt = mit[mit.policy == "predicted_optimized"].set_index("domain")["dev_reduction_pct"]
    opsd = pd.DataFrame({
        "arm": ["bounded (cap 3.0x)", "raw (uncapped)"],
        "domain": ["opsd_test", "opsd_raw_test"],
        "weighted_soft_macroF1": [round(ws.get("opsd_test", np.nan), 3), round(ws.get("opsd_raw_test", np.nan), 3)],
        "always_local_dev_reduction_pct": [round(al.get("opsd_test", np.nan), 1), round(al.get("opsd_raw_test", np.nan), 1)],
        "optimized_rams_dev_reduction_pct": [round(opt.get("opsd_test", np.nan), 1), round(opt.get("opsd_raw_test", np.nan), 1)],
        "interpretation": ["Sensitivity to a predetermined 3.0x load cap + electrical QC; NOT an electrical-feasibility claim.",
                           "Extreme external demand-domain shift (uncapped); hardest generalization stressor."]})
    opsd.to_csv(TAB / "m_opsd_raw_vs_bounded.csv", index=False)

    print("Methodology tables written to tables/m_*.csv")
    print("\nDetector seed selection (val macro-F1):"); print(seldf.to_string(index=False))
    print("\nRaw vs bounded OPSD:"); print(opsd[["arm", "weighted_soft_macroF1", "always_local_dev_reduction_pct", "optimized_rams_dev_reduction_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
