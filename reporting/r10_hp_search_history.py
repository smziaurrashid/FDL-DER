"""v4.3 R10 - full hyperparameter search-trial history.
Re-runs the RF depth x min-leaf grid on the FROZEN train/val features (reproducing the
selected winners recorded in model_config.json), and compiles the gate 24-trial grid,
closed-loop shortlist, SplitNN epoch selection and detector-seed selection."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, AREAS, SEEDS, load_features, load_cfg
TAB = V43 / "tables"
cfg = load_cfg(); RF = cfg["models"]["rf"]


def main():
    client, central, labels, splits = load_features()
    Xc = {a: client[a].to_numpy() for a in AREAS}; Xcen = central.to_numpy()
    y = labels["label"].to_numpy()
    tr = (splits["split"] == "train").to_numpy(); va = (splits["split"] == "val").to_numpy()
    depths = RF["depth_grid"]; leaves = RF["min_leaf_grid"]
    rows = []
    feats = {**{f"local_{a}": Xc[a] for a in AREAS}, "central": Xcen}
    for seed in SEEDS:
        for mname, X in feats.items():
            best = (-1, None)
            trials = []
            for d in depths:
                for lf in leaves:
                    clf = RandomForestClassifier(n_estimators=RF["n_estimators"], max_depth=d,
                                                 min_samples_leaf=lf, class_weight=RF["class_weight"],
                                                 random_state=seed, n_jobs=1)
                    clf.fit(X[tr], y[tr])
                    vf1 = f1_score(y[va], clf.predict(X[va]), labels=list(range(7)), average="macro", zero_division=0)
                    trials.append((d, lf, vf1))
                    if vf1 > best[0]:
                        best = (vf1, (d, lf))
            for d, lf, vf1 in trials:
                rows.append({"seed": seed, "model": mname, "max_depth": ("None" if d is None else d),
                             "min_samples_leaf": lf, "val_macro_f1": round(vf1, 4),
                             "selected": (d, lf) == best[1]})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "hp_search_trials.csv", index=False)

    # verify re-run winners match the frozen model_config selections
    checks = []
    for seed in SEEDS:
        mc = json.loads((OUT42 / f"models/seed{seed}/model_config.json").read_text())
        for a in AREAS:
            sel = df[(df.seed == seed) & (df.model == f"local_{a}") & (df.selected)]
            checks.append(int(sel.iloc[0]["max_depth"] == (mc["local"][a]["max_depth"] if mc["local"][a]["max_depth"] is not None else "None")
                              and int(sel.iloc[0]["min_samples_leaf"]) == mc["local"][a]["min_samples_leaf"]))
    rep = {"rf_grid": {"depths": [str(d) for d in depths], "min_leaf": leaves, "n_estimators": RF["n_estimators"]},
           "trials_per_model": len(depths) * len(leaves), "total_trials": len(df),
           "winners_match_frozen_model_config": bool(all(checks)),
           "splitnn_selection": {f"seed{s}": json.loads((OUT42 / f"models/seed{s}/model_config.json").read_text()).get("splitnn_best_epoch") for s in SEEDS},
           "gate_trials_file": "m_gate_offline_trials.csv (24 offline) + m_gate_closedloop_shortlist.csv"}
    (V43 / "outputs/r10_hp_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print("\nRF search winners (per seed, local_A1):")
    print(df[(df.model == "local_A1") & df.selected][["seed", "max_depth", "min_samples_leaf", "val_macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
