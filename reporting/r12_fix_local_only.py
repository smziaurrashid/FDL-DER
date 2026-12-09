"""v4.3.1 R12 - correct the local-only baseline.
local_only_mean (averaging local probability vectors) is identical to uniform-soft fusion
(verified max|Δ|=0), so it is NOT an independent local baseline. Remove it from exports and
define local-only as the arithmetic mean of metrics from independently evaluating
local_A1/local_A2/local_A3. Rebuild per-class with a correct local_only."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V43, OUT42
OUT = V43 / "outputs"; TAB = V43 / "tables"
CLASS_NAMES = {0: "normal", 1: "meas_A1", 2: "meas_A2", 3: "meas_A3", 4: "ctrl_A1", 5: "ctrl_A2", 6: "ctrl_A3"}


def main():
    full = pd.read_parquet(OUT / "test_prediction_scores_full.parquet")
    # (a) drop mislabeled probability-average
    before = sorted(full.config.unique())
    full = full[full.config != "local_only_mean"].copy()
    full.to_parquet(OUT / "test_prediction_scores_full.parquet", index=False)

    # (b) per-class: real per-config + local_only = arithmetic mean of local_A* per-class metrics
    rows = []
    for (cfg, dom, seed), g in full.groupby(["config", "domain", "seed"]):
        p, r, f, s = precision_recall_fscore_support(g.label, g.pred, labels=list(range(7)), zero_division=0)
        for c in range(7):
            rows.append({"config": cfg, "domain": dom, "seed": seed, "class": c,
                         "class_name": CLASS_NAMES[c], "precision": p[c], "recall": r[c], "f1": f[c], "support": int(s[c])})
    per = pd.DataFrame(rows)
    # local_only metric-mean across the three independent clients (per seed/domain/class)
    loc = per[per.config.isin(["local_A1", "local_A2", "local_A3"])]
    lo = loc.groupby(["domain", "seed", "class", "class_name"]).agg(
        precision=("precision", "mean"), recall=("recall", "mean"), f1=("f1", "mean"), support=("support", "mean")).reset_index()
    lo["config"] = "local_only"
    per = pd.concat([per, lo], ignore_index=True)
    agg = per.groupby(["config", "domain", "class", "class_name"]).agg(
        precision=("precision", "mean"), recall=("recall", "mean"),
        f1=("f1", "mean"), f1_std=("f1", "std"), support=("support", "mean")).reset_index()
    for c in ["precision", "recall", "f1", "f1_std"]:
        agg[c] = agg[c].round(3)
    agg.to_csv(TAB / "per_class_detection.csv", index=False)

    rep = {"removed_config": "local_only_mean",
           "reason": "identical to uniform_soft (mean of local probability vectors == uniform-soft fusion); not an independent local baseline",
           "configs_before": before, "configs_after": sorted(full.config.unique()),
           "local_only_definition": "arithmetic mean of macro/per-class metrics from independently evaluating local_A1, local_A2, local_A3 (metric averaging, NOT probability-vector averaging)",
           "local_only_source_for_detection_macroF1": "outputs_pub/tables/cross_domain_detection.csv config='local_only' (v4.2, metric-mean)"}
    (OUT / "r12_local_only_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print("\nlocal_only per-class F1 (metric-mean) by domain:")
    print(agg[agg.config == "local_only"].pivot_table(index="class_name", columns="domain", values="f1").round(3).to_string())


if __name__ == "__main__":
    main()
