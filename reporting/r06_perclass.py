"""v4.3 R06 - complete per-class (0..6) precision/recall/F1/support per config x domain,
averaged over seeds. From the re-exported full-score predictions."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V43
OUT = V43 / "outputs"; TAB = V43 / "tables"
CLASS_NAMES = {0: "normal", 1: "meas_A1", 2: "meas_A2", 3: "meas_A3",
               4: "ctrl_A1", 5: "ctrl_A2", 6: "ctrl_A3"}


def main():
    full = pd.read_parquet(OUT / "test_prediction_scores_full.parquet")
    rows = []
    for (cfg, dom, seed), g in full.groupby(["config", "domain", "seed"]):
        p, r, f, s = precision_recall_fscore_support(g.label, g.pred, labels=list(range(7)), zero_division=0)
        for c in range(7):
            rows.append({"config": cfg, "domain": dom, "seed": seed, "class": c,
                         "class_name": CLASS_NAMES[c], "precision": p[c], "recall": r[c],
                         "f1": f[c], "support": int(s[c])})
    df = pd.DataFrame(rows)
    agg = df.groupby(["config", "domain", "class", "class_name"]).agg(
        precision=("precision", "mean"), recall=("recall", "mean"),
        f1=("f1", "mean"), f1_std=("f1", "std"), support=("support", "mean")).reset_index()
    for c in ["precision", "recall", "f1", "f1_std"]:
        agg[c] = agg[c].round(3)
    agg.to_csv(TAB / "per_class_detection.csv", index=False)
    # headline: weighted_soft per-class F1 on each domain
    ws = agg[agg.config == "weighted_soft"].pivot_table(index="class_name", columns="domain", values="f1")
    print("weighted_soft per-class F1 by domain:")
    print(ws.round(3).to_string())
    print(f"\nSaved per_class_detection.csv ({len(agg)} rows, {agg.config.nunique()} configs x {agg.domain.nunique()} domains x 7 classes)")


if __name__ == "__main__":
    main()
