"""v4.3 R04 - validation-selected binary-detection threshold analysis.
For every model: select the binary threshold on the EULP VALIDATION p_attack (max F1 and
Youden-J), then report TEST binary precision/recall/F1/false-alarm/miss at the
validation-selected thresholds vs the fixed 0.5. No test-set tuning. Scores val+test with
FROZEN models."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_curve
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, AREAS, SEEDS, load_features, load_models
sys.path.insert(0, str(V42))
from src import models_rf, fusion
OUT = V43 / "outputs"; TAB = V43 / "tables"


def pscore(P):  # binary attack score = sum of attack-class probabilities
    return P[:, 1:].sum(1)


def configs_proba(local, cen, r, snn, Xc, Xcen, dm):
    loc = {a: models_rf.proba_full(local[a], Xc[a][dm]) for a in AREAS}
    return {"centralized_rf": models_rf.proba_full(cen, Xcen[dm]),
            "uniform_soft": fusion.fuse("uniform_soft", loc, r),
            "weighted_hard": fusion.fuse("weighted_hard", loc, r),
            "weighted_soft": fusion.fuse("weighted_soft", loc, r),
            "splitnn_avgpool": snn.predict_proba({a: Xc[a][dm] for a in AREAS})}


def main():
    client, central, labels, splits = load_features()
    Xc = {a: client[a].to_numpy() for a in AREAS}; Xcen = central.to_numpy()
    y = labels["label"].to_numpy()
    va = (splits["split"] == "val").to_numpy()
    doms = {d: (splits["split"] == d).to_numpy() for d in splits["split"].unique() if str(d).endswith("_test")}
    doms["eulp_test"] = (splits["split"] == "test").to_numpy()
    rows = []
    for seed in SEEDS:
        local, cen, r, snn = load_models(seed)
        val_p = configs_proba(local, cen, r, snn, Xc, Xcen, va)
        yb_va = (y[va] != 0).astype(int)
        thr_f1, thr_j = {}, {}
        for cname, P in val_p.items():
            s = pscore(P)
            grid = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 99)))
            f1s = [f1_score(yb_va, (s >= t).astype(int), zero_division=0) for t in grid]
            thr_f1[cname] = float(grid[int(np.argmax(f1s))])
            fpr, tpr, thr = roc_curve(yb_va, s)
            thr_j[cname] = float(thr[int(np.argmax(tpr - fpr))])
        for dom, dm in doms.items():
            if dm.sum() == 0:
                continue
            test_p = configs_proba(local, cen, r, snn, Xc, Xcen, dm)
            yb = (y[dm] != 0).astype(int)
            for cname, P in test_p.items():
                s = pscore(P)
                for scheme, t in [("fixed_0.5", 0.5), ("val_maxF1", thr_f1[cname]), ("val_youdenJ", thr_j[cname])]:
                    pr = (s >= t).astype(int)
                    rows.append({"seed": seed, "config": cname, "domain": dom, "scheme": scheme,
                                 "threshold": round(t, 4),
                                 "binary_f1": f1_score(yb, pr, zero_division=0),
                                 "precision": precision_score(yb, pr, zero_division=0),
                                 "recall": recall_score(yb, pr, zero_division=0),
                                 "false_alarm": float(((pr == 1) & (yb == 0)).sum() / max(1, (yb == 0).sum())),
                                 "miss": float(((pr == 0) & (yb == 1)).sum() / max(1, (yb == 1).sum()))})
    df = pd.DataFrame(rows)
    agg = df.groupby(["config", "domain", "scheme"]).agg(
        threshold=("threshold", "mean"), binary_f1=("binary_f1", "mean"),
        precision=("precision", "mean"), recall=("recall", "mean"),
        false_alarm=("false_alarm", "mean"), miss=("miss", "mean")).reset_index()
    for c in ["threshold", "binary_f1", "precision", "recall", "false_alarm", "miss"]:
        agg[c] = agg[c].round(3)
    agg.to_csv(TAB / "binary_threshold_analysis.csv", index=False)
    ws = agg[agg.config == "weighted_soft"].pivot_table(index="domain", columns="scheme", values="binary_f1")
    print("weighted_soft binary-F1 by threshold scheme:")
    print(ws.round(3).to_string())
    print(f"\nSaved binary_threshold_analysis.csv ({len(agg)} rows)")


if __name__ == "__main__":
    main()
