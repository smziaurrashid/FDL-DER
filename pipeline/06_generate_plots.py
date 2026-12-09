#!/usr/bin/env python3
"""Stage 6 - publication figures + machine-readable summary tables."""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.provenance import load_config, RunManifest, write_json
from src import plots


def main():
    cfg = load_config()
    man = RunManifest("06_generate_plots", cfg)
    root = Path(cfg["_root"]); out = root / cfg["paths"]["outputs"]
    nonpub = bool(cfg.get("label_nonpublication"))
    fig = out / "figures"; fig.mkdir(parents=True, exist_ok=True)

    agg = pd.read_csv(out / "tables/cross_domain_detection.csv")
    plots.fig_cross_domain_detection(agg, fig / "fig_cross_domain_detection", nonpub)
    man.add_output("fig_cross_domain_detection", fig / "fig_cross_domain_detection.png")

    # confusion matrices from stored predictions (summed over seeds)
    preds = pd.read_parquet(out / "predictions/all_predictions.parquet")
    metrics_rows = []
    for (cname, dom), g in preds.groupby(["config", "domain"]):
        cm = confusion_matrix(g["label"], g["pred"], labels=list(range(7)))
        metrics_rows.append({"config": cname, "domain": dom, "confusion_matrix": cm.tolist()})
    plots.fig_confusion(metrics_rows, fig / "fig_confusion_weighted_soft", nonpub, "weighted_soft")
    plots.fig_confusion(metrics_rows, fig / "fig_confusion_splitnn", nonpub, "splitnn_avgpool")
    man.add_output("fig_confusion", fig / "fig_confusion_weighted_soft.png")

    plots.fig_domain_shift(root / cfg["paths"]["processed"], cfg["load"]["domains"],
                           fig / "fig_domain_shift", nonpub)
    man.add_output("fig_domain_shift", fig / "fig_domain_shift.png")

    # RAMS figures (if Stage 5 done)
    mit = out / "tables/cross_domain_mitigation.csv"
    if mit.exists():
        agg_mit = pd.read_csv(mit)
        plots.fig_rams(agg_mit, fig / "fig_rams_deviation", nonpub)
        man.add_output("fig_rams_deviation", fig / "fig_rams_deviation.png")
        traj = pd.read_parquet(out / "mitigation/trajectories.parquet")
        # pick the highest-impact attacked episode (largest attacked_nomit deviation)
        summ = pd.read_csv(out / "mitigation/policy_summary.csv")
        imp = summ[(summ.cls != 0) & (summ.policy == "attacked_no_mitigation")]
        imp = imp[imp.episode_id.isin(traj.episode_id.unique())]
        area_of = {1: "A1", 2: "A2", 3: "A3", 4: "A1", 5: "A2", 6: "A3"}
        if not imp.empty:
            best = imp.sort_values("max_abs_dev_from_clean", ascending=False).iloc[0]
            eid = best["episode_id"]; tgt = area_of.get(int(best["cls"]), "A1")
            if plots.fig_trajectory(traj, eid, fig / "fig_trajectory_example", nonpub, tgt):
                man.note(f"trajectory figure: {eid} (target {tgt}, "
                         f"max dev {best['max_abs_dev_from_clean']:.2e})")

    # domain-shift numeric summary table
    rows = []
    for dom in cfg["load"]["domains"]:
        df = pd.read_parquet(root / cfg["paths"]["processed"] / dom / "load_profiles_15min.parquet")
        rows.append({"domain": dom, "mean_mult": float(df.multiplier.mean()),
                     "p95_mult": float(df.multiplier.quantile(0.95)),
                     "peak_mult": float(df.multiplier.max()),
                     "mean_ramp": float(df.groupby(["source_day", "area"])["multiplier"]
                                        .apply(lambda s: s.diff().abs().mean()).mean())})
    pd.DataFrame(rows).to_csv(out / "tables/domain_shift_summary.csv", index=False)
    man.add_output("domain_shift_summary", out / "tables/domain_shift_summary.csv")

    man.finish("complete")
    print("figures written to", fig)
    for p in sorted(fig.glob("*.png")):
        print("  -", p.name)


if __name__ == "__main__":
    main()
