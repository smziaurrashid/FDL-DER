"""v4.3.1 R16 - consolidated manuscript methodology tables (t01..t09) from frozen/corrected
artifacts, with actual denominators and the corrected local-only baseline."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, AREAS, SEEDS, load_cfg
MT = V43 / "manuscript_tables"; MT.mkdir(exist_ok=True)
cfg = load_cfg()


def main():
    splits = pd.read_parquet(OUT42 / "data/splits.parquet")
    prov = json.loads((V43 / "upstream_provenance/UPSTREAM_PROVENANCE.json").read_text())["datasets"]

    # T1 source datasets
    t1 = pd.DataFrame([
        {"domain": "EULP", "source": "NREL ResStock+ComStock AMY2018 (OK)", "region": "Oklahoma, USA",
         "role": "train/val/test", "license": prov["eulp"]["license"]},
        {"domain": "UCI", "source": "UCI ElectricityLoadDiagrams 2011-2014", "region": "Portugal",
         "role": "external test", "license": prov["uci"]["license"]},
        {"domain": "OPSD (bounded)", "source": "Open Power System Data household (2020)", "region": "Germany",
         "role": "external stress test (cap 3.0x)", "license": prov["opsd"]["license"]},
        {"domain": "OPSD (raw)", "source": "same OPSD days, uncapped", "region": "Germany",
         "role": "external stress test (separate persisted scenarios)", "license": prov["opsd"]["license"]}])
    t1.to_csv(MT / "t01_source_datasets.csv", index=False)

    # T2 topology + BESS
    amap = pd.read_csv(V42 / "feeder/area_phase_map.csv")
    ratings = json.loads((V42 / "manifests/bess_ratings.json").read_text())
    bess_meta = {"A1": ("675", "3-phase ABC wye"), "A2": ("611", "single-phase C"), "A3": ("646", "B-C delta")}
    t2 = pd.DataFrame([{"area": a, "buses": ", ".join(amap[amap.area == a].bus.astype(str)),
                        "BESS_node": bess_meta[a][0], "BESS_kW": ratings[f"BESS_{bess_meta[a][0]}"],
                        "connection": bess_meta[a][1]} for a in AREAS])
    t2.to_csv(MT / "t02_topology_bess.csv", index=False)

    # T3 episode counts + class distribution
    rows = []
    for (ls, sp), g in splits.groupby(["load_source", "split"]):
        rows.append({"load_source": ls, "split": sp, "episodes": g.episode_id.nunique(),
                     "rows": len(g), "attack_rows": int((g.label != 0).sum())})
    pd.DataFrame(rows).to_csv(MT / "t03a_episode_counts.csv", index=False)
    t = splits[splits.split.astype(str).str.endswith("test")]
    t.groupby(["load_source", "label"]).size().unstack(fill_value=0).to_csv(MT / "t03b_class_distribution_test.csv")

    # T4 feature definitions
    t4 = pd.DataFrame([
        {"feature": "rep_v", "definition": "reported (possibly corrupted) area voltage at t", "causal": "current obs"},
        {"feature": "recv", "definition": "received control/measurement channel value at t", "causal": "current obs"},
        {"feature": "measp_lag1", "definition": "measured area power at t-1 (one-step lag)", "causal": "past only"},
        {"feature": "soc", "definition": "BESS state of charge at t (pre-dispatch)", "causal": "current state"},
        {"feature": "d_rep_v", "definition": "rep_v(t) - rep_v(t-1)", "causal": "past-difference"},
        {"feature": "d_recv", "definition": "recv(t) - recv(t-1)", "causal": "past-difference"},
        {"feature": "roll_mean_rep_v", "definition": "mean of rep_v over trailing window (ROLL=5)", "causal": "trailing"},
        {"feature": "roll_std_rep_v", "definition": "std of rep_v over trailing window (ROLL=5, ddof=0)", "causal": "trailing"}])
    t4.to_csv(MT / "t04_feature_definitions.csv", index=False)

    # T5 partitions (EULP days by role; external ref/test)
    sel = {}
    for ls, g in splits.groupby("load_source"):
        sel[ls] = {sp: int(gg.source_day.nunique()) for sp, gg in g.groupby("split")}
    pd.DataFrame(sel).T.fillna(0).astype(int).to_csv(MT / "t05_partitions_days.csv")

    # T6 hyperparameters (selected) + search space
    pd.read_csv(V43 / "tables/m_selected_hyperparameters.csv").to_csv(MT / "t06a_selected_hyperparameters.csv", index=False)
    rf = cfg["models"]["rf"]; snn = cfg["models"]["splitnn"]
    t6b = pd.DataFrame([
        {"component": "RF (all)", "search_space": f"max_depth {rf['depth_grid']} x min_samples_leaf {rf['min_leaf_grid']}",
         "fixed": f"n_estimators={rf['n_estimators']}, class_weight={rf['class_weight']}", "selection": "validation macro-F1"},
        {"component": "SplitNN", "search_space": "epochs (early stopping)",
         "fixed": f"enc {snn['local_hidden']}, cut {snn['cut_dim']}, head {snn['global_hidden']}, lr {snn['lr']}, bs {snn['batch_size']}", "selection": "validation loss"},
        {"component": "Gate", "search_space": f"threshold {cfg['rams']['gate_grid']['thresholds']} x persistence {cfg['rams']['gate_grid']['persistences']}",
         "fixed": "area>=0.50 & channel>=0.60 confidence", "selection": "closed-loop validation objective"}])
    t6b.to_csv(MT / "t06b_search_space.csv", index=False)

    # T7 detection results (6 configs) + CI
    d = pd.read_csv(OUT42 / "tables/cross_domain_detection.csv")
    ci = pd.read_csv(OUT42 / "tables/cross_domain_bootstrap_ci.csv")
    cfgs = ["local_only", "centralized_rf", "uniform_soft", "weighted_hard", "weighted_soft", "splitnn_avgpool"]
    rows = []
    for cf in cfgs:
        row = {"config": cf}
        for dom in ["eulp_test", "uci_test", "opsd_test", "opsd_raw_test"]:
            v = d[(d.config == cf) & (d.domain == dom)]
            mv = float(v.macro_f1_mean.iloc[0]) if len(v) else np.nan
            c = ci[(ci.config == cf) & (ci.domain == dom)]
            row[dom] = f"{mv:.3f}" + (f" [{float(c.ci95_lo.iloc[0]):.3f},{float(c.ci95_hi.iloc[0]):.3f}]" if len(c) else "")
        rows.append(row)
    pd.DataFrame(rows).to_csv(MT / "t07_detection_results.csv", index=False)

    # T8 compute + communication
    tt = json.load(open(OUT42 / "models/timings.json")); r = next(x for x in tt if x["seed"] == 42)
    t8 = pd.DataFrame([
        {"model": "local RF (1 client)", "median_latency_ms": round(r["latency_local_single_rf"]["median_ms"], 3),
         "model_size_MB": round(r["model_size_bytes"]["local_rf_A1"] / 1e6, 2), "comm_floats_per_sample": 7},
        {"model": "weighted-soft RF ensemble (serial)", "median_latency_ms": round(r["latency_fusion_pipeline_serial"]["median_ms"], 3),
         "model_size_MB": round(sum(r["model_size_bytes"][f"local_rf_{a}"] for a in AREAS) / 1e6, 2), "comm_floats_per_sample": 21},
        {"model": "centralized RF", "median_latency_ms": round(r["latency_centralized"]["median_ms"], 3),
         "model_size_MB": round(r["model_size_bytes"]["central_rf"] / 1e6, 2), "comm_floats_per_sample": 24},
        {"model": "SplitNN AvgPool", "median_latency_ms": round(r["latency_splitnn"]["median_ms"], 3),
         "model_size_MB": round(r["model_size_bytes"]["splitnn"] / 1e6, 3), "comm_floats_per_sample": 18}])
    t8.to_csv(MT / "t08_compute_communication.csv", index=False)

    # T9 closed-loop intervention + physical metrics
    mit = pd.read_csv(OUT42 / "tables/cross_domain_mitigation.csv")
    fi = pd.read_csv(V43 / "tables/normal_only_expanded.csv")
    ia = pd.read_csv(V43 / "tables/intervention_accounting_corrected.csv")
    rows = []
    for dom in ["eulp_test", "uci_test", "opsd_test", "opsd_raw_test"]:
        for p in ["always_local", "oracle", "predicted_ungated", "predicted_fixed_gate", "predicted_optimized"]:
            mrow = mit[(mit.domain == dom) & (mit.policy == p)]
            frow = fi[(fi.domain == dom) & (fi.policy == p)]
            arow = ia[(ia.domain == dom) & (ia.policy == p)]
            rows.append({"domain": dom, "policy": p,
                         "dev_reduction_pct": round(float(mrow.dev_reduction_pct.iloc[0]), 1) if len(mrow) else None,
                         "correct_joint": round(float(arow.correct_joint.iloc[0]), 3) if len(arow) else None,
                         "wrong_area": round(float(arow.wrong_area.iloc[0]), 3) if len(arow) else None,
                         "false_intervention_rate_normal": round(float(frow.false_intervention_rate.iloc[0]), 3) if len(frow) else None})
    pd.DataFrame(rows).to_csv(MT / "t09_intervention_physical.csv", index=False)

    print("manuscript tables t01..t09 written:", sorted(p.name for p in MT.glob("t*.csv")))


if __name__ == "__main__":
    main()
