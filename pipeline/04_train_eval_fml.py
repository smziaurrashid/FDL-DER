#!/usr/bin/env python3
"""Stage 4 - detection model suite (6 configs) train-on-EULP, freeze, evaluate.

Configurations:
  1. local_only      (3 per-client RFs; individual + macro-average reported)
  2. centralized_rf  (concatenated features; accuracy reference)
  3. uniform_soft    (uniform soft voting over local RFs)
  4. weighted_hard   (class-recall-weighted hard voting)
  5. weighted_soft   (class-recall-weighted soft voting - proposed)
  6. splitnn_avgpool (mandatory jointly-trained vertical-FL baseline)

Trained/tuned only on EULP; all artefacts frozen before external inference.
Evaluated separately on EULP held-out test, UCI test and OPSD test.
"""
from __future__ import annotations
import sys, json, time, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.provenance import load_config, RunManifest, write_json, seed_everything
from src import models_rf, fusion, metrics
from src.splitnn import SplitNN
from src.loads import AREAS

LOCAL_CONFIGS = ["centralized_rf", "uniform_soft", "weighted_hard",
                 "weighted_soft", "splitnn_avgpool"]


def latency_ms(predict_fn, n_probe=150, seed=0):
    rng = np.random.default_rng(seed)
    import time as _t
    ts = []
    for _ in range(n_probe):
        _t0 = _t.perf_counter(); predict_fn(); ts.append((_t.perf_counter() - _t0) * 1000)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95))}


def main():
    cfg = load_config()
    man = RunManifest("04_train_eval_fml", cfg)
    root = Path(cfg["_root"]); out = root / cfg["paths"]["outputs"]

    client = {a: pd.read_parquet(out / f"data/client_{a}.parquet") for a in AREAS}
    central = pd.read_parquet(out / "data/central_features.parquet")
    splits = pd.read_parquet(out / "data/splits.parquet")
    meta = pd.read_parquet(out / "data/labels.parquet")
    y = splits["label"].to_numpy()
    split = splits["split"].to_numpy()

    def mask(s): return split == s
    tr, va = mask("train"), mask("val")
    # dynamic eval domains: EULP held-out + every external "*_test" domain present
    # (uci_test, opsd_test, opsd_raw_test, ...)
    ext = sorted({s for s in set(split.tolist()) if str(s).endswith("_test")})
    eval_domains = {"eulp_test": mask("test")}
    for e in ext:
        eval_domains[e] = mask(e)

    Xc = {a: client[a].to_numpy() for a in AREAS}
    Xcentral = central.to_numpy()

    seeds = cfg["models"]["seeds"]
    all_pred_rows, all_metric_rows, timings = [], [], []
    sev_rows = []                      # unseen-severity: ALL seeds x ALL configs (audit fix)
    splitnn_grad_report = {}
    # frozen stress (unseen-severity) features, if Stage 2 produced the stress arm
    sev_path = out / "data/client_stress_A1.parquet"
    stress = None
    if sev_path.exists():
        stress = {"cs": {a: pd.read_parquet(out / f"data/client_stress_{a}.parquet").to_numpy() for a in AREAS},
                  "ccen": pd.read_parquet(out / "data/central_stress.parquet").to_numpy(),
                  "meta": pd.read_parquet(out / "data/labels_stress.parquet")}
        stress["y"] = stress["meta"]["label"].to_numpy()
        stress["dom"] = stress["meta"]["load_source"].to_numpy()

    for seed in seeds:
        seed_everything(seed)
        mdir = out / f"models/seed{seed}"; mdir.mkdir(parents=True, exist_ok=True)
        man.note(f"=== seed {seed} ===")

        # ---- local RFs (per client) ----
        local_clf, local_cfg = {}, {}
        t0 = time.time()
        for a in AREAS:
            clf, info = models_rf.train_rf(Xc[a][tr], y[tr], Xc[a][va], y[va], cfg, seed)
            local_clf[a] = clf; local_cfg[a] = info
            joblib.dump(clf, mdir / f"local_rf_{a}.joblib")
        t_local = time.time() - t0

        # ---- centralized RF ----
        t0 = time.time()
        cen_clf, cen_info = models_rf.train_rf(Xcentral[tr], y[tr], Xcentral[va], y[va], cfg, seed)
        joblib.dump(cen_clf, mdir / "central_rf.joblib")
        t_cen = time.time() - t0

        # reliability weights from validation
        val_pred = {a: local_clf[a].predict(Xc[a][va]) for a in AREAS}
        r = fusion.reliability_weights(val_pred, y[va])
        write_json(mdir / "reliability_weights.json", {a: r[a].tolist() for a in AREAS})

        # conventional non-ML baseline: validation-selected anomaly threshold (binary only)
        def _nonml_score(mask):
            s = np.zeros(mask.sum())
            for a in AREAS:
                X = Xc[a][mask]
                s = np.maximum(s, np.abs(X[:, 4]) + np.abs(X[:, 0] - X[:, 6]))
            return s
        sv = _nonml_score(va); ybin_va = (y[va] != 0).astype(int)
        best_thr, best_f1 = 0.01, -1.0
        for thr in np.quantile(sv, np.linspace(0.5, 0.99, 20)):
            from sklearn.metrics import f1_score as _f1
            f1 = _f1(ybin_va, (sv >= thr).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_thr = f1, float(thr)
        write_json(mdir / "nonml_baseline.json",
                   {"anomaly_threshold": best_thr, "val_binary_f1": best_f1,
                    "rule": "max_a(|d_rep_v| + |rep_v - roll_mean_rep_v|) >= thr"})

        # export VALIDATION fused scores (full 7-vectors) for Stage 5 gate selection
        val_loc = {a: models_rf.proba_full(local_clf[a], Xc[a][va]) for a in AREAS}
        val_fused = fusion.fuse("weighted_soft", val_loc, r)
        vmeta = meta[va].reset_index(drop=True)
        vdf = vmeta[["episode_id", "time_index", "label", "cls_episode", "source_day"]].copy()
        for c in range(7):
            vdf[f"score_{c}"] = val_fused[:, c]
        vdf["seed"] = seed
        vdf.to_parquet(mdir / "validation_scores.parquet", index=False)

        # ---- SplitNN ----
        classes, counts = np.unique(y[tr], return_counts=True)
        cw = np.ones(7)
        for c, n in zip(classes, counts):
            cw[int(c)] = len(y[tr]) / (7 * n)
        t0 = time.time()
        snn = SplitNN(AREAS, cfg, seed=seed).fit(
            {a: Xc[a][tr] for a in AREAS}, y[tr],
            {a: Xc[a][va] for a in AREAS}, y[va], class_weight=cw)
        t_snn = time.time() - t0
        torch_sd = snn.state_dicts()
        import torch
        torch.save(torch_sd, mdir / "splitnn.pt")
        splitnn_grad_report[seed] = snn.grad_ok
        man.note(f"SplitNN best_epoch={snn.best_epoch} grad_ok={snn.grad_ok}")

        # size on disk
        sizes = {f"local_rf_{a}": (mdir / f"local_rf_{a}.joblib").stat().st_size for a in AREAS}
        sizes["central_rf"] = (mdir / "central_rf.joblib").stat().st_size
        sizes["splitnn"] = (mdir / "splitnn.pt").stat().st_size

        # ---- evaluate every config on every domain ----
        for dom, dm in eval_domains.items():
            if dm.sum() == 0:
                continue
            meta_d = meta[dm].reset_index(drop=True)
            yt = y[dm]
            # local RF probas on this domain
            loc_proba = {a: models_rf.proba_full(local_clf[a], Xc[a][dm]) for a in AREAS}

            cfg_proba = {}
            # local_only: individual + macro-average of per-client metrics
            for a in AREAS:
                m = metrics.detection_metrics(yt, loc_proba[a])
                ed = metrics.episode_detection(meta_d, loc_proba[a].argmax(1))
                all_metric_rows.append({"seed": seed, "config": f"local_{a}",
                                        "domain": dom, **_flat(m), **ed})
            # macro-average local (report)
            avg_local = {k: np.mean([all_metric_rows[-3+i][k] for i in range(3)])
                         for k in ("accuracy", "macro_f1", "balanced_accuracy")}
            all_metric_rows.append({"seed": seed, "config": "local_only",
                                    "domain": dom, **avg_local,
                                    "note": "macro-average of 3 local RFs"})

            cfg_proba["centralized_rf"] = models_rf.proba_full(cen_clf, Xcentral[dm])
            cfg_proba["uniform_soft"] = fusion.fuse("uniform_soft", loc_proba, r)
            cfg_proba["weighted_hard"] = fusion.fuse("weighted_hard", loc_proba, r)
            cfg_proba["weighted_soft"] = fusion.fuse("weighted_soft", loc_proba, r)
            cfg_proba["splitnn_avgpool"] = snn.predict_proba({a: Xc[a][dm] for a in AREAS})

            for cname, proba in cfg_proba.items():
                m = metrics.detection_metrics(yt, proba)
                ed = metrics.episode_detection(meta_d, proba.argmax(1))
                all_metric_rows.append({"seed": seed, "config": cname, "domain": dom,
                                        **_flat(m), **ed})
                # store predictions
                pr = meta_d[["episode_id", "time_index", "label", "cls_episode",
                             "load_source", "source_day"]].copy()
                pr["seed"] = seed; pr["config"] = cname; pr["domain"] = dom
                pr["pred"] = proba.argmax(1)
                pr["p_attack"] = proba[:, 1:].sum(1)
                all_pred_rows.append(pr)

            # conventional non-ML baseline (binary only)
            from sklearn.metrics import f1_score as _f1b
            s_dom = _nonml_score(dm); ybin = (yt != 0).astype(int)
            bpred = (s_dom >= best_thr).astype(int)
            all_metric_rows.append({"seed": seed, "config": "nonml_baseline", "domain": dom,
                "binary_f1": float(_f1b(ybin, bpred, zero_division=0)),
                "binary_accuracy": float((bpred == ybin).mean()),
                "binary_false_alarm": float(((bpred == 1) & (ybin == 0)).sum() / max(1, (ybin == 0).sum())),
                "binary_miss_rate": float(((bpred == 0) & (ybin == 1)).sum() / max(1, (ybin == 1).sum())),
                "note": "binary-only conventional baseline (validation-selected threshold)"})

        # timing + latency for ALL model configurations (measured on eulp test)
        dm = eval_domains["eulp_test"]
        for a in AREAS:
            local_clf[a].n_jobs = 1
        cen_clf.n_jobs = 1
        def _fusion_pipeline():   # 3 local predicts + weighted-soft fusion (serial)
            lp = {a: models_rf.proba_full(local_clf[a], Xc[a][dm][:1]) for a in AREAS}
            fusion.fuse("weighted_soft", lp, r)
        timings.append({"seed": seed, "train_time_local_s": t_local,
                        "train_time_central_s": t_cen, "train_time_splitnn_s": t_snn,
                        "model_size_bytes": sizes,
                        "latency_local_single_rf": latency_ms(
                            lambda: models_rf.proba_full(local_clf["A1"], Xc["A1"][dm][:1])),
                        "latency_fusion_pipeline_serial": latency_ms(_fusion_pipeline),
                        "latency_centralized": latency_ms(
                            lambda: cen_clf.predict(Xcentral[dm][:1])),
                        "latency_splitnn": latency_ms(
                            lambda: snn.predict_proba({a: Xc[a][dm][:1] for a in AREAS}))})
        write_json(mdir / "model_config.json",
                   {"local": local_cfg, "central": cen_info,
                    "splitnn_best_epoch": snn.best_epoch, "sizes": sizes})

        # ---- unseen-severity (E3) for THIS seed, ALL configs, ALL domains ----
        if stress is not None:
            cs, ccen, ys, dom_s = stress["cs"], stress["ccen"], stress["y"], stress["dom"]
            for dom in sorted(set(dom_s.tolist())):
                md = dom_s == dom
                if md.sum() == 0:
                    continue
                locp = {a: models_rf.proba_full(local_clf[a], cs[a][md]) for a in AREAS}
                config_probas = {
                    "centralized_rf": models_rf.proba_full(cen_clf, ccen[md]),
                    "uniform_soft": fusion.fuse("uniform_soft", locp, r),
                    "weighted_hard": fusion.fuse("weighted_hard", locp, r),
                    "weighted_soft": fusion.fuse("weighted_soft", locp, r),
                    "splitnn_avgpool": snn.predict_proba({a: cs[a][md] for a in AREAS})}
                # local_only = macro-average of the three per-client RFs
                loc_mf1 = np.mean([metrics.detection_metrics(ys[md], locp[a])["macro_f1"] for a in AREAS])
                sev_rows.append({"seed": seed, "domain": f"{dom}_stress", "config": "local_only",
                                 "macro_f1": float(loc_mf1)})
                for cname, proba in config_probas.items():
                    mm = metrics.detection_metrics(ys[md], proba)
                    sev_rows.append({"seed": seed, "domain": f"{dom}_stress", "config": cname,
                                     "macro_f1": mm["macro_f1"], "balanced_accuracy": mm["balanced_accuracy"],
                                     "binary_false_alarm": mm["binary_false_alarm"]})

    # ---- persist predictions + metrics ----
    preds = pd.concat(all_pred_rows, ignore_index=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out / "predictions/all_predictions.parquet", index=False)
    mdf = pd.DataFrame(all_metric_rows)
    mdf.to_csv(out / "predictions/all_metrics.csv", index=False)

    # aggregate cross-domain detection table (mean +/- std over seeds)
    core = mdf[mdf.config.isin(["local_only", "centralized_rf", "uniform_soft",
                                "weighted_hard", "weighted_soft", "splitnn_avgpool"])]
    agg = core.groupby(["config", "domain"]).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        bal_acc_mean=("balanced_accuracy", "mean"),
        binary_fa_mean=("binary_false_alarm", "mean"),
        binary_miss_mean=("binary_miss_rate", "mean"),
        ep_det_rate_mean=("episode_detection_rate", "mean"),
        det_delay_mean=("mean_detection_delay_min", "mean"),
    ).reset_index()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    agg.to_csv(out / "tables/cross_domain_detection.csv", index=False)

    # source-day-grouped uncertainty (independent unit = source day), proposed model
    from sklearn.metrics import f1_score as _f1g
    gu_rows = []
    ws = preds[preds.config == "weighted_soft"]
    for (dom, sd, seed), g in ws.groupby(["domain", "source_day", "seed"]):
        gu_rows.append({"domain": dom, "source_day": sd, "seed": seed,
                        "macro_f1": float(_f1g(g["label"], g["pred"],
                                               labels=list(range(7)), average="macro", zero_division=0))})
    gu = pd.DataFrame(gu_rows)
    if len(gu):
        gu.groupby("domain")["macro_f1"].agg(["mean", "std", "count"]).reset_index().to_csv(
            out / "tables/day_grouped_uncertainty.csv", index=False)

    # unseen-severity (E3): aggregate ALL seeds x ALL configs (mean +/- std over seeds)
    if sev_rows:
        sdf = pd.DataFrame(sev_rows)
        sdf.to_csv(out / "tables/cross_severity_by_seed.csv", index=False)
        sdf.groupby(["domain", "config"])["macro_f1"].agg(["mean", "std", "count"]).reset_index().to_csv(
            out / "tables/cross_severity.csv", index=False)
        man.note(f"unseen-severity: {len(sdf)} rows over {sdf.seed.nunique()} seeds x {sdf.config.nunique()} configs")
    else:
        man.note("unseen-severity stress features absent (Stage 2 stress arm not run)")

    # ---- source-day-grouped BOOTSTRAP CIs (independent unit = source day) ----
    # resample source days with replacement (2000 replicates), recompute pooled
    # macro-F1 per (config, domain). This is the honest uncertainty: episodes from
    # one day are correlated, so the day is the resampling unit.
    from sklearn.metrics import f1_score as _f1b2
    B = cfg.get("bootstrap_replicates", 2000)
    rng = np.random.default_rng(20260101)
    boot_rows = []
    for (cname, dom), g in preds.groupby(["config", "domain"]):
        # pool across seeds by averaging per (episode,time) is unnecessary for macro-F1;
        # use seed-pooled predictions grouped by source day
        days = g["source_day"].to_numpy()
        uniq = np.unique(days)
        if len(uniq) < 2:
            continue
        by_day = {d: g[g.source_day == d] for d in uniq}
        stats = []
        for _ in range(B):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            sub = pd.concat([by_day[d] for d in pick], ignore_index=True)
            stats.append(_f1b2(sub["label"], sub["pred"], labels=list(range(7)),
                               average="macro", zero_division=0))
        lo, md_, hi = np.percentile(stats, [2.5, 50, 97.5])
        boot_rows.append({"config": cname, "domain": dom, "n_source_days": int(len(uniq)),
                          "macro_f1_median": float(md_), "ci95_lo": float(lo), "ci95_hi": float(hi),
                          "bootstrap_replicates": B})
    if boot_rows:
        pd.DataFrame(boot_rows).to_csv(out / "tables/cross_domain_bootstrap_ci.csv", index=False)
        man.note(f"grouped bootstrap CIs: {len(boot_rows)} (config,domain) cells x {B} replicates")

    # ---- binary PR-AUC + calibration (reliability) per (config, domain) ----
    from sklearn.metrics import average_precision_score
    cal_rows = []
    for (cname, dom), g in preds.groupby(["config", "domain"]):
        ybin = (g["label"].to_numpy() != 0).astype(int)
        p = g["p_attack"].to_numpy()
        if ybin.sum() == 0 or ybin.sum() == len(ybin):
            pr_auc = None
        else:
            pr_auc = float(average_precision_score(ybin, p))
        # 10-bin reliability: mean predicted vs empirical positive rate -> ECE
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        ece = 0.0
        for b in range(10):
            mb = idx == b
            if mb.any():
                ece += (mb.sum() / len(p)) * abs(p[mb].mean() - ybin[mb].mean())
        cal_rows.append({"config": cname, "domain": dom, "binary_pr_auc": pr_auc,
                         "expected_calibration_error": float(ece), "n": int(len(p)),
                         "positive_rate": float(ybin.mean())})
    pd.DataFrame(cal_rows).to_csv(out / "tables/binary_pr_calibration.csv", index=False)
    man.note(f"PR-AUC + calibration: {len(cal_rows)} (config,domain) cells")
    write_json(out / "tables/gate_thresholds_validation.json",
               {"note": "fixed-gate value is a predeclared ablation; the optimized gate is "
                        "selected in Stage 5 by closed-loop validation screening (see "
                        "mitigation/selected_gate.json and tables/gate_closed_loop_shortlist.csv)",
                "fixed_aggregate_anomaly_threshold": cfg["rams"]["confidence_threshold"],
                "fixed_persistence": cfg["rams"]["persistence"],
                "nonml_binary_threshold_source": "validation-selected (models/seed*/nonml_baseline.json)"})

    # percentage-point change vs EULP held-out, per config
    rows = []
    for cname in agg.config.unique():
        base = agg[(agg.config == cname) & (agg.domain == "eulp_test")]
        if base.empty:
            continue
        b = float(base.macro_f1_mean.iloc[0])
        for dom in [e for e in eval_domains if e != "eulp_test"]:
            d = agg[(agg.config == cname) & (agg.domain == dom)]
            if not d.empty:
                rows.append({"config": cname, "domain": dom,
                             "macro_f1": float(d.macro_f1_mean.iloc[0]),
                             "eulp_macro_f1": b,
                             "delta_pp": round(100 * (float(d.macro_f1_mean.iloc[0]) - b), 2)})
    pd.DataFrame(rows).to_csv(out / "tables/cross_domain_generalization.csv", index=False)

    write_json(out / "models/timings.json", timings)
    write_json(out / "models/splitnn_gradient_check.json",
               {str(k): v for k, v in splitnn_grad_report.items()})
    for nm, p in [("all_predictions", out / "predictions/all_predictions.parquet"),
                  ("all_metrics", out / "predictions/all_metrics.csv"),
                  ("cross_domain_detection", out / "tables/cross_domain_detection.csv")]:
        man.add_output(nm, p)

    man.finish("complete")
    print("\nSTAGE 4 cross-domain detection (macro-F1 mean over seeds):")
    piv = agg.pivot(index="config", columns="domain", values="macro_f1_mean")
    print(piv.round(3).to_string())


def _flat(m: dict) -> dict:
    keep = {k: v for k, v in m.items()
            if k not in ("per_class_recall", "per_class_precision", "class_support",
                         "confusion_matrix")}
    return keep


if __name__ == "__main__":
    main()
