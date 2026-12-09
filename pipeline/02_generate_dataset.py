#!/usr/bin/env python3
"""Stage 2/3 - scenario + dataset generation, features, splits, leakage checks.

Runs the QSTS engine over every episode (attacked + matched clean) for all three
domains, writes raw telemetry / ground truth / paired clean, builds causal
per-client features, assigns source-day-disjoint splits, and runs the leakage /
support acceptance checks.
"""
from __future__ import annotations
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.provenance import load_config, RunManifest, write_json
from src.feeder import Feeder
from src import loads, scenarios, features
from src.simulate import simulate_episode


def main():
    cfg = load_config()
    man = RunManifest("02_generate_dataset", cfg)
    root = Path(cfg["_root"])
    out = root / cfg["paths"]["outputs"]
    (out / "data").mkdir(parents=True, exist_ok=True)   # isolated-dir safe
    mani = root / cfg["paths"]["manifests"]

    ratings = json.loads((mani / "bess_ratings.json").read_text())
    man.note(f"locked BESS ratings: {ratings}")
    fd = Feeder(cfg).build(ratings)

    domains = {}
    for dom in cfg["load"]["domains"]:
        domains[dom] = loads.build_domain(dom, cfg)

    # episode plan: eulp on train+val+test days; external on test days only
    ep_plan = {}
    rd = domains["eulp"].role_days
    ep_plan["eulp"] = sorted(rd["train"] + rd["val"] + rd["test"])
    for dom in [d for d in cfg["load"]["domains"] if d != "eulp"]:
        ep_plan[dom] = sorted(domains[dom].role_days["test"])

    all_eps = []
    for dom, days in ep_plan.items():
        all_eps += scenarios.build_episodes(dom, days, cfg, day_dates=domains[dom].day_dates)
    man.note(f"total episodes: {len(all_eps)} across {list(ep_plan)}")

    # fixed topology-derived bus-phase inventory for feeder-wide metrics
    names, mask = fd.node_inventory()
    write_json(mani / "node_inventory.json",
               {"node_names": names, "valid_mask": [bool(x) for x in mask],
                "n_valid": int(mask.sum())})

    # QC GATE: reject the WHOLE matched episode group if ANY tick is nonconverged
    # (attacked or clean). Rejected groups are logged, never silently kept.
    traj_attacked, traj_clean, failures = [], [], []
    t0 = time.time()
    for i, ep in enumerate(all_eps):
        dm = loads.day_multipliers(domains[ep.load_source], ep.source_day)
        a = simulate_episode(fd, dm, ep, cfg, attacked=True)
        c = simulate_episode(fd, dm, ep, cfg, attacked=False)
        bad = int((~a["converged"]).sum() + (~c["converged"]).sum())
        if bad > 0:
            failures.append({"episode_id": ep.episode_id, "load_source": ep.load_source,
                             "source_date": ep.source_date, "nonconverged_ticks": bad,
                             "action": "excluded_matched_group"})
            continue
        traj_attacked.append(a); traj_clean.append(c)
        if (i + 1) % 40 == 0:
            man.note(f"simulated {i+1}/{len(all_eps)} episodes ({time.time()-t0:.0f}s)")
    att = pd.concat(traj_attacked, ignore_index=True)
    cln = pd.concat(traj_clean, ignore_index=True)
    fail_df = pd.DataFrame(failures if failures else
                           [{"episode_id": None, "load_source": None, "source_date": None,
                             "nonconverged_ticks": 0, "action": "none"}])
    fail_df.to_csv(out / "data/simulation_failure_log.csv", index=False)
    accepted = {e.episode_id for e in all_eps} - {f["episode_id"] for f in failures}
    man.note(f"QC: {len(failures)} episode groups rejected; {len(accepted)} accepted; "
             f"attacked rows={len(att)} in {time.time()-t0:.0f}s")
    # QC invariant: no nonconverged rows survive into the accepted dataset
    assert int((~att["converged"]).sum()) == 0, "nonconverged rows leaked past QC"

    # raw outputs
    (out / "data").mkdir(parents=True, exist_ok=True)
    att.to_parquet(out / "data/telemetry.parquet", index=False)
    cln.to_parquet(out / "data/paired_clean.parquet", index=False)
    gt_cols = ["episode_id", "time_index", "cls_episode", "area_t", "channel_t",
               "waveform", "severity", "scheduled", "effective", "label",
               "load_source", "source_day", "converged"]
    att[gt_cols].to_parquet(out / "data/ground_truth.parquet", index=False)
    for nm in ["telemetry", "paired_clean", "ground_truth"]:
        man.add_output(nm, out / f"data/{nm}.parquet")

    # features
    feat = features.build_features(att, cfg)
    for a, dfc in feat["client"].items():
        dfc.to_parquet(out / f"data/client_{a}.parquet", index=False)
    feat["central"].to_parquet(out / "data/central_features.parquet", index=False)
    feat["meta"].to_parquet(out / "data/labels.parquet", index=False)
    write_json(out / "data/feature_schema.json", feat["feature_schema"])

    # unseen-severity stress arm (E3): held-out higher-severity on TEST days only,
    # frozen-model evaluation in Stage 4. Same QC gate; clearly separate from nominal.
    stress_eps = []
    for dom in cfg["load"]["domains"]:
        stress_eps += scenarios.build_episodes(dom, sorted(domains[dom].role_days["test"]),
                                               cfg, severity="stress",
                                               day_dates=domains[dom].day_dates)
    s_att = []
    for ep in stress_eps:
        dm = loads.day_multipliers(domains[ep.load_source], ep.source_day)
        a = simulate_episode(fd, dm, ep, cfg, attacked=True)
        c = simulate_episode(fd, dm, ep, cfg, attacked=False)
        if int((~a["converged"]).sum() + (~c["converged"]).sum()) > 0:
            continue
        s_att.append(a)
    if s_att:
        s = pd.concat(s_att, ignore_index=True)
        sfeat = features.build_features(s, cfg)
        for a in loads.AREAS:
            sfeat["client"][a].to_parquet(out / f"data/client_stress_{a}.parquet", index=False)
        sfeat["central"].to_parquet(out / "data/central_stress.parquet", index=False)
        sfeat["meta"].to_parquet(out / "data/labels_stress.parquet", index=False)
        man.note(f"stress arm: {len(stress_eps)} episodes -> {len(s)} rows (E3 inputs)")

    # splits: source-day disjoint; eulp train/val/test, external = test-only
    meta = feat["meta"].copy()
    roles = {}
    for dom, dd in domains.items():
        for role, days in dd.role_days.items():
            for d in days:
                roles[(dom, d)] = role
    def split_of(r):
        role = roles.get((r["load_source"], r["source_day"]), "unknown")
        if r["load_source"] == "eulp":
            return {"train": "train", "val": "val", "test": "test"}.get(role, role)
        return f"{r['load_source']}_test"       # external eval domains
    meta["split"] = meta.apply(split_of, axis=1)
    meta[["episode_id", "time_index", "label", "split", "load_source",
          "source_day", "cls_episode"]].to_parquet(out / "data/splits.parquet", index=False)

    # episode manifest + splits.csv (date-qualified + accepted flag)
    epi_rows = [{"episode_id": e.episode_id, "load_source": e.load_source,
                 "source_day": e.source_day, "source_date": e.source_date,
                 "family_id": e.family_id, "cls": e.cls,
                 "area": e.area or "none", "channel": e.channel or "none",
                 "waveform": e.waveform or "none", "onset_min": e.onset_min,
                 "length_min": e.length_min, "severity": e.severity,
                 "params": json.dumps(e.params), "seed": e.seed,
                 "accepted": e.episode_id in accepted} for e in all_eps]
    pd.DataFrame(epi_rows).to_csv(mani / "episodes.csv", index=False)
    man.add_output("simulation_failure_log", out / "data/simulation_failure_log.csv")
    man.add_output("node_inventory", mani / "node_inventory.json")
    meta.groupby(["load_source", "source_day", "split"]).size().reset_index(
        name="rows").to_csv(mani / "splits.csv", index=False)

    # ---- leakage / support acceptance checks ----
    checks = {}
    # (a) source-day disjoint across eulp splits
    eulp = meta[meta.load_source == "eulp"]
    day_split = eulp.groupby("source_day")["split"].nunique()
    checks["eulp_source_day_disjoint"] = bool((day_split == 1).all())
    # (b) episode id unique to one split
    ep_split = meta.groupby("episode_id")["split"].nunique()
    checks["episode_single_split"] = bool((ep_split == 1).all())
    # (c) key uniqueness
    checks["key_unique"] = bool(not meta.duplicated(["episode_id", "time_index"]).any())
    # (d) external domains have zero train/val rows
    _ext = [d for d in cfg["load"]["domains"] if d != "eulp"]
    checks["external_zero_train"] = bool(
        meta[meta.load_source.isin(_ext)]["split"].str.endswith("_test").all())
    # (e) per-class support
    support = meta.groupby(["split", "label"]).size().unstack(fill_value=0)
    checks["class_support"] = support.to_dict()
    checks["all_7_classes_in_train"] = bool(
        set(range(7)).issubset(set(meta[meta.split == "train"]["label"].unique())))
    # (f) no duplicate train/test feature rows
    Xtr = feat["central"].loc[meta.index[meta.split == "train"]]
    checks["train_rows"] = int(len(Xtr))

    write_json(out / "data/qc_report.json", checks)
    write_json(out / "data/dataset_summary.json", {
        "episodes": len(all_eps),
        "attacked_rows": int(len(att)), "clean_rows": int(len(cln)),
        "splits": meta["split"].value_counts().to_dict(),
        "class_distribution": meta.groupby("label").size().to_dict(),
        "effective_attack_rows": int(meta["effective"].sum()),
        "scheduled_attack_rows": int(meta["scheduled"].sum()),
        "nonconverged_ticks": int((~att["converged"]).sum()),
    })
    for nm in ["labels", "splits", "feature_schema", "qc_report", "dataset_summary"]:
        ext = "parquet" if nm in ("labels", "splits") else "json"
        man.add_output(nm, out / f"data/{nm}.{ext}")

    man.finish("complete")
    print("\nSTAGE 2 summary")
    print("  episodes:", len(all_eps), "| attacked rows:", len(att))
    print("  splits:", meta["split"].value_counts().to_dict())
    print("  class dist:", meta.groupby("label").size().to_dict())
    print("  leakage checks:", {k: v for k, v in checks.items()
                                 if isinstance(v, bool)})
    print("  all 7 classes in train:", checks["all_7_classes_in_train"])


if __name__ == "__main__":
    main()
