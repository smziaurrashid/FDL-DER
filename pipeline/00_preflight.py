#!/usr/bin/env python3
"""Stage 0 - automated acquisition + preflight for all three load-source families.

Attempts the REAL acquisition (anonymous S3 for EULP, ZIP for UCI, CSV for OPSD)
and records the exact outcome/blocker for each. Behaviour by data_mode:

  real            : any failed/unverified source -> FAIL CLOSED (exit 2). No
                    synthetic substitution; the multi-dataset release is blocked.
  synthetic_smoke : the real attempt is still made and its precise blocker is
                    recorded, then a clearly-labeled NON-PUBLICATION synthetic
                    domain is generated so downstream stages can run end-to-end.

Writes: data/raw/profile_sources.json, data/processed/<domain>/load_profiles_15min.parquet,
manifests/profile_groups.csv, profile_day_roles.csv, profile_normalization.json,
profile_quality_report.json, and the acquisition log.
"""
from __future__ import annotations
import sys, json, csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.provenance import load_config, RunManifest, write_json, sha256_file
from src import acquire, loads


def try_real(cfg, raw_dir, man):
    outcomes = {}
    attempts = {"eulp": acquire.acquire_eulp, "uci": acquire.acquire_uci,
                "opsd": acquire.acquire_opsd}
    for dom, fn in attempts.items():
        try:
            res = fn(cfg, raw_dir) if dom != "eulp" else fn(cfg, raw_dir)
            outcomes[dom] = {"status": "downloaded", "detail": res}
            man.note(f"{dom}: real acquisition succeeded")
        except acquire.DataUnavailable as e:
            outcomes[dom] = {"status": "blocked", "blocker": str(e)}
            man.note(f"{dom}: BLOCKED -> {e}")
        except Exception as e:  # pragma: no cover
            outcomes[dom] = {"status": "error", "blocker": f"{type(e).__name__}: {e}"}
            man.note(f"{dom}: ERROR -> {type(e).__name__}: {e}")
    # opsd_raw is the SAME upstream OPSD file, evaluated uncapped (raw stress arm)
    if "opsd_raw" in cfg["load"]["domains"] and "opsd" in outcomes:
        outcomes["opsd_raw"] = dict(outcomes["opsd"], note="raw (uncapped) arm of OPSD; same upstream file")
    return outcomes


def main():
    cfg = load_config()
    man = RunManifest("00_preflight", cfg)
    root = Path(cfg["_root"])
    raw_dir = root / cfg["paths"]["raw"]
    proc = root / cfg["paths"]["processed"]
    man_dir = root / cfg["paths"]["manifests"]

    man.note(f"data_mode={cfg['data_mode']} run_profile={cfg['run_profile']}")
    outcomes = try_real(cfg, raw_dir, man)

    # Real data may be present as UPLOADED files (not only network downloads).
    # Availability is decided per-domain AFTER building (dd.nonpublication); the
    # fail-closed check for real mode is applied after the build loop below.
    group_rows, role_rows, norm = [], [], {}
    qc = {}
    sources_json = {"data_mode": cfg["data_mode"], "nonpublication": None,
                    "real_acquisition_outcomes": outcomes, "domains": {}}

    for dom in cfg["load"]["domains"]:
        dd = loads.build_domain(dom, cfg)
        # persist canonical 15-min table
        dptr = proc / dom
        dptr.mkdir(parents=True, exist_ok=True)
        pq = dptr / "load_profiles_15min.parquet"
        dd.table.to_parquet(pq, index=False)
        csv_s = dptr / "load_profiles_15min.csv"
        dd.table.to_csv(csv_s, index=False)
        man.add_output(f"{dom}_15min", pq, rows=len(dd.table))

        # groups & roles & normalization manifests
        for _, r in dd.groups.iterrows():
            group_rows.append(dict(r))
        for role, days in dd.role_days.items():
            for d in days:
                role_rows.append({"load_source": dom, "day_role": role, "source_day": d})
        norm[dom] = {area: float(dd.table[(dd.table.area == area)]["ref_scale"].iloc[0])
                     for area in loads.AREAS}
        qc[dom] = {
            "rows": int(len(dd.table)),
            "days": int(dd.table.source_day.nunique()),
            "areas": sorted(dd.table.area.unique().tolist()),
            "intervals_per_day": int(dd.table.groupby("source_day").size().iloc[0] / 3),
            "negative_values": int((dd.table.agg_kw < 0).sum()),
            "nonfinite_values": int((~dd.table.agg_kw.apply(lambda x: x == x)).sum()),
            "min_kw": float(dd.table.agg_kw.min()),
            "max_kw": float(dd.table.agg_kw.max()),
        }
        sources_json["domains"][dom] = {
            "canonical_15min_csv": str(csv_s.relative_to(root)),
            "canonical_15min_parquet": str(pq.relative_to(root)),
            "sha256": sha256_file(pq),
            "role_days": dd.role_days,
            "nonpublication_synthetic": dd.nonpublication,
            "source_provenance": outcomes[dom],
        }

    synthetic_domains = [d for d, v in sources_json["domains"].items()
                         if v["nonpublication_synthetic"]]
    nonpub = bool(synthetic_domains)
    sources_json["nonpublication"] = nonpub
    sources_json["synthetic_domains"] = synthetic_domains
    sources_json["real_domains"] = [d for d in cfg["load"]["domains"] if d not in synthetic_domains]
    if cfg["data_mode"] == "real" and synthetic_domains:
        sources_json["status"] = "BLOCKED"
        write_json(raw_dir / "profile_sources.json", sources_json)
        man.note(f"REAL mode but these domains could not be made real: {synthetic_domains}")
        man.finish("blocked")
        print("STAGE 0 BLOCKED (real mode): synthetic domains ->", synthetic_domains)
        sys.exit(2)

    write_json(raw_dir / "profile_sources.json", sources_json)
    man.add_output("profile_sources", raw_dir / "profile_sources.json")

    import pandas as pd
    pd.DataFrame(group_rows).to_csv(man_dir / "profile_groups.csv", index=False)
    pd.DataFrame(role_rows).to_csv(man_dir / "profile_day_roles.csv", index=False)
    write_json(man_dir / "profile_normalization.json", norm)
    write_json(man_dir / "profile_quality_report.json", qc)
    for nm in ["profile_groups.csv", "profile_day_roles.csv",
               "profile_normalization.json", "profile_quality_report.json"]:
        man.add_output(nm, man_dir / nm)

    man.finish("complete" if not nonpub else "complete_nonpublication")
    print("\nSTAGE 0 summary:")
    for d in cfg["load"]["domains"]:
        tag = "REAL" if d in sources_json["real_domains"] else "SYNTH(nonpub)"
        net = outcomes[d]["status"]
        print(f"  {d:5s}: source={tag:13s} net_download={net:10s} rows={qc[d]['rows']} days={qc[d]['days']}")
    if nonpub:
        print("  NOTE: NON-PUBLICATION — one or more domains fell back to synthetic.")
    else:
        print("  All domains REAL -> publication-grade inputs.")


if __name__ == "__main__":
    main()
