"""Real-data parsers (v4.2) for EULP, UCI, OPSD.

Corrections vs v4:
  - EULP area mapping: A1 = single-family detached; A2 = medium office;
    A3 = 0.5*(multifamily/mu_mf) + 0.5*(retail/mu_retail), with component means
    mu_* from EULP TRAIN days only (no full-series/val/test normalization).
  - Seasonal, deterministic date selection (src.dates) with old-v4 test dates
    excluded from fresh selection.
Each returns the common canonical DomainData (via loads.assemble).
"""
from __future__ import annotations
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

from .loads import AREAS, N15, assemble
from . import dates as dsel


def _upstream(cfg, domain) -> Path:
    return Path(cfg["_root"]) / cfg["paths"]["raw"] / "upstream" / domain


def _counts(cfg, domain):
    sp = cfg["splits"][cfg["run_profile"]]
    if domain == "eulp":
        d = sp["eulp_days"]
        return {"train": d["train"], "val": d["val"], "test": d["test"]}
    return {"reference": sp["external_ref_days"], "test": sp["external_test_days"]}


def try_load_real(source: str, cfg: dict):
    up = _upstream(cfg, source)
    if source == "uci" and (up / "LD2011_2014.txt").exists():
        return load_real_uci(cfg, up / "LD2011_2014.txt")
    if source in ("opsd", "opsd_raw"):
        csv = _upstream(cfg, "opsd") / "opsd_household_data_15min_singleindex.csv"
        if csv.exists():
            return load_real_opsd(cfg, csv, arm=("raw" if source == "opsd_raw" else "bounded"))
    if source == "eulp":
        comp = {}
        for p in sorted(up.glob("*.csv")):
            n = p.name.lower()
            if "single-family_detached" in n or "single_family_detached" in n:
                comp["detached"] = p
            elif "multi-family" in n or "multifamily" in n:
                comp["multifamily"] = p
            elif "mediumoffice" in n or "medium_office" in n:
                comp["mediumoffice"] = p
            elif "retail" in n:
                comp["retail"] = p
        if all(k in comp for k in ("detached", "multifamily", "mediumoffice", "retail")):
            return load_real_eulp(cfg, comp)
    return None


# ---------------------------------------------------------------------------
# UCI
# ---------------------------------------------------------------------------
def load_real_uci(cfg, path: Path):
    counts = _counts(cfg, "uci")
    cpa = cfg["splits"][cfg["run_profile"]]["consumers_per_area"]
    dst = [pd.Timestamp(d) for d in cfg["acquire"]["uci"]["dst_exclude"]]

    parts = []
    for ch in pd.read_csv(path, sep=";", decimal=",", index_col=0,
                          parse_dates=True, chunksize=40000):
        ch = ch[ch.index.year == 2014]
        if len(ch):
            parts.append(ch)
    df = pd.concat(parts).sort_index().astype(float)
    df = df[~df.index.normalize().isin(dst)]
    norm = df.index.normalize()
    counts_by_day = pd.Series(1, index=df.index).groupby(norm).size()
    full_days = sorted(counts_by_day[counts_by_day == N15].index)
    role_days, day_dates, meta = dsel.select_roles("uci", full_days, counts, cfg)

    ref_idx = role_days["reference"]
    ref_dates = [day_dates[i] for i in ref_idx]
    refdf = df[df.index.normalize().isin([pd.Timestamp(d) for d in ref_dates])]
    elig = [c for c in df.columns
            if np.all(np.isfinite(refdf[c].to_numpy())) and refdf[c].mean() > 0
            and (refdf[c] > 0).mean() > 0.5 and (refdf[c] >= 0).all()]
    elig = sorted(elig)
    if len(elig) < cpa * 3:
        raise RuntimeError(f"UCI: {len(elig)} eligible consumers, need {cpa*3}")
    rng = np.random.default_rng(2026)
    pick = list(rng.choice(np.array(elig), size=cpa * 3, replace=False))
    assign, groups = {}, []
    for ai, area in enumerate(AREAS):
        members = pick[ai * cpa:(ai + 1) * cpa]
        assign[area] = members
        for mb in members:
            groups.append({"load_source": "uci", "area": area, "group_member_id": str(mb),
                           "ref_mean_kw": round(float(refdf[mb].mean()), 3)})
    day_area_kw = {}
    for i, date in day_dates.items():
        dd = df[df.index.normalize() == date].sort_index()
        day_area_kw[i] = {a: dd[assign[a]].sum(axis=1).to_numpy()[:N15] for a in AREAS}
    dd_obj = assemble("uci", day_area_kw, day_dates, role_days, pd.DataFrame(groups),
                      nonpublication=False)
    dd_obj.selection_meta = meta
    return dd_obj


# ---------------------------------------------------------------------------
# OPSD
# ---------------------------------------------------------------------------
def load_real_opsd(cfg, path: Path, arm: str = "bounded"):
    counts = _counts(cfg, "opsd")
    src_label = "opsd_raw" if arm == "raw" else "opsd"
    header = pd.read_csv(path, nrows=0).columns.tolist()
    gi = [c for c in header if c.endswith("_grid_import")]
    df = pd.read_csv(path, usecols=["utc_timestamp"] + gi, parse_dates=["utc_timestamp"])
    df = df.set_index("utc_timestamp").sort_index()
    kw = {}
    for f in gi:
        d = df[f].diff(); v = d * 4.0; v[d < 0] = np.nan; kw[f] = v
    kwdf = pd.DataFrame(kw)
    day = kwdf.index.normalize()
    full = {f: set(kwdf[f].groupby(day).apply(lambda x: int(x.notna().sum()))
                   .pipe(lambda s: s[s == N15]).index) for f in gi}
    best, best_common = None, set()
    for combo in itertools.combinations(sorted(gi), 3):
        inter = set.intersection(*(full[f] for f in combo))
        if len(inter) > len(best_common):
            best, best_common = combo, inter
    if best is None or len(best_common) < sum(counts.values()):
        raise RuntimeError(f"OPSD: no 3 feeds share >= {sum(counts.values())} full days "
                           f"(best {len(best_common)})")
    common_days = sorted(best_common)
    role_days, day_dates, meta = dsel.select_roles("opsd", common_days, counts, cfg)
    chosen = sorted(best)
    assign = {area: chosen[i] for i, area in enumerate(AREAS)}
    groups = [{"load_source": src_label, "area": a, "group_member_id": assign[a], "site": assign[a]}
              for a in AREAS]
    day_area_kw = {}
    for i, date in day_dates.items():
        dd = kwdf[kwdf.index.normalize() == date].sort_index()
        day_area_kw[i] = {a: dd[assign[a]].to_numpy()[:N15] for a in AREAS}
    dd_obj = assemble(src_label, day_area_kw, day_dates, role_days, pd.DataFrame(groups),
                      nonpublication=False)
    dd_obj.selection_meta = meta
    # Physically-screened benchmark: cap normalized multipliers at a PREDECLARED
    # feasibility factor (from EULP training envelope). The raw stress arm
    # (arm="raw") keeps NO cap: same OPSD partition, uncapped, for a controlled
    # bounded-vs-raw comparison.
    pp = cfg.get("opsd_preprocess", {})
    cap = pp.get("screen_cap_multiplier", 3.0)
    is_raw = (arm == "raw")
    before = dd_obj.table["multiplier"].quantile([0.5, 0.9, 0.99, 1.0]).to_dict()
    screen_report = {"arm": arm, "raw_stress": is_raw,
                     "cap_multiplier": cap,
                     "before_quantiles": {str(k): float(v) for k, v in before.items()},
                     "chosen_feeds": list(chosen),
                     "interpolation_flags": "per-value interpolation flags not present in the "
                                            "15-min singleindex CSV; full-coverage UTC days only "
                                            "used; provider gap-filling disclosed as a limitation"}
    if not is_raw:
        dd_obj.table["qc_flag"] = dd_obj.table["multiplier"].gt(cap).map(
            {True: "screened_capped", False: "ok"})
        dd_obj.table["multiplier"] = dd_obj.table["multiplier"].clip(upper=cap)
    after = dd_obj.table["multiplier"].quantile([0.5, 0.9, 0.99, 1.0]).to_dict()
    screen_report["after_quantiles"] = {str(k): float(v) for k, v in after.items()}
    dd_obj.screen_report = screen_report
    return dd_obj


# ---------------------------------------------------------------------------
# EULP (4-component, train-only normalization)
# ---------------------------------------------------------------------------
def _eulp_total_kw(csv: Path) -> pd.Series:
    head = pd.read_csv(csv, nrows=0).columns.tolist()
    tcol = "timestamp" if "timestamp" in head else next(c for c in head if "time" in c.lower())
    ecols = [c for c in head if "electricity" in c.lower() and "total" in c.lower()
             and "energy_consumption" in c.lower() and "emission" not in c.lower()]
    if not ecols:
        raise RuntimeError(f"EULP {csv.name}: no total-electricity energy_consumption column")
    df = pd.read_csv(csv, usecols=[tcol, ecols[0]])
    df[tcol] = pd.to_datetime(df[tcol], errors="coerce") - pd.Timedelta(minutes=15)  # end->start
    df = df.dropna(subset=[tcol]).set_index(tcol).sort_index()
    return df[ecols[0]].astype(float) * 4.0   # kWh/15min -> mean kW


def load_real_eulp(cfg, comp: dict):
    counts = _counts(cfg, "eulp")
    series = {k: _eulp_total_kw(p) for k, p in comp.items()}
    idx = series["detached"].index
    for k in series:
        idx = idx.intersection(series[k].index)
    series = {k: s.reindex(idx) for k, s in series.items()}
    norm = idx.normalize()
    full = pd.Series(1, index=idx).groupby(norm).size()
    full_days = sorted(full[full == N15].index)
    role_days, day_dates, meta = dsel.select_roles("eulp", full_days, counts, cfg)

    train_dates = [pd.Timestamp(day_dates[i]) for i in role_days["train"]]
    mu = {}
    for k, s in series.items():
        tr = s[s.index.normalize().isin(train_dates)]
        mu[k] = float(tr.mean())
        if not mu[k] > 0:
            raise RuntimeError(f"EULP component {k}: non-positive train mean")

    day_area_kw, day_area_mult = {}, {}
    for i, date in day_dates.items():
        dts = pd.Timestamp(date)
        comp_day = {k: series[k][series[k].index.normalize() == dts].to_numpy()[:N15]
                    for k in series}
        a1_mult = comp_day["detached"] / mu["detached"]
        a2_mult = comp_day["mediumoffice"] / mu["mediumoffice"]
        a3_mult = 0.5 * (comp_day["multifamily"] / mu["multifamily"]) + \
                  0.5 * (comp_day["retail"] / mu["retail"])
        day_area_kw[i] = {"A1": comp_day["detached"], "A2": comp_day["mediumoffice"],
                          "A3": 0.5 * (comp_day["multifamily"] + comp_day["retail"])}
        day_area_mult[i] = {"A1": a1_mult, "A2": a2_mult, "A3": a3_mult}
    groups = pd.DataFrame([
        {"load_source": "eulp", "area": "A1", "group_member_id": "ResStock_OK_single-family_detached"},
        {"load_source": "eulp", "area": "A2", "group_member_id": "ComStock_OK_mediumoffice"},
        {"load_source": "eulp", "area": "A3",
         "group_member_id": "0.5*norm(multifamily_5plus)+0.5*norm(retail_standalone)"}])
    dd_obj = assemble("eulp", day_area_kw, day_dates, role_days, groups,
                      nonpublication=False, day_area_mult=day_area_mult)
    dd_obj.selection_meta = meta
    dd_obj.component_means_train = mu
    return dd_obj
