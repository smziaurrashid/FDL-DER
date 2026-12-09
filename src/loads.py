"""Load-profile domain adapter + reference-day normalization.

Produces a single common canonical schema for all three domains (eulp/uci/opsd):
  load_source, source_day, day_role, area, interval15, interval_start_utc,
  agg_kw, ref_scale, multiplier, qc_flag

In data_mode=real the per-domain canonical CSVs produced by Stage 0 are parsed.
In data_mode=synthetic_smoke (NON-PUBLICATION), physically-plausible synthetic
profiles with THREE DISTINCT domain shapes are generated so the identical
adapter/normalization/split code path is exercised and genuine profile-shape
domain-shift is present for transfer evaluation. Synthetic data never enters a
publication run (Stage 0 fails closed in real mode).

Area-multiplier definition (spec 4A.3): for an area, at each interval,
    multiplier = group_kw / mean(group_kw over that area's reference days)
EULP uses training-day mean as the reference; UCI/OPSD use reference-only days.
This source-specific exogenous normalization removes absolute feeder-size
differences and isolates profile SHAPE.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

AREAS = ["A1", "A2", "A3"]
N15 = 96  # 15-min intervals per day


# ---------------------------------------------------------------------------
# synthetic domain shapes (NON-PUBLICATION). Each returns a 96-pt daily factor.
# ---------------------------------------------------------------------------
def _tod_hours():
    return np.arange(N15) * 0.25  # 0 .. 23.75


def _shape_eulp(weekend: bool) -> np.ndarray:
    """Building-stock blend: morning + evening double peak."""
    h = _tod_hours()
    morning = np.exp(-0.5 * ((h - 8.0) / 1.6) ** 2)
    evening = np.exp(-0.5 * ((h - 19.0) / 2.0) ** 2)
    base = 0.45 + 0.35 * morning + 0.75 * evening
    if weekend:
        base = 0.50 + 0.30 * np.exp(-0.5 * ((h - 11.0) / 3.0) ** 2) + 0.55 * evening
    return base


def _shape_uci(weekend: bool) -> np.ndarray:
    """Portugal consumer-sum: broad midday-to-evening commercial peak, spikier."""
    h = _tod_hours()
    midday = np.exp(-0.5 * ((h - 13.0) / 3.2) ** 2)
    evening = np.exp(-0.5 * ((h - 20.0) / 1.5) ** 2)
    base = 0.35 + 0.80 * midday + 0.45 * evening
    if weekend:
        base = 0.40 + 0.55 * midday + 0.30 * evening
    return base


def _shape_opsd(weekend: bool) -> np.ndarray:
    """Southern-Germany household grid-import: PV midday dip, strong evening peak."""
    h = _tod_hours()
    morning = np.exp(-0.5 * ((h - 7.5) / 1.3) ** 2)
    pv_dip = np.exp(-0.5 * ((h - 13.0) / 2.5) ** 2)   # PV reduces midday import
    evening = np.exp(-0.5 * ((h - 19.5) / 1.8) ** 2)
    base = 0.55 + 0.45 * morning - 0.30 * pv_dip + 0.85 * evening
    if weekend:
        base = 0.60 + 0.25 * morning - 0.25 * pv_dip + 0.70 * evening
    return np.clip(base, 0.15, None)


_SHAPES = {"eulp": _shape_eulp, "uci": _shape_uci, "opsd": _shape_opsd}
_START = {"eulp": "2018-01-08", "uci": "2014-01-06", "opsd": "2020-01-06", "opsd_raw": "2020-01-06"}
_SEED = {"eulp": 42, "uci": 2026, "opsd": 7, "opsd_raw": 7}
_NOISE = {"eulp": 0.05, "uci": 0.11, "opsd": 0.08, "opsd_raw": 0.08}
_SHAPES["opsd_raw"] = _SHAPES["opsd"]


@dataclass
class DomainData:
    source: str
    table: pd.DataFrame            # canonical schema
    groups: pd.DataFrame           # area -> group/consumer ids
    role_days: dict                # role -> list of source_day ints
    nonpublication: bool
    day_dates: dict = None         # source_day int -> calendar date (immutable identity)


def _day_roles(source: str, cfg: dict) -> dict:
    prof = cfg["run_profile"]
    sp = cfg["splits"][prof]
    if source == "eulp":
        d = sp["eulp_days"]
        n = d["train"] + d["val"] + d["test"]
        days = list(range(n))
        return {"train": days[:d["train"]],
                "val": days[d["train"]:d["train"] + d["val"]],
                "test": days[d["train"] + d["val"]:]}
    else:
        r, t = sp["external_ref_days"], sp["external_test_days"]
        days = list(range(r + t))
        return {"reference": days[:r], "test": days[r:]}


def ref_role_for(roles: dict) -> str:
    return "train" if "train" in roles else "reference"


def assemble(source: str, day_area_kw: dict, day_dates: dict, roles: dict,
             groups: pd.DataFrame, nonpublication: bool,
             day_area_mult: dict | None = None) -> DomainData:
    """Build the common canonical table + reference-day normalization.

    day_area_mult (optional): precomputed per-day/area multiplier arrays. When
    supplied (e.g. EULP A3 = mix of independently normalized components), it is
    used directly instead of agg_kw / reference-mean. Reference means are taken
    from the reference role (EULP: train days; external: reference days) ONLY.
    """
    role_of = {d: r for r, ds in roles.items() for d in ds}
    rows = []
    for day in sorted(day_area_kw):
        date = day_dates[day]
        for area in AREAS:
            arr = day_area_kw[day][area]
            for k in range(N15):
                ts = date + pd.Timedelta(minutes=15 * k)
                rows.append({"load_source": source, "source_day": day, "area": area,
                             "interval15": k, "interval_start_utc": ts.isoformat(),
                             "agg_kw": float(arr[k]), "qc_flag": "ok"})
    table = pd.DataFrame(rows)
    table["day_role"] = table["source_day"].map(role_of)
    ref_days = roles[ref_role_for(roles)]
    ref_scale = {a: float(table[(table.area == a) & (table.source_day.isin(ref_days))]["agg_kw"].mean())
                 for a in AREAS}
    table["ref_scale"] = table["area"].map(ref_scale)
    if day_area_mult is not None:
        mult_col = []
        for _, r in table.iterrows():
            mult_col.append(float(day_area_mult[r["source_day"]][r["area"]][r["interval15"]]))
        table["multiplier"] = mult_col
    else:
        table["multiplier"] = table["agg_kw"] / table["ref_scale"]
    dd_dates = {int(d): pd.Timestamp(day_dates[d]).strftime("%Y-%m-%d") for d in day_dates}
    return DomainData(source=source, table=table, groups=groups,
                      role_days=roles, nonpublication=nonpublication, day_dates=dd_dates)


def generate_synthetic(source: str, cfg: dict) -> DomainData:
    rng = np.random.default_rng(_SEED[source])
    roles = _day_roles(source, cfg)
    ndays = sum(len(v) for v in roles.values())
    start = pd.Timestamp(_START[source], tz="UTC")
    cpa = cfg["splits"][cfg["run_profile"]]["consumers_per_area"]
    shape_fn = _SHAPES[source]
    noise = _NOISE[source]
    area_scale = {"A1": 3.0, "A2": 6.0, "A3": 2.0}
    groups_rows = []
    consumer_scales = {}
    for area in AREAS:
        for c in range(cpa):
            cid = f"{source}_{area}_{c:03d}"
            consumer_scales[(area, c)] = area_scale[area] * rng.uniform(0.6, 1.6)
            groups_rows.append({"load_source": source, "area": area,
                                "group_member_id": cid,
                                "member_scale_kw": round(consumer_scales[(area, c)], 3)})
    day_area_kw, day_dates = {}, {}
    for day in range(ndays):
        date = start + pd.Timedelta(days=day)
        day_dates[day] = date
        weekend = date.dayofweek >= 5
        base_shape = shape_fn(weekend)
        day_area_kw[day] = {}
        for area in AREAS:
            agg = np.zeros(N15)
            for c in range(cpa):
                series = consumer_scales[(area, c)] * base_shape * (1.0 + noise * rng.standard_normal(N15))
                agg += np.clip(series, 0.01, None)
            day_area_kw[day][area] = agg
    return assemble(source, day_area_kw, day_dates, roles,
                    pd.DataFrame(groups_rows), nonpublication=True)


def build_domain(source: str, cfg: dict) -> DomainData:
    """Use REAL data when the upstream file is present; otherwise synthetic (labeled)."""
    from . import loads_real
    real = loads_real.try_load_real(source, cfg)
    if real is not None:
        return real
    return generate_synthetic(source, cfg)


def day_multipliers(dd: DomainData, source_day: int) -> dict:
    """Return {area: np.array(96)} of multipliers for one source day."""
    out = {}
    for area in AREAS:
        sub = dd.table[(dd.table.source_day == source_day) & (dd.table.area == area)]
        out[area] = sub.sort_values("interval15")["multiplier"].to_numpy()
    return out


def minute_series(mult15: np.ndarray, onset_min: int, duration_min: int) -> np.ndarray:
    """Piecewise-constant 1-min expansion of a 96-pt 15-min multiplier array."""
    out = np.empty(duration_min)
    for m in range(duration_min):
        abs_min = onset_min + m
        idx = int((abs_min % (N15 * 15)) // 15)
        out[m] = mult15[idx]
    return out
