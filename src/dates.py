"""Deterministic, seasonally-stratified source-day selection (v4.2 fix).

Replaces v4's first-available-day selection. Chooses days spread across the
calendar (monthly round-robin), assigns roles, and reserves fresh confirmatory
test days that EXCLUDE the dates the preliminary v4 run used for testing.

Selection is by calendar/QC only and is frozen before any model result is seen.
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd


def _dstr(d):
    return str(pd.Timestamp(d).date())


def _v4_role_counts(domain: str) -> dict:
    """The preliminary v4 publication-profile role counts (to locate old test dates)."""
    if domain == "eulp":
        return {"train": 14, "val": 7, "test": 7}
    return {"reference": 7, "test": 7}


def old_v4_test_dates(domain: str, full_days_sorted: list) -> list:
    """v4 selected the FIRST available full days; reconstruct its TEST dates."""
    c = _v4_role_counts(domain)
    if domain == "eulp":
        start = c["train"] + c["val"]
        end = start + c["test"]
    else:
        start = c["reference"]
        end = start + c["test"]
    return list(full_days_sorted[start:end])


def seasonal_pick(avail: list, n: int, seed: int) -> list:
    """Pick n days spread across months (deterministic monthly round-robin)."""
    bins = defaultdict(list)
    for d in sorted(avail):
        bins[pd.Timestamp(d).month].append(d)
    months = sorted(bins)
    rng = np.random.default_rng(seed)
    # deterministic per-month ordering shuffle for diversity, fixed seed
    for m in months:
        idx = rng.permutation(len(bins[m]))
        bins[m] = [bins[m][i] for i in idx]
    chosen, i, guard = [], 0, 0
    while len(chosen) < n and any(bins[m] for m in months):
        m = months[i % len(months)]
        if bins[m]:
            chosen.append(bins[m].pop(0))
        i += 1
        guard += 1
        if guard > len(months) * 100000:
            break
    return sorted(chosen)


def select_roles(domain: str, full_days_sorted: list, counts: dict,
                 cfg: dict) -> tuple[dict, dict]:
    """Return (role_days index-based, day_dates) with seasonal selection and
    old-v4-test exclusion. counts: role->n. Role order preserves contract roles.
    """
    ds = cfg.get("date_selection", {})
    seed = ds.get("seed", 20260101)
    exclude = set(_dstr(d) for d in old_v4_test_dates(domain, full_days_sorted)) \
        if ds.get("exclude_old_v4_test", True) else set()
    # exclude dates already inspected during Phase A / A+ smoke (freshness; audit fix)
    inspected = set()
    ins_file = ds.get("inspected_dates_file")
    if ins_file:
        p = Path(cfg["_root"], ins_file)
        if p.exists():
            d = json.loads(p.read_text())
            inspected = set(_dstr(x) for x in d.get(domain, []))
    all_excl = exclude | inspected
    avail = [d for d in full_days_sorted if _dstr(d) not in all_excl]
    n_total = sum(counts.values())
    if len(avail) < n_total:
        raise RuntimeError(f"{domain}: {len(avail)} eligible days after exclusion, need {n_total}")
    chosen = seasonal_pick(avail, n_total, seed)
    # assign roles by interleaving so each role is seasonally spread
    order = sorted(chosen)
    role_names = list(counts.keys())
    assign = {r: [] for r in role_names}
    # round-robin assignment across roles over the season-sorted list
    ri = 0
    per = counts.copy()
    for d in order:
        # find next role still needing days
        placed = False
        for _ in range(len(role_names)):
            r = role_names[ri % len(role_names)]
            ri += 1
            if len(assign[r]) < per[r]:
                assign[r].append(d); placed = True; break
        if not placed:
            break
    # map to integer source_day indices (0..n_total-1) in chronological order
    all_sorted = sorted(d for r in role_names for d in assign[r])
    date_to_idx = {d: i for i, d in enumerate(all_sorted)}
    role_days = {r: sorted(date_to_idx[d] for d in assign[r]) for r in role_names}
    day_dates = {i: pd.Timestamp(d) for d, i in date_to_idx.items()}
    meta = {"excluded_old_v4_test": sorted(exclude),
            "excluded_inspected_smoke": sorted(inspected),
            "selected": {r: [str(pd.Timestamp(d).date()) for d in assign[r]] for r in role_names},
            "seed": seed}
    return role_days, day_dates, meta
