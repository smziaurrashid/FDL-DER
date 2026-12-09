"""Cyber-physical scenario families, attack waveforms, episode scheduling, labels.

Seven classes (event-location objective):
    0 = normal
    1,2,3 = MEASUREMENT-channel attack in area A1,A2,A3 (corrupts reported telemetry)
    4,5,6 = CONTROL-channel attack in area A1,A2,A3     (corrupts issued/received command)

Thirteen scenario families:
    1 normal  +  3 areas x 2 channels x 2 waveforms (pulse/ramp) = 13

Derived labels: binary = (class != 0); location = 0 or ((class-1) % 3) + 1.
Waveform (pulse/ramp) is metadata, not a class.
"""
from __future__ import annotations
import hashlib
from dataclasses import dataclass, field
import numpy as np


def _stable_seed(*parts) -> int:
    """Deterministic 32-bit seed from immutable keys (independent of call order)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(h[:8], 16)

AREAS = ["A1", "A2", "A3"]
CHANNELS = ["measurement", "control"]
WAVEFORMS = ["pulse", "ramp"]


def class_of(area: str | None, channel: str | None) -> int:
    if area is None:
        return 0
    ai = AREAS.index(area) + 1
    return ai if channel == "measurement" else 3 + ai


def binary_of(c: int) -> int:
    return int(c != 0)


def location_of(c: int) -> int:
    return 0 if c == 0 else ((c - 1) % 3) + 1


def channel_of(c: int) -> str | None:
    if c == 0:
        return None
    return "measurement" if c <= 3 else "control"


@dataclass
class Family:
    family_id: int
    area: str | None
    channel: str | None
    waveform: str | None
    cls: int


def scenario_families() -> list[Family]:
    fams = [Family(0, None, None, None, 0)]
    fid = 1
    for area in AREAS:
        for channel in CHANNELS:
            for wf in WAVEFORMS:
                fams.append(Family(fid, area, channel, wf, class_of(area, channel)))
                fid += 1
    return fams


def corruption_factor(waveform: str, params: dict, n_min: int) -> np.ndarray:
    """Per-minute multiplicative corruption factor over the disturbance window.

    pulse: periodic rectangular pulses of amplitude `magnitude`, on for
           `duty_cycle` of each pulse period; off -> factor 1.0.
    ramp:  linear ramp from 1.0 to 1 + direction*slope across the window.
    """
    f = np.ones(n_min)
    if waveform == "pulse":
        mag = params["magnitude"]
        duty = params["duty_cycle"]
        period = max(2, int(params.get("period_min", 10)))
        for m in range(n_min):
            if (m % period) < int(round(duty * period)):
                f[m] = mag
    elif waveform == "ramp":
        slope = params["slope"]
        direction = params["direction"]
        f = 1.0 + direction * slope * (np.arange(n_min) / max(1, n_min - 1))
    return f


def sample_params(fam: Family, rng: np.random.Generator, cfg: dict,
                  severity: str = "nominal") -> dict:
    wf = cfg["scenarios"]["waveform"]
    if fam.waveform == "pulse":
        mags = list(wf["pulse"]["magnitude"])
        dutys = list(wf["pulse"]["duty_cycle"])
        if severity == "stress":        # held-out higher severity for E3
            mags = [1.6, 1.8]
        return {"magnitude": float(rng.choice(mags)),
                "duty_cycle": float(rng.choice(dutys)),
                "period_min": int(rng.choice([6, 10, 15]))}
    else:
        slopes = list(wf["ramp"]["slope"])
        if severity == "stress":
            slopes = [0.9, 1.1]
        return {"slope": float(rng.choice(slopes)),
                "direction": int(rng.choice(wf["ramp"]["direction"]))}


@dataclass
class Episode:
    episode_id: str
    load_source: str
    source_day: int
    source_date: str
    family_id: int
    cls: int
    area: str | None
    channel: str | None
    waveform: str | None
    params: dict
    onset_min: int            # absolute minute-of-day of disturbance onset
    clean_min: int
    disturb_min: int
    recovery_min: int
    seed: int
    severity: str = "nominal"

    @property
    def length_min(self) -> int:
        return self.clean_min + self.disturb_min + self.recovery_min


def build_episodes(load_source: str, source_days: list[int], cfg: dict,
                   seed: int = 1234, severity: str = "nominal",
                   day_dates: dict | None = None) -> list[Episode]:
    """One episode per family per source day. IDs, onset and parameters are
    derived DETERMINISTICALLY from IMMUTABLE CALENDAR-DATE keys (load_source,
    source_date, family_id, severity) when day_dates is supplied, so an episode
    ID always refers to the same real date regardless of partition/order/size
    (v4.2+ fix). Falls back to integer index only if no dates are available."""
    sc = cfg["scenarios"]
    clean, dist, rec = sc["clean_history_min"], sc["disturbance_min"], sc["recovery_min"]
    length = clean + dist + rec
    fams = scenario_families()
    eps = []
    for day in source_days:
        key = (day_dates or {}).get(day, f"idx{day:03d}")   # immutable date key
        drng = np.random.default_rng(_stable_seed(load_source, key, severity, "onset"))
        latest_onset = 24 * 60 - length - 60
        base_start = int(drng.integers(60, max(61, latest_onset)))
        for fam in fams:
            frng = np.random.default_rng(_stable_seed(load_source, key, fam.family_id, severity))
            params = sample_params(fam, frng, cfg, severity) if fam.cls != 0 else {}
            datetag = str(key).replace("-", "")
            eid = f"{load_source}_{datetag}_f{fam.family_id:02d}_{severity}"
            eps.append(Episode(
                episode_id=eid, load_source=load_source, source_day=day,
                source_date=str(key),
                family_id=fam.family_id, cls=fam.cls, area=fam.area,
                channel=fam.channel, waveform=fam.waveform, params=params,
                onset_min=base_start + clean, clean_min=clean, disturb_min=dist,
                recovery_min=rec, seed=_stable_seed(load_source, key, fam.family_id, severity),
                severity=severity))
    return eps
