# DATA CARD

## Intended load-profile sources (publication / `data_mode: real`)

| Domain | Source | Release / version | Geography | License | Role |
|---|---|---|---|---|---|
| EULP residential | NREL ResStock (OEDI `oedi-data-lake`) | 2025 Release 1, AMY2018, baseline (upgrade 0), 15-min | Oklahoma, USA | see NREL/OEDI terms | train/val/test + normalization |
| EULP commercial | NREL ComStock (OEDI `oedi-data-lake`) | 2025 Release 3, AMY2018, baseline, 15-min | Oklahoma, USA | see NREL/OEDI terms | train/val/test + normalization |
| UCI | ElectricityLoadDiagrams2011-2014 (Trindade 2015) | DOI 10.24432/C58C86; 2014 used | Portugal | CC BY 4.0 | external test only |
| OPSD | Open Power System Data Household Data | version 2020-04-15, 15-min | Southern Germany | CC BY 4.0 (per metadata) | external test only |

Acquisition is automated (`00_preflight.py`): anonymous S3 `ListObjectsV2` for the
pinned EULP `timeseries_aggregates/` prefixes (Oklahoma, baseline, AMY2018, all
building types), streamed ZIP for UCI (semicolon-delimited, decimal comma, DST
transition days 2014-03-30 / 2014-10-26 excluded, not whole months), and the OPSD
15-min CSV + metadata (cumulative-vs-interval verified before converting to mean
kW; interpolation flags and counter resets handled). Byte bounds: 100 MB/object,
500 MB total. Hashes, sizes, URLs/keys and retrieval times are recorded; original
bytes preserved separately from derived CSVs. EULP are calibrated simulations, not
measured feeder loads; OPSD grid-import is behind-the-meter-influenced purchased
power with provider gap-filling, not raw gross demand.

## This archive's data (HYBRID — UCI/OPSD real, EULP synthetic; NON-PUBLICATION)

**UCI and OPSD are the REAL datasets** (user-supplied, CC BY 4.0), parsed by
`src/loads_real.py`; their derived canonical 15-min tables are included and raw
provenance/hashes are in `data/raw/upstream/upload_provenance.json`.
**EULP remains synthetic** because the NREL `oedi-data-lake` S3 is unreachable
from the build environment. The exact blockers are recorded verbatim in
`data/raw/profile_sources.json`
(`oedi-data-lake.s3.amazonaws.com`, `archive.ics.uci.edu`,
`data.open-power-system-data.org` — all refused by the egress proxy). To keep the
pipeline runnable end-to-end, **synthetic** 15-minute profiles were generated with
three deliberately distinct daily shapes (EULP double-peak building-stock blend;
UCI broad midday/evening commercial-sum; OPSD PV-dip morning/evening household
grid-import). These exercise the identical adapter, normalization, split, model and
RAMS code and provide genuine profile-shape domain shift — but they are **not**
real measurements and are **never** valid publication evidence. All derived figures
and tables are stamped NON-PUBLICATION and `publication_ready=false` in the release
manifest.

## Derived data
`data/processed/<domain>/load_profiles_15min.parquet` (canonical schema: load_source,
source_day, day_role, area, interval15, interval_start_utc, agg_kw, ref_scale,
multiplier, qc_flag). QC report in `manifests/profile_quality_report.json`;
normalization constants in `manifests/profile_normalization.json`; group/day-role
assignment in `manifests/profile_groups.csv` / `profile_day_roles.csv`.

## Citations to include when real data are used
NREL ResStock 2025 R1 & ComStock 2025 R3 End-Use Load Profiles (OEDI data lake);
UCI ElectricityLoadDiagrams2011-2014 (Trindade, 2015, DOI 10.24432/C58C86);
OPSD Household Data v2020-04-15 and CoSSMic; Tucker et al., IEEE RWS 2024.
