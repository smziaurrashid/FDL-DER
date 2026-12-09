# Data

This directory holds the **processed** 15-minute demand profiles used as pipeline inputs.
Raw third-party datasets are **not** redistributed here; fetch them as described below.

## Processed profiles (included)

```
data/processed/eulp/load_profiles_15min.parquet       building-stock (development + held-out test)
data/processed/uci/load_profiles_15min.parquet        aggregated-consumer external test
data/processed/opsd/load_profiles_15min.parquet       household external test (bounded)
data/processed/opsd_raw/load_profiles_15min.parquet   household external test (uncapped)
```
These are derived (normalized, 15-min, kW) profiles produced from the raw sources by
`pipeline/03_prepare_features.py` and the loaders in `src/`. They are shared with attribution
to the original providers; transformations are documented in `docs/DATA_CARD.md`.

## Raw datasets (fetch separately)

| Source | Provider / licence | Exact file used |
|---|---|---|
| EULP — End-Use Load Profiles for the U.S. Building Stock | National Laboratory of the Rockies (NLR), open | Oklahoma state-level ResStock 2025 R1 and ComStock 2025 R3 aggregate timeseries (AMY2018) for the selected building types |
| UCI — ElectricityLoadDiagrams20112014 | UCI Machine Learning Repository, CC BY 4.0 | `LD2011_2014.txt` |
| OPSD — Household Data 2020-04-15 | Open Power System Data, CC BY 4.0 | `household_data_15min_singleindex.csv`, grid-import channels `DE_KN_residential4`, `5`, `6` |

Download the raw files from each provider and place them under `data/raw/` following the
paths in `config.yaml`, then run the Tier-2 pipeline (see top-level `README.md`). Checksums
and the exact selection/cleaning rules are in `docs/DATA_CARD.md`.

## Licences

The processed profiles are derivatives of CC BY 4.0 (UCI, OPSD) and openly licensed (EULP)
sources; cite the providers when you use them. The repository code is MIT-licensed; the
datasets are **not** relicensed.
