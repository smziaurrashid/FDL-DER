# THIRD-PARTY NOTICES

This repository's MIT license covers the pipeline **code** only. The following
third-party components carry their own terms and are **not** relicensed here.

## IEEE 13-bus feeder (OpenDSS)
- Source: `dss-extensions/electricdss-tst`, commit `3b208397160213cae4a9e2d0a7d1aa3528ce26e1`,
  path `Version8/Distrib/IEEETestCases/13Bus/` plus the shared `IEEELineCodes.DSS`.
- Vendored into `feeder/` for a self-contained, reproducible model. Governed by the
  upstream repository's license; see dss-extensions / EPRI OpenDSS terms.

## Load-profile datasets (used only in `data_mode: real`)
- **NREL ResStock 2025 R1 / ComStock 2025 R3 End-Use Load Profiles** via the OEDI
  `oedi-data-lake` S3 bucket (NREL / Alliance for Sustainable Energy; U.S. DOE).
  Review NREL/OEDI data use terms before redistribution.
- **UCI ElectricityLoadDiagrams2011-2014** (Trindade, 2015), DOI 10.24432/C58C86 —
  CC BY 4.0.
- **Open Power System Data — Household Data v2020-04-15** (and CoSSMic) — CC BY 4.0
  per package metadata.

Raw third-party bytes may be omitted from redistribution; when omitted, the exact
source keys/URLs, SHA-256 checksums and the executable acquisition script
(`00_preflight.py`) are provided so a third party can retrieve and verify the
originals themselves (`data/raw/profile_sources.json`).

## Python dependencies
OpenDSSDirect.py, NumPy, pandas, scikit-learn, SciPy, PyTorch, Matplotlib,
PyArrow, PyYAML, boto3 — each under its own license; pinned in `requirements.lock`.

## Shipped-build note
This build is HYBRID: **UCI and OPSD are the real CC BY 4.0 datasets** (user-supplied).
Their derived canonical 15-min tables are included (`data/processed/{uci,opsd}/`) and
raw provenance/SHA-256 are recorded (`data/raw/upstream/upload_provenance.json`); the
large raw originals are omitted from the archive per the redistribution exception, with
checksums and the acquisition path retained. **EULP is synthetic** (NON-PUBLICATION)
because the NREL source was unreachable at build time.
