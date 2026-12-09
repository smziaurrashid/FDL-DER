# FDL-DER

**Feature-Distributed Learning for Cyberattack Diagnosis and Mitigation in DER-Integrated Distribution Networks**

Reproducible, simulation-only pipeline for feature-distributed cyberattack **diagnosis** (independently trained random-forest score fusion vs. a jointly trained vertical SplitNN) and **confidence-aware closed-loop mitigation** (RAMS) on a modified IEEE 13-node feeder with three battery energy storage systems (BESS), evaluated across heterogeneous public demand sources (EULP, UCI, OPSD).

This repository accompanies the manuscript and contains the complete pipeline (simulation, dataset generation, feature construction, detection, mitigation), the analysis/reporting layer, the figure generators, the processed demand profiles, and the frozen results needed to regenerate every figure.

---

## Repository layout

```
FDL-DER/
├── pipeline/        Full pipeline, numbered execution stages 00–06
│   ├── 00_preflight.py            environment / feeder sanity checks
│   ├── 01_sim_opendss.py          OpenDSS QSTS feeder simulation
│   ├── 02_generate_dataset.py     attack-scenario episode generation (clean + disturbed)
│   ├── 03_prepare_features.py     decision-time causal feature construction
│   ├── 04_train_eval_fml.py       local RF, fusion, centralized RF, SplitNN; detection eval
│   ├── 05_run_rams_closedloop.py  confidence-aware closed-loop mitigation (RAMS)
│   └── 06_generate_plots.py       baseline plotting
├── src/             Library used by the pipeline (feeder, loads, scenarios, models_rf,
│                    fusion, splitnn, rams, metrics, provenance, …)
├── reporting/       Analysis layer (r01–r18 + v43common.py): paired statistics, per-class
│                    tables, timing, intervention accounting, manuscript tables/figures
├── figures/         Self-contained figure generator (fdlder_figures.py) + Colab notebook
│                    (FML.ipynb) that reproduce the manuscript results figures
├── feeder/          Modified IEEE 13-node OpenDSS case (pinned DSS-Extensions revision)
├── manifests/       Scenario manifests, node inventory (38 valid node-phases),
│                    source-day roles/groups, normalization constants, BESS ratings
├── data/
│   ├── processed/   15-min demand profiles (eulp/ uci/ opsd/ opsd_raw/) used as inputs
│   └── README.md    data sources, licences, and how to fetch the raw datasets
├── results/         Frozen outputs to regenerate every figure without rerunning the pipeline
├── docs/            METHODS, MODEL_CARD, DATA_CARD, EXPERIMENTAL_METHODOLOGY, reproduce.md
├── config.yaml      pipeline configuration (paths, seeds, scenario grid)
├── requirements.txt pinned dependencies
├── CITATION.cff
└── LICENSE          MIT (code); datasets retain their own licences (see data/README.md)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
OpenDSS is accessed through the Python bindings in `requirements.txt`; no separate install is required for the simulation stages.

## Reproduction

**Tier 1 — regenerate the figures (fast, no simulation).**
Everything the figures need is frozen in `results/`.
```bash
python figures/fdlder_figures.py          # writes PNG(600dpi)+PDF+SVG to figures/out/
```
Or open `figures/FML.ipynb` in Google Colab, point it at `results/` (or the provided
`fml_data` layout), and run all cells to regenerate and customize any figure.

**Tier 2 — full pipeline from raw data.**
Fetch the raw demand datasets (see `data/README.md`), then run the stages in order:
```bash
python pipeline/00_preflight.py
python pipeline/01_sim_opendss.py
python pipeline/02_generate_dataset.py
python pipeline/03_prepare_features.py
python pipeline/04_train_eval_fml.py
python pipeline/05_run_rams_closedloop.py
```
The analysis layer then produces the paper tables and intermediate result files:
```bash
export FDLDER_ROOT=$(pwd)
python reporting/r01_export_predictions.py    # … through r18 (see docs/reproduce.md)
```
Tier 2 requires the raw datasets and non-trivial compute; it was run in the authors'
environment to produce the frozen artifacts in `results/`. `docs/reproduce.md` gives the
stage-by-stage details and the paper-artifact → file map.

## Figure ↔ data map (Tier 1)

| Manuscript | Generator stem | Frozen inputs (under `results/`) |
|---|---|---|
| Fig 5 Comparative detection | `detection` | `tables/cross_domain_detection.csv`, `tables/paired_model_comparison.csv` |
| Fig 6 Demand characteristics | `load_shift` | `processed/*/load_profiles_15min.parquet` |
| Fig 7 Waveform diagnosis | `waveform` | `tables/detection_by_waveform.csv` |
| Fig 8 Per-class heatmaps | `perclass` | `tables/per_class_detection.csv` |
| Fig 9 Mitigation trade-offs | `mitigation` | `mitigation/policy_summary.csv`, `tables/normal_only_expanded.csv` |
| Fig 10 Case studies | `trajectories` | `mitigation/trajectories.parquet`, `mitigation/override_log.parquet`, `outputs/rams_confidence_vectors_per_minute.parquet`, `outputs/test_prediction_scores_full.parquet`, `manifests/node_inventory.json` |
| Supp. severity | `detection_severity` | `tables/cross_severity.csv` |
| Supp. paired policy | `mitigation_paired` | `tables/paired_policy_comparison.csv` |

The Fig 10 inputs in `results/` are sliced to the two case-study episodes shown in the
paper; the full trajectories regenerate from Tier 2.

## Citation

See `CITATION.cff`. Please also cite the demand-data sources (EULP, UCI, OPSD) as described
in `data/README.md`.

## License

Code is released under the MIT License (`LICENSE`). The demand datasets retain their own
licences and are not relicensed here; see `data/README.md`.
