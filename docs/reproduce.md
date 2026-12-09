# Reproduction guide

Two tiers: **Tier 1** regenerates the figures from frozen results (minutes, no simulation);
**Tier 2** rebuilds everything from the raw demand data.

## Tier 1 — figures from frozen results

```bash
pip install -r requirements.txt
python figures/fdlder_figures.py      # -> figures/out/{detection,load_shift,...}.{png,pdf,svg}
```
The script defaults to reading `results/` and writing `figures/out/`. To customize a single
figure, edit its function in `figures/fdlder_figures.py` (one function per figure) or use the
Colab notebook `figures/FML.ipynb`. The figure ↔ data map is in the top-level `README.md`.

## Tier 2 — full pipeline from raw data

1. Fetch the raw datasets into `data/raw/` (see `data/README.md`) and confirm paths in `config.yaml`.
2. Run the pipeline stages in order:

| Stage | Produces |
|---|---|
| `pipeline/00_preflight.py` | feeder/environment sanity checks |
| `pipeline/01_sim_opendss.py` | OpenDSS QSTS base solution and feeder validation |
| `pipeline/02_generate_dataset.py` | clean + disturbed episodes (pulse/ramp, measurement/control) |
| `pipeline/03_prepare_features.py` | aligned decision-time features, labels, splits |
| `pipeline/04_train_eval_fml.py` | local RF, uniform/hard/soft fusion, centralized RF, SplitNN; detection metrics |
| `pipeline/05_run_rams_closedloop.py` | closed-loop policies (clean, no-mit, oracle, ungated, fixed, selected, always-local) |
| `pipeline/06_generate_plots.py` | baseline plots |

3. Run the analysis layer to produce the manuscript tables and intermediate CSV/parquet:

```bash
export FDLDER_ROOT=$(pwd)
python reporting/r01_export_predictions.py
python reporting/r03_intervention_accounting.py
python reporting/r04_binary_threshold.py
python reporting/r05_paired_stats.py
python reporting/r06_perclass.py
python reporting/r07_confidence_replay.py
python reporting/r07b_normal_expansion.py
python reporting/r15_waveform_channel.py
# … remaining r0x/r1x scripts as needed; see file headers
```
`reporting/v43common.py` resolves paths from `FDLDER_ROOT` (defaults to the repo root), so set
that variable before running the analysis layer.

## Notes

* Seeds 42/43/44 are used for detection; seed 43 is fixed for the closed-loop mitigation.
* The gate-screening objective, selected hyperparameters and thresholds are in `config.yaml`
  and the stage-04/05 scripts.
* Tier 2 requires the raw datasets and non-trivial compute and was run in the authors'
  environment to produce the artifacts frozen under `results/`.
