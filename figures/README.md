# Figures

`fdlder_figures.py` regenerates all eight manuscript results figures from `../results/`.

```bash
python fdlder_figures.py        # -> figures/out/*.{png,pdf,svg}
```

- One function per figure (`fig05_detection` … `fig_supp_paired_policy`); edit a function to
  customize that figure. Shared style (palette, fonts, panel headings) is at the top.
- `check_inputs()` reports which figures are ready given the current data root.
- `FML.ipynb` is the Google Colab version (mount Drive or upload the data bundle, then run).

Stems: `detection` (Fig 5), `load_shift` (Fig 6), `waveform` (Fig 7), `perclass` (Fig 8),
`mitigation` (Fig 9), `trajectories` (Fig 10), `detection_severity` and `mitigation_paired`
(supplementary).
