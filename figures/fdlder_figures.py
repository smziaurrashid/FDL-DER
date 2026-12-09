# ==============================================================================
#  FDCD / FML  Paper 1  —  Results figures generator  (single-file, Colab-ready)
# ==============================================================================
#  Reproduces, in one file, the publication figures used in the manuscript:
#
#    Fig 5  detection          Comparative detection performance
#    Fig 6  load_shift         Demand characteristics and domain shift
#    Fig 7  waveform           Waveform-specific diagnosis (2-D performance space)
#    Fig 8  perclass           Class-specific precision / recall / F1 heatmaps
#    Fig 9  mitigation         Physical mitigation and intervention trade-offs
#    Fig 10 trajectories       Synchronized closed-loop case studies
#    Supp   detection_severity Unseen-severity generalization
#    Supp   mitigation_paired  Paired policy comparisons (forest plot)
#
#  This file only reads the frozen reporting artifacts and *plots* them. It runs
#  no simulation, no retraining, and changes no experimental result. Each figure
#  is an independent function, so you can customize one without touching the rest.
#
#  HOW TO USE IN COLAB
#  -------------------
#    1. Run the "DEPENDENCIES" cell (or let the guard at the bottom install them).
#    2. Point CONFIG.data_root at the folder that holds the input artifacts
#       (see the DATA MANIFEST below). On Colab this is usually a Google Drive
#       mount, e.g. "/content/drive/MyDrive/fml_data".
#    3. Run.  check_inputs() prints what is found vs missing; build_all() renders
#       every figure whose inputs are present and writes PNG (600 dpi) + PDF + SVG
#       to CONFIG.out_dir.
#
#  Customizing: edit the STYLE block (palette, fonts, sizes) once and every figure
#  follows; or edit a single fig_*() function for a one-off change. Paths are all
#  in CONFIG.paths — remap any key if your folder layout differs.
# ==============================================================================

from __future__ import annotations

# ------------------------------------------------------------------ DEPENDENCIES
# In a Colab cell you can also use:  !pip install matplotlib numpy pandas pyarrow
def _ensure_deps():
    import importlib, subprocess, sys
    need = []
    for mod, pkg in [("matplotlib", "matplotlib"), ("numpy", "numpy"),
                     ("pandas", "pandas"), ("pyarrow", "pyarrow")]:
        try:
            importlib.import_module(mod)
        except ImportError:
            need.append(pkg)
    if need:
        print("Installing:", need)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)


# ==============================================================================
#  DATA MANIFEST  —  what each figure needs and the columns it reads
# ==============================================================================
#  CSV
#    cross_domain_detection.csv   Fig5a   config, domain, macro_f1_mean, macro_f1_std
#    paired_model_comparison.csv  Fig5b   model_a, model_b, metric, domain,
#                                         median_diff, ci95_lo, ci95_hi
#    detection_by_waveform.csv    Fig7    config, domain, waveform, joint_macro_f1,
#                                         binary_recall_fixed0.5
#    per_class_detection.csv      Fig8    config, class, domain, precision, recall, f1
#    normal_only_expanded.csv     Fig9b   policy, domain, false_intervention_rate
#    policy_summary.csv           Fig9/10 policy, domain, cls, source_date, episode_id,
#                                         mean_abs_dev_from_clean, requested_override_ticks
#    cross_severity.csv           Supp    domain, config, mean, std
#    paired_policy_comparison.csv Supp    policy_a, policy_b, metric, domain,
#                                         median_diff, ci95_lo, ci95_hi
#  PARQUET
#    <src>/load_profiles_15min.parquet  Fig6   multiplier, source_day, area, interval15
#                                              for src in {eulp, uci, opsd, opsd_raw}
#    trajectories.parquet         Fig10   episode_id, policy, time_index, node_pu,
#                                         applied_A1, applied_A2, applied_A3
#    override_log.parquet         Fig10   episode_id, policy, t
#    rams_confidence_vectors_per_minute.parquet  Fig10  policy, episode_id, t, anomaly, state
#    test_prediction_scores_full.parquet Fig10  config, seed, episode_id, time_index,
#                                               p_attack, label
#  JSON
#    node_inventory.json          Fig10   key "valid_mask": list[bool]  (38 True)
# ==============================================================================

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


@dataclass
class Config:
    # Root folder holding the input artifacts. EDIT THIS for your environment.
    #   Colab + Drive:  "/content/drive/MyDrive/fml_data"
    #   Local repo:     keep the default resolver below.
    data_root: Path = Path("fml_data")
    out_dir: Path = Path("figures_out")
    seed: int = 43            # deterministic replay seed used in Fig 10
    sel_gate: float = 0.80    # selected-gate threshold drawn in Fig 10
    png_dpi: int = 600

    # Logical input name -> path relative to data_root. Remap if your layout differs.
    paths: Dict[str, str] = field(default_factory=lambda: {
        "cross_domain_detection":  "tables/cross_domain_detection.csv",
        "cross_severity":          "tables/cross_severity.csv",
        "paired_model_comparison": "tables/paired_model_comparison.csv",
        "detection_by_waveform":   "tables/detection_by_waveform.csv",
        "per_class_detection":     "tables/per_class_detection.csv",
        "normal_only_expanded":    "tables/normal_only_expanded.csv",
        "paired_policy_comparison":"tables/paired_policy_comparison.csv",
        "policy_summary":          "mitigation/policy_summary.csv",
        "trajectories":            "mitigation/trajectories.parquet",
        "override_log":            "mitigation/override_log.parquet",
        "rams_per_minute":         "outputs/rams_confidence_vectors_per_minute.parquet",
        "test_scores_full":        "outputs/test_prediction_scores_full.parquet",
        "node_inventory":          "manifests/node_inventory.json",
        "load_eulp":               "processed/eulp/load_profiles_15min.parquet",
        "load_uci":                "processed/uci/load_profiles_15min.parquet",
        "load_opsd":               "processed/opsd/load_profiles_15min.parquet",
        "load_opsd_raw":           "processed/opsd_raw/load_profiles_15min.parquet",
    })

    def path(self, key: str) -> Path:
        return (self.data_root / self.paths[key]).expanduser()


CONFIG = Config()


def require(key: str) -> Path:
    """Resolve an input path and fail with a clear, actionable message."""
    p = CONFIG.path(key)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing input '{key}' expected at: {p}\n"
            f"  Fix: set CONFIG.data_root to the folder holding the artifacts, "
            f"or remap CONFIG.paths['{key}'] to its actual location."
        )
    return p


# ==============================================================================
#  STYLE  —  shared palette, typography and small helpers (edit once, all follow)
# ==============================================================================
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as _LSC

MM = 1.0 / 25.4
FULLW = 168 * MM            # manuscript text width

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0, "axes.titlesize": 8.5, "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7.2,
    "figure.dpi": 150, "savefig.dpi": 400,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "axes.edgecolor": "#444444", "axes.labelcolor": "#1a1a1a", "text.color": "#1a1a1a",
    "xtick.color": "#444444", "ytick.color": "#444444", "axes.grid": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "legend.frameon": False, "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
})

# Okabe-Ito core palette (colorblind-safe)
INK, GRIDC, REFC = "#1a1a1a", "#d9d9d9", "#9a9a9a"
BLUE, ORANGE, GREEN, VERM = "#0072B2", "#E69F00", "#009E73", "#D55E00"
PURPLE, SKY, YELLOW, GREY = "#CC79A7", "#56B4E9", "#F0E442", "#7f7f7f"

# model identity
MODEL_ORDER = ["local_only", "centralized_rf", "uniform_soft",
               "weighted_hard", "weighted_soft", "splitnn_avgpool"]
PROPOSED = "weighted_soft"
MODEL_SHORT = {"local_only": "Local-only", "centralized_rf": "Central RF",
               "uniform_soft": "Uniform-soft", "weighted_hard": "Weighted-hard",
               "weighted_soft": "Weighted-soft", "splitnn_avgpool": "SplitNN"}
MODEL_COLOR = {"local_only": GREY, "centralized_rf": SKY, "uniform_soft": ORANGE,
               "weighted_hard": PURPLE, "weighted_soft": BLUE, "splitnn_avgpool": GREEN}
MODEL_MARKER = {"local_only": "o", "centralized_rf": "s", "uniform_soft": "^",
                "weighted_hard": "D", "weighted_soft": "P", "splitnn_avgpool": "X"}
MODEL_LINESTYLE = {"local_only": (0, (1, 1)), "centralized_rf": (0, (4, 2)),
                   "uniform_soft": (0, (3, 1, 1, 1)),
                   "weighted_hard": (0, (5, 1, 1, 1, 1, 1)),
                   "weighted_soft": "solid", "splitnn_avgpool": (0, (2, 2))}

# domain identity
DOM_ORDER = ["eulp_test", "uci_test", "opsd_test", "opsd_raw_test"]
DOM_LABEL = {"eulp_test": "EULP", "uci_test": "UCI",
             "opsd_test": "OPSD (bounded)", "opsd_raw_test": "OPSD (raw)"}
DOM_SHORT = {"eulp_test": "EULP", "uci_test": "UCI",
             "opsd_test": "OPSD-b", "opsd_raw_test": "OPSD-r"}
DOM_COLOR = {"eulp_test": BLUE, "uci_test": GREEN,
             "opsd_test": ORANGE, "opsd_raw_test": VERM}
DOM_MARKER = {"eulp_test": "o", "uci_test": "s", "opsd_test": "^", "opsd_raw_test": "D"}

# policy identity
POLICY_LABEL = {"always_local": "Always-local", "oracle": "Oracle-informed",
                "predicted_ungated": "Ungated RAMS", "predicted_fixed_gate": "Fixed-gate RAMS",
                "predicted_optimized": "Selected-gate RAMS",
                "attacked_no_mitigation": "No mitigation", "clean": "Matched clean"}
POLICY_COLOR = {"always_local": GREY, "oracle": PURPLE, "predicted_ungated": ORANGE,
                "predicted_fixed_gate": SKY, "predicted_optimized": BLUE,
                "attacked_no_mitigation": VERM, "clean": INK}
POLICY_MARKER = {"always_local": "o", "oracle": "P", "predicted_ungated": "v",
                 "predicted_fixed_gate": "^", "predicted_optimized": "D",
                 "attacked_no_mitigation": "x", "clean": "."}

CLASS_ROWS = [(0, "Normal"), (1, "Meas A1"), (2, "Meas A2"), (3, "Meas A3"),
              (4, "Ctrl A1"), (5, "Ctrl A2"), (6, "Ctrl A3")]

# metric + diverging colormaps (light, ivory-based)
IVORY = "#FBF7EC"
CMAP_PRECISION = _LSC.from_list("prec", [IVORY, "#8CBECF"])
CMAP_RECALL = _LSC.from_list("rec", [IVORY, "#A9CBB1"])
CMAP_F1 = _LSC.from_list("f1", [IVORY, "#E2BD86"])
METRIC_CMAP = {"precision": CMAP_PRECISION, "recall": CMAP_RECALL, "f1": CMAP_F1}
CMAP_DIVERGING = _LSC.from_list("div0", ["#C77B6B", "#EBD9C3", IVORY, "#CFE0EC", "#6B9EC7"])

STATE_ORDER = ["NORMAL", "SUSPECTED", "UNCERTAIN", "MITIGATION", "RECOVERY"]
STATE_COLOR = {"NORMAL": "#E8E8E8", "SUSPECTED": "#F0E442", "UNCERTAIN": "#E69F00",
               "MITIGATION": "#D55E00", "RECOVERY": "#56B4E9"}


def panel_label(ax, s, dx=-0.02, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold",
            va="bottom", ha="right", color=INK)


def phead(ax, s, pad=10, fs=8.6):
    """Panel heading (a)/(b)/(c) placed above the axes with padded space below,
    so it never overlaps the plot, ticks or colorbar scale."""
    ax.set_title(s, loc="left", fontsize=fs, fontweight="bold", color=INK, pad=pad)


def despine(ax, left=True, bottom=True):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left); ax.spines["bottom"].set_visible(bottom)


def soft_xgrid(ax):
    ax.xaxis.grid(True, color=GRIDC, lw=0.5, zorder=0); ax.set_axisbelow(True)


def soft_ygrid(ax):
    ax.yaxis.grid(True, color=GRIDC, lw=0.5, zorder=0); ax.set_axisbelow(True)


def save(fig, stem):
    """Write PDF + SVG + 600-dpi PNG for one figure into CONFIG.out_dir."""
    out = CONFIG.out_dir.expanduser(); out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{stem}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{stem}.png", bbox_inches="tight", pad_inches=0.02, dpi=CONFIG.png_dpi)
    plt.close(fig)
    print(f"  wrote {stem}.pdf / .svg / .png ({CONFIG.png_dpi} dpi)")


# ==============================================================================
#  FIGURE BUILDERS  —  one function per figure
# ==============================================================================
import json
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ---- Figure 5 : comparative detection performance ----------------------------
def fig05_detection():
    det = pd.read_csv(require("cross_domain_detection"))[
        ["config", "domain", "macro_f1_mean", "macro_f1_std"]]
    pm = pd.read_csv(require("paired_model_comparison"))
    contrasts = ["weighted_hard", "uniform_soft", "centralized_rf"]
    fp = pm[(pm.model_a == "weighted_soft") & (pm.model_b.isin(contrasts))
            & (pm.metric == "macro_f1")].copy()

    fig = plt.figure(figsize=(FULLW, 150 * MM))
    gs = GridSpec(2, 1, height_ratios=[1.05, 0.95], hspace=0.58, top=0.92,
                  bottom=0.075, left=0.10, right=0.995)

    # (a) performance profile
    axa = fig.add_subplot(gs[0, 0])
    xpos = np.arange(len(DOM_ORDER))
    dp = det.pivot_table(index="config", columns="domain", values="macro_f1_mean")
    ds = det.pivot_table(index="config", columns="domain", values="macro_f1_std")
    for m in MODEL_ORDER:
        y = [dp.loc[m, d] for d in DOM_ORDER]
        e = [ds.loc[m, d] for d in DOM_ORDER]
        hi = m == PROPOSED
        axa.plot(xpos, y, color=MODEL_COLOR[m], lw=1.8 if hi else 1.1,
                 ls=MODEL_LINESTYLE[m], marker=MODEL_MARKER[m], ms=7.0 if hi else 5.4,
                 mec="white", mew=0.6, zorder=5 if hi else 3, label=MODEL_SHORT[m])
        axa.errorbar(xpos, y, yerr=e, fmt="none", ecolor=MODEL_COLOR[m], elinewidth=0.8,
                     capsize=1.8, alpha=0.6, zorder=2)
    axa.set_xticks(xpos); axa.set_xticklabels([DOM_LABEL[d] for d in DOM_ORDER])
    axa.set_xlim(-0.25, len(DOM_ORDER) - 0.75); axa.set_ylim(0.18, 1.0)
    axa.set_ylabel("Seven-class macro F1")
    soft_ygrid(axa); despine(axa)
    phead(axa, "(a) Cross-domain diagnostic performance")
    axa.legend(loc="lower left", ncol=3, handlelength=2.6, columnspacing=1.2,
               labelspacing=0.3, borderpad=0.3, fontsize=6.9)

    # (b) effect-size matrix (percentage points)
    axb = fig.add_subplot(gs[1, 0])
    rowlabs = {"weighted_hard": "vs Weighted-hard", "uniform_soft": "vs Uniform-soft",
               "centralized_rf": "vs Centralized RF"}
    M = np.full((len(contrasts), len(DOM_ORDER)), np.nan); cell = {}
    for i, c in enumerate(contrasts):
        for j, d in enumerate(DOM_ORDER):
            r = fp[(fp.model_b == c) & (fp.domain == d)]
            if r.empty:
                continue
            r = r.iloc[0]; M[i, j] = r.median_diff
            cell[(i, j)] = (r.median_diff, r.ci95_lo, r.ci95_hi)
    vlim = 0.15
    im = axb.imshow(M, cmap=CMAP_DIVERGING, vmin=-vlim, vmax=vlim, aspect="auto")
    axb.set_xticks(range(len(DOM_ORDER))); axb.set_xticklabels([DOM_LABEL[d] for d in DOM_ORDER])
    axb.set_yticks(range(len(contrasts))); axb.set_yticklabels([rowlabs[c] for c in contrasts])
    for (i, j), (md, lo, hi) in cell.items():
        axb.text(j, i - 0.17, f"{md*100:+.1f}", ha="center", va="center", fontsize=7.8,
                 fontweight="bold", color=INK)
        axb.text(j, i + 0.22, f"[{lo*100:+.1f}, {hi*100:+.1f}]", ha="center", va="center",
                 fontsize=6.3, color="#333333")
    axb.set_xticks(np.arange(-0.5, len(DOM_ORDER), 1), minor=True)
    axb.set_yticks(np.arange(-0.5, len(contrasts), 1), minor=True)
    axb.grid(which="minor", color="white", lw=2.0); axb.tick_params(which="minor", length=0)
    axb.tick_params(which="major", length=0)
    for sp in axb.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=axb, fraction=0.046, pad=0.02, ticks=[-vlim, 0, vlim])
    cb.set_label("Paired Δ macro F1 (pp)\n(weighted-soft minus comparator)", fontsize=7.0)
    cb.ax.set_yticklabels([f"-{vlim*100:g}", "0", f"+{vlim*100:g}"])
    cb.outline.set_visible(False)
    phead(axb, "(b) Paired macro F1 differences (pp)")
    save(fig, "detection")


# ---- Figure 6 : demand characteristics and domain shift ----------------------
def _ecdf(v):
    v = np.sort(np.asarray(v, float))
    return v, np.arange(1, v.size + 1) / v.size


def fig06_load_shift():
    srckey = {"eulp_test": "load_eulp", "uci_test": "load_uci",
              "opsd_test": "load_opsd", "opsd_raw_test": "load_opsd_raw"}
    prof = {dom: pd.read_parquet(require(srckey[dom])) for dom in DOM_ORDER}

    mult, dmult, fingerprint = {}, {}, []
    for dom, df in prof.items():
        mult[dom] = df["multiplier"].to_numpy()
        dvals = []
        for (sd, area), g in df.sort_values("interval15").groupby(["source_day", "area"]):
            m = g["multiplier"].to_numpy(); dv = np.abs(np.diff(m)); dvals.append(dv)
            fingerprint.append(dict(domain=dom, max_mult=float(m.max()),
                                    mean_abs_change=float(dv.mean())))
        dmult[dom] = np.concatenate(dvals)
    fp = pd.DataFrame(fingerprint)

    fig = plt.figure(figsize=(FULLW, 74 * MM))
    gs = GridSpec(1, 3, wspace=0.52, left=0.065, right=0.995, top=0.80, bottom=0.24)

    axa = fig.add_subplot(gs[0, 0])
    for dom in DOM_ORDER:
        x, y = _ecdf(mult[dom])
        axa.plot(x, y, color=DOM_COLOR[dom], lw=1.6, label=DOM_LABEL[dom],
                 zorder=3, drawstyle="steps-post")
    axa.axvline(3.0, color=REFC, lw=0.8, ls=":", zorder=2)
    axa.set_xscale("symlog", linthresh=1.0, linscale=0.9)
    axa.set_xlim(0, 11); axa.set_ylim(0, 1.004)
    axa.set_xticks([0, 0.5, 1, 2, 3, 5, 10])
    axa.set_xticklabels(["0", "0.5", "1", "2", "3", "5", "10"])
    axa.set_xlabel("Normalized demand multiplier"); axa.set_ylabel("Empirical CDF")
    soft_ygrid(axa); despine(axa); phead(axa, "(a) Demand multiplier")
    axa.legend(loc="lower right", handlelength=1.3, borderpad=0.2, labelspacing=0.25)

    axb = fig.add_subplot(gs[0, 1])
    for dom in DOM_ORDER:
        x, y = _ecdf(dmult[dom])
        axb.plot(x, y, color=DOM_COLOR[dom], lw=1.6, zorder=3, drawstyle="steps-post")
    axb.set_xscale("symlog", linthresh=0.1, linscale=0.8)
    axb.set_xlim(0, 10); axb.set_ylim(0, 1.004)
    axb.set_xticks([0, 0.05, 0.1, 0.5, 1, 5])
    axb.set_xticklabels(["0", "0.05", "0.1", "0.5", "1", "5"])
    axb.set_xlabel("Absolute 15-min multiplier change"); axb.set_ylabel("Empirical CDF")
    soft_ygrid(axb); despine(axb); phead(axb, "(b) 15-min change")

    axc = fig.add_subplot(gs[0, 2])
    for dom in DOM_ORDER:
        g = fp[fp.domain == dom]
        axc.scatter(g.max_mult, g.mean_abs_change, s=20, marker=DOM_MARKER[dom],
                    facecolor=DOM_COLOR[dom], edgecolor="white", linewidth=0.4,
                    alpha=0.85, label=DOM_SHORT[dom], zorder=3)
    axc.set_xscale("log"); axc.set_xlim(0.9, 12)
    axc.set_xticks([1, 2, 3, 5, 10]); axc.set_xticklabels(["1", "2", "3", "5", "10"])
    axc.set_xlabel("Maximum demand multiplier")
    axc.set_ylabel("Mean absolute 15-min multiplier change")
    soft_ygrid(axc); despine(axc); phead(axc, "(c) Demand-domain fingerprint")
    axc.legend(loc="upper left", handlelength=1.0, borderpad=0.2,
               labelspacing=0.25, handletextpad=0.3)
    save(fig, "load_shift")


# ---- Figure 7 : waveform-specific diagnosis (2-D performance space) ----------
def fig07_waveform():
    cfg = "weighted_soft"
    wmark = {"pulse": "o", "ramp": "^"}; wcol = {"pulse": VERM, "ramp": BLUE}
    d = pd.read_csv(require("detection_by_waveform"))
    d = d[d.config.isin(MODEL_ORDER)].copy()
    dw = d[d.config == cfg]

    XL, YL = (0.18, 1.02), (0.80, 1.005)
    fig = plt.figure(figsize=(FULLW, 100 * MM))
    gs = GridSpec(2, 2, wspace=0.22, hspace=0.34, left=0.085, right=0.80, top=0.92, bottom=0.095)
    for k, dom in enumerate(DOM_ORDER):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        sub = dw[dw.domain == dom]
        for _, r in sub.iterrows():
            ax.plot(r.joint_macro_f1, r["binary_recall_fixed0.5"], marker=wmark[r.waveform],
                    ms=9.0, color=wcol[r.waveform], mec="white", mew=0.8,
                    linestyle="none", zorder=4)
        ax.set_xlim(*XL); ax.set_ylim(*YL)
        ax.set_title(f"({'abcd'[k]}) {DOM_LABEL[dom]}", loc="left", pad=8,
                     fontsize=8.4, fontweight="bold", color=INK)
        soft_xgrid(ax); soft_ygrid(ax); despine(ax)
        ax.set_ylabel("Binary recall at 0.5" if k % 2 == 0 else "")
        if k % 2 == 1:
            ax.set_yticklabels([])
        ax.set_xlabel("Joint seven-class macro F1" if k // 2 == 1 else "")
        if k // 2 == 0:
            ax.set_xticklabels([])
    wh = [Line2D([0], [0], marker=wmark[w], color="w", markerfacecolor=wcol[w],
                 markeredgecolor="white", markersize=8, label=w.capitalize())
          for w in ["pulse", "ramp"]]
    fig.legend(handles=wh, loc="center left", bbox_to_anchor=(0.805, 0.5), title="Waveform",
               title_fontsize=7.6, fontsize=7.2, handletextpad=0.3, labelspacing=0.4, frameon=False)
    save(fig, "waveform")


# ---- Figure 8 : class-specific precision / recall / F1 heatmaps --------------
def fig08_perclass():
    d = pd.read_csv(require("per_class_detection"))
    d = d[d.config == "weighted_soft"].copy()
    classes = [c for c, _ in CLASS_ROWS]; rowlabels = [lab for _, lab in CLASS_ROWS]
    doms = DOM_ORDER; collabels = [DOM_SHORT[x] for x in doms]
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]

    def matrix(metric):
        M = np.full((len(classes), len(doms)), np.nan)
        for i, c in enumerate(classes):
            for j, dom in enumerate(doms):
                r = d[(d["class"] == c) & (d.domain == dom)]
                if not r.empty:
                    M[i, j] = float(r.iloc[0][metric]) * 100.0
        return M

    fig = plt.figure(figsize=(FULLW, 84 * MM))
    gs = GridSpec(1, 3, wspace=0.56, left=0.11, right=0.985, top=0.80, bottom=0.12)
    for k, (mkey, mlab) in enumerate(metrics):
        ax = fig.add_subplot(gs[0, k]); M = matrix(mkey)
        im = ax.imshow(M, cmap=METRIC_CMAP[mkey], vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(range(len(doms)))
        ax.set_xticklabels(collabels, rotation=30, ha="right", fontsize=6.6)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(rowlabels if k == 0 else [])
        phead(ax, f"({'abc'[k]}) {mlab}", pad=12)
        for i in range(len(classes)):
            for j in range(len(doms)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                            fontsize=7.2, color=INK)
        for sep in (0.5, 3.5):
            ax.axhline(sep, color="white", lw=2.4)
        ax.set_xticks(np.arange(-0.5, len(doms), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(classes), 1), minor=True)
        ax.grid(which="minor", color="white", lw=1.0); ax.tick_params(which="minor", length=0)
        ax.tick_params(which="major", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=[0, 25, 50, 75, 100])
        cb.ax.tick_params(labelsize=6.2, length=0); cb.outline.set_visible(False)
        cb.set_label("", fontsize=6.8)  # values are percentages (stated in caption)
    ax0 = fig.axes[0]
    ax0.annotate("Measurement", xy=(-0.5, 2), xycoords=("axes fraction", "data"), rotation=90,
                 ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK)
    ax0.annotate("Control", xy=(-0.5, 5), xycoords=("axes fraction", "data"), rotation=90,
                 ha="center", va="center", fontsize=7.0, fontweight="bold", color=INK)
    save(fig, "perclass")


# ---- Figure 9 : physical mitigation and intervention trade-offs --------------
def fig09_mitigation():
    ps = pd.read_csv(require("policy_summary"))
    tgt = ps[ps.cls != 0]                                 # 84 targeted episodes per arm
    pool = tgt.groupby(["policy", "domain"]).mean_abs_dev_from_clean.mean().unstack()
    nomit = pool.loc["attacked_no_mitigation"]
    ne = pd.read_csv(require("normal_only_expanded"))
    pols = ["always_local", "oracle", "predicted_ungated",
            "predicted_fixed_gate", "predicted_optimized"]

    def daylevel(p, d):
        sub = tgt[tgt.domain == d]; reds = []
        for _, gg in sub.groupby("source_date"):
            a = gg[gg.policy == "attacked_no_mitigation"].mean_abs_dev_from_clean.mean()
            b = gg[gg.policy == p].mean_abs_dev_from_clean.mean()
            if a > 0:
                reds.append((a - b) / a * 100.0)
        return float(np.mean(reds)) if reds else np.nan

    red = pd.DataFrame([
        dict(policy=p, domain=d, abs_dev=float(pool.loc[p, d]),
             pooled_reduction_pct=float((nomit[d] - pool.loc[p, d]) / nomit[d] * 100.0),
             daylevel_reduction_pct=daylevel(p, d))
        for p in pols for d in DOM_ORDER])

    fig = plt.figure(figsize=(FULLW, 88 * MM))
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.0], wspace=0.48, left=0.145, right=0.805,
                  top=0.82, bottom=0.14)

    # (a) diverging pooled-mean reduction
    axa = fig.add_subplot(gs[0, 0])
    yr = {p: len(pols) - 1 - i for i, p in enumerate(pols)}
    axa.axvline(0.0, color=INK, lw=1.0, ls="--", zorder=2)
    jit = {"eulp_test": 0.24, "uci_test": 0.08, "opsd_test": -0.08, "opsd_raw_test": -0.24}
    for p in pols:
        for d in DOM_ORDER:
            r = red[(red.policy == p) & (red.domain == d)].iloc[0]
            axa.plot(r.pooled_reduction_pct, yr[p] + jit[d], marker=DOM_MARKER[d], ms=6.0,
                     color=DOM_COLOR[d], mec="white", mew=0.5, linestyle="none", zorder=4)
    axa.set_yticks(list(yr.values())); axa.set_yticklabels([POLICY_LABEL[p] for p in pols])
    axa.set_ylim(-0.6, len(pols) - 0.4); axa.set_xlim(-35, 108)
    axa.set_xlabel("Pooled-mean deviation reduction (%)")
    axa.text(-33, len(pols) - 0.4, "deterioration", fontsize=6.4, color=REFC, ha="left", va="center")
    soft_xgrid(axa); despine(axa, left=False); axa.tick_params(axis="y", length=0)
    phead(axa, "(a) Physical mitigation effectiveness")

    # (b) false-intervention vs targeted deviation
    axb = fig.add_subplot(gs[0, 1])
    pred = ["predicted_ungated", "predicted_fixed_gate", "predicted_optimized"]
    doms_b = ["eulp_test", "uci_test", "opsd_test"]
    for p in pred:
        for d in doms_b:
            fr = ne[(ne.policy == p) & (ne.domain == d)]
            if fr.empty:
                continue
            x = float(fr.iloc[0]["false_intervention_rate"]) * 100.0
            y = float(pool.loc[p, d]) * 1e6
            axb.plot(x, y, marker=POLICY_MARKER[p], ms=8.0, color=DOM_COLOR[d],
                     mec="white", mew=0.6, linestyle="none", zorder=4)
    axb.set_xlabel("Normal-episode dispatch-divergence rate (%)")
    axb.set_ylabel("Mean abs. voltage deviation,\ntargeted episodes ($10^{-6}$ p.u.)")
    axb.set_xlim(-3, 103); soft_ygrid(axb); despine(axb)
    phead(axb, "(b) Dispatch divergence vs. deviation")

    dh = [Line2D([0], [0], marker=DOM_MARKER[d], color="w", markerfacecolor=DOM_COLOR[d],
                 markeredgecolor="white", markersize=6.5, label=DOM_SHORT[d]) for d in DOM_ORDER]
    ph = [Line2D([0], [0], marker=POLICY_MARKER[p], color="w", markerfacecolor="#777777",
                 markeredgecolor="white", markersize=7, label=POLICY_LABEL[p]) for p in pred]
    l1 = fig.legend(handles=dh, loc="upper left", bbox_to_anchor=(0.81, 0.78), title="Domain",
                    title_fontsize=7.2, fontsize=7.0, handletextpad=0.3, labelspacing=0.3, frameon=False)
    fig.add_artist(l1)
    fig.legend(handles=ph, loc="upper left", bbox_to_anchor=(0.81, 0.45), title="Policy, panel (b)",
               title_fontsize=7.2, fontsize=7.0, handletextpad=0.3, labelspacing=0.3, frameon=False)
    save(fig, "mitigation")


# ---- Figure 10 : synchronized closed-loop case studies -----------------------
def fig10_trajectories():
    SEED, SELGATE = CONFIG.seed, CONFIG.sel_gate
    SCHED = (29.5, 59.5)                                  # 30 scheduled minutes 30..59
    STATE_FIX = {"CLEAR": "NORMAL", "REENTER": "MITIGATION"}
    AREA_C = {"A1": BLUE, "A2": ORANGE, "A3": GREEN}
    EP = [dict(eid="eulp_20180422_f01_nominal", title="(a) EULP pulse, true area A1",
               true_area="A1", target_area="A1"),
          dict(eid="opsd_20160626_f10_nominal", title="(b) OPSD-b ramp, true area A3",
               true_area="A3", target_area="A1")]

    vm = np.array(json.loads(require("node_inventory").read_text())["valid_mask"], bool)
    tr = pd.read_parquet(require("trajectories"))
    ov = pd.read_parquet(require("override_log"))
    ps = pd.read_csv(require("policy_summary"))
    rep = pd.read_parquet(require("rams_per_minute"))
    rep = rep[rep.policy == "predicted_optimized"]
    off = pd.read_parquet(require("test_scores_full"))
    off = off[(off.config == "weighted_soft") & (off.seed == SEED)]

    def nodedev(e, pol, clean_valid):
        a = tr[(tr.episode_id == e) & (tr.policy == pol)].sort_values("time_index")
        A = np.vstack(a.node_pu.map(lambda z: np.asarray(z, float)[vm]))
        return a.time_index.to_numpy(), np.max(np.abs(A - clean_valid), axis=1)

    def applied(e, pol, area):
        a = tr[(tr.episode_id == e) & (tr.policy == pol)].sort_values("time_index")
        return a.time_index.to_numpy(), a[f"applied_{area}"].to_numpy()

    fig = plt.figure(figsize=(FULLW, 172 * MM))
    outer = GridSpec(5, 2, height_ratios=[0.5, 1.0, 1.0, 1.0, 0.9], hspace=0.3, wspace=0.24,
                     left=0.1, right=0.83, top=0.95, bottom=0.055)

    for col, cfg in enumerate(EP):
        e = cfg["eid"]; ta = cfg["true_area"]; ga = cfg["target_area"]
        rp = rep[rep.episode_id == e].sort_values("t")
        t = rp.t.to_numpy(); anom = rp.anomaly.to_numpy()
        state = rp.state.map(lambda s: STATE_FIX.get(s, s)).to_numpy()
        T = int(t.max()) + 1
        of = off[off.episode_id == e].sort_values("time_index")
        offt = of.time_index.to_numpy(); offa = of.p_attack.to_numpy(); lab = of.label.to_numpy()
        eff = (lab != 0).astype(int)
        cl = tr[(tr.episode_id == e) & (tr.policy == "clean")].sort_values("time_index")
        CLEANv = np.vstack(cl.node_pu.map(lambda z: np.asarray(z, float)[vm]))
        realized = {ar: [] for ar in ["A1", "A2", "A3"]}
        for ar in ["A1", "A2", "A3"]:
            _, sa = applied(e, "predicted_optimized", ar); _, na = applied(e, "attacked_no_mitigation", ar)
            realized[ar] = list(np.where(np.abs(sa - na) > 0.5)[0])
        am = sum(len(v) for v in realized.values()); uniq = len(set(sum(realized.values(), [])))
        o = ov[(ov.episode_id == e) & (ov.policy == "predicted_optimized")]
        psr = ps[(ps.episode_id == e) & (ps.policy == "predicted_optimized")].iloc[0]

        ax1 = fig.add_subplot(outer[0, col])
        ax1.axvspan(*SCHED, color="#e6e6e6", zorder=0)
        ax1.fill_between(offt, 0, eff, step="mid", color=VERM, alpha=0.85, lw=0, zorder=3)
        ax1.set_ylim(0, 1.25); ax1.set_yticks([]); ax1.set_xlim(0, T - 1)
        ax1.set_title(cfg["title"], loc="left", pad=8, fontsize=8.2,
                      fontweight="bold", color=INK)
        if col == 0:
            ax1.set_ylabel("Reference eff.\ncorruption", fontsize=7.0)
        despine(ax1, left=False); ax1.tick_params(axis="y", length=0, labelbottom=False)

        ax2 = fig.add_subplot(outer[1, col], sharex=ax1)
        ax2.axvspan(*SCHED, color="#f0f0f0", zorder=0)
        ax2.plot(offt, offa, color="#b5b5b5", lw=1.0, ls=(0, (4, 2)), zorder=3)
        ax2.plot(t, anom, color=INK, lw=1.5, zorder=4)
        ax2.axhline(SELGATE, color=BLUE, lw=0.9, ls="--", zorder=2)
        ax2.set_ylim(-0.03, 1.03)
        if col == 0:
            ax2.set_ylabel("Anomaly\nevidence", fontsize=7.0)
            ax2.text(1.5, SELGATE + 0.02, f"gate {SELGATE:.2f}", fontsize=6.2, color=BLUE, va="bottom")
        soft_ygrid(ax2); despine(ax2); ax2.tick_params(labelbottom=False)

        ax3 = fig.add_subplot(outer[2, col], sharex=ax1)
        ax3.axvspan(*SCHED, color="#f0f0f0", zorder=0)
        for pol, c, lw, ls in [("clean", INK, 1.0, (0, (1, 1))),
                               ("attacked_no_mitigation", VERM, 1.1, "solid"),
                               ("predicted_optimized", BLUE, 1.4, "solid")]:
            xx, yy = applied(e, pol, ta); ax3.plot(xx, yy, color=c, lw=lw, ls=ls, zorder=3)
        if ga != ta:
            xx, yy = applied(e, "predicted_optimized", ga)
            ax3.plot(xx, yy, color=PURPLE, lw=1.1, ls=(0, (3, 1, 1, 1)), zorder=3)
        ax3.axhline(0, color=REFC, lw=0.6, zorder=1)
        ax3.set_ylabel((f"BESS power\n(kW), area {ta}") if col == 0 else f"area {ta}", fontsize=7.0)
        soft_ygrid(ax3); despine(ax3); ax3.tick_params(labelbottom=False)

        ax4 = fig.add_subplot(outer[3, col], sharex=ax1)
        ax4.axvspan(*SCHED, color="#f0f0f0", zorder=0)
        for pol in ["attacked_no_mitigation", "predicted_optimized", "always_local"]:
            xx, dv = nodedev(e, pol, CLEANv)
            ax4.plot(xx, dv * 1e3, color=POLICY_COLOR[pol], lw=1.3, zorder=3)
        ax4.set_ylim(0, 7)                       # shared scale across both cases
        if col == 0:
            ax4.set_ylabel("Max node-phase\ndev. ($10^{-3}$ p.u.)", fontsize=7.0)
        soft_ygrid(ax4); despine(ax4); ax4.tick_params(labelbottom=False)

        ax5 = fig.add_subplot(outer[4, col], sharex=ax1)
        runs = []; s0 = state[0]; a0 = t[0]
        for i in range(1, len(state)):
            if state[i] != state[i - 1]:
                runs.append((a0, t[i], s0)); s0 = state[i]; a0 = t[i]
        runs.append((a0, T, s0))
        for a, b, st in runs:
            ax5.axvspan(a - 0.5, b - 0.5, ymin=0.55, ymax=0.98,
                        color=STATE_COLOR.get(st, "#ccc"), lw=0, zorder=2)
        ax5.plot(o.t.to_numpy(), np.full(len(o), 0.36), "|", color=AREA_C[ga], ms=6, mew=1.2, zorder=4)
        for ar in ["A1", "A2", "A3"]:
            if realized[ar]:
                ax5.plot(realized[ar], np.full(len(realized[ar]), 0.14), "|",
                         color=AREA_C[ar], ms=6, mew=1.0, zorder=4)
        ax5.set_ylim(0, 1.0); ax5.set_xlim(0, T - 1)
        ax5.set_yticks([0.76, 0.36, 0.14])
        ax5.set_yticklabels(["RAMS state", "Requested (A1)", "Realized change"] if col == 0 else [],
                            fontsize=6.3)
        ax5.set_xlabel("Episode-local time (min)")
        ax5.tick_params(axis="x", labelbottom=True, labelsize=7.0); ax5.tick_params(axis="y", length=0)
        despine(ax5, left=False)
        print(f"  {e}: requested {int(psr.requested_override_ticks)} ({ga}); "
              f"realized {am} area-min over {uniq} min")

    state_h = [Patch(facecolor=STATE_COLOR[s], label=s.capitalize()) for s in STATE_ORDER]
    dev_h = [Line2D([0], [0], color=POLICY_COLOR[p], lw=1.6, label=POLICY_LABEL[p])
             for p in ["attacked_no_mitigation", "predicted_optimized", "always_local"]]
    bess_h = [Line2D([0], [0], color=INK, lw=1.0, ls=(0, (1, 1)), label="Matched clean"),
              Line2D([0], [0], color=VERM, lw=1.1, label="No mitigation"),
              Line2D([0], [0], color=BLUE, lw=1.4, label="Selected-gate"),
              Line2D([0], [0], color=PURPLE, lw=1.1, ls=(0, (3, 1, 1, 1)), label="Selected-gate, mistargeted A1")]
    anom_h = [Line2D([0], [0], color=INK, lw=1.5, label="Replay (closed-loop)"),
              Line2D([0], [0], color="#b5b5b5", lw=1.0, ls=(0, (4, 2)), label="Offline reference")]
    area_h = [Line2D([0], [0], color=AREA_C[a], lw=0, marker="|", ms=7, mew=1.4, label=a)
              for a in ["A1", "A2", "A3"]]
    y0 = 0.955
    for title, handles in [("Anomaly (row 2)", anom_h), ("BESS power (row 3)", bess_h),
                           ("Deviation (row 4)", dev_h), ("RAMS state (row 5)", state_h),
                           ("Markers: area (rows 1,5)", area_h)]:
        lg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.835, y0), title=title,
                        title_fontsize=7.0, fontsize=6.6, handletextpad=0.4, labelspacing=0.28,
                        borderpad=0.2, frameon=False)
        fig.add_artist(lg); y0 -= 0.052 * (len(handles) + 1.7)
    save(fig, "trajectories")


# ---- Supplement to Fig 5 : unseen-severity generalization --------------------
def fig_supp_severity():
    cs = pd.read_csv(require("cross_severity"))
    STRESS = ["eulp_stress", "uci_stress", "opsd_stress", "opsd_raw_stress"]
    SLAB = {"eulp_stress": "EULP (stress)", "uci_stress": "UCI (stress)",
            "opsd_stress": "OPSD-b (stress)", "opsd_raw_stress": "OPSD-r (stress)"}
    yorder = list(reversed(MODEL_ORDER)); ypos = {m: i for i, m in enumerate(yorder)}

    fig = plt.figure(figsize=(FULLW, 70 * MM))
    gs = GridSpec(1, 4, wspace=0.24, left=0.17, right=0.985, top=0.82, bottom=0.22)
    for j, dom in enumerate(STRESS):
        ax = fig.add_subplot(gs[0, j]); sub = cs[cs.domain == dom].set_index("config")
        for m in yorder:
            if m not in sub.index:
                continue
            mu = float(sub.loc[m, "mean"]); sd = float(sub.loc[m, "std"]); y = ypos[m]
            hi = m == PROPOSED
            ax.errorbar(mu, y, xerr=sd, fmt="none", ecolor=MODEL_COLOR[m],
                        elinewidth=1.2 if hi else 1.0, capsize=2.0, alpha=0.9, zorder=3)
            ax.plot(mu, y, "o", ms=6.0 if hi else 4.6, color=MODEL_COLOR[m],
                    mec=INK if hi else "white", mew=0.9 if hi else 0.5, zorder=4)
        ax.set_xlim(0.15, 0.9); ax.set_ylim(-0.6, len(yorder) - 0.4)
        ax.set_yticks(range(len(yorder)))
        ax.set_yticklabels([MODEL_SHORT[m] for m in yorder] if j == 0 else [])
        ax.set_title(f"({'abcd'[j]}) {SLAB[dom]}", loc="left", pad=6, fontsize=7.6,
                     fontweight="bold", color=INK)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8])
        soft_xgrid(ax); despine(ax, left=False); ax.tick_params(axis="y", length=0)
    fig.supxlabel("Seven-class macro F1", fontsize=8.0, y=0.04)
    save(fig, "detection_severity")


# ---- Supplement to Fig 9 : paired policy comparisons (forest plot) -----------
def fig_supp_paired_policy():
    pp = pd.read_csv(require("paired_policy_comparison"))
    pp = pp[pp.metric == "dev_reduction_pct"].copy()
    pairs = pp[["policy_a", "policy_b"]].drop_duplicates().values.tolist()

    fig = plt.figure(figsize=(FULLW, 92 * MM))
    ax = fig.add_axes([0.40, 0.12, 0.57, 0.82])
    y = 0.0; yticks, ylabels, blockspan, rows = [], [], {}, []
    for (pa, pb) in pairs:
        ys = []
        for dom in DOM_ORDER:
            r = pp[(pp.policy_a == pa) & (pp.policy_b == pb) & (pp.domain == dom)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append((y, r.median_diff, r.ci95_lo, r.ci95_hi, dom))
            yticks.append(y); ylabels.append(DOM_SHORT[dom]); ys.append(y); y += 1.0
        blockspan[(pa, pb)] = (min(ys), max(ys)); y += 1.0
    ymax = y
    ax.axvline(0.0, color=INK, lw=1.0, ls="--", zorder=2)
    for (yy, md, lo, hi, dom) in rows:
        r = ymax - yy
        ax.plot([lo, hi], [r, r], color=DOM_COLOR[dom], lw=1.5, solid_capstyle="round", zorder=3)
        ax.plot(md, r, DOM_MARKER[dom], ms=5.8, color=DOM_COLOR[dom], mec="white", mew=0.6, zorder=4)
    ax.set_yticks([ymax - t for t in yticks]); ax.set_yticklabels(ylabels)
    for (pa, pb), (a, b) in blockspan.items():
        lab = f"{POLICY_LABEL[pa]}\nminus {POLICY_LABEL[pb]}"
        ax.text(-0.345, ymax - (a + b) / 2.0, lab, transform=ax.get_yaxis_transform(),
                ha="center", va="center", fontsize=7.0, fontweight="bold", linespacing=1.1)
    ax.set_ylim(0.3, ymax + 0.7)
    ax.set_xlabel("Paired difference in mean day-level deviation reduction (percentage points),\n"
                  "day-grouped bootstrap median and 95% interval  (n = 7 source days)")
    soft_xgrid(ax); despine(ax, left=False); ax.tick_params(axis="y", length=0)
    save(fig, "mitigation_paired")


# ==============================================================================
#  RUNNER
# ==============================================================================
# figure name -> (builder, [input keys it needs])
FIGURES = {
    "detection":          (fig05_detection,        ["cross_domain_detection", "paired_model_comparison"]),
    "load_shift":         (fig06_load_shift,        ["load_eulp", "load_uci", "load_opsd", "load_opsd_raw"]),
    "waveform":           (fig07_waveform,          ["detection_by_waveform"]),
    "perclass":           (fig08_perclass,          ["per_class_detection"]),
    "mitigation":         (fig09_mitigation,        ["policy_summary", "normal_only_expanded"]),
    "trajectories":       (fig10_trajectories,      ["node_inventory", "trajectories", "override_log",
                                                     "policy_summary", "rams_per_minute", "test_scores_full"]),
    "detection_severity": (fig_supp_severity,       ["cross_severity"]),
    "mitigation_paired":  (fig_supp_paired_policy,  ["paired_policy_comparison"]),
}


def check_inputs():
    """Print which inputs each figure needs and whether they are present."""
    print(f"data_root = {CONFIG.data_root.expanduser().resolve()}\n")
    for name, (_, keys) in FIGURES.items():
        missing = [k for k in keys if not CONFIG.path(k).exists()]
        status = "READY" if not missing else f"MISSING {missing}"
        print(f"  {name:20s} {status}")
    print()


def build_all(only=None):
    """Build every figure whose inputs are present (or only the names in `only`)."""
    CONFIG.out_dir.expanduser().mkdir(parents=True, exist_ok=True)
    names = only or list(FIGURES)
    ok, skipped = [], []
    for name in names:
        builder, keys = FIGURES[name]
        missing = [k for k in keys if not CONFIG.path(k).exists()]
        if missing:
            print(f"[skip] {name}: missing inputs {missing}")
            skipped.append(name); continue
        try:
            print(f"[build] {name}")
            builder(); ok.append(name)
        except Exception as ex:                       # keep going; report the rest
            print(f"[error] {name}: {type(ex).__name__}: {ex}")
            skipped.append(name)
    print(f"\nDone. built={ok}  skipped={skipped}")
    print(f"Output folder: {CONFIG.out_dir.expanduser().resolve()}")


# ==============================================================================
#  GOOGLE DRIVE / COLAB DATA SETUP  (helpers)
# ==============================================================================
#  The generator needs the input artifacts (see DATA MANIFEST) under
#  CONFIG.data_root, laid out as an "fml_data/" folder:
#      fml_data/tables/...  mitigation/...  outputs/...  manifests/...  processed/...
#  Pick ONE of the setup options in the __main__ block below. These helpers
#  support all of them. They no-op gracefully outside Colab.
# ==============================================================================
import zipfile


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def mount_drive(mount_point: str = "/content/drive"):
    """Mount Google Drive in Colab (prompts for authorization once)."""
    if not in_colab():
        print("Not running in Colab; skipping Drive mount."); return None
    from google.colab import drive
    drive.mount(mount_point)
    print(f"Drive mounted at {mount_point}")
    return Path(mount_point)


def use_data_folder(folder) -> Path:
    """Point CONFIG.data_root at an existing fml_data folder (local or on Drive)."""
    p = Path(folder).expanduser()
    CONFIG.data_root = p
    print(f"CONFIG.data_root -> {p.resolve() if p.exists() else p}  (exists={p.exists()})")
    return p


def unzip_bundle(zip_path, dest: str = "/content/fml_bundle") -> Path:
    """Extract fml_data.zip and set CONFIG.data_root to the fml_data folder inside."""
    zp = Path(zip_path).expanduser()
    if not zp.exists():
        raise FileNotFoundError(f"Zip not found: {zp}")
    dest = Path(dest).expanduser(); dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        z.extractall(dest)
    root = dest / "fml_data"
    if not root.exists():                     # zip may not contain the top folder
        root = dest
    return use_data_folder(root)


def upload_and_setup() -> Path:
    """Colab only: prompt to upload fml_data.zip, then extract and wire it up."""
    if not in_colab():
        print("Not in Colab; use unzip_bundle('/path/to/fml_data.zip') instead."); return CONFIG.data_root
    from google.colab import files
    up = files.upload()                       # choose fml_data.zip
    name = next(iter(up))
    return unzip_bundle(name, dest="/content/fml_bundle")


def drive_list(folder):
    """List the files/subfolders under a Drive (or any) folder, for a quick check."""
    p = Path(folder).expanduser()
    if not p.exists():
        print(f"Not found: {p}"); return []
    items = sorted(p.iterdir())
    for it in items:
        tag = "dir " if it.is_dir() else "file"
        print(f"  [{tag}] {it.name}")
    return items


def drive_read(path):
    """Read one artifact by extension (.csv/.parquet/.json) for inspection."""
    p = Path(path).expanduser()
    if p.suffix == ".csv":
        return pd.read_csv(p)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".json":
        return json.loads(p.read_text())
    raise ValueError(f"Unsupported extension: {p.suffix}")


# ==============================================================================
#  MAIN  —  choose one setup option, then render
# ==============================================================================
if __name__ == "__main__":
    _ensure_deps()

    # ---- DEFAULT (running inside the FDL-DER repo) ----------------------------
    # Regenerates every figure from the frozen results/ shipped with the repo.
    _repo = Path(__file__).resolve().parents[1]
    if (_repo / "results").exists():
        use_data_folder(_repo / "results")
        CONFIG.out_dir = _repo / "figures" / "out"

    # ---- OPTION A : upload the zip directly (simplest in Colab) ---------------
    # upload_and_setup()                    # prompts for fml_data.zip, extracts it

    # ---- OPTION B : mount Google Drive, then extract a zip stored on Drive ----
    # mount_drive()                                           # one-time auth
    # unzip_bundle("/content/drive/MyDrive/fml_data.zip")     # -> /content/fml_bundle/fml_data

    # ---- OPTION C : mount Google Drive, point at an fml_data FOLDER on Drive --
    # mount_drive()
    # use_data_folder("/content/drive/MyDrive/fml_data")
    # drive_list(CONFIG.data_root / "tables")                 # optional sanity check

    # ---- OPTION D : running locally with fml_data/ beside this script ---------
    # use_data_folder("fml_data")

    # Where PNG/PDF/SVG are written (e.g. onto Drive so outputs persist):
    # CONFIG.out_dir = Path("/content/drive/MyDrive/figures_out")

    check_inputs()
    build_all()
