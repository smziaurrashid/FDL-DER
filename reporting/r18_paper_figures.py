"""Generate the 3 manuscript figures that are not direct reuses:
load_shift (4-arm demand volatility + distribution), waveform (pulse/ramp detection),
perclass (weighted-soft per-class P/R/F1 across 4 arms). Vector PDF+PNG from verified data."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43
FIG = V43 / "manuscript/figures"; TAB = V43 / "tables"
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
DOM = ["eulp_test", "uci_test", "opsd_test", "opsd_raw_test"]
DOML = ["EULP", "UCI", "OPSD\n(bounded)", "OPSD\n(raw)"]


def save(fig, n):
    fig.tight_layout(); fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{n}.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def load_shift():
    doms = [("eulp", "EULP"), ("uci", "UCI"), ("opsd", "OPSD (bounded)"), ("opsd_raw", "OPSD (raw)")]
    vol, dens = [], []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for key, lab in doms:
        p = V42 / f"data/processed/{key}/load_profiles_15min.parquet"
        df = pd.read_parquet(p)
        v = []
        for a, g in df.groupby("area"):
            s = g.sort_values("interval15")["agg_kw"].to_numpy().astype(float)
            s = s / np.nanmean(s[s > 0])
            v.append(np.nanmean(np.abs(np.diff(s))))
        vol.append(np.nanmean(v))
        allm = df["agg_kw"].to_numpy().astype(float); allm = allm[np.isfinite(allm)]
        allm = allm / np.median(allm[allm > 0]); dens.append((lab, allm))
    axes[0].bar(range(4), vol, color=["#1f77b4", "#2ca02c", "#d62728", "#7030a0"])
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels(DOML, fontsize=8)
    axes[0].set_ylabel("mean abs interval-to-interval\nmultiplier change")
    axes[0].set_title("Demand volatility by arm"); axes[0].grid(alpha=0.3, axis="y")
    for i, val in enumerate(vol):
        axes[0].text(i, val, f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    for lab, m in dens:
        axes[1].hist(m, bins=60, range=(0, 5), histtype="step", lw=1.4, density=True, label=lab)
    axes[1].set_xlabel("normalized area load (median=1)"); axes[1].set_ylabel("density")
    axes[1].set_title("Normalized demand distribution"); axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)
    save(fig, "load_shift")


def waveform():
    d = pd.read_csv(TAB / "detection_by_waveform.csv")
    d = d[d.config == "weighted_soft"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9)); x = np.arange(4); w = 0.36
    for j, wf in enumerate(["pulse", "ramp"]):
        vals = [float(d[(d.domain == dm) & (d.waveform == wf)].joint_macro_f1.iloc[0]) for dm in DOM]
        axes[0].bar(x + (j - 0.5) * w, vals, w, label=wf)
    axes[0].set_xticks(x); axes[0].set_xticklabels(DOML, fontsize=8); axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("seven-class macro F1"); axes[0].set_title("Joint classification by waveform")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3, axis="y")
    for j, wf in enumerate(["pulse", "ramp"]):
        vals = [float(d[(d.domain == dm) & (d.waveform == wf)]["binary_recall_fixed0.5"].iloc[0]) for dm in DOM]
        axes[1].bar(x + (j - 0.5) * w, vals, w, label=wf)
    axes[1].set_xticks(x); axes[1].set_xticklabels(DOML, fontsize=8); axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("binary recall (fixed 0.5)"); axes[1].set_title("Binary recall by waveform")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3, axis="y")
    save(fig, "waveform")


def perclass():
    pc = pd.read_csv(TAB / "per_class_detection.csv"); pc = pc[pc.config == "weighted_soft"]
    classes = ["normal", "meas_A1", "meas_A2", "meas_A3", "ctrl_A1", "ctrl_A2", "ctrl_A3"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, metric, ttl in zip(axes, ["precision", "recall", "f1"], ["Precision", "Recall", "F1"]):
        M = np.array([[float(pc[(pc.domain == dm) & (pc.class_name == cl)][metric].iloc[0]) for dm in DOM] for cl in classes])
        im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(4)); ax.set_xticklabels(DOML, fontsize=7, rotation=0)
        ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=7)
        ax.set_title(ttl)
        for i in range(len(classes)):
            for j in range(4):
                ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=5.5)
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    fig.suptitle("Weighted-soft per-class metrics across the four evaluation arms", y=1.02)
    save(fig, "perclass")


if __name__ == "__main__":
    load_shift(); waveform(); perclass()
    print("generated:", sorted(p.name for p in FIG.glob("*.pdf")))
