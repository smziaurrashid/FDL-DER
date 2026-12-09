"""Publication-grade figure generation (matplotlib, vector + raster)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 320, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
    "axes.spines.right": False, "figure.autolayout": True,
})
PALETTE = ["#2f6f9f", "#d98434", "#3a8a5f", "#b0484b", "#6a5a9a", "#8a8a8a"]
CLASS_NAMES = ["normal", "meas-A1", "meas-A2", "meas-A3", "ctrl-A1", "ctrl-A2", "ctrl-A3"]


STAMP_TEXT = "NON-PUBLICATION\nEULP synthetic · UCI/OPSD real"


def _stamp(fig, nonpub):
    if nonpub:
        fig.text(0.5, 0.5, STAMP_TEXT,
                 ha="center", va="center", fontsize=24, color="0.85",
                 rotation=30, alpha=0.35, zorder=0)


def _save(fig, path):
    p = Path(path)
    fig.savefig(p.with_suffix(".png"))
    fig.savefig(p.with_suffix(".pdf"))
    plt.close(fig)


def fig_cross_domain_detection(agg: pd.DataFrame, outstem, nonpub):
    configs = ["local_only", "centralized_rf", "uniform_soft", "weighted_hard",
               "weighted_soft", "splitnn_avgpool"]
    domains = ["eulp_test", "uci_test", "opsd_test"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(configs)); w = 0.26
    for i, dom in enumerate(domains):
        vals = [float(agg[(agg.config == c) & (agg.domain == dom)]["macro_f1_mean"].iloc[0])
                if not agg[(agg.config == c) & (agg.domain == dom)].empty else 0 for c in configs]
        errs = [float(agg[(agg.config == c) & (agg.domain == dom)]["macro_f1_std"].fillna(0).iloc[0])
                if not agg[(agg.config == c) & (agg.domain == dom)].empty else 0 for c in configs]
        ax.bar(x + (i - 1) * w, vals, w, yerr=errs, capsize=2, label=dom.replace("_test", ""),
               color=PALETTE[i])
    ax.set_xticks(x); ax.set_xticklabels([c.replace("_", "\n") for c in configs], fontsize=8)
    ax.set_ylabel("macro-F1"); ax.set_ylim(0, 1)
    ax.set_title("Cross-domain detection (7-class) macro-F1")
    ax.legend(title="domain", loc="upper left", fontsize=8)
    _stamp(fig, nonpub); _save(fig, outstem)


def fig_confusion(metrics_rows, outstem, nonpub, config="weighted_soft"):
    domains = ["eulp_test", "uci_test", "opsd_test"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, dom in zip(axes, domains):
        cms = [r["confusion_matrix"] for r in metrics_rows
               if r["config"] == config and r["domain"] == dom]
        if not cms:
            continue
        cm = np.sum([np.array(c) for c in cms], axis=0).astype(float)
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(7)); ax.set_yticks(range(7))
        ax.set_xticklabels(CLASS_NAMES, rotation=90, fontsize=6)
        ax.set_yticklabels(CLASS_NAMES, fontsize=6)
        ax.set_title(f"{config}  |  {dom.replace('_test','')}", fontsize=9)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        for i in range(7):
            for j in range(7):
                if cmn[i, j] > 0.02:
                    ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center",
                            fontsize=5, color="black" if cmn[i, j] < 0.6 else "white")
    _stamp(fig, nonpub); _save(fig, outstem)


def fig_domain_shift(proc_dir: Path, domains, outstem, nonpub):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, dom in enumerate(domains):
        df = pd.read_parquet(Path(proc_dir) / dom / "load_profiles_15min.parquet")
        prof = df.groupby("interval15")["multiplier"].mean()
        q10 = df.groupby("interval15")["multiplier"].quantile(0.1)
        q90 = df.groupby("interval15")["multiplier"].quantile(0.9)
        h = prof.index * 0.25
        ax.plot(h, prof.values, color=PALETTE[i], label=dom, lw=2)
        ax.fill_between(h, q10.values, q90.values, color=PALETTE[i], alpha=0.15)
    ax.set_xlabel("hour of day"); ax.set_ylabel("normalized load multiplier")
    ax.set_title("Load-profile domain shift (mean, 10-90% band)")
    ax.legend(); _stamp(fig, nonpub); _save(fig, outstem)


def fig_rams(agg_mit: pd.DataFrame, outstem, nonpub):
    policies = ["attacked_no_mitigation", "oracle", "predicted_ungated",
                "predicted_fixed_gate", "predicted_optimized", "always_local"]
    policies = [p for p in policies if p in set(agg_mit.policy)]
    domains = sorted(agg_mit.domain.unique())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(policies)); w = 0.26
    for i, dom in enumerate(domains):
        vals = [float(agg_mit[(agg_mit.policy == p) & (agg_mit.domain == dom)]["mean_dev"].iloc[0])
                if not agg_mit[(agg_mit.policy == p) & (agg_mit.domain == dom)].empty else 0
                for p in policies]
        ax.bar(x + (i - 1) * w, vals, w, label=dom.replace("_test", ""), color=PALETTE[i])
    ax.set_xticks(x); ax.set_xticklabels([p.replace("_", "\n") for p in policies], fontsize=8)
    ax.set_ylabel("mean |voltage dev. from clean| (p.u.)")
    ax.set_title("Closed-loop RAMS: physical deviation by policy")
    ax.legend(title="domain", fontsize=8); _stamp(fig, nonpub); _save(fig, outstem)


def fig_trajectory(traj: pd.DataFrame, episode_id, outstem, nonpub, target_area="A1"):
    sub = traj[traj.episode_id == episode_id]
    if sub.empty:
        return False
    clean = sub[sub.policy == "clean"].sort_values("time_index")
    if clean.empty:
        return False
    vcol = f"phys_v_{target_area}"
    vclean = clean.set_index("time_index")[vcol]
    fig, ax = plt.subplots(figsize=(8.2, 4.3))
    colors = {"attacked_no_mitigation": "#b0484b", "predicted_ungated": "#d98434",
              "predicted_fixed_gate": "#6a5a9a", "predicted_optimized": "#2f6f9f",
              "oracle": "#3a8a5f", "always_local": "#8a8a8a"}
    for pol, c in colors.items():
        s = sub[sub.policy == pol].sort_values("time_index").set_index("time_index")
        if s.empty:
            continue
        dev = (s[vcol] - vclean).reindex(vclean.index) * 1000.0  # millivolt-pu
        ax.plot(dev.index, dev.values, label=pol, color=c, lw=1.8)
    # shade disturbance window (onset 30, duration 30 for nominal episodes)
    ax.axvspan(30, 60, color="0.85", alpha=0.4, lw=0, label="attack window")
    ax.axhline(0, ls="--", color="0.4", lw=0.8)
    ax.set_xlabel("minute"); ax.set_ylabel(f"{target_area} voltage deviation\nfrom matched clean (mp.u.)")
    ax.set_title(f"Closed-loop recovery — {episode_id} (target {target_area})")
    ax.legend(fontsize=8, ncol=2); _stamp(fig, nonpub); _save(fig, outstem)
    return True
