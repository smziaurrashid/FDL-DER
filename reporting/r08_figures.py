"""v4.3 R08 - 10 manuscript figures from frozen/corrected artifacts (PNG+PDF)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42
TAB = V43 / "tables"; FIG = V43 / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 140, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.axisbelow": True})
DOM = ["eulp_test", "uci_test", "opsd_test", "opsd_raw_test"]
DOML = ["EULP", "UCI", "OPSD\n(bounded)", "OPSD\n(raw)"]
C = {"centralized_rf": "#1f77b4", "weighted_soft": "#d62728", "uniform_soft": "#2ca02c",
     "weighted_hard": "#9467bd", "splitnn_avgpool": "#ff7f0e", "local_only_mean": "#7f7f7f", "local_only": "#7f7f7f"}
PLABEL = {"always_local": "Always-local", "oracle": "Oracle", "predicted_ungated": "Ungated",
          "predicted_fixed_gate": "Fixed gate", "predicted_optimized": "Optimized"}


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"{name}.png", bbox_inches="tight"); fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def f1_detection():
    d = pd.read_csv(OUT42 / "tables/cross_domain_detection.csv")
    try:
        ci = pd.read_csv(OUT42 / "tables/cross_domain_bootstrap_ci.csv")
    except Exception:
        ci = None
    cfgs = ["centralized_rf", "weighted_soft", "uniform_soft", "weighted_hard", "splitnn_avgpool", "local_only"]
    fig, ax = plt.subplots(figsize=(8, 4.2)); w = 0.14
    x = np.arange(len(DOM))
    for i, cf in enumerate(cfgs):
        vals, los, his = [], [], []
        for dom in DOM:
            row = d[(d.config == cf) & (d.domain == dom)]
            v = float(row.macro_f1_mean.iloc[0]) if len(row) else np.nan
            vals.append(v)
            lo = hi = v
            if ci is not None:
                c = ci[(ci.config == cf) & (ci.domain == dom)]
                if len(c):
                    lo, hi = float(c.ci95_lo.iloc[0]), float(c.ci95_hi.iloc[0])
            los.append(v - lo); his.append(hi - v)
        ax.bar(x + (i - 2.5) * w, vals, w, label=cf.replace("_", " "), color=C.get(cf, None),
               yerr=[los, his], capsize=2, error_kw={"elinewidth": 0.7})
    ax.set_xticks(x); ax.set_xticklabels(DOML); ax.set_ylabel("7-class macro-F1")
    ax.set_title("Cross-domain detection (mean over 3 seeds; source-day 95% bootstrap CI)")
    ax.legend(ncol=3, fontsize=7, loc="upper right"); ax.set_ylim(0, 1)
    save(fig, "fig01_cross_domain_detection")


def f2_binary_joint():
    b = pd.read_csv(TAB / "binary_threshold_analysis.csv")
    d = pd.read_csv(OUT42 / "tables/cross_domain_detection.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    bw = b[(b.config == "weighted_soft")]
    x = np.arange(len(DOM))
    for j, sch in enumerate(["fixed_0.5", "val_maxF1"]):
        vals = [float(bw[(bw.domain == dm) & (bw.scheme == sch)].binary_f1.iloc[0]) for dm in DOM]
        axes[0].bar(x + (j - 0.5) * 0.35, vals, 0.35, label=sch)
    axes[0].set_xticks(x); axes[0].set_xticklabels(DOML, fontsize=7); axes[0].set_ylabel("binary F1")
    axes[0].set_title("Binary detection: fixed 0.5 vs\nvalidation-selected threshold (weighted-soft)"); axes[0].legend(fontsize=7); axes[0].set_ylim(0, 1)
    for cf in ["centralized_rf", "weighted_soft", "splitnn_avgpool"]:
        vals = [float(d[(d.config == cf) & (d.domain == dm)].macro_f1_mean.iloc[0]) for dm in DOM]
        axes[1].plot(DOML, vals, "o-", label=cf.replace("_", " "), color=C.get(cf))
    axes[1].set_ylabel("7-class macro-F1"); axes[1].set_title("Joint classification by domain"); axes[1].legend(fontsize=7); axes[1].set_ylim(0, 1)
    save(fig, "fig02_binary_and_joint")


def f3_efficiency():
    t = json.load(open(OUT42 / "models/timings.json")); r = next(x for x in t if x["seed"] == 42)
    d = pd.read_csv(OUT42 / "tables/cross_domain_detection.csv")
    lat = {"weighted_soft": r["latency_fusion_pipeline_serial"]["median_ms"],
           "centralized_rf": r["latency_centralized"]["median_ms"],
           "splitnn_avgpool": r["latency_splitnn"]["median_ms"]}
    size = {"weighted_soft": sum(r["model_size_bytes"][f"local_rf_{a}"] for a in ["A1", "A2", "A3"]) / 1e6,
            "centralized_rf": r["model_size_bytes"]["central_rf"] / 1e6,
            "splitnn_avgpool": r["model_size_bytes"]["splitnn"] / 1e6}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for cf, l in lat.items():
        mf = float(d[(d.config == cf) & (d.domain == "uci_test")].macro_f1_mean.iloc[0])
        ax.scatter(l, mf, s=max(30, size[cf] * 30), color=C.get(cf), alpha=0.75, edgecolors="k", linewidths=0.5)
        ax.annotate(f"{cf.replace('_',' ')}\n({size[cf]:.2f} MB)", (l, mf), fontsize=7,
                    xytext=(6, 4), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("median inference latency (ms, log)"); ax.set_ylabel("UCI macro-F1")
    ax.set_title("Accuracy–efficiency trade-off (marker area ∝ model storage)")
    save(fig, "fig03_accuracy_efficiency")


def f4_gate():
    g = pd.read_csv(OUT42 / "tables/gate_selection_results.csv")
    sg = json.loads((OUT42 / "mitigation/selected_gate.json").read_text())
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    sc = ax.scatter(g.false_act_rate, g.correct_rate, c=g.cost, cmap="viridis_r", s=40, edgecolors="k", linewidths=0.4)
    opt = sg["optimized_closed_loop"]
    row = g[(g.threshold == opt["threshold"]) & (g.persistence == opt["persistence"])]
    if len(row):
        ax.scatter(row.false_act_rate, row.correct_rate, s=240, marker="*", color="red", edgecolors="k", label=f"selected (t={opt['threshold']},p={opt['persistence']})", zorder=5)
    ax.set_xlabel("validation false-activation rate"); ax.set_ylabel("validation correct-activation rate")
    ax.set_title("Gate operating points (24 offline trials; colour=cost)\nfinal chosen by closed-loop validation")
    plt.colorbar(sc, ax=ax, label="offline cost"); ax.legend(fontsize=8)
    save(fig, "fig04_gate_operating_points")


def f5_recovery():
    m = pd.read_csv(OUT42 / "tables/cross_domain_mitigation.csv")
    pols = ["always_local", "oracle", "predicted_ungated", "predicted_fixed_gate", "predicted_optimized"]
    fig, ax = plt.subplots(figsize=(8.5, 4.3)); w = 0.16; x = np.arange(len(DOM))
    for i, p in enumerate(pols):
        vals = [float(m[(m.policy == p) & (m.domain == dm)].dev_reduction_pct.iloc[0]) if len(m[(m.policy == p) & (m.domain == dm)]) else np.nan for dm in DOM]
        ax.bar(x + (i - 2) * w, vals, w, label=PLABEL[p])
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(DOML)
    ax.set_ylabel("voltage-deviation reduction vs\nno-mitigation (%)")
    ax.set_title("Physical recovery — all policies (negative = policy worsened voltage)")
    ax.legend(ncol=5, fontsize=7.5, loc="lower left"); save(fig, "fig05_physical_recovery")


def f6_traj():
    traj = pd.read_parquet(OUT42 / "mitigation/trajectories.parquet")
    inv = json.loads((V42 / "manifests/node_inventory.json").read_text()); vm = np.array(inv["valid_mask"], bool)
    # pick an attacked EULP episode (success) and an OPSD one (failure) by cls!=0
    def series(eid, pol):
        s = traj[(traj.episode_id == eid) & (traj.policy == pol)].sort_values("time_index")
        return s["sys_vmin"].to_numpy()
    att = traj[(traj.cls != 0)]
    eul = att[att.domain == "eulp_test"].episode_id.iloc[0]
    ops = att[att.domain == "opsd_test"].episode_id.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, eid, ttl in [(axes[0], eul, "EULP attacked episode"), (axes[1], ops, "OPSD attacked episode")]:
        for pol, col in [("clean", "k"), ("attacked_no_mitigation", "#999"), ("always_local", "#d62728"), ("predicted_optimized", "#1f77b4")]:
            y = series(eid, pol)
            if len(y):
                ax.plot(y, label=PLABEL.get(pol, pol), color=col, lw=1.3, ls="--" if pol == "clean" else "-")
        ax.axhline(0.95, color="orange", lw=0.7, ls=":"); ax.set_title(ttl); ax.set_xlabel("minute"); ax.legend(fontsize=7)
    axes[0].set_ylabel("system min voltage (p.u.)")
    fig.suptitle("Closed-loop trajectories: always-local tracks clean; detector-gated lags", y=1.02)
    save(fig, "fig06_closed_loop_trajectories")


def f7_opsd():
    o = pd.read_csv(TAB / "m_opsd_raw_vs_bounded.csv")
    fig, ax = plt.subplots(figsize=(6.2, 4)); x = np.arange(2); w = 0.25
    ax.bar(x - w, o.weighted_soft_macroF1, w, label="weighted-soft macro-F1")
    ax.bar(x, o.always_local_dev_reduction_pct / 100, w, label="always-local dev-reduction (/100)")
    ax.bar(x + w, o.optimized_rams_dev_reduction_pct / 100, w, label="optimized-RAMS dev-reduction (/100)")
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(["bounded\n(cap 3.0×)", "raw\n(uncapped)"])
    ax.set_title("OPSD: bounded vs raw (detection & mitigation)"); ax.legend(fontsize=7)
    save(fig, "fig07_opsd_raw_vs_bounded")


def f8_channel():
    pc = pd.read_csv(TAB / "per_class_detection.csv")
    ws = pc[pc.config == "weighted_soft"].copy()
    ws["channel"] = ws["class_name"].map(lambda s: "measurement" if s.startswith("meas") else ("control" if s.startswith("ctrl") else "normal"))
    agg = ws[ws.channel != "normal"].groupby(["domain", "channel"]).f1.mean().unstack()
    fig, ax = plt.subplots(figsize=(6.2, 4)); x = np.arange(len(DOM)); w = 0.35
    for j, ch in enumerate(["measurement", "control"]):
        vals = [float(agg.loc[dm, ch]) if dm in agg.index else np.nan for dm in DOM]
        ax.bar(x + (j - 0.5) * w, vals, w, label=ch)
    ax.set_xticks(x); ax.set_xticklabels(DOML); ax.set_ylabel("mean per-class F1 (weighted-soft)")
    ax.set_title("Channel-specific detection (measurement vs control)"); ax.legend(fontsize=8); ax.set_ylim(0, 1)
    save(fig, "fig08_channel_specific")


def f9_perclass_heat():
    pc = pd.read_csv(TAB / "per_class_detection.csv")
    cfgs = ["centralized_rf", "weighted_soft", "uniform_soft", "weighted_hard", "splitnn_avgpool"]
    classes = ["normal", "meas_A1", "meas_A2", "meas_A3", "ctrl_A1", "ctrl_A2", "ctrl_A3"]
    M = np.zeros((len(cfgs), len(classes)))
    for i, cf in enumerate(cfgs):
        for j, cl in enumerate(classes):
            r = pc[(pc.config == cf) & (pc.domain == "uci_test") & (pc.class_name == cl)]
            M[i, j] = float(r.f1.iloc[0]) if len(r) else np.nan
    fig, ax = plt.subplots(figsize=(7, 3.6)); im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(cfgs))); ax.set_yticklabels([c.replace("_", " ") for c in cfgs], fontsize=8)
    for i in range(len(cfgs)):
        for j in range(len(classes)):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=6.5)
    ax.set_title("Per-class F1 (UCI)"); plt.colorbar(im, ax=ax, label="F1")
    save(fig, "fig09_per_class_f1_uci")


def f10_paired():
    p = pd.read_csv(TAB / "paired_policy_comparison.csv")
    sub = p[p.policy_b == "predicted_optimized"].copy()
    sub["lbl"] = sub.policy_a.map(PLABEL) + " vs Optimized\n" + sub.domain.str.replace("_test", "")
    fig, ax = plt.subplots(figsize=(7, 4.6)); y = np.arange(len(sub))
    ax.errorbar(sub.median_diff, y, xerr=[sub.median_diff - sub.ci95_lo, sub.ci95_hi - sub.median_diff],
                fmt="o", color="#d62728", capsize=3)
    ax.axvline(0, color="k", lw=0.8); ax.set_yticks(y); ax.set_yticklabels(sub.lbl, fontsize=6.5)
    ax.set_xlabel("Δ deviation-reduction (pp), paired source-day 95% CI")
    ax.set_title("Paired policy comparison vs optimized RAMS")
    save(fig, "fig10_paired_policy_comparison")


if __name__ == "__main__":
    fns = [f1_detection, f2_binary_joint, f3_efficiency, f4_gate, f5_recovery, f6_traj, f7_opsd, f8_channel, f9_perclass_heat, f10_paired]
    ok = []
    for fn in fns:
        try:
            fn(); ok.append(fn.__name__)
        except Exception as e:
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print("figures done:", len(ok), "/", len(fns))
    print([p.name for p in sorted(FIG.glob('*.png'))])
