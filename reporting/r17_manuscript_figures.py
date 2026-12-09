"""v4.3.1 R17 - 10 publication-quality manuscript figures (vector PDF + PNG).
Schematics (1-4) drawn from the actual topology/architecture/state machine; data figures
(5-10) from verified frozen/corrected artifacts with actual episode identifiers. Retains
always-local and unsuccessful cases."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, AREAS
sys.path.insert(0, str(V42))
MF = V43 / "manuscript_figures"; MF.mkdir(exist_ok=True)
TAB = V43 / "tables"
plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42})
AC = {"A1": "#1f77b4", "A2": "#ff7f0e", "A3": "#2ca02c"}
DOM = ["eulp_test", "uci_test", "opsd_test", "opsd_raw_test"]
DOML = ["EULP", "UCI", "OPSD\n(bounded)", "OPSD\n(raw)"]


def save(fig, name):
    fig.savefig(MF / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(MF / f"{name}.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="#eef", ec="#333", fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, style="-|>", color="#333", ls="-", lw=1.1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, color=color, ls=ls, lw=lw))


# ---- Fig 1: IEEE 13-bus feeder, 3 areas, BESS, comm interfaces ----
def fig1():
    pos = {"650": (0, 6), "632": (0, 5), "633": (1.3, 5), "634": (2.4, 5), "645": (-1.3, 5),
           "646": (-2.4, 5), "670": (0, 4.2), "671": (0, 3.2), "684": (-1.5, 3.2), "611": (-1.5, 2.1),
           "652": (-2.6, 3.2), "692": (1.3, 3.2), "675": (2.4, 3.2), "680": (0, 2.2)}
    edges = [("650", "632"), ("632", "633"), ("633", "634"), ("632", "645"), ("645", "646"),
             ("632", "670"), ("670", "671"), ("671", "684"), ("684", "611"), ("684", "652"),
             ("671", "692"), ("692", "675"), ("671", "680")]
    area = {"A1": ["650", "632", "633", "634", "671", "680", "692", "675", "670"],
            "A2": ["684", "611", "652"], "A3": ["645", "646"]}
    n2a = {n: a for a, ns in area.items() for n in ns}
    bess = {"675": "BESS-675\n300 kW (3φ)", "611": "BESS-611\n50 kW (φC)", "646": "BESS-646\n75 kW (φB-C)"}
    fig, ax = plt.subplots(figsize=(8.2, 6))
    for u, v in edges:
        ax.plot(*zip(pos[u], pos[v]), color="#888", lw=1.6, zorder=1)
    for n, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 0.17, fc=AC[n2a[n]], ec="k", lw=0.8, zorder=3))
        ax.text(x, y - 0.33, n, ha="center", va="top", fontsize=7)
    # substation
    ax.add_patch(Rectangle((-0.4, 6.25), 0.8, 0.3, fc="#555", ec="k")); ax.text(0, 6.7, "115/4.16 kV\nsubstation", ha="center", fontsize=7)
    # BESS + comm to RAMS
    box(ax, 3.2, 4.2, 2.4, 1.1, "RAMS / supervisory\nconfidence-gated controller", fc="#fde9d9", fs=8)
    for b, lbl in bess.items():
        x, y = pos[b]
        ax.add_patch(Rectangle((x + 0.22, y - 0.12), 0.26, 0.26, fc="w", ec=AC[n2a[b]], lw=1.6, zorder=4))
        ax.text(x + 0.9, y + 0.35, lbl, fontsize=6.5, color=AC[n2a[b]])
        arrow(ax, (x + 0.5, y), (3.2, 4.7), style="<|-|>", color=AC[n2a[b]], ls=(0, (4, 2)), lw=1.0)
    ax.text(4.4, 4.0, "measurement + control\ncommunication channels\n(attack surface)", ha="center", fontsize=6.5, style="italic")
    import matplotlib.patches as mp
    ax.legend(handles=[mp.Patch(color=AC[a], label=f"Area {a}") for a in AREAS], loc="lower left", fontsize=8)
    ax.set_xlim(-3.2, 6); ax.set_ylim(1.5, 7.1); ax.axis("off")
    ax.set_title("IEEE 13-bus feeder: three electrical areas, BESS and communication interfaces")
    save(fig, "fig1_feeder_areas_comm")


# ---- Fig 2: end-to-end cyber-physical framework ----
def fig2():
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4)
    box(ax, 0.2, 1.5, 1.5, 1.0, "OpenDSS\nIEEE 13-bus\nQSTS", fc="#e8f0fe")
    box(ax, 2.0, 2.3, 1.6, 0.9, "3 BESS +\nvoltage droop", fc="#e8f0fe")
    box(ax, 2.0, 0.7, 1.6, 0.9, "Cyberattack\ninjection\n(meas/ctrl)", fc="#fde8e8")
    box(ax, 3.9, 1.5, 1.6, 1.0, "Causal 8-feature\nbuilder (per client)", fc="#eaf7ea")
    box(ax, 5.8, 2.4, 1.9, 1.0, "Feature-distributed\ndetection (RF ens.\n/ SplitNN)", fc="#f3eafe")
    box(ax, 5.8, 0.6, 1.9, 1.0, "Conventional\nnon-ML baseline", fc="#f0f0f0")
    box(ax, 8.0, 1.5, 1.7, 1.0, "RAMS state machine\n+ gated mitigation", fc="#fde9d9")
    arrow(ax, (1.7, 2.0), (2.0, 2.6)); arrow(ax, (1.7, 2.0), (2.0, 1.1))
    arrow(ax, (3.6, 2.0), (3.9, 2.0)); arrow(ax, (5.5, 2.0), (5.8, 2.6)); arrow(ax, (5.5, 1.9), (5.8, 1.1))
    arrow(ax, (7.7, 2.6), (8.0, 2.1)); arrow(ax, (9.0, 1.5), (9.0, 0.3)); arrow(ax, (9.0, 0.3), (0.95, 0.3)); arrow(ax, (0.95, 0.3), (0.95, 1.5))
    ax.text(5.0, 0.12, "closed-loop dispatch feedback", fontsize=7, ha="center", style="italic")
    ax.set_title("End-to-end cyber-physical evaluation framework")
    save(fig, "fig2_framework")


# ---- Fig 3: RF ensemble + SplitNN architectures ----
def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    ax = axes[0]; ax.axis("off"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
    ax.set_title("Reliability-weighted feature-distributed RF ensemble\n(independently trained; NOT FedAvg)", fontsize=9)
    for i, a in enumerate(AREAS):
        y = 4.6 - i * 1.7
        box(ax, 0.2, y, 1.5, 1.0, f"Client {a}\n8 features", fc="#eaf7ea")
        box(ax, 2.1, y, 1.5, 1.0, f"Local RF {a}\n(7-class P)", fc="#f3eafe")
        arrow(ax, (1.7, y + 0.5), (2.1, y + 0.5))
        arrow(ax, (3.6, y + 0.5), (4.3, 3.0), color=AC[a])
    box(ax, 4.3, 2.4, 1.6, 1.2, "class-reliability\nweighted soft\nfusion", fc="#fde9d9")
    ax.text(5.1, 2.2, "r_{a,c} from validation", fontsize=6.5, ha="center", style="italic")
    ax = axes[1]; ax.axis("off"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
    ax.set_title("Jointly-trained vertical SplitNN (AvgPool)\n(single joint objective)", fontsize=9)
    for i, a in enumerate(AREAS):
        y = 4.6 - i * 1.7
        box(ax, 0.2, y, 1.4, 1.0, f"Client {a}\nencoder", fc="#eaf7ea")
        arrow(ax, (1.6, y + 0.5), (2.6, 3.0), color=AC[a])
    box(ax, 2.6, 2.6, 1.3, 1.0, "AvgPool\n(cut=6)", fc="#e8f0fe")
    box(ax, 4.2, 2.6, 1.5, 1.0, "global head\n(7-class)", fc="#f3eafe")
    arrow(ax, (3.9, 3.1), (4.2, 3.1))
    ax.text(3.0, 1.9, "backprop through all clients jointly", fontsize=6.5, ha="center", style="italic")
    save(fig, "fig3_architectures")


# ---- Fig 4: RAMS state machine ----
def fig4():
    fig, ax = plt.subplots(figsize=(9, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    st = {"NORMAL": (0.6, 2.2), "SUSPECTED": (2.7, 3.4), "UNCERTAIN": (2.7, 0.9),
          "MITIGATION": (5.4, 2.2), "RECOVERY": (8.0, 2.2)}
    col = {"NORMAL": "#d1e7dd", "SUSPECTED": "#fff3cd", "UNCERTAIN": "#ffe0b2",
           "MITIGATION": "#f8d7da", "RECOVERY": "#cfe2ff"}
    for s, (x, y) in st.items():
        box(ax, x, y, 1.7, 0.8, s, fc=col[s], fs=8)
    def ar(a, b, t, off=0.0):
        (x1, y1), (x2, y2) = st[a], st[b]
        p = (x1 + 1.7, y1 + 0.4) if x2 > x1 else ((x1, y1 + 0.4) if x2 < x1 else (x1 + 0.85, y1))
        q = (x2, y2 + 0.4) if x2 > x1 else ((x2 + 1.7, y2 + 0.4) if x2 < x1 else (x2 + 0.85, y2 + 0.8))
        arrow(ax, p, q)
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12 + off, t, fontsize=6.3, ha="center", color="#333")
    ar("NORMAL", "SUSPECTED", "anomaly ≥ gate\n(persistence)")
    ar("SUSPECTED", "MITIGATION", "area&channel\nconfident")
    ar("SUSPECTED", "UNCERTAIN", "low conf.")
    ar("UNCERTAIN", "MITIGATION", "bounded\nfallback")
    ar("MITIGATION", "RECOVERY", "anomaly cleared")
    ar("RECOVERY", "NORMAL", "in-band verified")
    ax.text(5.0, 4.6, "Mitigations: measurement-history substitution · trusted-local bypass",
            ha="center", fontsize=7, style="italic")
    ax.set_title("RAMS closed-loop state machine (as implemented)")
    save(fig, "fig4_rams_state_machine")


# ---- Fig 5: source load distributions + representative waveforms ----
def fig5():
    from src import scenarios
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    for dom, col in [("eulp", "#1f77b4"), ("uci", "#2ca02c"), ("opsd", "#d62728")]:
        p = V42 / f"data/processed/{dom}/load_profiles_15min.parquet"
        if p.exists():
            v = pd.read_parquet(p)["agg_kw"].to_numpy()
            v = v[np.isfinite(v)]
            v = v / np.median(v[v > 0])
            ax.hist(v, bins=60, range=(0, 5), histtype="step", lw=1.5, density=True, color=col, label=dom.upper())
    ax.set_xlabel("normalized area load (median=1)"); ax.set_ylabel("density")
    ax.set_title("Source load distributions"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax = axes[1]
    t = np.arange(0, 30)
    # representative corruption multipliers (illustrative of scenario definitions)
    pulse = np.ones(30); pulse[5:9] = 1.25; pulse[14:18] = 1.25; pulse[23:27] = 1.25
    ramp = 1 + np.clip((t - 3) / 24, 0, 1) * 0.25
    ax.plot(t, pulse, lw=1.8, color="#7030a0", label="pulse (intermittent)")
    ax.plot(t, ramp, lw=1.8, color="#c55a11", label="ramp (sustained)")
    ax.set_xlabel("minute within disturbance window"); ax.set_ylabel("corruption multiplier")
    ax.set_title("Representative scenario waveforms"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    save(fig, "fig5_load_and_waveforms")


# ---- Fig 6: corrected six-model cross-domain detection ----
def fig6():
    d = pd.read_csv(OUT42 / "tables/cross_domain_detection.csv")
    ci = pd.read_csv(OUT42 / "tables/cross_domain_bootstrap_ci.csv")
    cfgs = ["centralized_rf", "weighted_soft", "uniform_soft", "weighted_hard", "splitnn_avgpool", "local_only"]
    cols = {"centralized_rf": "#1f77b4", "weighted_soft": "#d62728", "uniform_soft": "#2ca02c",
            "weighted_hard": "#9467bd", "splitnn_avgpool": "#ff7f0e", "local_only": "#7f7f7f"}
    fig, ax = plt.subplots(figsize=(8.5, 4.3)); w = 0.14; x = np.arange(len(DOM))
    for i, cf in enumerate(cfgs):
        vals, lo, hi = [], [], []
        for dom in DOM:
            v = float(d[(d.config == cf) & (d.domain == dom)].macro_f1_mean.iloc[0])
            vals.append(v)
            c = ci[(ci.config == cf) & (ci.domain == dom)]
            lo.append(v - float(c.ci95_lo.iloc[0]) if len(c) else 0)
            hi.append(float(c.ci95_hi.iloc[0]) - v if len(c) else 0)
        ax.bar(x + (i - 2.5) * w, vals, w, color=cols[cf], label=cf.replace("_", " "),
               yerr=[lo, hi], capsize=2, error_kw={"elinewidth": 0.7})
    ax.set_xticks(x); ax.set_xticklabels(DOML); ax.set_ylabel("7-class macro-F1"); ax.set_ylim(0, 1)
    ax.set_title("Cross-domain detection, six configurations (3-seed mean, source-day 95% CI)")
    ax.legend(ncol=3, fontsize=7.5); ax.grid(alpha=0.3, axis="y")
    save(fig, "fig6_detection_six_models")


# ---- Fig 7: per-class diagnosis + binary threshold ----
def fig7():
    pc = pd.read_csv(TAB / "per_class_detection.csv")
    bt = pd.read_csv(TAB / "binary_threshold_analysis.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    classes = ["normal", "meas_A1", "meas_A2", "meas_A3", "ctrl_A1", "ctrl_A2", "ctrl_A3"]
    ws = pc[(pc.config == "weighted_soft")]
    M = np.array([[float(ws[(ws.domain == dm) & (ws.class_name == cl)].f1.iloc[0]) for dm in DOM] for cl in classes])
    im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=7)
    ax.set_xticks(range(len(DOM))); ax.set_xticklabels(DOML, fontsize=7)
    for i in range(len(classes)):
        for j in range(len(DOM)):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title("Per-class F1 (weighted-soft)"); plt.colorbar(im, ax=ax, fraction=0.046)
    ax = axes[1]
    wb = bt[bt.config == "weighted_soft"]; x = np.arange(len(DOM))
    for j, sch in enumerate(["fixed_0.5", "val_maxF1"]):
        vals = [float(wb[(wb.domain == dm) & (wb.scheme == sch)].binary_f1.iloc[0]) for dm in DOM]
        ax.bar(x + (j - 0.5) * 0.36, vals, 0.36, label=sch)
    ax.set_xticks(x); ax.set_xticklabels(DOML, fontsize=7); ax.set_ylim(0, 1); ax.set_ylabel("binary F1")
    ax.set_title("Binary detection: fixed vs validation-selected"); ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")
    save(fig, "fig7_perclass_binary")


# ---- Fig 8: accuracy / latency / size / communication ----
def fig8():
    t = json.load(open(OUT42 / "models/timings.json")); r = next(x for x in t if x["seed"] == 42)
    d = pd.read_csv(OUT42 / "tables/cross_domain_detection.csv")
    models = {"weighted_soft": ("latency_fusion_pipeline_serial", sum(r["model_size_bytes"][f"local_rf_{a}"] for a in AREAS), 21),
              "centralized_rf": ("latency_centralized", r["model_size_bytes"]["central_rf"], 24),
              "splitnn_avgpool": ("latency_splitnn", r["model_size_bytes"]["splitnn"], 18)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    for m, (lk, sz, comm) in models.items():
        lat = r[lk]["median_ms"]; mf = float(d[(d.config == m) & (d.domain == "uci_test")].macro_f1_mean.iloc[0])
        ax.scatter(lat, mf, s=max(40, sz / 1e5), edgecolors="k", alpha=0.8)
        ax.annotate(f"{m.replace('_',' ')}\n{sz/1e6:.2f} MB", (lat, mf), fontsize=7, xytext=(6, 3), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("median latency (ms, log)"); ax.set_ylabel("UCI macro-F1")
    ax.set_title("Accuracy vs latency (marker ∝ model size)"); ax.grid(alpha=0.3)
    ax = axes[1]
    names = list(models.keys()); comm = [models[m][2] for m in names]
    ax.bar([m.replace("_", " ") for m in names], comm, color=["#d62728", "#1f77b4", "#ff7f0e"])
    ax.set_ylabel("per-inference payload (floats/sample)")
    ax.set_title("Communication payload per inference")
    for i, c in enumerate(comm):
        ax.text(i, c + 0.3, f"{c}", ha="center", fontsize=8)
    ax.text(0.5, -0.22, "RF ensemble: 3×7 class scores · SplitNN: 3×6 cut activations · central: 3×8 raw features",
            transform=ax.transAxes, ha="center", fontsize=6.5, style="italic")
    save(fig, "fig8_efficiency_communication")


# ---- Fig 9: false-intervention + physical mitigation ----
def fig9():
    m = pd.read_csv(OUT42 / "tables/cross_domain_mitigation.csv")
    ne = pd.read_csv(TAB / "normal_only_expanded.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    pols = ["always_local", "oracle", "predicted_ungated", "predicted_fixed_gate", "predicted_optimized"]
    PL = {"always_local": "Always-local", "oracle": "Oracle", "predicted_ungated": "Ungated",
          "predicted_fixed_gate": "Fixed gate", "predicted_optimized": "Optimized"}
    w = 0.16; x = np.arange(len(DOM))
    for i, p in enumerate(pols):
        vals = [float(m[(m.policy == p) & (m.domain == dm)].dev_reduction_pct.iloc[0]) for dm in DOM]
        ax.bar(x + (i - 2) * w, vals, w, label=PL[p])
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(DOML, fontsize=7)
    ax.set_ylabel("deviation reduction vs no-mit (%)"); ax.set_title("Physical mitigation (incl. always-local)")
    ax.legend(ncol=3, fontsize=6.8, loc="lower left"); ax.grid(alpha=0.3, axis="y")
    ax = axes[1]
    for j, p in enumerate(["predicted_ungated", "predicted_fixed_gate", "predicted_optimized"]):
        sub = ne[ne.policy == p]
        vals = [float(sub[sub.domain == dm].false_intervention_rate.iloc[0]) for dm in DOM]
        sd = [float(sub[sub.domain == dm].day_grouped_sd.iloc[0]) for dm in DOM]
        ax.bar(x + (j - 1) * 0.26, vals, 0.26, yerr=sd, capsize=2, label=PL[p], error_kw={"elinewidth": 0.7})
    ax.set_xticks(x); ax.set_xticklabels(DOML, fontsize=7); ax.set_ylim(0, 1.05)
    ax.set_ylabel("false-intervention rate (35 normal/dom)")
    ax.set_title("False intervention on normal episodes\n(source-day SD)"); ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")
    save(fig, "fig9_false_intervention_mitigation")


# ---- Fig 10: synchronized representative closed-loop trajectories ----
def fig10():
    traj = pd.read_parquet(OUT42 / "mitigation/trajectories.parquet")
    att = traj[traj.cls != 0]
    eul = att[att.domain == "eulp_test"].episode_id.iloc[0]
    ops = att[att.domain == "opsd_test"].episode_id.iloc[0]
    PL = {"clean": ("Clean", "k", "--"), "attacked_no_mitigation": ("No mitigation", "#999", "-"),
          "always_local": ("Always-local", "#d62728", "-"), "predicted_optimized": ("Optimized RAMS", "#1f77b4", "-")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, eid, ttl in [(axes[0], eul, f"EULP — {eul}"), (axes[1], ops, f"OPSD — {ops}")]:
        for pol, (lab, col, ls) in PL.items():
            s = traj[(traj.episode_id == eid) & (traj.policy == pol)].sort_values("time_index")
            if len(s):
                ax.plot(s.time_index, s.sys_vmin, color=col, ls=ls, lw=1.3, label=lab)
        ax.axhline(0.95, color="orange", lw=0.7, ls=":")
        ax.set_title(ttl, fontsize=8); ax.set_xlabel("minute"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    axes[0].set_ylabel("system min voltage (p.u.)")
    fig.suptitle("Synchronized closed-loop trajectories (actual episodes)", y=1.02)
    save(fig, "fig10_trajectories")


if __name__ == "__main__":
    fns = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]
    ok = []
    for fn in fns:
        try:
            fn(); ok.append(fn.__name__)
        except Exception as e:
            import traceback; print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}"); traceback.print_exc()
    print("manuscript figures done:", len(ok), "/", len(fns), "->", [p.name for p in sorted(MF.glob('*.pdf'))])
