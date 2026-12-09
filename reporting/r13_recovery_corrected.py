"""v4.3.1 R13 - recovery-time, gated on the FIRST MATERIAL EXCURSION (supersedes R02).
The recovery search now starts only AFTER the first post-onset tick whose max-node deviation
exceeds the material threshold. Saves actual first-excursion and recovery timestamps and
separates recovery-delay (from excursion) from onset-to-excursion delay. Recovery is
SUPPLEMENTARY; the primary physical measure is absolute voltage deviation from matched clean
(tables/primary_physical_deviation.csv)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, load_cfg
OUT = V43 / "outputs"; TAB = V43 / "tables"; SUP = V43 / "supplementary"; SUP.mkdir(exist_ok=True)
cfg = load_cfg()
TOL = cfg["rams"]["recovery_tolerance_pu"]; VERIFY = cfg["rams"]["recovery_verify_min"]
MATERIAL = max(2 * TOL, 0.005)


def classify(dev_max, onset):
    T = len(dev_max)
    if onset is None or onset >= T:
        return dict(recovery_class="no_material_excursion", first_excursion_t=None, recovery_t=None,
                    recovery_delay_from_excursion=None, onset_to_excursion_delay=None, peak=float(dev_max.max() if T else 0))
    first_exc = None
    for i in range(onset, T):
        if dev_max[i] > MATERIAL:
            first_exc = i; break
    if first_exc is None:
        return dict(recovery_class="no_material_excursion", first_excursion_t=None, recovery_t=None,
                    recovery_delay_from_excursion=None, onset_to_excursion_delay=None, peak=float(dev_max[onset:].max()))
    peak = float(dev_max[first_exc:].max())
    run, rec_t = 0, None
    for i in range(first_exc, T):               # search recovery ONLY after the excursion
        run = run + 1 if dev_max[i] <= TOL else 0
        if run >= VERIFY:
            rec_t = i - VERIFY + 1; break
    if rec_t is None:
        return dict(recovery_class="not_recovered", first_excursion_t=int(first_exc), recovery_t=None,
                    recovery_delay_from_excursion=None, onset_to_excursion_delay=int(first_exc - onset), peak=peak)
    return dict(recovery_class="recovered", first_excursion_t=int(first_exc), recovery_t=int(rec_t),
                recovery_delay_from_excursion=int(rec_t - first_exc), onset_to_excursion_delay=int(first_exc - onset), peak=peak)


def main():
    traj = pd.read_parquet(OUT42 / "mitigation/trajectories.parquet")
    inv = json.loads((V42 / "manifests/node_inventory.json").read_text()); vm = np.array(inv["valid_mask"], bool)
    splits = pd.read_parquet(OUT42 / "data/splits.parquet")
    onset = {eid: (int(np.argmax(g.sort_values("time_index")["label"].to_numpy() != 0)) if (g["label"].to_numpy() != 0).any() else None)
             for eid, g in splits.groupby("episode_id")}
    rows = []
    for eid, g in traj.groupby("episode_id"):
        gp = {p: s.sort_values("time_index") for p, s in g.groupby("policy")}
        if "clean" not in gp:
            continue
        clean = np.stack(gp["clean"]["node_pu"].to_numpy())[:, vm]
        dom = gp["clean"]["domain"].iloc[0]; cls = int(gp["clean"]["cls"].iloc[0])
        for p, s in gp.items():
            if p == "clean":
                continue
            M = np.stack(s["node_pu"].to_numpy())[:, vm]; T = min(len(M), len(clean))
            dev_max = np.abs(M[:T] - clean[:T]).max(1)
            c = classify(dev_max, onset[eid])
            rows.append({"episode_id": eid, "domain": dom, "cls": cls, "policy": p, **c})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "recovery_corrected_v431.parquet", index=False)
    att = df[df.cls != 0]
    summ = []
    for (dom, p), gg in att.groupby(["domain", "policy"]):
        mat = gg[gg.recovery_class != "no_material_excursion"]
        rec = mat[mat.recovery_class == "recovered"]
        summ.append({"domain": dom, "policy": p, "n_attacked": len(gg), "n_material_excursion": len(mat),
                     "recovered_given_excursion": round(float((mat.recovery_class == "recovered").mean()), 3) if len(mat) else None,
                     "median_recovery_delay_from_excursion_min": float(rec.recovery_delay_from_excursion.median()) if len(rec) else None,
                     "median_onset_to_excursion_min": float(mat.onset_to_excursion_delay.median()) if len(mat) else None})
    pd.DataFrame(summ).to_csv(SUP / "recovery_time_supplementary.csv", index=False)

    # PRIMARY physical measure: absolute voltage deviation from matched clean (post-onset)
    ps = pd.read_csv(OUT42 / "mitigation/policy_summary.csv")
    prim = ps[ps.cls != 0].groupby(["domain", "policy"]).agg(
        mean_abs_dev_from_clean=("mean_abs_dev_from_clean", "mean"),
        max_abs_dev_from_clean=("max_abs_dev_from_clean", "mean")).reset_index()
    prim["mean_abs_dev_from_clean"] = prim["mean_abs_dev_from_clean"].round(6)
    prim["max_abs_dev_from_clean"] = prim["max_abs_dev_from_clean"].round(6)
    prim.to_csv(TAB / "primary_physical_deviation.csv", index=False)
    rep = {"material_threshold_pu": MATERIAL, "recovery_is": "supplementary",
           "primary_physical_measure": "absolute voltage deviation from matched clean (mean/max over valid node-phases, post-onset)",
           "overall_recovery_class": att.recovery_class.value_counts().to_dict(),
           "fix": "recovery search starts only AFTER first material excursion; recovery-delay measured from excursion, not onset"}
    (OUT / "r13_recovery_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print("\nSupplementary recovery (material-excursion-gated):")
    print(pd.DataFrame(summ)[pd.DataFrame(summ).n_material_excursion > 0].to_string(index=False))


if __name__ == "__main__":
    main()
