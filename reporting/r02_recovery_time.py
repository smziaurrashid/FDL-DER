"""v4.3 R02 - corrected physical recovery-time, conditional on a MATERIAL excursion.
Recomputed from FROZEN saved bus-phase trajectories (no re-simulation).

Correction vs v4.2: material excursion is judged on the MAX deviation across valid
node-phases from matched-clean (a localized phase excursion is physically real and must
not be averaged away), not the feeder-mean. We also report the attack-attributable
band-violation criterion for transparency. Recovery time is reported ONLY for episodes
with a material excursion."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, load_cfg

OUT = V43 / "outputs"; TAB = V43 / "tables"; TAB.mkdir(exist_ok=True)
cfg = load_cfg()
TOL = cfg["rams"]["recovery_tolerance_pu"]          # 0.002 p.u.
VERIFY = cfg["rams"]["recovery_verify_min"]          # 5 samples
MATERIAL = max(2 * TOL, 0.005)                        # 0.005 p.u. material-excursion threshold
BAND_LO, BAND_HI = cfg["rams"]["study_band"]


def classify(dev_max, onset):
    T = len(dev_max)
    if onset is None or onset >= T:
        return "no_material_excursion", None, float(dev_max.max() if T else 0.0)
    post = dev_max[onset:]
    peak = float(post.max()) if len(post) else 0.0
    if peak <= MATERIAL:
        return "no_material_excursion", None, peak
    run, rec_t = 0, None
    for i in range(onset, T):
        run = run + 1 if dev_max[i] <= TOL else 0
        if run >= VERIFY:
            rec_t = i - VERIFY + 1
            break
    return ("recovered", float(rec_t - onset), peak) if rec_t is not None else ("not_recovered", None, peak)


def main():
    traj = pd.read_parquet(OUT42 / "mitigation/trajectories.parquet")
    inv = json.loads((V42 / "manifests/node_inventory.json").read_text())
    vm = np.array(inv["valid_mask"], dtype=bool)
    splits = pd.read_parquet(OUT42 / "data/splits.parquet")
    onset = {}
    for eid, g in splits.groupby("episode_id"):
        nz = g.sort_values("time_index")["label"].to_numpy() != 0
        onset[eid] = int(np.argmax(nz)) if nz.any() else None

    rows = []
    for eid, g in traj.groupby("episode_id"):
        gp = {p: sub.sort_values("time_index") for p, sub in g.groupby("policy")}
        if "clean" not in gp:
            continue
        clean = np.stack(gp["clean"]["node_pu"].to_numpy())[:, vm]
        dom = gp["clean"]["domain"].iloc[0]; cls = int(gp["clean"]["cls"].iloc[0])
        o = onset[eid]
        for p, sub in gp.items():
            if p == "clean":
                continue
            M = np.stack(sub["node_pu"].to_numpy())[:, vm]
            T = min(len(M), len(clean))
            devn = np.abs(M[:T] - clean[:T])                     # [T, 38]
            dev_max = devn.max(1)                                 # worst phase per tick
            dev_mean = devn.mean(1)
            # attack-attributable NEW band violation: policy out of band while clean in band
            pol_oob = (M[:T] < BAND_LO) | (M[:T] > BAND_HI)
            cln_in = (clean[:T] >= BAND_LO) & (clean[:T] <= BAND_HI)
            attrib_min = int(((pol_oob & cln_in).any(1)).sum())
            rc, rt, peak = classify(dev_max, o)
            rows.append({"episode_id": eid, "domain": dom, "cls": cls, "policy": p,
                         "recovery_class": rc, "recovery_time_min": rt,
                         "peak_maxnode_dev": peak, "peak_mean_dev": float(dev_mean[o:].max() if (o is not None and o < T) else dev_mean.max()),
                         "attrib_violation_min": attrib_min,
                         "material_excursion": rc != "no_material_excursion"})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "recovery_time_corrected.parquet", index=False)

    att = df[df.cls != 0]
    summ = []
    for (dom, p), gg in att.groupby(["domain", "policy"]):
        mat = gg[gg.material_excursion]
        rec = mat[mat.recovery_class == "recovered"]
        summ.append({"domain": dom, "policy": p, "n_attacked": len(gg),
                     "n_material_excursion": int(len(mat)),
                     "n_attrib_violation": int((gg.attrib_violation_min > 0).sum()),
                     "recovered_given_excursion": round(float((mat.recovery_class == "recovered").mean()), 3) if len(mat) else None,
                     "mean_recovery_time_min": round(float(rec.recovery_time_min.mean()), 2) if len(rec) else None})
    sdf = pd.DataFrame(summ)
    sdf.to_csv(TAB / "recovery_time_corrected.csv", index=False)
    rep = {"material_threshold_pu": MATERIAL, "tol_pu": TOL, "verify_samples": VERIFY,
           "basis": "max over valid node-phases of |policy - matched_clean|",
           "overall_recovery_class": att.recovery_class.value_counts().to_dict(),
           "episodes_with_maxnode_material_excursion": int((att.material_excursion).sum()),
           "episodes_with_attrib_band_violation": int((att.attrib_violation_min > 0).sum()),
           "note": "v4.2 policy_summary had 379 'recovered' because it also counted attack-attributable band violations as material; v4.3 separates max-node material excursion (primary) from the band-violation criterion (reported alongside)."}
    (OUT / "r02_recovery_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print("\nPolicies with any material excursion or attributable violation:")
    print(sdf[(sdf.n_material_excursion > 0) | (sdf.n_attrib_violation > 0)].to_string(index=False))


if __name__ == "__main__":
    main()
