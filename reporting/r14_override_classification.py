"""v4.3.1 R14 - classify each override by timing relative to the EFFECTIVE corruption.
Supersedes the single 'mistimed' lump. Per override tick t (attacked episodes):
  premature          : before disturbance onset (first effective-corruption tick)
  active             : within the disturbance window AND effective corruption on (label!=0)
  pulse_off          : within the disturbance window but corruption momentarily off (pulse gap)
  post_disturbance   : after the last effective-corruption tick (legitimate recovery action)
Uses per-tick ground-truth labels (effective corruption) from the frozen dataset."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42
OUT = V43 / "outputs"; TAB = V43 / "tables"


def main():
    ov = pd.read_parquet(OUT42 / "mitigation/override_log.parquet")
    splits = pd.read_parquet(OUT42 / "data/splits.parquet")
    epi = pd.read_csv(V42 / "manifests/episodes.csv").set_index("episode_id")
    # per-episode effective-corruption label vector
    lab = {}
    for eid, g in splits.groupby("episode_id"):
        gg = g.sort_values("time_index")
        lab[eid] = (gg["time_index"].to_numpy(), gg["label"].to_numpy())
    def classify(eid, t):
        ti, ly = lab[eid]
        nz = ti[ly != 0]
        if len(nz) == 0:
            return "on_normal_episode"
        onset, end = int(nz.min()), int(nz.max())
        if t < onset:
            return "premature"
        if t > end:
            return "post_disturbance"
        # in [onset,end]
        here = ly[ti == t]
        return "active" if (len(here) and here[0] != 0) else "pulse_off"
    ov2 = ov.copy()
    # only attacked episodes (cls!=0); join cls
    ov2["cls"] = ov2.episode_id.map(lambda e: int(epi.loc[e, "cls"]) if e in epi.index else -1)
    ov2["waveform"] = ov2.episode_id.map(lambda e: epi.loc[e, "waveform"] if e in epi.index else "na")
    ova = ov2[ov2.cls != 0].copy()
    ova["timing_class"] = [classify(e, int(t)) for e, t in zip(ova.episode_id, ova.t)]
    ova.to_parquet(OUT / "override_timing_classified.parquet", index=False)
    # rates per policy (fraction of overrides in each timing class) + by waveform
    tab = ova.groupby(["policy", "timing_class"]).size().unstack(fill_value=0)
    tab_frac = tab.div(tab.sum(1), axis=0).round(3)
    tab_frac.to_csv(TAB / "override_timing_by_policy.csv")
    wf = ova.groupby(["policy", "waveform", "timing_class"]).size().unstack(fill_value=0)
    wf.to_csv(TAB / "override_timing_by_policy_waveform.csv")
    rep = {"note": "'mistimed' is now decomposed into premature / pulse_off / post_disturbance; pulse_off and post_disturbance are not necessarily errors (pulse gaps and legitimate recovery actions).",
           "timing_classes": sorted(ova.timing_class.unique().tolist()),
           "total_overrides_attacked": int(len(ova))}
    (OUT / "r14_override_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print("\nOverride timing fractions by policy:")
    print(tab_frac.to_string())


if __name__ == "__main__":
    main()
