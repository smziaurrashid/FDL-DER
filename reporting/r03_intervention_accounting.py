"""v4.3 R03 - corrected wrong-area / wrong-channel intervention accounting.
From FROZEN override logs. Supersedes v4.2's area-only 'correct activation': reports
correct vs WRONG area, correct vs WRONG channel ('uncertain' = abstention, not error),
joint correctness, and mistimed (pre/post-window) interventions. Always-local is a
permanent untargeted policy -> reported as occupancy, not scored on targeting."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42

OUT = V43 / "outputs"; TAB = V43 / "tables"


def main():
    ov = pd.read_parquet(OUT42 / "mitigation/override_log.parquet")
    epi = pd.read_csv(V42 / "manifests/episodes.csv").set_index("episode_id")
    splits = pd.read_parquet(OUT42 / "data/splits.parquet")
    # disturbance window (set of in-window ticks) per episode = label != 0
    win = {}
    for eid, g in splits.groupby("episode_id"):
        gg = g.sort_values("time_index")
        nz = gg["time_index"].to_numpy()[gg["label"].to_numpy() != 0]
        win[eid] = set(nz.tolist())

    ps = pd.read_csv(OUT42 / "mitigation/policy_summary.csv")
    att = ps[(ps.cls != 0)][["episode_id", "domain", "policy", "cls"]].drop_duplicates()
    rows = []
    for _, e in att.iterrows():
        eid, dom, pol, cls = e.episode_id, e.domain, e.policy, int(e.cls)
        ta = epi.loc[eid, "area"]; tc = epi.loc[eid, "channel"]
        W = win.get(eid, set())
        o = ov[(ov.episode_id == eid) & (ov.policy == pol)]
        oin = o[o.t.isin(W)]
        outw = o[~o.t.isin(W)]
        rec = {"episode_id": eid, "domain": dom, "policy": pol, "true_area": ta, "true_channel": tc,
               "n_override_in_window": int(len(oin)), "n_override_pre_or_post": int(len(outw)),
               "intervened": bool(len(oin) > 0)}
        if pol == "always_local":
            rec.update({"targeted": False})
        else:
            areas = set(oin.area.dropna()); chans = set(oin.channel.dropna())
            rec["correct_area"] = ta in areas
            rec["wrong_area"] = any(a != ta for a in areas)
            rec["correct_channel"] = tc in chans
            rec["wrong_channel"] = any(c not in (tc, "uncertain") for c in chans)   # committed to wrong channel
            rec["uncertain_channel"] = "uncertain" in chans
            rec["correct_joint"] = any((r.area == ta) and (r.channel == tc) for r in oin.itertuples())
            rec["missed"] = len(oin) == 0
            rec["targeted"] = True
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "intervention_accounting_detailed.parquet", index=False)

    tgt = df[df.targeted]
    agg = tgt.groupby(["domain", "policy"]).agg(
        n=("episode_id", "count"),
        correct_area=("correct_area", "mean"), wrong_area=("wrong_area", "mean"),
        correct_channel=("correct_channel", "mean"), wrong_channel=("wrong_channel", "mean"),
        uncertain_channel=("uncertain_channel", "mean"),
        correct_joint=("correct_joint", "mean"), missed=("missed", "mean"),
        mistimed=("n_override_pre_or_post", lambda s: float((s > 0).mean()))).reset_index()
    for c in agg.columns:
        if agg[c].dtype == float:
            agg[c] = agg[c].round(3)
    agg.to_csv(TAB / "intervention_accounting_corrected.csv", index=False)
    # overall (pooled) per policy
    pol_agg = tgt.groupby("policy").agg(
        correct_area=("correct_area", "mean"), wrong_area=("wrong_area", "mean"),
        correct_channel=("correct_channel", "mean"), wrong_channel=("wrong_channel", "mean"),
        correct_joint=("correct_joint", "mean")).round(3).reset_index()
    print("Corrected intervention accounting (pooled over domains, attacked episodes):")
    print(pol_agg.to_string(index=False))
    print("\nBy domain (saved to tables/intervention_accounting_corrected.csv):")
    print(agg[agg.policy.isin(["predicted_fixed_gate", "predicted_optimized"])].to_string(index=False))
    (OUT / "r03_report.json").write_text(json.dumps(
        {"note": "'uncertain' channel = abstention, not wrong_channel. always_local excluded (untargeted permanent policy).",
         "pooled": pol_agg.to_dict(orient="records")}, indent=2))


if __name__ == "__main__":
    main()
