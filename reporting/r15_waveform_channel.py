"""v4.3.1 R15 - detection + physical metrics split by waveform (pulse/ramp) and channel
(measurement/control). Uses ARCHIVED predictions and closed-loop outputs only; no
regeneration or tuning. Reports actual denominators. NOT a waveform-classification claim."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score, recall_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42
OUT = V43 / "outputs"; TAB = V43 / "tables"
DOM = ["eulp_test","uci_test","opsd_test","opsd_raw_test"]


def main():
    full = pd.read_parquet(OUT / "test_prediction_scores_full.parquet")
    epi = pd.read_csv(V42 / "manifests/episodes.csv")[["episode_id", "waveform", "channel", "cls", "onset_min"]]
    f = full.merge(epi, on="episode_id", how="left")

    # per-episode onset (within-window) from label
    onset = {}
    for eid, g in full[full.config == "weighted_soft"].groupby("episode_id"):
        nzti = g.loc[g["label"] != 0, "time_index"]
        onset[eid] = int(nzti.min()) if len(nzti) else None   # actual time_index of first corruption

    # --- detection by waveform (attacked episodes) for each config ---
    rows = []
    for (cfg, dom, wf), g in f[f.cls != 0].groupby(["config", "domain", "waveform"]):
        yb = (g.label.to_numpy() != 0).astype(int); pb = (g.p_attack.to_numpy() >= 0.5).astype(int)
        rows.append({"config": cfg, "domain": dom, "waveform": wf,
                     "n_rows": int(len(g)), "n_episodes": int(g.episode_id.nunique()),
                     "binary_recall_fixed0.5": round(recall_score(yb, pb, zero_division=0), 3),
                     "joint_macro_f1": round(f1_score(g.label, g.pred, labels=list(range(7)), average="macro", zero_division=0), 3)})
    wdf = pd.DataFrame(rows)
    wdf.to_csv(TAB / "detection_by_waveform.csv", index=False)

    # --- detection delay by waveform (weighted_soft), CORRECTED (audit v4.3.1) ---
    # Detection success is restricted to the DECLARED disturbance window [onset, window_end]
    # (window_end = last effective-corruption minute). Separate:
    #   binary in-window detection (pred!=0), joint in-window diagnosis (pred==true class),
    #   and PRE-ONSET false alarms (pred!=0 before onset). A post-window prediction no longer
    #   counts as detection, and delays are measured from onset within the window only.
    window = {}
    for eid, g in full[full.config == "weighted_soft"].groupby("episode_id"):
        nzti = g.loc[g["label"] != 0, "time_index"]
        window[eid] = (int(nzti.min()), int(nzti.max())) if len(nzti) else None
    dd = []
    ws = f[(f.config == "weighted_soft") & (f.cls != 0)]
    for (dom, wf), g in ws.groupby(["domain", "waveform"]):
        bdel, jdel, det_b, det_j, pre_fa, total = [], [], 0, 0, 0, 0
        for (eid, seed), ge in g.groupby(["episode_id", "seed"]):
            win = window.get(eid)
            if win is None:
                continue
            o, wend = win
            total += 1
            ge = ge.sort_values("time_index")
            ti = ge.time_index.to_numpy(); pr = ge.pred.to_numpy()
            cls = int(ge.cls.iloc[0])
            inwin = (ti >= o) & (ti <= wend)                 # enforce window END
            b = inwin & (pr != 0)
            j = inwin & (pr == cls)
            if b.any():
                det_b += 1; bdel.append(int(ti[b][0] - o))
            if j.any():
                det_j += 1; jdel.append(int(ti[j][0] - o))
            if ((ti < o) & (pr != 0)).any():
                pre_fa += 1
        dd.append({"domain": dom, "waveform": wf, "n_episode_seed_units": total,
                   "binary_detect_rate_in_window": round(det_b / total, 3) if total else None,
                   "median_binary_delay_min": float(np.median(bdel)) if bdel else None,
                   "joint_diagnosis_rate_in_window": round(det_j / total, 3) if total else None,
                   "median_joint_delay_min": float(np.median(jdel)) if jdel else None,
                   "pre_onset_false_alarm_rate": round(pre_fa / total, 3) if total else None})
    pd.DataFrame(dd).to_csv(TAB / "detection_delay_by_waveform.csv", index=False)

    # --- physical deviation by waveform x channel (closed-loop) ---
    ps = pd.read_csv(OUT42 / "mitigation/policy_summary.csv")
    ps = ps.merge(epi[["episode_id", "waveform"]], on="episode_id", how="left")
    att = ps[ps.cls != 0]
    phys = att.groupby(["policy", "waveform", "channel"]).agg(
        n_episodes=("episode_id", "nunique"),
        mean_abs_dev_from_clean=("mean_abs_dev_from_clean", "mean")).reset_index()
    phys["mean_abs_dev_from_clean"] = phys["mean_abs_dev_from_clean"].round(6)
    phys.to_csv(TAB / "physical_deviation_by_waveform_channel.csv", index=False)

    print("Detection by waveform (weighted_soft):")
    print(wdf[wdf.config == "weighted_soft"].to_string(index=False))
    print("\nDetection delay by waveform (weighted_soft):")
    print(pd.DataFrame(dd).to_string(index=False))
    print("\nPhysical deviation by waveform x channel (optimized vs always_local):")
    print(phys[phys.policy.isin(["always_local", "predicted_optimized"])].to_string(index=False))
    timing_definition_analysis()
    (OUT / "r15_report.json").write_text(json.dumps(
        {"note": "fixed-threshold (0.5) binary retained here; validation-selected thresholds are additional (tables/binary_threshold_analysis.csv). No waveform classification claimed — waveform is episode metadata used only to stratify.",
         "denominators": "n_episodes reported per cell"}, indent=2))



def timing_definition_analysis():

    full = pd.read_parquet(OUT / "test_prediction_scores_full.parquet")
    wfm = pd.read_csv(V42 / "manifests/episodes.csv")[["episode_id", "waveform"]]
    ws = full[(full.config == "weighted_soft") & (full.cls_episode != 0)].merge(wfm, on="episode_id", how="left")
    recs = []
    for (eid, seed), ge in ws.groupby(["episode_id", "seed"]):
        ge = ge.sort_values("time_index")
        ti = ge.time_index.to_numpy(); pr = ge.pred.to_numpy(); lab = ge.label.to_numpy()
        cls = int(ge.cls_episode.iloc[0]); wf = ge.waveform.iloc[0]
        dom = ge.domain.iloc[0]
        active = lab != 0
        if not active.any():
            continue                                   # no effective-corruption minute -> excluded from timing
        onset = int(ti[active][0]); wend = int(ti[active][-1])
        inwin = (ti >= onset) & (ti <= wend)
        # event-span (predictions may fall in pulse-off gaps)
        es_b = inwin & (pr != 0)
        es_j = inwin & (pr == cls)
        # active-corruption (primary): qualifying prediction must coincide with an active minute
        ac_b = active & (pr != 0)
        ac_j = active & (pr == lab)                    # lab==cls on active minutes
        pre_fa = ((ti < onset) & (pr != 0)).any()
        def first_delay(mask):
            return int(ti[mask][0] - onset) if mask.any() else None
        # was event-span joint first credited on a pulse-off (gap) minute?
        es_j_first_gap = False
        if es_j.any():
            ft = ti[es_j][0]; es_j_first_gap = bool(lab[ti == ft][0] == 0)
        recs.append(dict(domain=dom, waveform=wf, episode_id=eid, seed=seed,
                         es_bin=bool(es_b.any()), ac_bin=bool(ac_b.any()),
                         es_joint=bool(es_j.any()), ac_joint=bool(ac_j.any()),
                         es_bin_delay=first_delay(es_b), ac_bin_delay=first_delay(ac_b),
                         es_joint_delay=first_delay(es_j), ac_joint_delay=first_delay(ac_j),
                         pre_fa=bool(pre_fa), es_joint_first_gap=es_j_first_gap))
    R = pd.DataFrame(recs)

    def iqr(s):
        s = s.dropna()
        return (float(np.median(s)) if len(s) else None,
                float(np.percentile(s, 25)) if len(s) else None,
                float(np.percentile(s, 75)) if len(s) else None)

    strict, comp, faf = [], [], []
    for dom in DOM:
        for wf in ["pulse", "ramp"]:
            g = R[(R.domain == dom) & (R.waveform == wf)]
            n = len(g)
            if n == 0:
                continue
            acb_m = iqr(g.loc[g.ac_bin, "ac_bin_delay"]); acj_m = iqr(g.loc[g.ac_joint, "ac_joint_delay"])
            esb_m = iqr(g.loc[g.es_bin, "es_bin_delay"]); esj_m = iqr(g.loc[g.es_joint, "es_joint_delay"])
            strict.append(dict(domain=dom, waveform=wf, n_eligible_units=n,
                               ac_binary_count=int(g.ac_bin.sum()), ac_binary_rate=round(g.ac_bin.mean(), 3),
                               ac_binary_delay_median=acb_m[0], ac_binary_delay_q25=acb_m[1], ac_binary_delay_q75=acb_m[2],
                               ac_joint_count=int(g.ac_joint.sum()), ac_joint_rate=round(g.ac_joint.mean(), 3),
                               ac_joint_delay_median=acj_m[0], ac_joint_delay_q25=acj_m[1], ac_joint_delay_q75=acj_m[2],
                               pre_onset_fa_count=int(g.pre_fa.sum()), pre_onset_fa_rate=round(g.pre_fa.mean(), 3)))
            # transitions
            j_es_to_miss = int((g.es_joint & ~g.ac_joint).sum())
            b_es_to_miss = int((g.es_bin & ~g.ac_bin).sum())
            gap_first = int(g.es_joint_first_gap.sum())
            gap_first_still_ac = int((g.es_joint_first_gap & g.ac_joint).sum())
            comp.append(dict(domain=dom, waveform=wf, n_eligible=n,
                             es_binary_count=int(g.es_bin.sum()), es_binary_rate=round(g.es_bin.mean(), 3),
                             ac_binary_count=int(g.ac_bin.sum()), ac_binary_rate=round(g.ac_bin.mean(), 3),
                             es_joint_count=int(g.es_joint.sum()), es_joint_rate=round(g.es_joint.mean(), 3),
                             ac_joint_count=int(g.ac_joint.sum()), ac_joint_rate=round(g.ac_joint.mean(), 3),
                             es_binary_delay_median=esb_m[0], ac_binary_delay_median=acb_m[0],
                             es_joint_delay_median=esj_m[0], ac_joint_delay_median=acj_m[0],
                             pre_onset_fa_rate=round(g.pre_fa.mean(), 3),
                             pulseoff_first_joint_units=gap_first,
                             pulseoff_first_but_ac_joint_success=gap_first_still_ac,
                             joint_units_became_missed=j_es_to_miss, binary_units_became_missed=b_es_to_miss))
            fb = g.ac_bin & ~g.pre_fa; fj = g.ac_joint & ~g.pre_fa
            faf.append(dict(domain=dom, waveform=wf, n_eligible=n,
                            faf_ac_binary_count=int(fb.sum()), faf_ac_binary_rate=round(fb.mean(), 3),
                            faf_ac_joint_count=int(fj.sum()), faf_ac_joint_rate=round(fj.mean(), 3)))
    pd.DataFrame(strict).to_csv(TAB / "detection_delay_by_waveform_strict.csv", index=False)
    pd.DataFrame(comp).to_csv(TAB / "detection_timing_definition_comparison.csv", index=False)
    pd.DataFrame(faf).to_csv(TAB / "detection_timing_false_alarm_free.csv", index=False)

    cmp = pd.DataFrame(comp)
    tot_gap = int(cmp.pulseoff_first_joint_units.sum())
    tot_gap_still = int(cmp.pulseoff_first_but_ac_joint_success.sum())
    tot_j_miss = int(cmp.joint_units_became_missed.sum())
    tot_b_miss = int(cmp.binary_units_became_missed.sum())
    rep = {"total_pulseoff_first_joint_units": tot_gap,
           "of_which_still_succeed_under_active_corruption": tot_gap_still,
           "of_which_become_missed_joint": tot_gap - tot_gap_still,
           "total_joint_units_became_missed(es->ac)": tot_j_miss,
           "total_binary_units_became_missed(es->ac)": tot_b_miss}
    (OUT / "r15b_timing_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print("\n=== definition comparison (rates) ===")
    print(cmp[["domain","waveform","es_binary_rate","ac_binary_rate","es_joint_rate","ac_joint_rate",
               "pre_onset_fa_rate","joint_units_became_missed"]].to_string(index=False))
    print("\n=== active-corruption primary (delays, median[q25,q75]) ===")
    sdf=pd.DataFrame(strict)
    for _,r in sdf.iterrows():
        print(f"{r.domain:14s} {r.waveform:5s} bin {r.ac_binary_rate} d={r.ac_binary_delay_median}[{r.ac_binary_delay_q25},{r.ac_binary_delay_q75}]"
              f" | joint {r.ac_joint_rate} d={r.ac_joint_delay_median}[{r.ac_joint_delay_q25},{r.ac_joint_delay_q75}] | preFA {r.pre_onset_fa_rate}")



if __name__ == "__main__":
    main()
