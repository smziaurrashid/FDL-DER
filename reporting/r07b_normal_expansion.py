"""v4.3 R07b - expanded normal-only evaluation (where feasible).
Builds ADDITIONAL normal (cls=0) episodes at non-overlapping intra-day windows of the SAME
frozen test days (no new days, no partition change), and runs the 3 detector policies with
the FROZEN detector+gate to estimate false-intervention rates on more normal episodes."""
import sys, json
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd, joblib
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, AREAS, load_cfg
sys.path.insert(0, str(V42))
from src.feeder import Feeder
from src import loads, scenarios
from src.simulate import simulate_episode
from src.rams import RamsController
OUT = V43 / "outputs"; TAB = V43 / "tables"
WINDOW_STARTS = [2 * 60, 7 * 60, 12 * 60, 17 * 60, 21 * 60]   # 5 windows/day
DET = ["predicted_ungated", "predicted_fixed_gate", "predicted_optimized"]


def main():
    cfg = load_cfg()
    sg = json.loads((OUT42 / "mitigation/selected_gate.json").read_text())
    opt, fix, seed = sg["optimized_closed_loop"], sg["fixed_aggregate_anomaly"], sg["detector_seed"]
    ratings = json.loads((V42 / "manifests/bess_ratings.json").read_text())
    fd = Feeder(cfg).build(ratings)
    md = OUT42 / f"models/seed{seed}"
    local = {a: joblib.load(md / f"local_rf_{a}.joblib") for a in AREAS}
    for a in AREAS:
        local[a].n_jobs = 1
    r = {a: np.array(v) for a, v in json.loads((md / "reliability_weights.json").read_text()).items()}
    domains = {d: loads.build_domain(d, cfg) for d in cfg["load"]["domains"]}
    inv = json.loads((V42 / "manifests/node_inventory.json").read_text()); vm = np.array(inv["valid_mask"], bool)

    def gate_for(p):
        return fix if p == "predicted_fixed_gate" else (opt if p == "predicted_optimized" else None)

    rows = []
    for dom in cfg["load"]["domains"]:
        dd = domains[dom]; days = sorted(dd.role_days["test"])
        # template normal episode for this domain (cls 0)
        base = [e for e in scenarios.build_episodes(dom, days[:1], cfg, day_dates=dd.day_dates) if e.cls == 0][0]
        clean_min, dist, rec = base.clean_min, base.disturb_min, base.recovery_min
        length = clean_min + dist + rec
        for day in days:
            dm = loads.day_multipliers(dd, day)
            for wi, ws in enumerate(WINDOW_STARTS):
                if ws + length > 24 * 60:
                    continue
                ep = replace(base, episode_id=f"{dom}_d{day}_normwin{wi}", source_day=day,
                             onset_min=ws + clean_min, cls=0, area=None, channel=None,
                             waveform=None, family_id="normal_expanded")
                clean = simulate_episode(fd, dm, ep, cfg, attacked=False)
                capp = {a: clean[f"applied_{a}"].to_numpy() for a in AREAS}
                clean_conv = bool(clean["converged"].all())
                for pol in DET:
                    ctrl = RamsController(fd, cfg, local, r, ep, gate=gate_for(pol)); ctrl.reset()
                    traj = simulate_episode(fd, dm, ep, cfg, attacked=True,
                                            hook=(lambda c, p: (lambda m, o: c.decide(m, o, p)))(ctrl, pol))
                    realized = 0
                    for a in AREAS:
                        realized += int(np.sum(np.abs(traj[f"applied_{a}"].to_numpy() - capp[a]) > 0.5))
                    rows.append({"domain": f"{dom}_test", "episode_id": ep.episode_id,
                                 "source_day": int(day), "policy": pol,
                                 "false_intervention": int(realized > 0),
                                 "override_ticks": len(ctrl.override_log),
                                 "converged": bool(clean_conv and bool(traj["converged"].all()))})
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "normal_only_expanded.parquet", index=False)
    # source-day-grouped uncertainty: per-day false-intervention rate, then mean +/- SD over days
    def grouped(gd):
        per_day = gd.groupby("source_day")["false_intervention"].mean()
        return pd.Series({"n_normal": gd.episode_id.nunique(), "n_source_days": per_day.shape[0],
                          "false_intervention_rate": round(gd.false_intervention.mean(), 3),
                          "day_grouped_mean": round(per_day.mean(), 3),
                          "day_grouped_sd": round(per_day.std(ddof=1), 3) if per_day.shape[0] > 1 else np.nan,
                          "converged_frac": round(gd.converged.mean(), 4)})
    agg = df.groupby(["domain", "policy"]).apply(grouped, include_groups=False).reset_index()
    agg.to_csv(TAB / "normal_only_expanded.csv", index=False)
    print("Expanded normal-only (source-day-grouped):")
    print(agg.to_string(index=False))
    print("\nconvergence: all converged =", bool(df.converged.all()),
          "| nonconverged rows =", int((~df.converged).sum()))


if __name__ == "__main__":
    main()
