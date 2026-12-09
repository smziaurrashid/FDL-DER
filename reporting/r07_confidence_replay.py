"""v4.3 R07 - per-minute RAMS confidence-vector replay (deterministic, frozen).
Re-runs the 3 detector policies on the accepted TEST episodes with the FROZEN detector
(seed 43), FROZEN reliability weights and the FROZEN selected gate. Logs the full per-tick
fused 7-class vector + anomaly/area/channel confidence + state. Verifies that the replayed
physical deviation reproduces v4.2 exactly (reproducibility check). No model/gate/science
change. Resumable per-episode."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, joblib
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42, AREAS, load_cfg
sys.path.insert(0, str(V42))
from src.feeder import Feeder
from src import loads, scenarios
from src.simulate import simulate_episode
from src.rams import RamsController, evidence_from_vector

OUT = V43 / "outputs"; PROG = OUT / "_conf_progress"; PROG.mkdir(parents=True, exist_ok=True)
DET_POLICIES = ["predicted_ungated", "predicted_fixed_gate", "predicted_optimized"]


def main():
    cfg = load_cfg()
    sg = json.loads((OUT42 / "mitigation/selected_gate.json").read_text())
    opt_gate, fixed_gate, seed = sg["optimized_closed_loop"], sg["fixed_aggregate_anomaly"], sg["detector_seed"]
    ratings = json.loads((V42 / "manifests/bess_ratings.json").read_text())
    fd = Feeder(cfg).build(ratings)
    md = OUT42 / f"models/seed{seed}"
    local = {a: joblib.load(md / f"local_rf_{a}.joblib") for a in AREAS}
    for a in AREAS:
        local[a].n_jobs = 1
    r = {a: np.array(v) for a, v in json.loads((md / "reliability_weights.json").read_text()).items()}

    domains = {d: loads.build_domain(d, cfg) for d in cfg["load"]["domains"]}
    epi = pd.read_csv(V42 / "manifests/episodes.csv")
    accepted = set(epi[epi["accepted"]]["episode_id"])
    episodes = []
    for dom in cfg["load"]["domains"]:
        days = sorted(domains[dom].role_days["test"])
        episodes += [e for e in scenarios.build_episodes(dom, days, cfg, day_dates=domains[dom].day_dates)
                     if e.episode_id in accepted]

    def gate_for(p):
        return fixed_gate if p == "predicted_fixed_gate" else (opt_gate if p == "predicted_optimized" else None)

    v42 = pd.read_csv(OUT42 / "mitigation/policy_summary.csv").set_index(["episode_id", "policy"])["mean_abs_dev_from_clean"]
    done = {p.stem for p in PROG.glob("*.parquet")}
    t0 = time.time()
    dev_checks = []
    for i, ep in enumerate(episodes):
        if ep.episode_id in done:
            continue
        dm = loads.day_multipliers(domains[ep.load_source], ep.source_day)
        clean = simulate_episode(fd, dm, ep, cfg, attacked=False)
        cvm = np.stack(clean["node_pu"].to_numpy())
        rows = []
        for pol in DET_POLICIES:
            ctrl = RamsController(fd, cfg, local, r, ep, gate=gate_for(pol)); ctrl.reset()
            log = []
            orig = ctrl.detect_vector
            def wrapped(obs, _o=orig, _L=log):
                v = _o(obs); _L.append(v); return v
            ctrl.detect_vector = wrapped
            captured = []
            def hook(m, obs, _c=ctrl, _p=pol, _cap=captured):
                before = len(_c.override_log)
                cmd = _c.decide(m, obs, _p)
                vec = _c._last_vec_cache if hasattr(_c, "_last_vec_cache") else None
                return cmd
            # simulate with per-tick logging of vector+evidence+state
            step_log = []
            def hook2(m, obs, _c=ctrl, _p=pol, _L=step_log):
                v = _c.detect_vector(obs)
                ev = evidence_from_vector(v)
                _c.detect_vector = lambda o, _vv=v: _vv   # avoid 2nd detector call inside decide
                cmd = _c.decide(m, obs, _p)
                _c.detect_vector = wrapped
                _L.append({"t": m, "state": _c.state, "anomaly": ev["anomaly"],
                           "loc_conf": ev["loc_conf"], "chan_conf": ev["chan_conf"],
                           "pred_area": ev["pred_area"], "pred_channel": ev["pred_channel"],
                           **{f"score_{c}": float(v[c]) for c in range(7)}})
                return cmd
            ctrl.reset()
            traj = simulate_episode(fd, dm, ep, cfg, attacked=True, hook=hook2)
            # physical dev vs clean (verification)
            pvm = np.stack(traj["node_pu"].to_numpy())
            inv = json.loads((V42 / "manifests/node_inventory.json").read_text())
            vmask = np.array(inv["valid_mask"], dtype=bool)
            T = min(len(pvm), len(cvm))
            onset = ep.clean_min
            dev = np.abs(pvm[:T][:, vmask] - cvm[:T][:, vmask]).mean(1)[onset:].mean() if T > onset else np.nan
            if (ep.episode_id, pol) in v42.index:
                dev_checks.append(abs(float(dev) - float(v42.loc[(ep.episode_id, pol)])))
            df = pd.DataFrame(step_log); df["episode_id"] = ep.episode_id; df["policy"] = pol
            df["domain"] = f"{ep.load_source}_test"; df["cls"] = ep.cls
            rows.append(df)
        pd.concat(rows).to_parquet(PROG / f"{ep.episode_id}.parquet", index=False)
        if (i + 1) % 40 == 0:
            print(f"  conf-replay {i+1}/{len(episodes)} ({time.time()-t0:.0f}s) dev_maxerr={max(dev_checks) if dev_checks else 0:.2e}")

    parts = [pd.read_parquet(p) for p in sorted(PROG.glob("*.parquet"))]
    allc = pd.concat(parts, ignore_index=True)
    allc.to_parquet(OUT / "rams_confidence_vectors_per_minute.parquet", index=False)
    rep = {"episodes": len(parts), "policies": DET_POLICIES, "rows": int(len(allc)),
           "reproduction_max_abs_dev_error_vs_v42": float(max(dev_checks)) if dev_checks else None,
           "reproduced_v42_physics": bool((max(dev_checks) < 1e-6) if dev_checks else False)}
    (OUT / "r07_confidence_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
