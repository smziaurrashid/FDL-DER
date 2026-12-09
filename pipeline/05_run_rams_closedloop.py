#!/usr/bin/env python3
"""Stage 5 (Phase B) - closed-loop RAMS, seven matched policies, corrected.

Phase-B corrections over A+:
  - gate selection: corrected OFFLINE screen (penalizes pre-disturbance triggers,
    requires correct area+channel) -> SHORTLIST -> actual closed-loop RAMS on EULP
    validation, selected on physical deviation + correct activation + false
    interventions (not an anomaly-only proxy);
  - intervention accounting: correct area / channel / joint, incorrect targeting,
    pre-disturbance, missed, first-intervention delay, intervention duration,
    requested overrides, REALIZED dispatch change (vs no-mitigation), formal
    mitigation transitions; always-local reported as operating-mode occupancy,
    NOT an anomaly-triggered false intervention;
  - per-policy convergence QC (whole matched episode excluded if any policy tick
    fails); accepted persisted episode manifest reused (no re-reconstruction);
  - resume signature bound to fitted model bytes, reliability, profiles, feeder,
    scenario manifest and driver source;
  - full post-dispatch bus-phase trajectories + override logs retained.
"""
from __future__ import annotations
import sys, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.provenance import load_config, RunManifest, write_json, sha256_file
from src.feeder import Feeder
from src import loads, scenarios, metrics, fusion
from src.simulate import simulate_episode
from src.rams import RamsController, evidence_from_vector
from src.loads import AREAS

POLICIES = RamsController.POLICIES
AREA_IDX = {"A1": 1, "A2": 2, "A3": 3}


def run_signature(cfg, ratings, sel_seed, episode_ids, out):
    h = hashlib.sha256()
    h.update(cfg["_config_sha256"].encode())
    for p in sorted(Path(cfg["_root"], "src").glob("*.py")):
        h.update(sha256_file(p).encode())
    h.update(sha256_file(Path(cfg["_root"], "05_run_rams_closedloop.py")).encode())
    h.update(json.dumps(ratings, sort_keys=True).encode())
    h.update(str(sel_seed).encode())
    # fitted model bytes + reliability + feeder + processed profiles + scenario manifest
    mdir = out / f"models/seed{sel_seed}"
    for f in sorted(mdir.glob("*.joblib")) + sorted(mdir.glob("*.pt")) + sorted(mdir.glob("reliability_weights.json")):
        h.update(sha256_file(f).encode())
    for f in sorted(Path(cfg["_root"], "feeder").glob("*.dss")) + sorted(Path(cfg["_root"], "feeder").glob("*.DSS")):
        h.update(sha256_file(f).encode())
    for dom in cfg["load"]["domains"]:
        p = Path(cfg["_root"], cfg["paths"]["processed"], dom, "load_profiles_15min.parquet")
        if p.exists():
            h.update(sha256_file(p).encode())
    em = Path(cfg["_root"], "manifests/episodes.csv")
    if em.exists():
        h.update(sha256_file(em).encode())
    h.update("|".join(sorted(episode_ids)).encode())
    return h.hexdigest()


def select_detector_seed(out, seeds):
    from sklearn.metrics import f1_score
    best, best_f1 = seeds[0], -1.0
    for s in seeds:
        vp = out / f"models/seed{s}/validation_scores.parquet"
        if not vp.exists():
            continue
        v = pd.read_parquet(vp)
        pred = v[[f"score_{c}" for c in range(7)]].to_numpy().argmax(1)
        f1 = f1_score(v["label"], pred, labels=list(range(7)), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, best = f1, s
    return best, best_f1


def screen_gate_offline(out, sel_seed, cfg, topk=3):
    """Corrected offline screen on EULP validation scores.
    Correct activation requires first in-window trigger with CORRECT area+channel;
    pre-disturbance triggers are penalized; missed and delay penalized."""
    v = pd.read_parquet(out / f"models/seed{sel_seed}/validation_scores.parquet").sort_values(
        ["episode_id", "time_index"])
    S = v[[f"score_{c}" for c in range(7)]].to_numpy()
    v = v.assign(anomaly=S[:, 1:].sum(1), pred=S.argmax(1))
    rows = []
    for thr in cfg["rams"]["gate_grid"]["thresholds"]:
        for pers in cfg["rams"]["gate_grid"]["persistences"]:
            fa, correct, premature, miss, delays, n_norm, n_att = 0, 0, 0, 0, [], 0, 0
            for eid, g in v.groupby("episode_id"):
                an = g["anomaly"].to_numpy(); pr = g["pred"].to_numpy()
                lab = g["label"].to_numpy(); cls = int(g["cls_episode"].iloc[0])
                run, trig = 0, None
                for i in range(len(an)):
                    run = run + 1 if an[i] >= thr else 0
                    if run >= pers:
                        trig = i; break
                if cls == 0:
                    n_norm += 1
                    if trig is not None:
                        fa += 1
                else:
                    n_att += 1
                    onset = int(np.argmax(lab != 0)) if (lab != 0).any() else None
                    if trig is None:
                        miss += 1
                    elif onset is not None and trig < onset:
                        premature += 1          # pre-disturbance trigger: penalized, not "correct"
                    elif onset is not None:
                        # correct only if predicted class at trigger matches TRUE class (area+channel)
                        if pr[trig] == cls:
                            correct += 1
                        delays.append(trig - onset)
            J = (fa / max(1, n_norm)) + (1 - correct / max(1, n_att)) + \
                (premature / max(1, n_att)) + 0.1 * (np.mean(delays) / 30.0 if delays else 0.0)
            rows.append({"threshold": thr, "persistence": pers, "false_act_rate": fa / max(1, n_norm),
                         "correct_rate": correct / max(1, n_att), "premature_rate": premature / max(1, n_att),
                         "miss_rate": miss / max(1, n_att), "cost": J})
    res = pd.DataFrame(rows).sort_values(["cost", "persistence", "threshold"]).reset_index(drop=True)
    res.to_csv(out / "tables/gate_selection_results.csv", index=False)
    shortlist = [{"threshold": float(r.threshold), "persistence": int(r.persistence)}
                 for r in res.head(topk).itertuples()]
    return res, shortlist


def closed_loop_gate_select(fd, domains, local_clf, r, cfg, shortlist, out):
    """Run the ACTUAL RAMS controller closed-loop on EULP validation episodes for each
    shortlisted gate; select by physical deviation + correct activation - false interv."""
    inv = json.loads((Path(cfg["_root"], "manifests/node_inventory.json")).read_text())
    vmask = np.array(inv["valid_mask"], dtype=bool)
    dd = domains["eulp"]; vdays = sorted(dd.role_days["val"])
    veps = scenarios.build_episodes("eulp", vdays, cfg, day_dates=dd.day_dates)
    rows = []
    for gate in shortlist:
        devs, correct, false_int = [], 0, 0
        for ep in veps:
            dm = loads.day_multipliers(dd, ep.source_day)
            clean = simulate_episode(fd, dm, ep, cfg, attacked=False)
            ctrl = RamsController(fd, cfg, local_clf, r, ep, gate=gate); ctrl.reset()
            traj = simulate_episode(fd, dm, ep, cfg, attacked=True,
                                    hook=lambda m, o: ctrl.decide(m, o, "predicted_optimized"))
            pm = metrics.physical_metrics(traj, clean, ep, cfg, valid_mask=vmask)
            if ep.cls != 0:
                devs.append(pm["mean_abs_dev_from_clean"])
                tgt = AREAS[(ep.cls - 1) % 3]; tch = "measurement" if ep.cls <= 3 else "control"
                win = range(ep.clean_min, ep.clean_min + ep.disturb_min)
                if any(o["area"] == tgt and o.get("channel") == tch and o["t"] in win for o in ctrl.override_log):
                    correct += 1
            else:
                if any(o["t"] for o in ctrl.override_log):
                    false_int += 1
        natt = sum(1 for e in veps if e.cls != 0); nnorm = sum(1 for e in veps if e.cls == 0)
        obj = float(np.mean(devs)) + 0.001 * (false_int / max(1, nnorm)) - 0.0005 * (correct / max(1, natt))
        rows.append({**gate, "mean_dev": float(np.mean(devs)) if devs else None,
                     "correct_rate": correct / max(1, natt), "false_int_rate": false_int / max(1, nnorm),
                     "objective": obj})
    cl = pd.DataFrame(rows).sort_values("objective").reset_index(drop=True)
    cl.to_csv(out / "tables/gate_closed_loop_shortlist.csv", index=False)
    best = cl.iloc[0]
    return {"threshold": float(best["threshold"]), "persistence": int(best["persistence"])}, cl


def intervention_metrics(ctrl, ep, applied_pol, applied_nomit):
    """Area/channel-resolved intervention accounting + realized dispatch change."""
    tol = 0.5
    out = {"requested_override_ticks": len(ctrl.override_log) if ctrl else 0,
           "formal_mitigation_entries": sum(1 for t in (ctrl.transitions if ctrl else []) if t["kind"] == "MITIGATE")}
    # realized dispatch change vs no-mitigation
    realized = 0
    for a in AREAS:
        realized += int(np.sum(np.abs(applied_pol[a] - applied_nomit[a]) > tol))
    out["realized_dispatch_change_ticks"] = int(realized)
    # targeting correctness
    win = set(range(ep.clean_min, ep.clean_min + ep.disturb_min))
    pre = sum(1 for o in (ctrl.override_log if ctrl else []) if o["t"] < ep.clean_min)
    out["pre_disturbance_override_ticks"] = int(pre)
    if ep.cls != 0 and ctrl:
        tgt = AREAS[(ep.cls - 1) % 3]; tch = "measurement" if ep.cls <= 3 else "control"
        ow = [o for o in ctrl.override_log if o["t"] in win]
        out["correct_area"] = bool(any(o["area"] == tgt for o in ow))
        out["correct_channel"] = bool(any(o.get("channel") == tch for o in ow))
        out["correct_joint"] = bool(any(o["area"] == tgt and o.get("channel") == tch for o in ow))
        out["incorrect_targeting"] = bool(any(o["area"] != tgt for o in ow))
        first = min((o["t"] for o in ow), default=None)
        onset = ep.clean_min
        out["first_intervention_delay_min"] = (first - onset) if first is not None else None
        out["missed"] = len(ow) == 0
    else:
        out.update({"correct_area": False, "correct_channel": False, "correct_joint": False,
                    "incorrect_targeting": bool((ctrl.override_log if ctrl else [])),
                    "first_intervention_delay_min": None, "missed": None})
    out["intervention_duration_ticks"] = len({o["t"] for o in (ctrl.override_log if ctrl else [])})
    return out


def main():
    cfg = load_config()
    man = RunManifest("05_run_rams_closedloop", cfg)
    root = Path(cfg["_root"]); out = root / cfg["paths"]["outputs"]
    for sub in ("tables", "mitigation"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    ratings = json.loads((root / "manifests/bess_ratings.json").read_text())
    fd = Feeder(cfg).build(ratings)
    inv = json.loads((root / "manifests/node_inventory.json").read_text())
    vmask = np.array(inv["valid_mask"], dtype=bool)

    seeds = cfg["models"]["seeds"]
    sel_seed, sel_f1 = select_detector_seed(out, seeds)
    mdir = out / f"models/seed{sel_seed}"
    local_clf = {a: joblib.load(mdir / f"local_rf_{a}.joblib") for a in AREAS}
    for a in AREAS:
        local_clf[a].n_jobs = 1
    r = {a: np.array(v) for a, v in json.loads((mdir / "reliability_weights.json").read_text()).items()}
    man.note(f"detector seed={sel_seed} (val macroF1={sel_f1:.3f})")

    domains = {d: loads.build_domain(d, cfg) for d in cfg["load"]["domains"]}
    # corrected gate selection: offline screen -> closed-loop shortlist on EULP validation
    _, shortlist = screen_gate_offline(out, sel_seed, cfg)
    opt_gate, cl = closed_loop_gate_select(fd, domains, local_clf, r, cfg, shortlist, out)
    fixed_gate = {"threshold": cfg["rams"]["confidence_threshold"], "persistence": cfg["rams"]["persistence"]}
    write_json(out / "mitigation/selected_gate.json",
               {"optimized_closed_loop": opt_gate, "fixed_aggregate_anomaly": fixed_gate,
                "detector_seed": sel_seed, "shortlist": shortlist,
                "note": "fixed gate = aggregate-anomaly threshold (renamed; NOT the v4 max-joint-score gate)"})
    man.note(f"gate fixed={fixed_gate} optimized(closed-loop)={opt_gate}")

    # accepted persisted episode manifest (test days), per domain
    epi = pd.read_csv(root / "manifests/episodes.csv")
    accepted_ids = set(epi[epi["accepted"]]["episode_id"])
    plan = {d: sorted(domains[d].role_days["test"]) for d in cfg["load"]["domains"]}
    episodes = []
    for dom, days in plan.items():
        episodes += [e for e in scenarios.build_episodes(dom, days, cfg, day_dates=domains[dom].day_dates)
                     if e.episode_id in accepted_ids]
    man.note(f"RAMS episodes (accepted): {len(episodes)} x {len(POLICIES)} policies")

    prog = out / "mitigation/_progress"; prog.mkdir(parents=True, exist_ok=True)
    sig = run_signature(cfg, ratings, sel_seed, [e.episode_id for e in episodes], out)
    sig_file = prog / "signature.txt"
    if sig_file.exists() and sig_file.read_text().strip() != sig:
        man.note("STALE PROGRESS REJECTED (signature mismatch) -> clearing")
        for p in prog.glob("*"):
            p.unlink()
    sig_file.write_text(sig)
    done = {p.stem for p in prog.glob("*.json") if p.stem != "signature"}
    man.note(f"resume: {len(done)}/{len(episodes)} done; signature {sig[:12]}")

    def gate_for(p):
        return fixed_gate if p == "predicted_fixed_gate" else (opt_gate if p == "predicted_optimized" else None)

    t0 = time.time()
    for i, ep in enumerate(episodes):
        if ep.episode_id in done:
            continue
        dm = loads.day_multipliers(domains[ep.load_source], ep.source_day)
        clean = simulate_episode(fd, dm, ep, cfg, attacked=False)
        nomit = simulate_episode(fd, dm, ep, cfg, attacked=True, hook=None)
        applied_nomit = {a: nomit[f"applied_{a}"].to_numpy() for a in AREAS}
        trajs = {"clean": clean, "attacked_no_mitigation": nomit}
        ctrls = {}
        for pol in POLICIES:
            if pol in trajs:
                continue
            ctrl = RamsController(fd, cfg, local_clf, r, ep, gate=gate_for(pol)); ctrl.reset()
            trajs[pol] = simulate_episode(fd, dm, ep, cfg, attacked=True,
                                          hook=(lambda c, p: (lambda m, o: c.decide(m, o, p)))(ctrl, pol))
            ctrls[pol] = ctrl
        # per-policy convergence QC: exclude whole matched episode if any policy nonconverged
        nonconv = sum(int((~trajs[p]["converged"]).sum()) for p in trajs)
        if nonconv > 0:
            write_json(prog / f"{ep.episode_id}.json",
                       {"summary": [], "transitions": [], "excluded": True, "nonconv": nonconv})
            continue
        ep_rows, ep_trans, ep_traj, ep_over = [], [], [], []
        for pol, traj in trajs.items():
            ctrl = ctrls.get(pol)
            applied_pol = {a: traj[f"applied_{a}"].to_numpy() for a in AREAS}
            pm = metrics.physical_metrics(traj, clean, ep, cfg, valid_mask=vmask)
            im = intervention_metrics(ctrl, ep, applied_pol, applied_nomit)
            # false intervention (anomaly-triggered, realized dispatch change) on NORMAL,
            # excluding always_local (a permanent operating policy, not a false alarm)
            false_interv = int(ep.cls == 0 and pol.startswith("predicted") and im["realized_dispatch_change_ticks"] > 0)
            local_occupancy = float(im["requested_override_ticks"] / max(1, len(traj))) if pol == "always_local" else None
            ep_rows.append({"episode_id": ep.episode_id, "load_source": ep.load_source,
                            "source_date": ep.source_date, "domain": f"{ep.load_source}_test",
                            "cls": ep.cls, "channel": ep.channel or "none", "policy": pol,
                            **pm, **im, "false_intervention": false_interv,
                            "local_mode_occupancy": local_occupancy,
                            "first_detect_min": (ctrl.first_detect if ctrl else None)})
            if ctrl:
                for tr in ctrl.transitions:
                    ep_trans.append({"episode_id": ep.episode_id, "policy": pol, **tr})
                for o in ctrl.override_log:
                    ep_over.append({"episode_id": ep.episode_id, "policy": pol, **o})
            keep = (["time_index", "node_pu", "sys_vmin", "sys_vmax"]
                    + [f"phys_v_{a}" for a in AREAS] + [f"applied_{a}" for a in AREAS]
                    + [f"soc_{a}" for a in AREAS])
            tr = traj[keep].copy(); tr["episode_id"] = ep.episode_id; tr["policy"] = pol
            tr["cls"] = ep.cls; tr["domain"] = f"{ep.load_source}_test"
            ep_traj.append(tr)
        write_json(prog / f"{ep.episode_id}.json",
                   {"summary": ep_rows, "transitions": ep_trans, "overrides": ep_over, "excluded": False})
        pd.concat(ep_traj).to_parquet(prog / f"{ep.episode_id}.traj.parquet", index=False)
        if (i + 1) % 10 == 0:
            man.note(f"RAMS {i+1}/{len(episodes)} ({time.time()-t0:.0f}s)")

    # assemble
    all_rows, all_trans, all_over, traj_parts, excluded = [], [], [], [], []
    for jp in sorted(prog.glob("*.json")):
        if jp.stem == "signature":
            continue
        rec = json.loads(jp.read_text())
        if rec.get("excluded"):
            excluded.append(jp.stem); continue
        all_rows += rec["summary"]; all_trans += rec["transitions"]; all_over += rec.get("overrides", [])
        tp = prog / (jp.stem + ".traj.parquet")
        if tp.exists():
            traj_parts.append(pd.read_parquet(tp))
    summ = pd.DataFrame(all_rows)
    summ.to_csv(out / "mitigation/policy_summary.csv", index=False)
    if traj_parts:
        pd.concat(traj_parts, ignore_index=True).to_parquet(out / "mitigation/trajectories.parquet", index=False)
    pd.DataFrame(all_trans).to_parquet(out / "mitigation/transitions.parquet", index=False)
    pd.DataFrame(all_over).to_parquet(out / "mitigation/override_log.parquet", index=False)
    write_json(out / "mitigation/excluded_episodes.json", {"excluded": excluded, "count": len(excluded)})

    # cross-domain mitigation + deviation-reduction vs no-mitigation
    att = summ[summ.cls != 0]
    base = att[att.policy == "attacked_no_mitigation"].groupby("domain")["mean_abs_dev_from_clean"].mean()
    agg = att.groupby(["domain", "policy"]).agg(
        mean_dev=("mean_abs_dev_from_clean", "mean"),
        correct_joint=("correct_joint", "mean"),
        realized_change=("realized_dispatch_change_ticks", "mean")).reset_index()
    agg["dev_reduction_pct"] = agg.apply(
        lambda row: 100 * (1 - row["mean_dev"] / base[row["domain"]]) if base.get(row["domain"], 0) else None, axis=1)
    agg.to_csv(out / "tables/cross_domain_mitigation.csv", index=False)
    summ[summ.cls == 0].groupby(["domain", "policy"])["false_intervention"].mean().reset_index().to_csv(
        out / "tables/false_intervention_rate.csv", index=False)
    # always-local operating-mode occupancy (reported separately, not as false alarm)
    al = summ[summ.policy == "always_local"]
    if len(al):
        al.groupby("domain").agg(local_mode_occupancy=("local_mode_occupancy", "mean"),
                                 mean_dev=("mean_abs_dev_from_clean", "mean")).reset_index().to_csv(
            out / "tables/always_local_occupancy.csv", index=False)
    man.add_output("policy_summary", out / "mitigation/policy_summary.csv")
    man.finish("complete")
    print("\nSTAGE 5 deviation-reduction vs no-mitigation (%):")
    print(agg.pivot(index="policy", columns="domain", values="dev_reduction_pct").round(1).to_string())


if __name__ == "__main__":
    main()
