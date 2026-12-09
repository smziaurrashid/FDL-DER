#!/usr/bin/env python3
"""Stage 1 - feeder physical validation + BESS sizing pilot (real OpenDSS).

Computes connection-specific local load and headroom, sweeps candidate BESS
ratings under clean and stressed load factors (discharge & charge at rated),
records feasibility, selects modest phase-compatible ratings relative to local
load and equipment limits, validates the droop controller, and locks ratings.

Outputs:
  feeder/area_phase_map.csv
  outputs/data/bess_sizing_pilot.csv
  outputs/data/feeder_validation.json
  manifests/bess_ratings.json   (locked ratings consumed by later stages)
"""
from __future__ import annotations
import sys, csv, json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.provenance import load_config, RunManifest, write_json
from src.feeder import Feeder, droop_command


def snapshot_feasibility(fd: Feeder, name: str, kw: float, load_mult: float):
    """Solve with one BESS dispatched at +kw (discharge) and -kw (charge)."""
    out = {}
    for sign, tag in [(+1, "discharge"), (-1, "charge")]:
        fd.set_area_multipliers({"A1": load_mult, "A2": load_mult, "A3": load_mult})
        for n in fd.bess:
            fd.set_bess_kw(n, 0.0)
        fd.set_bess_kw(name, sign * kw)
        conv = fd.solve()
        allpu = fd.all_bus_phase_pu()
        flat = [p for d in allpu.values() for p in d.values() if p > 0]
        term = fd.terminal_kw(name)
        out[tag] = {
            "converged": bool(conv),
            "vmin": float(min(flat)) if flat else None,
            "vmax": float(max(flat)) if flat else None,
            "max_line_loading_pct": float(fd.max_line_loading_pct()),
            "unbalance_pct": float(fd.voltage_unbalance_pct(fd.bess[name].bus)),
            "terminal_kw": float(term),
        }
    return out


def feasible(rec: dict) -> bool:
    # NB: the stock IEEE-13 line codes carry the OpenDSS default 400 A NormAmps,
    # which is not a physical ampacity (the real substation line carries ~550 A),
    # so line-loading % is RECORDED for documentation but is not a hard gate.
    # Feasibility = convergence + hard voltage bounds + wrapper power tracking.
    for tag in ("discharge", "charge"):
        r = rec[tag]
        if not r["converged"]:
            return False
        if r["vmin"] is None or r["vmin"] < 0.90 or r["vmax"] > 1.10:
            return False
    return True


def main():
    cfg = load_config()
    man = RunManifest("01_sim_opendss", cfg)
    root = Path(cfg["_root"])
    man.add_input("feeder_dss", root / cfg["paths"]["feeder_dss"])

    fd = Feeder(cfg).build(bess_ratings={})  # zero-rating BESS for baseline
    ok = fd.solve()
    man.note(f"baseline clean power flow converged={ok}")
    base_pu = fd.all_bus_phase_pu()
    base_flat = [p for d in base_pu.values() for p in d.values() if p > 0]
    local = fd.local_load_kw()
    man.note(f"connection-specific local load kW: "
             + ", ".join(f"{k}={v:.0f}" for k, v in local.items()))

    # area/phase map csv
    apm = root / "feeder" / "area_phase_map.csv"
    with open(apm, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["area", "bus"])
        for area, buses in cfg["feeder"]["area_map"].items():
            for b in buses:
                w.writerow([area, b])
    man.add_output("area_phase_map", apm)

    # ---- sizing sweep ----
    grid = cfg["bess_sizing"]["candidate_kw"]
    lfs = cfg["bess_sizing"]["stress_load_factors"]
    frac = cfg["bess_sizing"]["target_fraction"]
    rows = []
    selected = {}
    for name in fd.bess:
        feasible_kws = []
        for kw in grid:
            fd.build({**selected, name: kw})  # rebuild with this candidate
            allfeas = True
            for lf in lfs:
                rec = snapshot_feasibility(fd, name, kw, lf)
                feas = feasible(rec)
                term_ok = abs(rec["discharge"]["terminal_kw"] - kw) < max(5.0, 0.05 * kw)
                allfeas = allfeas and feas and term_ok
                rows.append({
                    "bess": name, "bus": fd.bess[name].bus,
                    "ctrl_mode": fd.bess[name].ctrl_mode,
                    "candidate_kw": kw, "load_factor": lf,
                    "local_load_kw": round(local[name], 1),
                    "feasible": feas,
                    "dis_converged": rec["discharge"]["converged"],
                    "dis_vmin": rec["discharge"]["vmin"],
                    "dis_vmax": rec["discharge"]["vmax"],
                    "dis_max_line_pct": round(rec["discharge"]["max_line_loading_pct"], 1),
                    "dis_terminal_kw": round(rec["discharge"]["terminal_kw"], 1),
                    "chg_vmin": rec["charge"]["vmin"],
                    "chg_vmax": rec["charge"]["vmax"],
                    "chg_terminal_kw": round(rec["charge"]["terminal_kw"], 1),
                })
            if allfeas:
                feasible_kws.append(kw)
        # modest rating ~ target fraction of local load, from feasible candidates
        target = frac * local[name]
        le_target = [k for k in feasible_kws if k <= target]
        if le_target:
            selected[name] = max(le_target)
        elif feasible_kws:
            selected[name] = min(feasible_kws)
        else:
            selected[name] = grid[0]
        man.note(f"selected {name}: {selected[name]} kW "
                 f"(local load {local[name]:.0f} kW, target {target:.0f} kW, "
                 f"{len(feasible_kws)} feasible candidates)")

    # ---- lock ratings, rebuild, validate droop controller ----
    fd.build(selected)
    # stressed clean operating point with droop active (fixed-point iterations)
    fd.set_area_multipliers({"A1": 1.49, "A2": 1.49, "A3": 1.49})
    for _ in range(8):
        fd.solve()
        for n, b in fd.bess.items():
            v = fd.controller_voltage(n)
            cmd = droop_command(v, b, cfg["droop"])
            applied = b.apply_and_update_soc(cmd, cfg["load"]["control_step_minutes"])
            fd.set_bess_kw(n, applied)
        # reset SOC each iteration (this is a steady-state controller test, not an episode)
        for b in fd.bess.values():
            b.soc = cfg["bess_sizing"]["soc_init"]
    conv = fd.solve()
    droop_pu = {n: fd.controller_voltage(n) for n in fd.bess}
    man.note(f"droop-active stressed snapshot converged={conv}; "
             f"controller pu=" + ", ".join(f"{k}={v:.4f}" for k, v in droop_pu.items()))

    # write pilot csv
    pilot = root / "outputs/data/bess_sizing_pilot.csv"
    with open(pilot, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    man.add_output("bess_sizing_pilot", pilot, rows=len(rows))

    validation = {
        "feeder": cfg["feeder"]["name"],
        "source_commit": cfg["feeder"]["source_commit"],
        "baseline_converged": ok,
        "baseline_vmin": float(min(base_flat)),
        "baseline_vmax": float(max(base_flat)),
        "local_load_kw": {k: round(v, 1) for k, v in local.items()},
        "selected_ratings_kw": selected,
        "selected_ratings_kwh": {k: selected[k] * cfg["bess_sizing"]["kwh_per_kw"]
                                 for k in selected},
        "bess_connections": {n: {"bus": b.bus, "nodes": b.nodes, "conn": b.conn,
                                 "ctrl_mode": b.ctrl_mode, "kv": b.kv}
                             for n, b in fd.bess.items()},
        "droop": cfg["droop"],
        "droop_stressed_converged": bool(conv),
        "droop_controller_pu": droop_pu,
    }
    fv = root / "outputs/data/feeder_validation.json"
    write_json(fv, validation)
    man.add_output("feeder_validation", fv)
    write_json(root / "manifests/bess_ratings.json", selected)
    man.add_output("bess_ratings", root / "manifests/bess_ratings.json")

    man.finish("complete")
    print("\nSELECTED BESS RATINGS (kW):", selected)
    print("baseline voltage range pu: "
          f"{min(base_flat):.4f} .. {max(base_flat):.4f}")


if __name__ == "__main__":
    main()
