"""QSTS episode engine with the observability / causal simulation contract.

Per 1-minute tick (spec §5):
  1. set exogenous load (15-min values held piecewise-constant);
  2. solve PRE-dispatch physical state using the PREVIOUS applied command;
  3. observe physical voltage -> reported voltage (measurement corruption);
  4. form candidate supervisory command via droop on reported voltage;
  5. apply control-channel corruption -> received command;
  6. (optional) mitigation hook overrides the received command;
  7. constrain to rating/energy and update SOC EXACTLY ONCE;
  8. solve POST-dispatch physical response; log measured power & physical voltage.

Signals distinguished and logged: (i) physical voltage, (ii) reported voltage,
(iii) issued command, (iv) received command, (v) applied dispatch, (vi) measured
power. Observable-vs-evaluation-only is enforced downstream by the feature
allowlist (features.py). Threat model: at most one compromised channel (one
area, one channel) per episode.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

from .feeder import Feeder, droop_command
from .loads import minute_series, AREAS
from .scenarios import Episode, corruption_factor

AREA_BESS = {"A1": "BESS_675", "A2": "BESS_611", "A3": "BESS_646"}


def reset_bess(fd: Feeder, cfg: dict):
    for b in fd.bess.values():
        b.soc = cfg["bess_sizing"]["soc_init"]
        b.cmd_kw = 0.0
        b.applied_kw = 0.0
    for n in fd.bess:
        fd.set_bess_kw(n, 0.0)


def _channel_factors(ep: Episode, cfg: dict):
    """Return (meas_factor[length], ctrl_factor[length]) for the targeted area."""
    length = ep.length_min
    meas = np.ones(length)
    ctrl = np.ones(length)
    if ep.cls == 0:
        return meas, ctrl
    cf = corruption_factor(ep.waveform, ep.params, ep.disturb_min)
    lo, hi = ep.clean_min, ep.clean_min + ep.disturb_min
    if ep.channel == "measurement":
        meas[lo:hi] = cf
    else:
        ctrl[lo:hi] = cf
    return meas, ctrl


def simulate_episode(fd: Feeder, day_mult: dict, ep: Episode, cfg: dict,
                     attacked: bool, hook=None) -> pd.DataFrame:
    """Simulate one episode. attacked=False -> matched clean counterfactual.

    hook(tick, area, obs_dict) -> override applied-command target (float) or None,
    used by closed-loop RAMS. Default None = no mitigation (raw dataset).
    """
    # Full deterministic circuit reset (v4.2 A05 fix): rebuild re-reads the feeder
    # so regulator taps, capacitor states, generators and SOC all start identically
    # for every run (clean / attacked / each policy) -> matched pre-onset state.
    fd.build(getattr(fd, "ratings", {}))
    reset_bess(fd, cfg)
    droop = cfg["droop"]
    dt = cfg["load"]["control_step_minutes"]
    rate = droop["rate_limit_kw_per_min"]
    length = ep.length_min
    start_min = ep.onset_min - ep.clean_min

    # minute-resolution exogenous multipliers per area (piecewise-constant)
    mmin = {a: minute_series(day_mult[a], start_min, length) for a in AREAS}
    meas_f, ctrl_f = _channel_factors(ep, cfg)
    tol = cfg["scenarios"]["effective_tol"]

    band_lo, band_hi = cfg["rams"]["study_band"]
    prev_issued = {a: 0.0 for a in AREAS}
    prev_measp = {a: 0.0 for a in AREAS}          # prior MEASURED response (for measp_lag1)
    rows = []
    for m in range(length):
        # (1) exogenous load
        fd.set_area_multipliers({a: float(mmin[a][m]) for a in AREAS})
        # (2) PRE-dispatch solve using previous applied command (already on gens)
        conv_pre = fd.solve()
        phys_v = {a: fd.controller_voltage(AREA_BESS[a]) for a in AREAS}

        issued, recv, rep_store, soc_pre = {}, {}, {}, {}
        for a in AREAS:
            b = fd.bess[AREA_BESS[a]]
            soc_pre[a] = b.soc          # pre-dispatch SOC = decision-time SOC (feature)
            # (3) reported voltage (measurement corruption only on targeted area)
            mf = meas_f[m] if (attacked and ep.area == a and ep.channel == "measurement") else 1.0
            rep = phys_v[a] * mf
            rep_store[a] = rep
            # (4) candidate droop command from reported voltage, with rate limit
            cmd = droop_command(rep, b, droop)
            cmd = float(np.clip(cmd, prev_issued[a] - rate, prev_issued[a] + rate))
            issued[a] = cmd
            prev_issued[a] = cmd
            # (5) received command (control corruption only on targeted area)
            cf = ctrl_f[m] if (attacked and ep.area == a and ep.channel == "control") else 1.0
            recv[a] = cmd * cf

        # (6) tick-level mitigation hook may override received commands (per area)
        overrides = {}
        if hook is not None:
            obs = {a: {"rep_v": rep_store[a], "recv": recv[a], "issued": issued[a],
                       "soc_pre": soc_pre[a],                 # pre-dispatch SOC
                       "measp_prev": prev_measp[a],           # MEASURED response at t-1
                       "phys_v": phys_v[a]}  # phys_v = trusted LOCAL sensor (actuation only)
                   for a in AREAS}
            overrides = hook(m, obs) or {}

        applied, soc_post = {}, {}
        for a in AREAS:
            b = fd.bess[AREA_BESS[a]]
            target = overrides[a] if overrides.get(a) is not None else recv[a]
            # (7) constrain + single SOC update
            ap = b.apply_and_update_soc(target, dt)
            applied[a] = ap
            soc_post[a] = b.soc
            fd.set_bess_kw(AREA_BESS[a], ap)

        # (8) POST-dispatch physical response
        conv_post = fd.solve()
        measp, vmin, vmax = {}, {}, {}
        for a in AREAS:
            measp[a] = fd.terminal_kw(AREA_BESS[a])
            pu, nodes = fd.bus_pu(fd.bess[AREA_BESS[a]].bus)
            valid = [p for p in pu if p > 0]
            vmin[a] = float(min(valid)) if valid else np.nan
            vmax[a] = float(max(valid)) if valid else np.nan
        # feeder-wide post-dispatch voltages (ALL valid bus-phase nodes)
        node_pu = fd.all_node_pu()[1]
        vmask = node_pu > 0.5
        vp = node_pu[vmask]
        sys_vmin = float(vp.min()) if vp.size else np.nan
        sys_vmax = float(vp.max()) if vp.size else np.nan
        viol_phase_count = int(((vp < band_lo) | (vp > band_hi)).sum())
        valid_phase_count = int(vmask.sum())

        # labels
        in_window = ep.clean_min <= m < ep.clean_min + ep.disturb_min
        scheduled = bool(attacked and ep.cls != 0 and in_window)
        if ep.channel == "measurement":
            eff_mag = abs(meas_f[m] - 1.0)
        else:
            eff_mag = abs(ctrl_f[m] - 1.0) * (abs(issued[ep.area]) if ep.area else 0.0)
        effective = bool(scheduled and eff_mag > tol)
        label = ep.cls if effective else 0

        row = {
            "episode_id": ep.episode_id, "load_source": ep.load_source,
            "source_day": ep.source_day, "family_id": ep.family_id,
            "variant": "attacked" if attacked else "clean",
            "time_index": m, "abs_minute": start_min + m,
            "cls_episode": ep.cls, "area_t": ep.area or "none",
            "channel_t": ep.channel or "none", "waveform": ep.waveform or "none",
            "severity": ep.severity,
            "scheduled": scheduled, "effective": effective, "label": label,
            "converged": bool(conv_pre and conv_post),
        }
        row["sys_vmin"] = sys_vmin
        row["sys_vmax"] = sys_vmax
        row["viol_phase_count"] = viol_phase_count
        row["valid_phase_count"] = valid_phase_count
        row["node_pu"] = node_pu.tolist()           # all bus-phase post-dispatch pu (fixed order)
        for a in AREAS:
            row[f"phys_v_{a}"] = phys_v[a]
            row[f"rep_v_{a}"] = rep_store[a]
            row[f"issued_{a}"] = issued[a]
            row[f"recv_{a}"] = recv[a]
            row[f"applied_{a}"] = applied[a]
            row[f"measp_{a}"] = measp[a]            # current measured (evaluation/bookkeeping)
            row[f"measp_prev_{a}"] = prev_measp[a]  # prior measured response -> feature measp_lag1
            row[f"soc_pre_{a}"] = soc_pre[a]        # pre-dispatch SOC -> feature soc
            row[f"soc_{a}"] = soc_post[a]           # post-dispatch SOC (bookkeeping)
            row[f"vmin_{a}"] = vmin[a]
            row[f"vmax_{a}"] = vmax[a]
        rows.append(row)
        for a in AREAS:                             # measured response becomes next tick's lag
            prev_measp[a] = measp[a]
    return pd.DataFrame(rows)
