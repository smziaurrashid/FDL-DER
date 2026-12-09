"""Closed-loop RAMS controller (v4.2+ Phase A+ corrected state machine).

Detector exposes the FULL 7-class fused score vector and three separated
evidences (aggregate anomaly, per-area, per-channel). Triggering uses anomaly
evidence; targeting uses area/channel confidence. Low-localization evidence
routes to UNCERTAIN (a distinct state with a bounded sanitized fallback) rather
than being collapsed to NORMAL.

States: NORMAL -> SUSPECTED (confident class-consistent) | UNCERTAIN
(anomalous but not localizable) -> MITIGATION -> RECOVERY -> NORMAL(+cooldown).

Corrections (Phase A+):
  - full score vector + anomaly/area/channel evidence (no argmax/max collapse);
  - low-confidence -> UNCERTAIN, never silently NORMAL;
  - trusted-history ADMISSIBILITY check before accepting an observation;
  - history frozen at suspicion; max-age enforced CONTINUOUSLY while used;
  - no-trusted-history -> bounded hold (last feasible command), never corrupted rep_v;
  - retargeting when the predicted area/channel changes mid-mitigation;
  - every applied override logged (intervention counted in any acting state);
  - recovery requires detector-normal persistence (observable), documented caveat;
  - learned policies never read attack onset/end/labels (oracle alone uses labels).
"""
from __future__ import annotations
from collections import deque
import numpy as np

from .feeder import droop_command
from .models_rf import proba_full
from .fusion import weighted_soft
from .features import FeatureBuilder
from .loads import AREAS

AREA_BESS = {"A1": "BESS_675", "A2": "BESS_611", "A3": "BESS_646"}
EPS = 1e-9


def _class_target(cls: int):
    if cls == 0:
        return None, None
    return AREAS[(cls - 1) % 3], ("measurement" if cls <= 3 else "control")


def evidence_from_vector(v: np.ndarray) -> dict:
    """Derive aggregate anomaly, per-area and per-channel evidence from a 7-vector."""
    anomaly = float(v[1:].sum())
    area_scores = {AREAS[k]: float(v[1 + k] + v[4 + k]) for k in range(3)}  # meas+ctrl per area
    pred_area = max(area_scores, key=area_scores.get)
    loc_conf = area_scores[pred_area] / (anomaly + EPS)
    p_meas, p_ctrl = float(v[1:4].sum()), float(v[4:7].sum())
    pred_channel = "measurement" if p_meas >= p_ctrl else "control"
    chan_conf = max(p_meas, p_ctrl) / (anomaly + EPS)
    return {"anomaly": anomaly, "pred_area": pred_area, "loc_conf": loc_conf,
            "pred_channel": pred_channel, "chan_conf": chan_conf,
            "area_scores": area_scores, "pred_class": int(v.argmax())}


class RamsController:
    POLICIES = ["clean", "attacked_no_mitigation", "oracle", "predicted_ungated",
                "predicted_fixed_gate", "predicted_optimized", "always_local"]

    def __init__(self, fd, cfg, local_clf, reliability, ep, gate=None):
        self.fd = fd
        self.cfg = cfg
        self.rc = cfg["rams"]
        self.droop = cfg["droop"]
        self.local_clf = local_clf
        self.r = reliability
        self.ep = ep
        self.band_lo, self.band_hi = self.rc["study_band"]
        self.admit_lo, self.admit_hi = self.rc["hist_admit_band"]
        self.gate = gate or {"threshold": self.rc["confidence_threshold"],
                             "persistence": self.rc["persistence"]}
        self.fb = FeatureBuilder(AREAS)
        self.reset()

    def reset(self):
        self.fb.reset()
        self.state = "NORMAL"
        self.cand_target = None          # (area, channel) candidate
        self.cand_count = 0
        self.anom_count = 0
        self.target_area = None
        self.target_channel = None
        self.hist = {a: deque() for a in AREAS}      # (t, rep_v) admissible observations
        self.hist_frozen = {a: None for a in AREAS}  # (t_snapshot, mean_v)
        self.inband_run = 0
        self.cooldown = 0
        self.first_detect = None
        self.last_override = {a: None for a in AREAS}
        self.transitions = []            # list of dicts (named fields)
        self.override_log = []           # every applied override (requested intervention)
        self._retarget_cand = None
        self._retarget_count = 0

    # ---- detection ----
    def detect_vector(self, obs):
        feats = {}
        for a in AREAS:
            vec, _ = self.fb.step(a, obs[a]["rep_v"], obs[a]["recv"],
                                  obs[a]["soc_pre"], obs[a]["measp_prev"])
            feats[a] = vec.reshape(1, -1)
        probas = {a: proba_full(self.local_clf[a], feats[a]) for a in AREAS}
        return weighted_soft(probas, self.r)[0]

    # ---- history ----
    def _admissible(self, rep_v):
        return self.admit_lo <= rep_v <= self.admit_hi

    def _frozen_voltage(self, area, t):
        """Mean of FROZEN observations still within max-age by their ACTUAL timestamps.
        Age is enforced continuously from each observation's own time, never reset
        by re-snapshotting. Returns None when no frozen obs remain fresh -> bounded
        fallback upstream."""
        snap = self.hist_frozen[area]
        if not snap:
            return None
        max_age = self.rc["max_history_age"]
        fresh = [v for (tt, v) in snap if (t - tt) <= max_age]
        if not fresh:
            return None
        return float(np.mean(fresh))

    def _freeze_history(self, t):
        """Freeze the admissible observations (with their real timestamps) at suspicion."""
        max_age = self.rc["max_history_age"]
        for a in AREAS:
            obs = [(tt, v) for (tt, v) in self.hist[a] if (t - tt) <= max_age]
            self.hist_frozen[a] = obs[-self.rc["history_len"]:]   # keep tuples (age by real t)

    def _override(self, area, channel, obs, t):
        b = self.fd.bess[AREA_BESS[area]]
        if channel == "control":
            cmd = droop_command(obs[area]["phys_v"], b, self.droop)   # trusted local sensor
        else:
            v = self._frozen_voltage(area, t)
            if v is None:
                # bounded fallback: hold last feasible command (never corrupted rep_v)
                return self.last_override[area] if self.last_override[area] is not None else 0.0
            cmd = droop_command(v, b, self.droop)
        self.last_override[area] = cmd
        return cmd

    def decide(self, m, obs, policy):
        if policy in ("clean", "attacked_no_mitigation", "attacked_nomit"):
            return {}
        if policy == "always_local":     # always bypass supervisory path (trusted local droop)
            ov = {}
            for a in AREAS:
                b = self.fd.bess[AREA_BESS[a]]
                cmd = droop_command(obs[a]["phys_v"], b, self.droop)
                ov[a] = cmd
                self.override_log.append({"t": m, "area": a, "state": "ALWAYS_LOCAL",
                                          "override_kw": cmd})
            return ov

        # evidence
        if policy == "oracle":
            in_win = (self.ep.clean_min <= m < self.ep.clean_min + self.ep.disturb_min
                      and self.ep.cls != 0)
            if in_win:
                ta, tc = _class_target(self.ep.cls)
                ev = {"anomaly": 1.0, "pred_area": ta, "pred_channel": tc,
                      "loc_conf": 1.0, "chan_conf": 1.0, "pred_class": self.ep.cls}
            else:
                ev = {"anomaly": 0.0, "pred_area": None, "pred_channel": None,
                      "loc_conf": 0.0, "chan_conf": 0.0, "pred_class": 0}
            vec = None
        else:
            vec = self.detect_vector(obs)
            ev = evidence_from_vector(vec)

        thr = self.gate["threshold"]
        pers = self.gate["persistence"]
        loc_thr = self.rc["loc_threshold"]
        if policy == "predicted_ungated":
            triggered = ev["pred_class"] != 0
        else:  # fixed/optimized gate act on anomaly evidence
            triggered = ev["anomaly"] >= thr
        if policy == "oracle":
            triggered = ev["anomaly"] >= 0.5

        # confident targeting requires BOTH area and channel confidence (v4.2 Phase-B fix)
        chan_thr = self.rc.get("chan_threshold", self.rc["loc_threshold"])
        confident = triggered and ev["loc_conf"] >= loc_thr and ev.get("chan_conf", 1.0) >= chan_thr
        target = (ev["pred_area"], ev["pred_channel"]) if confident else None

        # Admit the CURRENT observation to trusted history only AFTER evaluating
        # detector evidence, and only when NORMAL and not triggered (admissibility
        # gate: plausible AND no anomaly evidence). Prevents learning corrupted obs.
        if self.state == "NORMAL" and not triggered:
            for a in AREAS:
                if self._admissible(obs[a]["rep_v"]):
                    self.hist[a].append((m, obs[a]["rep_v"]))

        if triggered:
            self.anom_count += 1
            if self.first_detect is None:
                self.first_detect = m
            if confident and target == self.cand_target:
                self.cand_count += 1
            elif confident:
                self.cand_target = target
                self.cand_count = 1
            else:
                self.cand_count = 0      # anomalous but not localizable
        else:
            self.anom_count = 0
            self.cand_count = 0
            self.cand_target = None

        sp = self.rc["suspect_persistence"]

        # ---- transitions ----
        if self.state == "NORMAL":
            if self.cooldown > 0:
                self.cooldown -= 1
            elif confident and self.cand_count >= sp:
                self.state = "SUSPECTED"
                self.target_area, self.target_channel = self.cand_target
                self._freeze_history(m)
                self._log(m, "SUSPECT", ev)
            elif triggered and self.anom_count >= sp:
                self.state = "UNCERTAIN"
                self.target_area = ev["pred_area"]   # best guess; channel unknown
                self.target_channel = None
                self._freeze_history(m)
                self._log(m, "UNCERTAIN", ev)
        elif self.state in ("SUSPECTED", "UNCERTAIN"):
            if not triggered:
                self.state = "NORMAL"; self._log(m, "CLEAR", ev)
                self.target_area = self.target_channel = None
            elif confident and self.cand_count >= pers:
                self.state = "MITIGATION"
                self.target_area, self.target_channel = self.cand_target
                self._log(m, "MITIGATE", ev)
            elif confident and self.state == "UNCERTAIN":
                self.state = "SUSPECTED"
                self.target_area, self.target_channel = self.cand_target
                self._log(m, "SUSPECT", ev)
        elif self.state == "MITIGATION":
            if not triggered:
                self.state = "RECOVERY"; self.inband_run = 0; self._log(m, "RECOVER_START", ev)
            elif confident and (ev["pred_area"], ev["pred_channel"]) != (self.target_area, self.target_channel):
                # retarget only after the NEW target is class-consistent for suspect_persistence
                newt = (ev["pred_area"], ev["pred_channel"])
                if newt == self._retarget_cand:
                    self._retarget_count += 1
                else:
                    self._retarget_cand, self._retarget_count = newt, 1
                if self._retarget_count >= self.rc["suspect_persistence"]:
                    self.target_area, self.target_channel = newt
                    self._retarget_count = 0
                    self._log(m, "RETARGET", ev)
            else:
                self._retarget_count = 0; self._retarget_cand = None
        elif self.state == "RECOVERY":
            self.inband_run = self.inband_run + 1 if not triggered else 0
            if triggered:
                self.state = "MITIGATION"; self._log(m, "REENTER", ev)
            elif self.inband_run >= self.rc["recovery_verify_min"]:
                self.state = "NORMAL"; self.cooldown = self.rc["cooldown"]
                self._log(m, "NORMAL", ev)
                self.target_area = self.target_channel = None
                for a in AREAS:
                    self.hist_frozen[a] = None

        # ---- override (and intervention logging in ANY acting state) ----
        if self.state in ("SUSPECTED", "UNCERTAIN", "MITIGATION", "RECOVERY") and self.target_area:
            a = self.target_area
            cmd = self._override(a, self.target_channel, obs, m)
            self.override_log.append({"t": m, "area": a, "state": self.state,
                                      "channel": self.target_channel or "uncertain",
                                      "override_kw": float(cmd)})
            return {a: cmd}
        return {}

    def _log(self, m, kind, ev):
        self.transitions.append({
            "time_index": int(m), "kind": kind,
            "area": self.target_area, "channel": self.target_channel,
            "pred_class": int(ev.get("pred_class", 0)),
            "anomaly": round(float(ev.get("anomaly", 0.0)), 4),
            "loc_conf": round(float(ev.get("loc_conf", 0.0)), 4),
            "chan_conf": round(float(ev.get("chan_conf", 0.0)), 4)})
