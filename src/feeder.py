"""IEEE 13-bus feeder + BESS + droop controller (real OpenDSS physics).

BESS are modelled as an explicitly-validated storage wrapper: each device is an
OpenDSS Generator element (active-power injection, Q=0) whose kW is commanded
each physical interval, with SOC / energy / rating accounting performed in
Python (one energy update per physical interval, documented sign convention,
efficiencies and SOC bounds). This is the "explicitly validated storage
wrapper" permitted by the spec and is fully testable.

Sign convention: commanded kW > 0  => BESS DISCHARGES (injects P, SOC falls)
                 commanded kW < 0  => BESS CHARGES  (absorbs P, SOC rises)
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import opendssdirect as dss


# ----------------------------------------------------------------------------
# BESS state (validated wrapper)
# ----------------------------------------------------------------------------
@dataclass
class BESS:
    name: str
    bus: str
    nodes: str
    conn: str
    kv: float
    ctrl_mode: str          # abc | c_neutral | bc_ll
    rated_kw: float = 0.0
    rated_kwh: float = 0.0
    kva: float = 0.0
    eff_c: float = 0.95
    eff_d: float = 0.95
    soc: float = 0.5        # fraction 0..1
    soc_min: float = 0.2
    soc_max: float = 0.9
    cmd_kw: float = 0.0     # last commanded power (pre-constraint)
    applied_kw: float = 0.0  # power after rating/energy constraints

    @property
    def stored_kwh(self) -> float:
        return self.soc * self.rated_kwh

    def feasible_discharge_kw(self, dt_min: float) -> float:
        """Max discharge power this interval given SOC floor and rating."""
        avail_kwh = max(0.0, (self.soc - self.soc_min) * self.rated_kwh)
        # energy leaving battery = p*dt/eff_d ; terminal p limited so battery not over-drained
        p_energy = avail_kwh * self.eff_d / (dt_min / 60.0) if dt_min > 0 else 0.0
        return min(self.rated_kw, p_energy)

    def feasible_charge_kw(self, dt_min: float) -> float:
        headroom_kwh = max(0.0, (self.soc_max - self.soc) * self.rated_kwh)
        p_energy = headroom_kwh / self.eff_c / (dt_min / 60.0) if dt_min > 0 else 0.0
        return min(self.rated_kw, p_energy)

    def apply_and_update_soc(self, cmd_kw: float, dt_min: float) -> float:
        """Constrain command to rating/energy, update SOC exactly once, return applied kW."""
        self.cmd_kw = cmd_kw
        if cmd_kw >= 0:  # discharge
            applied = min(cmd_kw, self.feasible_discharge_kw(dt_min))
            d_kwh = applied * (dt_min / 60.0) / self.eff_d   # battery energy removed
            self.soc -= d_kwh / self.rated_kwh if self.rated_kwh else 0.0
        else:            # charge
            applied = -min(-cmd_kw, self.feasible_charge_kw(dt_min))
            c_kwh = (-applied) * (dt_min / 60.0) * self.eff_c  # battery energy added
            self.soc += c_kwh / self.rated_kwh if self.rated_kwh else 0.0
        self.soc = min(self.soc_max, max(self.soc_min, self.soc))
        self.applied_kw = applied
        return applied


# ----------------------------------------------------------------------------
# Feeder wrapper
# ----------------------------------------------------------------------------
class Feeder:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = Path(cfg["_root"])
        self.dss_path = (self.root / cfg["paths"]["feeder_dss"]).resolve()
        self.area_map = cfg["feeder"]["area_map"]
        self.bus_to_area = {}
        for area, buses in self.area_map.items():
            for b in buses:
                self.bus_to_area[b.lower()] = area
        self.bess: dict[str, BESS] = {}
        self._base_loads = {}      # load name -> (bus, area, kW, kvar)
        self.built = False

    # -- build -------------------------------------------------------------
    def build(self, bess_ratings: dict | None = None):
        self.ratings = dict(bess_ratings or {})   # stored for deterministic per-episode reset
        dss.Text.Command("Clear")
        dss.Basic.AllowForms(False)
        dss.Text.Command(f'Redirect "{self.dss_path}"')
        self._read_base_loads()
        bc = self.cfg["feeder"]["bess"]
        sz = self.cfg["bess_sizing"]
        for name, spec in bc.items():
            rated = (bess_ratings or {}).get(name, 0.0)
            kwh = rated * sz["kwh_per_kw"]
            kva = rated * sz["kva_headroom"]
            dss.Text.Command(
                f"New Generator.{name} bus1={spec['bus']}.{spec['nodes']} "
                f"phases={1 if spec['ctrl_mode']!='abc' else 3} "
                f"conn={spec['conn']} kv={spec['kv']} kW=0 kvar=0 Model=1 "
                f"Vminpu=0.8 Vmaxpu=1.2 status=fixed"
            )
            self.bess[name] = BESS(
                name=name, bus=spec["bus"], nodes=spec["nodes"], conn=spec["conn"],
                kv=spec["kv"], ctrl_mode=spec["ctrl_mode"], rated_kw=rated,
                rated_kwh=kwh, kva=kva, eff_c=sz["eff_charge"], eff_d=sz["eff_discharge"],
                soc=sz["soc_init"], soc_min=sz["soc_min"], soc_max=sz["soc_max"],
            )
        dss.Solution.Mode(0)  # snapshot
        self.built = True
        return self

    def _read_base_loads(self):
        self._base_loads = {}
        i = dss.Loads.First()
        while i:
            name = dss.Loads.Name()
            dss.Circuit.SetActiveElement(f"Load.{name}")
            bus_full = dss.CktElement.BusNames()[0]
            bus = bus_full.split(".")[0].lower()
            area = self.bus_to_area.get(bus, "A1")
            self._base_loads[name] = {
                "bus": bus, "area": area,
                "kW": dss.Loads.kW(), "kvar": dss.Loads.kvar(),
            }
            i = dss.Loads.Next()

    # -- load control ------------------------------------------------------
    def set_area_multipliers(self, mult: dict):
        """Scale each load by its area multiplier (constant power factor)."""
        for name, base in self._base_loads.items():
            m = mult.get(base["area"], 1.0)
            dss.Loads.Name(name)
            dss.Loads.kW(base["kW"] * m)
            dss.Loads.kvar(base["kvar"] * m)

    def local_load_kw(self):
        """Connected load kW per BESS bus (connection-specific)."""
        out = {}
        for name, b in self.bess.items():
            tot = sum(v["kW"] for v in self._base_loads.values()
                      if v["bus"] == b.bus.lower())
            out[name] = tot
        return out

    # -- BESS dispatch -----------------------------------------------------
    def set_bess_kw(self, name: str, kw: float):
        dss.Generators.Name(name)
        dss.Generators.kW(kw)
        dss.Generators.kvar(0.0)

    def terminal_kw(self, name: str) -> float:
        dss.Circuit.SetActiveElement(f"Generator.{name}")
        p = dss.CktElement.Powers()  # kW,kvar per terminal-node
        return -sum(p[0::2])  # injected power = -(power into element)

    # -- solve / measurements ---------------------------------------------
    def solve(self) -> bool:
        dss.Solution.Solve()
        return dss.Solution.Converged()

    def bus_pu(self, bus: str):
        dss.Circuit.SetActiveBus(bus)
        v = dss.Bus.puVmagAngle()
        return list(v[0::2]), list(dss.Bus.Nodes())

    def controller_voltage(self, name: str) -> float:
        b = self.bess[name]
        dss.Circuit.SetActiveBus(b.bus)
        nodes = list(dss.Bus.Nodes())
        if b.ctrl_mode == "abc":
            pu = list(dss.Bus.puVmagAngle()[0::2])
            return float(np.mean([p for p in pu if p > 0]))
        if b.ctrl_mode == "c_neutral":
            pu = list(dss.Bus.puVmagAngle()[0::2])
            idx = nodes.index(3) if 3 in nodes else 0
            return float(pu[idx])
        if b.ctrl_mode == "bc_ll":
            vcomplex = dss.Bus.Voltages()  # [re,im per node]
            vb = complex(vcomplex[0], vcomplex[1])
            vc = complex(vcomplex[2], vcomplex[3])
            kvbase_ln = dss.Bus.kVBase() * 1000.0
            vll_base = kvbase_ln * math.sqrt(3)
            return abs(vb - vc) / vll_base
        return 1.0

    def all_node_pu(self):
        """All node per-unit magnitudes in a fixed order (names, pu-array)."""
        names = list(dss.Circuit.AllNodeNames())
        pu = np.array(dss.Circuit.AllBusMagPu(), dtype=float)
        return names, pu

    def node_inventory(self):
        """Fixed topology-derived bus-phase inventory (names, boolean mask).

        Excludes only the substation source nodes; real feeder phases are kept
        regardless of instantaneous voltage (undervoltage phases are NOT dropped).
        """
        names = list(dss.Circuit.AllNodeNames())
        mask = np.array([not n.lower().startswith("sourcebus") for n in names], dtype=bool)
        return names, mask

    def all_bus_phase_pu(self):
        out = {}
        for b in dss.Circuit.AllBusNames():
            dss.Circuit.SetActiveBus(b)
            pu = list(dss.Bus.puVmagAngle()[0::2])
            nodes = list(dss.Bus.Nodes())
            out[b] = {n: p for n, p in zip(nodes, pu)}
        return out

    def max_line_loading_pct(self) -> float:
        worst = 0.0
        i = dss.Lines.First()
        while i:
            dss.Circuit.SetActiveElement(f"Line.{dss.Lines.Name()}")
            normamps = dss.CktElement.NormalAmps()
            currents = dss.CktElement.CurrentsMagAng()[0::2]
            nt = dss.CktElement.NumPhases()
            imax = max(currents[:nt]) if nt and currents else 0.0
            if normamps > 0:
                worst = max(worst, 100.0 * imax / normamps)
            i = dss.Lines.Next()
        return worst

    def voltage_unbalance_pct(self, bus: str) -> float:
        dss.Circuit.SetActiveBus(bus)
        pu = [p for p in dss.Bus.puVmagAngle()[0::2] if p > 0]
        if len(pu) < 2:
            return 0.0
        avg = float(np.mean(pu))
        return 100.0 * max(abs(p - avg) for p in pu) / avg if avg else 0.0


def droop_command(v_pu: float, bess: BESS, droop: dict) -> float:
    """Bidirectional voltage-dependent active-power droop.

    V < v_low  -> discharge (inject, +kW) up to rated at/below v_low-band
    V > v_high -> charge    (absorb, -kW) up to rated at/above v_high+band
    Linear within the band, deadband around v_ref, clipped to rating.
    """
    v_ref, v_low, v_high = droop["v_ref"], droop["v_low"], droop["v_high"]
    db = droop["deadband"]
    r = bess.rated_kw
    if v_pu < v_low:
        frac = min(1.0, (v_low - v_pu) / max(1e-6, (v_low - (v_low - 0.05))))
        return +r * frac
    if v_pu > v_high:
        frac = min(1.0, (v_pu - v_high) / max(1e-6, ((v_high + 0.05) - v_high)))
        return -r * frac
    if abs(v_pu - v_ref) <= db:
        return 0.0
    # gentle proportional response inside [v_low, v_high]
    if v_pu < v_ref:
        return +r * (v_ref - v_pu) / (v_ref - v_low) * 0.3
    return -r * (v_pu - v_ref) / (v_high - v_ref) * 0.3
