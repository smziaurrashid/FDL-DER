"""Provenance, hashing, run-manifest and logging helpers.

Every stage records a run_id, config hash, UTC timestamp, input hashes,
dependency versions, seeds, output paths and completion status. Nothing is
overwritten silently: run manifests are appended.
"""
from __future__ import annotations
import hashlib, json, os, platform, sys, time, datetime as dt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_config(path: str | Path = None) -> dict:
    import yaml
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_config_sha256"] = sha256_file(path)
    cfg["_root"] = str(ROOT)
    return cfg


def dependency_versions() -> dict:
    mods = {}
    for name in ["numpy", "pandas", "sklearn", "scipy", "torch",
                 "opendssdirect", "matplotlib", "pyarrow", "yaml"]:
        try:
            m = __import__(name)
            mods[name] = getattr(m, "__version__", "unknown")
        except Exception as e:  # pragma: no cover
            mods[name] = f"missing ({e.__class__.__name__})"
    return mods


def environment_manifest() -> dict:
    return {
        "utc": utc_now(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "dependencies": dependency_versions(),
    }


def new_run_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")


def seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(False)
    except Exception:
        pass


class RunManifest:
    """Accumulates per-stage provenance and appends to manifests/run_manifest.jsonl."""

    def __init__(self, stage: str, cfg: dict, run_id: str | None = None):
        self.stage = stage
        self.cfg = cfg
        self.run_id = run_id or new_run_id()
        self.record = {
            "run_id": self.run_id,
            "stage": stage,
            "started_utc": utc_now(),
            "config_sha256": cfg.get("_config_sha256"),
            "data_mode": cfg.get("data_mode"),
            "run_profile": cfg.get("run_profile"),
            "environment": environment_manifest(),
            "inputs": {},
            "outputs": {},
            "seeds": cfg.get("models", {}).get("seeds"),
            "status": "running",
            "notes": [],
        }

    def add_input(self, name: str, path: str | Path):
        p = Path(path)
        self.record["inputs"][name] = {
            "path": str(p),
            "sha256": sha256_file(p) if p.exists() else None,
            "bytes": p.stat().st_size if p.exists() else None,
        }

    def add_output(self, name: str, path: str | Path, rows: int | None = None):
        p = Path(path)
        self.record["outputs"][name] = {
            "path": str(p),
            "sha256": sha256_file(p) if p.exists() and p.is_file() else None,
            "bytes": p.stat().st_size if p.exists() and p.is_file() else None,
            "rows": rows,
        }

    def note(self, msg: str):
        self.record["notes"].append(f"[{utc_now()}] {msg}")
        print(f"  · {msg}", flush=True)

    def finish(self, status: str = "complete"):
        self.record["status"] = status
        self.record["ended_utc"] = utc_now()
        man_dir = ROOT / self.cfg["paths"]["manifests"]
        man_dir.mkdir(parents=True, exist_ok=True)
        with open(man_dir / "run_manifest.jsonl", "a") as f:
            f.write(json.dumps(self.record) + "\n")
        # also drop a per-run copy
        with open(man_dir / f"{self.run_id}_{self.stage}.json", "w") as f:
            json.dump(self.record, f, indent=2)
        print(f"[{self.stage}] status={status} run_id={self.run_id}", flush=True)


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)
