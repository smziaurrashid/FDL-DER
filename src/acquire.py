"""Genuine automated acquisition for the three public load-profile families.

These functions implement the REAL acquisition workflow described in Section 4
/ 4A of the spec (anonymous S3 ListObjectsV2 for EULP, streamed ZIP for UCI,
CSV + metadata for OPSD) with hash/size/provenance recording. They fail CLOSED
with a precise blocker when a host is unreachable (e.g. an egress-restricted
sandbox); nothing is silently substituted. 00_preflight.py decides what to do
with a blocker depending on data_mode.
"""
from __future__ import annotations
import io, json, os, time, zipfile, hashlib, urllib.request, urllib.error
from pathlib import Path


class DataUnavailable(RuntimeError):
    """Raised when a required public input cannot be retrieved/verified."""


def _sha256_stream(fp) -> str:
    h = hashlib.sha256()
    for b in iter(lambda: fp.read(1 << 20), b""):
        h.update(b)
    return h.hexdigest()


def _http_get(url: str, dest: Path, max_mb: int, timeout: int = 120) -> dict:
    """Stream a URL to dest through the environment proxy, bounded."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "fml-der-preflight/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ctype = r.headers.get("Content-Type", "")
            if "text/html" in ctype:
                raise DataUnavailable(f"{url}: server returned HTML (not the data file)")
            total = 0
            h = hashlib.sha256()
            with open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_mb * (1 << 20):
                        raise DataUnavailable(
                            f"{url}: exceeded {max_mb} MB byte bound (stopped)")
                    h.update(chunk)
                    f.write(chunk)
    except urllib.error.URLError as e:
        raise DataUnavailable(f"{url}: unreachable ({e.reason})") from e
    except (ConnectionError, OSError) as e:
        raise DataUnavailable(f"{url}: connection failed ({e})") from e
    os.replace(tmp, dest)
    return {"url": url, "path": str(dest), "bytes": total,
            "sha256": h.hexdigest(), "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def acquire_eulp(cfg: dict, raw_dir: Path) -> dict:
    """Discover + download Oklahoma baseline AMY2018 15-min aggregates via anonymous S3."""
    try:
        import boto3
        from botocore import UNSIGNED
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError, EndpointConnectionError
    except Exception as e:  # pragma: no cover
        raise DataUnavailable(f"boto3 unavailable: {e}")

    ac = cfg["acquire"]["eulp"]
    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED,
                                          connect_timeout=30, read_timeout=60, retries={"max_attempts": 2}))
    result = {"bucket": ac["s3_bucket"], "prefixes": {}, "objects": []}
    for sector, prefix in [("resstock", ac["resstock_prefix"]),
                           ("comstock", ac["comstock_prefix"])]:
        try:
            paginator = s3.get_paginator("list_objects_v2")
            keys = []
            for page in paginator.paginate(Bucket=ac["s3_bucket"], Prefix=prefix):
                for obj in page.get("Contents", []):
                    keys.append((obj["Key"], obj["Size"]))
        except (EndpointConnectionError, ClientError, BotoCoreError, OSError) as e:
            raise DataUnavailable(
                f"EULP {sector}: cannot list s3://{ac['s3_bucket']}/{prefix} ({e})") from e
        # select Oklahoma state-level all-building-type aggregate electricity keys
        state = ac["state"].lower()
        cand = [(k, sz) for k, sz in keys
                if (f"/{state}/" in k.lower() or k.lower().endswith(f"{state}.csv")
                    or f"-{state}-" in k.lower()) and k.lower().endswith((".csv", ".csv.gz", ".parquet"))]
        result["prefixes"][sector] = {"prefix": prefix, "n_keys": len(keys),
                                      "n_candidates": len(cand)}
        if not cand:
            raise DataUnavailable(f"EULP {sector}: no Oklahoma aggregate key found under {prefix}")
        key, size = sorted(cand, key=lambda t: t[1])[0]
        dest = raw_dir / "upstream" / "eulp" / Path(key).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(ac["s3_bucket"], key, str(dest))
        with open(dest, "rb") as f:
            sha = _sha256_stream(f)
        result["objects"].append({"sector": sector, "key": key, "bytes": size,
                                  "path": str(dest), "sha256": sha})
    return result


def acquire_uci(cfg: dict, raw_dir: Path) -> dict:
    ac = cfg["acquire"]["uci"]
    dest = raw_dir / "upstream" / "uci" / "electricityloaddiagrams20112014.zip"
    bound = cfg["acquire"]["per_object_mb"] * 3  # ~249 MB expected
    meta = _http_get(ac["url"], dest, max_mb=max(bound, 300))
    # validate it is a real zip with the expected member
    try:
        with zipfile.ZipFile(dest) as z:
            members = [m for m in z.namelist() if not m.startswith("__MACOSX")]
            meta["zip_members"] = members[:5]
            if not any(m.endswith(".txt") for m in members):
                raise DataUnavailable("UCI: expected LD2011_2014.txt member not found")
    except zipfile.BadZipFile as e:
        raise DataUnavailable(f"UCI: downloaded file is not a valid ZIP ({e})")
    return meta


def acquire_opsd(cfg: dict, raw_dir: Path) -> dict:
    ac = cfg["acquire"]["opsd"]
    meta_dest = raw_dir / "upstream" / "opsd" / "datapackage.json"
    csv_dest = raw_dir / "upstream" / "opsd" / "household_data_15min_singleindex.csv"
    m1 = _http_get(ac["metadata_url"], meta_dest, max_mb=5)
    m2 = _http_get(ac["url"], csv_dest, max_mb=cfg["acquire"]["per_object_mb"])
    return {"metadata": m1, "csv": m2}
