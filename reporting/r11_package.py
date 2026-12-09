"""v4.3 R11 - package the reporting release with an EXACT, re-verified manifest.
Self-contained for the manuscript: all v4.3 corrected outputs/tables/figures/docs + the
SMALL frozen v4.2 inputs needed to reproduce them + embedded redistributable upstream
(EULP, OPSD). Bulky RF joblib models and UCI raw are referenced by SHA-256 (see
upstream_provenance / BIG_FILES_REFERENCED). The written archive is re-opened and every
member hash re-verified."""
import sys, json, shutil, tarfile, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42

STAGE = V43 / "_stage/fml_der_security_v4.3.1"
REL = V43 / "release"; REL.mkdir(exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copytree(src, dst, skip=()):
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.rglob("*"):
        if any(s in p.parts for s in skip):
            continue
        if p.is_file():
            rel = p.relative_to(src); out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)


def main():
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir(parents=True)
    # v4.3 artifacts
    for f in ["README_v4.3.md", "CHANGELOG_v4.3.md", "CHANGELOG_v4.3.1.md"]:
        shutil.copy2(V43 / f, STAGE / f)
    for d in ["reporting", "tables", "figures", "figures_pub", "docs", "upstream_provenance", "manuscript_figures", "manuscript_tables", "supplementary", "manuscript"]:
        copytree(V43 / d, STAGE / d, skip=("__pycache__",))
    copytree(V43 / "outputs", STAGE / "outputs", skip=("_conf_progress", "__pycache__"))

    # frozen v4.2 inputs (small) needed to reproduce the reporting
    fi = STAGE / "frozen_inputs_v4.2"
    shutil.copy2(V42 / "config.yaml", fi / "config.yaml") if False else None
    (fi).mkdir(parents=True, exist_ok=True)
    shutil.copy2(V42 / "config.yaml", fi / "config.yaml")
    copytree(V42 / "src", fi / "src", skip=("__pycache__",))
    copytree(V42 / "manifests", fi / "manifests")
    copytree(OUT42 / "data", fi / "outputs_pub/data")
    copytree(OUT42 / "predictions", fi / "outputs_pub/predictions")
    copytree(OUT42 / "tables", fi / "outputs_pub/tables")
    copytree(OUT42 / "mitigation", fi / "outputs_pub/mitigation", skip=("_progress",))
    # models: keep everything EXCEPT the big joblib RFs
    for seed_dir in sorted((OUT42 / "models").glob("seed*")):
        for p in seed_dir.iterdir():
            if p.suffix == ".joblib":
                continue
            out = fi / "outputs_pub/models" / seed_dir.name / p.name
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)
    if (OUT42 / "models/timings.json").exists():
        shutil.copy2(OUT42 / "models/timings.json", fi / "outputs_pub/models/timings.json")

    # datasets are NOT embedded in this archive (per request); all upstream files are
    # referenced by exact SHA-256 + license + URL in upstream_provenance/ and BIG_FILES_REFERENCED.

    # reference list for big omitted files (with hashes)
    joblib_hashes = {}
    for seed_dir in sorted((OUT42 / "models").glob("seed*")):
        for p in sorted(seed_dir.glob("*.joblib")):
            joblib_hashes[f"outputs_pub/models/{seed_dir.name}/{p.name}"] = {"sha256": sha(p), "bytes": p.stat().st_size}
    allprov = json.loads((V43 / "upstream_provenance/UPSTREAM_PROVENANCE.json").read_text())["datasets"]
    ds_lines = []
    for dom, pv in allprov.items():
        ds_lines.append(f"\n## {dom.upper()} upstream ({pv['license']})\n- url: {pv['source_url']}")
        for fn, meta in pv["files"].items():
            ds_lines.append(f"- {meta['sha256']}  {fn}  ({meta['bytes']/1e6:.1f} MB)")
    (STAGE / "BIG_FILES_REFERENCED.md").write_text(
        "# Referenced (not embedded) files\n\n"
        "This reporting archive does NOT embed the upstream demand datasets or the frozen RF "
        "model checkpoints. Every such file is pinned below by exact SHA-256 with its license "
        "and source URL, and full per-file hashes are in upstream_provenance/UPSTREAM_PROVENANCE.json. "
        "The reporting OUTPUTS they produce are already included, so re-running is optional; "
        "re-running r01/r07/r10 additionally needs the frozen RF joblib models from the v4.2 "
        "release archive and the UCI source file.\n\n"
        "## Frozen RF model checkpoints (in the v4.2 archive)\n```\n"
        + "\n".join(f"{v['sha256']}  {k}  ({v['bytes']/1e6:.1f} MB)" for k, v in joblib_hashes.items())
        + "\n```\n\n# Upstream demand datasets (referenced, not embedded)\n"
        + "\n".join(ds_lines) + "\n")

    # exact manifest over staged files
    files = []
    for p in sorted(STAGE.rglob("*")):
        if p.is_file():
            files.append({"path": str(p.relative_to(STAGE)), "sha256": sha(p), "bytes": p.stat().st_size})
    manifest = {"release": "fml_der_security_v4.3.1", "kind": "reporting_release",
                "based_on": "fml_der_security_v4.2 (frozen, unchanged)",
                "file_count": len(files), "total_bytes": sum(f["bytes"] for f in files),
                "datasets_embedded": False,
                "files": files, "referenced_not_embedded": {"rf_joblib_models": joblib_hashes,
                "upstream_datasets": {d: allprov[d]["files"] for d in allprov}}}
    (STAGE / "artifact_manifest_v4.3.1.json").write_text(json.dumps(manifest, indent=2))
    files.append({"path": "artifact_manifest_v4.3.1.json",
                  "sha256": sha(STAGE / "artifact_manifest_v4.3.1.json"),
                  "bytes": (STAGE / "artifact_manifest_v4.3.1.json").stat().st_size})

    archive = REL / "fml_der_security_v4.3.1_reporting.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(STAGE, arcname="fml_der_security_v4.3.1")

    # re-open + verify
    index = {"fml_der_security_v4.3.1/" + f["path"]: f["sha256"] for f in files}
    seen, mism = set(), []
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            if m.name in index:
                seen.add(m.name)
                if hashlib.sha256(tar.extractfile(m).read()).hexdigest() != index[m.name]:
                    mism.append(m.name)
    missing = sorted(set(index) - seen)
    verified = not mism and not missing
    ver = {"file_count": len(files), "verified_count": len(seen), "hash_mismatches": mism,
           "missing_from_archive": missing, "manifest_verified": verified,
           "archive_bytes": archive.stat().st_size}
    (REL / "manifest_verification_v4.3.1.json").write_text(json.dumps(ver, indent=2))
    shutil.copy2(STAGE / "artifact_manifest_v4.3.1.json", REL / "artifact_manifest_v4.3.1.json")
    print(json.dumps({"archive": archive.name, "size_MB": round(archive.stat().st_size / 1e6, 1),
                      "files": len(files), "manifest_verified": verified,
                      "mismatches": len(mism), "missing": len(missing)}, indent=2))


if __name__ == "__main__":
    main()
