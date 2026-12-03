"""Phase 9: Clean smoke reproduction, offline archived demo verification, and release manifest."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent
for extra in (PROJECT / "runtime" / "phase3_lib", PROJECT / "runtime" / "phase4_lib", PROJECT / "runtime" / "phase7_lib"):
    if extra.exists() and str(extra) not in sys.path:
        sys.path.append(str(extra))
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import demo
import phase2
import phase7


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_smoke_reproduction(out_dir: Path) -> dict[str, Any]:
    """Reproduce the smoke demo cleanly and verify units, oracle checks, and trace replay."""
    unit_bp = demo.spread_bp(6.80, 6.00)
    if abs(unit_bp - 80.0) > 1e-6:
        raise RuntimeError(f"Expected 80 bp, got {unit_bp}")

    smoke_p2_dir, smoke_sum = phase2.run("smoke", 42, -0.8, out_dir / "smoke-repro")
    trace = json.loads((smoke_p2_dir / "trace.json").read_text(encoding="utf-8"))
    beta = [trace["intercept_bp"]] + [trace["coefficients"][f] for f in demo.FEATURES]
    replayed = demo.predict(beta, trace["bond"])
    if abs(replayed - trace["predicted_bp"]) > 1e-8:
        raise RuntimeError("Smoke trace replay mismatch")

    return {
        "unit_check_680_minus_600_bp": unit_bp,
        "smoke_bonds_total": smoke_sum["bonds_total"],
        "smoke_bonds_missing": smoke_sum["bonds_missing"],
        "smoke_trace_bond": trace["bond"]["bond_id"],
        "smoke_predicted_bp": trace["predicted_bp"],
        "smoke_replay_delta_bp": abs(replayed - trace["predicted_bp"]),
    }


def verify_offline_archived_demo() -> dict[str, Any]:
    """Verify archived Phase 5, Phase 6, Phase 7, and Phase 8 artifacts without live Fabric peers."""
    audit = phase7.audit_payload()
    if not audit["verification"]["originalMatches"] or audit["verification"]["alteredCopyMatches"]:
        raise RuntimeError("Archived Phase 5 verification summary failed")
    unverified = [r["commitment"] for r in audit["evidence_records"] if not r["verified"]]
    if unverified:
        raise RuntimeError(f"Offline commitment check failed for {unverified}")

    trace = phase7.build_bond_trace("P009-B00", "fabric_2_fixed")
    if not trace["reading"]["crypto_check"]["signature_valid"]:
        raise RuntimeError("Reference bond Ed25519 signature check failed")
    if not trace["explanation"]["within_tolerance"]:
        raise RuntimeError("Reference bond SHAP additivity exceeded tolerance")

    p8_summary_path = PROJECT / "runs" / "phase8" / "paper-size-5seeds" / "summary.json"
    p8_loaded = p8_summary_path.exists()
    p8_seeds = json.loads(p8_summary_path.read_text(encoding="utf-8"))["seeds"] if p8_loaded else []

    return {
        "phase5_run": audit["phase5_run"],
        "phase5_commitments_verified": len(audit["evidence_records"]),
        "phase6_run": audit["phase6_run"],
        "phase6_fabric_rounds": len(audit["phase6_fabric_rounds"]),
        "reference_bond": trace["bond"]["bond_id"],
        "reference_predicted_bp": trace["bond"]["predicted_spread_bp"],
        "reference_shap_gap_bp": trace["explanation"]["additivity_error_bp"],
        "phase8_5seed_archived": p8_loaded,
        "phase8_seeds": p8_seeds,
    }


def build_release_manifest() -> Path:
    out_dir = PROJECT / "runs" / "phase9"
    out_dir.mkdir(parents=True, exist_ok=True)

    smoke_report = verify_smoke_reproduction(out_dir)
    offline_report = verify_offline_archived_demo()

    deliverables = [
        "demo.py",
        "oracle.py",
        "phase2.py",
        "phase3.py",
        "phase4.py",
        "phase6.py",
        "phase7.py",
        "phase7_api.py",
        "phase8.py",
        "phase9.py",
        "README.md",
        "frontend/dist/index.html",
        "docs/SETUP_AND_REPRODUCIBILITY.md",
        "docs/PROJECT_REPORT.md",
        "docs/SLIDES.md",
        "docs/slides.html",
        "docs/VIVA_NOTES.md",
        "runs/phase8/paper-size-5seeds/summary.json",
    ]
    checksums = {}
    missing = []
    for rel in deliverables:
        p = PROJECT / rel
        if p.exists():
            checksums[rel] = {"bytes": p.stat().st_size, "sha256": _sha256_file(p)}
        else:
            missing.append(rel)

    manifest = {
        "project": "GreenFed-XAI",
        "smoke_reproduction": smoke_report,
        "offline_archived_demo": offline_report,
        "deliverables_present": len(checksums),
        "deliverables_missing": missing,
        "checksums": checksums,
    }
    out_path = out_dir / "manifest.json"
    demo.write_json(out_path, manifest)
    print(f"Phase 9 manifest written: {out_path} (missing={len(missing)})")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Fail if any deliverable is missing")
    args = parser.parse_args()
    path = build_release_manifest()
    if args.strict:
        m = json.loads(path.read_text(encoding="utf-8"))
        if m["deliverables_missing"]:
            raise SystemExit(f"Missing deliverables: {m['deliverables_missing']}")

