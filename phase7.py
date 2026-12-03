"""Phase 7 core engine: Federated model SHAP explanations, trace provenance, and ledger audit."""
import csv
import hashlib
import json
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent
for extra in (PROJECT / "runtime" / "phase3_lib", PROJECT / "runtime" / "phase4_lib", PROJECT / "runtime" / "phase7_lib"):
    if extra.exists() and str(extra) not in sys.path:
        sys.path.append(str(extra))
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

import phase4 as fl
from phase4 import np, torch
from oracle import BASELINE_NANO, canonical as oracle_canonical
from Cryptodome.Signature import eddsa

FEATURES = tuple(fl.FEATURES)
FEATURE_LABELS = {
    "rating_tier": "Credit Rating Tier",
    "years_to_maturity": "Years to Maturity",
    "coupon_pct": "Coupon Rate (%)",
    "carbon_score": "Verified Carbon Score",
    "controversies": "ESG Controversies",
}
BACKGROUND_VERSION = "greenfed/shap-bg/v1/seed-42/n-100"
TOLERANCE_BP = 1.0


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fabric_canonical(value: Any) -> str:
    """Match fabric/src/common.ts canonical JSON encoding."""
    if isinstance(value, list):
        return "[" + ",".join(fabric_canonical(v) for v in value) + "]"
    if isinstance(value, dict):
        items = ",".join(f"{json.dumps(k)}:{fabric_canonical(value[k])}" for k in sorted(value))
        return "{" + items + "}"
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return json.dumps(value, ensure_ascii=False)


def fabric_commitment(bank: str, kind: str, record: Any, salt_hex: str) -> str:
    prefix = f"greenfed/receipt/v1\0{bank}\0{kind}\0".encode("utf-8")
    body = fabric_canonical(record).encode("utf-8")
    salt = bytes.fromhex(salt_hex)
    return hashlib.sha256(prefix + salt + body).hexdigest()


@lru_cache(maxsize=1)
def latest_dirs() -> dict[str, Path]:
    p2_default = None
    p2_all: dict[float, Path] = {}
    for s in sorted((PROJECT / "runs" / "phase2").glob("paper-size-42-*/summary.json")):
        cfg = _read_json(s)["configuration"]
        eff = float(cfg["carbon_effect_bp_per_point"])
        p2_all[eff] = s.parent
        if math.isclose(eff, -0.8):
            p2_default = s.parent

    p3_all: dict[float, Path] = {}
    for s in sorted((PROJECT / "runs" / "phase3").glob("paper-size-42-*/summary.json")):
        cfg = _read_json(s)["config"]
        p3_all[float(cfg["effect"])] = s.parent

    p4_balanced = sorted((PROJECT / "runs" / "phase4").glob("paper-size-42-balanced-*"))[-1]
    p4_skewed = sorted((PROJECT / "runs" / "phase4").glob("paper-size-42-skewed-*"))[-1]
    p5_latest = sorted((PROJECT / "runs" / "phase5").glob("*"))[-1]
    p6_latest = sorted((PROJECT / "runs" / "phase6").glob("*"))[-1]
    return {
        "phase2_default": p2_default,
        "phase2_by_effect": p2_all,
        "phase3_by_effect": p3_all,
        "phase4_balanced": p4_balanced,
        "phase4_skewed": p4_skewed,
        "phase5": p5_latest,
        "phase6": p6_latest,
    }


def available_models() -> dict[str, dict[str, Any]]:
    dirs = latest_dirs()
    p4 = dirs["phase4_balanced"]
    p6 = dirs["phase6"]
    candidates = {
        "fabric_2_fixed": {
            "label": "GreenFed-XAI Screened + Fabric (2 Noisy Banks, τ=2.5)",
            "short_label": "GreenFed-XAI + Fabric (τ=2.5)",
            "checkpoint": p6 / "fabric-2-fixed" / "final.npz",
            "summary": p6 / "fabric-2-fixed" / "summary.json",
            "predictions": p6 / "fabric-2-fixed" / "predictions.csv",
        },
        "phase6_2_calibrated": {
            "label": "GreenFed-XAI Calibrated Screening (2 Noisy Banks, τ=99th pct)",
            "short_label": "GreenFed-XAI Calibrated",
            "checkpoint": p6 / "2-calibrated" / "final.npz",
            "summary": p6 / "2-calibrated" / "summary.json",
            "predictions": p6 / "2-calibrated" / "predictions.csv",
        },
        "phase6_2_plain": {
            "label": "Unscreened Plain FedAvg (2 Noisy Banks)",
            "short_label": "Plain FedAvg (2 Noisy)",
            "checkpoint": p6 / "2-plain" / "final.npz",
            "summary": p6 / "2-plain" / "summary.json",
            "predictions": p6 / "2-plain" / "predictions.csv",
        },
        "phase4_clean": {
            "label": "Phase 4 Clean FedAvg (Balanced, Sample-Weighted, Round 100)",
            "short_label": "Phase 4 Clean FedAvg",
            "checkpoint": p4 / "sample" / "checkpoints" / "round-0100.npz",
            "summary": p4 / "sample" / "evaluation-0100" / "summary.json",
            "predictions": p4 / "sample" / "evaluation-0100" / "predictions.csv",
        },
    }
    return {k: v for k, v in candidates.items() if v["checkpoint"].exists()}


@lru_cache(maxsize=8)
def load_federated_model(model_key: str = "fabric_2_fixed"):
    models = available_models()
    if model_key not in models:
        model_key = next(iter(models))
    info = models[model_key]
    arrays, meta = fl.restore(info["checkpoint"])
    net = fl.base.network(len(FEATURES))
    fl.load_weights(net, arrays)
    net.eval()
    summary = _read_json(info["summary"]) if info["summary"].exists() else {}
    return {
        "key": model_key,
        "label": info["label"],
        "short_label": info["short_label"],
        "net": net,
        "meta": meta,
        "model_hash": meta["model_hash"],
        "round": meta.get("round", 100),
        "summary": summary,
    }


def predict_raw_batch(net: torch.nn.Module, raw_x: np.ndarray) -> np.ndarray:
    """Predict spread in bp from raw 5-feature matrix (N, 5)."""
    scaled = (raw_x - np.asarray(fl.CENTER, dtype=np.float64)) / np.asarray(fl.SCALE, dtype=np.float64)
    with torch.no_grad():
        out = net(fl.base.tensor(scaled)).flatten().numpy()
    return out * fl.TARGET_SCALE + fl.TARGET_CENTER


@lru_cache(maxsize=1)
def phase2_dataset() -> dict[str, Any]:
    p2_dir = latest_dirs()["phase2_default"]
    bonds = _read_csv(p2_dir / "bonds.csv")
    registry = _read_json(p2_dir / "registry.json")
    trace = _read_json(p2_dir / "trace.json")
    summary = _read_json(p2_dir / "summary.json")

    by_bond = {r["bond_id"]: r for r in bonds}
    train_rows = [r for r in bonds if r["split"] == "train"]
    test_rows = [r for r in bonds if r["split"] == "test"]

    # Deterministic representative training background (100 rows, seed=42)
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(train_rows), size=min(100, len(train_rows)), replace=False))
    bg_rows = [train_rows[i] for i in idx]
    bg_matrix = fl.base.matrix(bg_rows, FEATURES, 50.0)
    bg_digest = hashlib.sha256(
        json.dumps([r["bond_id"] for r in bg_rows], separators=(",", ":")).encode()
    ).hexdigest()

    # Index accepted/latest evidence by reading_sha256 and by project_id for fast lookup
    evidence_by_sha: dict[str, dict[str, Any]] = {}
    evidence_by_project: dict[str, list[dict[str, Any]]] = {}
    with (p2_dir / "evidence.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            evidence_by_sha[rec["reading_sha256"]] = rec
            pid = rec.get("payload", {}).get("project_id")
            if pid:
                evidence_by_project.setdefault(pid, []).append(rec)

    return {
        "dir": p2_dir,
        "bonds": bonds,
        "by_bond": by_bond,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "registry": registry,
        "trace": trace,
        "summary": summary,
        "bg_matrix": bg_matrix,
        "bg_bond_ids": [r["bond_id"] for r in bg_rows],
        "bg_digest": bg_digest,
        "evidence_by_sha": evidence_by_sha,
        "evidence_by_project": evidence_by_project,
    }


def exact_shapley(net: torch.nn.Module, x_row: np.ndarray, bg: np.ndarray) -> dict[str, Any]:
    """Compute exact interventional Shapley values for M=5 features over background bg (K, 5)."""
    m = len(FEATURES)
    k = len(bg)
    # Precompute coalition values v(S) for all 2^m = 32 masks
    coalition_inputs = []
    for mask in range(1 << m):
        mat = bg.copy()
        for j in range(m):
            if (mask >> j) & 1:
                mat[:, j] = x_row[j]
        coalition_inputs.append(mat)
    stacked = np.vstack(coalition_inputs)  # (32 * K, 5)
    preds = predict_raw_batch(net, stacked).reshape(1 << m, k)
    v = preds.mean(axis=1)  # (32,)

    base_value = float(v[0])
    full_pred = float(predict_raw_batch(net, x_row.reshape(1, m))[0])
    # Note: v[(1<<m)-1] equals full_pred because all 5 features are fixed to x_row
    shap_vals = np.zeros(m, dtype=np.float64)
    fact = [math.factorial(i) for i in range(m + 1)]
    denom = fact[m]
    for i in range(m):
        bit = 1 << i
        total = 0.0
        for mask in range(1 << m):
            if mask & bit:
                continue
            s_size = mask.bit_count()
            weight = (fact[s_size] * fact[m - s_size - 1]) / denom
            total += weight * (v[mask | bit] - v[mask])
        shap_vals[i] = total

    additivity_gap = abs((base_value + float(shap_vals.sum())) - full_pred)
    contributions = []
    running = base_value
    # Sort by absolute impact descending for waterfall clarity, also retain canonical order
    for idx, feat in enumerate(FEATURES):
        val = float(shap_vals[idx])
        contributions.append({
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "input_value": float(x_row[idx]),
            "shap_bp": val,
            "abs_shap_bp": abs(val),
        })
    ordered = sorted(contributions, key=lambda c: c["abs_shap_bp"], reverse=True)
    waterfall = [{"step": "Base Value (E[f(x)])", "feature": "base", "start": 0.0, "end": base_value, "delta": base_value, "kind": "base"}]
    for c in ordered:
        start = running
        end = running + c["shap_bp"]
        waterfall.append({
            "step": c["label"],
            "feature": c["feature"],
            "input_value": c["input_value"],
            "start": start,
            "end": end,
            "delta": c["shap_bp"],
            "kind": "positive" if c["shap_bp"] >= 0 else "negative",
        })
        running = end
    waterfall.append({
        "step": "Model Prediction",
        "feature": "prediction",
        "start": 0.0,
        "end": full_pred,
        "delta": full_pred,
        "kind": "total",
    })
    return {
        "background_version": BACKGROUND_VERSION,
        "background_size": k,
        "base_value_bp": base_value,
        "predicted_bp": full_pred,
        "sum_contributions_bp": float(shap_vals.sum()),
        "reconstructed_bp": base_value + float(shap_vals.sum()),
        "additivity_error_bp": additivity_gap,
        "within_tolerance": additivity_gap <= TOLERANCE_BP,
        "tolerance_bp": TOLERANCE_BP,
        "contributions": contributions,
        "waterfall": waterfall,
    }


def _verify_reading_signature(ev: dict[str, Any], reg: dict[str, Any] | None) -> dict[str, Any]:
    if not ev or not reg:
        return {"signature_valid": False, "digest_valid": False, "reason": "missing_evidence"}
    payload = ev["payload"]
    canon = oracle_canonical(payload)
    digest = hashlib.sha256(canon).hexdigest()
    digest_valid = digest == ev.get("reading_sha256")
    sig_valid = False
    try:
        pub = eddsa.import_public_key(bytes.fromhex(reg["public_key"]))
        eddsa.new(pub, "rfc8032").verify(canon, bytes.fromhex(ev["signature"]))
        sig_valid = True
    except (ValueError, TypeError, KeyError):
        sig_valid = False
    return {
        "signature_valid": sig_valid,
        "digest_valid": digest_valid,
        "computed_sha256": digest,
        "verdict": ev.get("verdict"),
    }


def explain_custom(features: dict[str, float], model_key: str = "fabric_2_fixed") -> dict[str, Any]:
    ds = phase2_dataset()
    mdl = load_federated_model(model_key)
    x_row = np.array([float(features[f]) for f in FEATURES], dtype=np.float64)
    shap_res = exact_shapley(mdl["net"], x_row, ds["bg_matrix"])

    # Carbon sensitivity curve 0..100
    curve = []
    for cs in range(0, 101, 10):
        probe = x_row.copy()
        probe[FEATURES.index("carbon_score")] = float(cs)
        pred_cs = float(predict_raw_batch(mdl["net"], probe.reshape(1, len(FEATURES)))[0])
        curve.append({"carbon_score": cs, "predicted_bp": pred_cs})

    return {
        "model": {
            "key": mdl["key"],
            "label": mdl["label"],
            "model_hash": mdl["model_hash"],
            "round": mdl["round"],
        },
        "inputs": {f: float(features[f]) for f in FEATURES},
        "explanation": shap_res,
        "carbon_sensitivity": curve,
    }


def list_bonds(split: str = "test", bank: str = "ALL", search: str = "", missing_only: bool = False, limit: int = 80, offset: int = 0) -> dict[str, Any]:
    ds = phase2_dataset()
    rows = ds["bonds"] if split == "ALL" else [r for r in ds["bonds"] if r["split"] == split]
    if bank != "ALL":
        rows = [r for r in rows if r["bank_id"] == bank]
    if missing_only:
        rows = [r for r in rows if r["reading_missing"] == "True"]
    if search:
        q = search.strip().lower()
        rows = [r for r in rows if q in r["bond_id"].lower() or q in r["project_id"].lower() or q in r["bank_id"].lower()]
    total = len(rows)
    page = rows[offset : offset + limit]
    return {
        "total": total,
        "reference_bond_id": ds["trace"]["bond"]["bond_id"],
        "items": [
            {
                "bond_id": r["bond_id"],
                "project_id": r["project_id"],
                "bank_id": r["bank_id"],
                "split": r["split"],
                "rating_tier": int(r["rating_tier"]),
                "years_to_maturity": int(r["years_to_maturity"]),
                "coupon_pct": float(r["coupon_pct"]),
                "carbon_score": None if r["carbon_score"] == "" else float(r["carbon_score"]),
                "controversies": int(r["controversies"]),
                "spread_bp": float(r["spread_bp"]),
                "reading_missing": r["reading_missing"] == "True",
                "reading_sha256": r["reading_sha256"] or None,
            }
            for r in page
        ],
    }


def build_bond_trace(bond_id: str | None = None, model_key: str = "fabric_2_fixed") -> dict[str, Any]:
    ds = phase2_dataset()
    if not bond_id or bond_id not in ds["by_bond"]:
        bond_id = ds["trace"]["bond"]["bond_id"]
    row = ds["by_bond"][bond_id]
    project_id = row["project_id"]
    device_id = "D" + project_id[1:]
    reg = ds["registry"].get(device_id)
    sha = row["reading_sha256"]
    ev = ds["evidence_by_sha"].get(sha) if sha else None
    crypto_check = _verify_reading_signature(ev, reg)
    project_history = ds["evidence_by_project"].get(project_id, [])

    carbon_missing = row["carbon_score"] == ""
    carbon_val = 50.0 if carbon_missing else float(row["carbon_score"])
    features = {
        "rating_tier": float(row["rating_tier"]),
        "years_to_maturity": float(row["years_to_maturity"]),
        "coupon_pct": float(row["coupon_pct"]),
        "carbon_score": carbon_val,
        "controversies": float(row["controversies"]),
    }
    explained = explain_custom(features, model_key=model_key)

    # Link Fabric Phase 5 / Phase 6 receipt
    p5 = latest_dirs()["phase5"]
    p5_receipts = _read_json(p5 / "receipts.json")
    p5_inputs = _read_json(p5 / "inputs.json")
    reading_receipt = next((r for r in p5_receipts if r["kind"] == "reading"), None)
    expl_receipt = next((r for r in p5_receipts if r["kind"] == "explanation"), None)
    bank_update_receipt = next((r for r in p5_receipts if r["kind"] == "update" and r["bank"] == row["bank_id"]), None)

    p6_dir = latest_dirs()["phase6"]
    p6_last_round = None
    verdicts_file = p6_dir / "fabric-2-fixed" / "verdicts.jsonl"
    if verdicts_file.exists():
        with verdicts_file.open(encoding="utf-8") as f:
            last_line = None
            for line in f:
                last_line = line
            if last_line:
                parsed = json.loads(last_line)
                p6_last_round = parsed.get("receipt")

    actual_bp = float(row["spread_bp"])
    pred_bp = explained["explanation"]["predicted_bp"]
    return {
        "bond": {
            "bond_id": row["bond_id"],
            "project_id": project_id,
            "bank_id": row["bank_id"],
            "split": row["split"],
            "prediction_utc": row["prediction_utc"],
            "benchmark_pct": float(row["benchmark_pct"]),
            "bond_yield_pct": float(row["bond_yield_pct"]),
            "actual_spread_bp": actual_bp,
            "predicted_spread_bp": pred_bp,
            "prediction_error_bp": pred_bp - actual_bp,
            "carbon_imputed": carbon_missing,
            "reading_age_minutes": None if row["reading_age_minutes"] == "" else float(row["reading_age_minutes"]),
        },
        "device": {
            "device_id": device_id,
            "registration": reg,
        },
        "reading": {
            "envelope": ev,
            "crypto_check": crypto_check,
            "baseline_kgco2e_per_kwh": BASELINE_NANO / 1e9,
            "project_event_count": len(project_history),
            "rejected_events": [
                {
                    "sequence": h["payload"]["sequence"],
                    "time_utc": h["payload"]["time_utc"],
                    "verdict": h["verdict"],
                    "reading_sha256": h["reading_sha256"],
                }
                for h in project_history
                if h.get("verdict") != "accepted"
            ],
        },
        "model": explained["model"],
        "inputs": explained["inputs"],
        "explanation": explained["explanation"],
        "carbon_sensitivity": explained["carbon_sensitivity"],
        "ledger_receipts": {
            "phase5_reading_receipt": reading_receipt,
            "phase5_explanation_receipt": expl_receipt,
            "phase5_bank_update_receipt": bank_update_receipt,
            "phase5_reference_bond": p5_inputs.get("explanation", {}).get("bond_id"),
            "phase6_round100_receipt": p6_last_round,
        },
    }


@lru_cache(maxsize=4)
def global_shap_summary(model_key: str = "fabric_2_fixed", sample_size: int = 200) -> dict[str, Any]:
    ds = phase2_dataset()
    mdl = load_federated_model(model_key)
    test_rows = ds["test_rows"]
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(len(test_rows), size=min(sample_size, len(test_rows)), replace=False))
    bg = ds["bg_matrix"]

    # Vectorized exact Shapley across sample_size rows: (32 * K, 5) per row -> batch all at once!
    m = len(FEATURES)
    k = len(bg)
    sample_x = fl.base.matrix([test_rows[i] for i in idx], FEATURES, 50.0)
    fact = [math.factorial(i) for i in range(m + 1)]
    denom = fact[m]

    # Build mask weights once
    weights = np.zeros((m, 1 << m), dtype=np.float64)
    for i in range(m):
        bit = 1 << i
        for mask in range(1 << m):
            if not (mask & bit):
                s_size = mask.bit_count()
                w = (fact[s_size] * fact[m - s_size - 1]) / denom
                weights[i, mask | bit] += w
                weights[i, mask] -= w

    all_shap = np.zeros((len(sample_x), m), dtype=np.float64)
    for r_i, x_row in enumerate(sample_x):
        coalition_inputs = []
        for mask in range(1 << m):
            mat = bg.copy()
            for j in range(m):
                if (mask >> j) & 1:
                    mat[:, j] = x_row[j]
            coalition_inputs.append(mat)
        preds = predict_raw_batch(mdl["net"], np.vstack(coalition_inputs)).reshape(1 << m, k)
        v = preds.mean(axis=1)
        all_shap[r_i] = weights @ v

    mean_abs = np.mean(np.abs(all_shap), axis=0)
    mean_signed = np.mean(all_shap, axis=0)
    rows = []
    for i, feat in enumerate(FEATURES):
        rows.append({
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "mean_abs_shap_bp": float(mean_abs[i]),
            "mean_signed_shap_bp": float(mean_signed[i]),
        })
    rows.sort(key=lambda r: r["mean_abs_shap_bp"], reverse=True)
    return {
        "model_key": mdl["key"],
        "model_hash": mdl["model_hash"],
        "background_version": BACKGROUND_VERSION,
        "sample_size": len(sample_x),
        "features": rows,
    }


@lru_cache(maxsize=1)
def benchmarks_payload() -> dict[str, Any]:
    dirs = latest_dirs()
    effects_data = {}
    for eff, p3_dir in sorted(dirs["phase3_by_effect"].items()):
        summary = _read_json(p3_dir / "summary.json")
        metrics_rows = _read_csv(p3_dir / "metrics.csv")
        test_all = [r for r in metrics_rows if r["split"] == "test" and r["bank"] == "ALL"]
        test_banks = [r for r in metrics_rows if r["split"] == "test" and r["bank"] != "ALL"]
        effects_data[str(eff)] = {
            "effect": eff,
            "training_mean_bp": summary["training_mean_bp"],
            "imputed_counts": summary["imputed_counts"],
            "rows": [
                {
                    "model": r["model"],
                    "features": r["features"],
                    "rmse_bp": float(r["rmse_bp"]),
                    "mae_bp": float(r["mae_bp"]),
                    "mape_pct": None if r["mape_pct"] == "" else float(r["mape_pct"]),
                    "count": int(r["count"]),
                }
                for r in test_all
            ],
            "per_bank": [
                {
                    "model": r["model"],
                    "features": r["features"],
                    "bank": r["bank"],
                    "rmse_bp": float(r["rmse_bp"]),
                    "mae_bp": float(r["mae_bp"]),
                    "mape_pct": None if r["mape_pct"] == "" else float(r["mape_pct"]),
                    "count": int(r["count"]),
                }
                for r in test_banks
            ],
        }

    p4_cmp = _read_csv(PROJECT / "runs" / "phase4" / "comparison-seed42.csv")
    p4_rows = [
        {
            "layout": r["layout"],
            "policy": r["policy"],
            "rounds": int(r["rounds"]),
            "rmse_bp": float(r["rmse_bp"]),
            "mae_bp": float(r["mae_bp"]),
            "mape_pct": float(r["mape_pct"]),
            "count": int(r["count"]),
            "model_sha256": r["model_sha256"],
        }
        for r in p4_cmp
    ]

    # Per-bank test metrics for Phase 4 balanced sample & Phase 6 fabric-2-fixed
    p4_bank_metrics = [
        {
            "bank": r["bank"],
            "rmse_bp": float(r["rmse_bp"]),
            "mae_bp": float(r["mae_bp"]),
            "mape_pct": float(r["mape_pct"]),
            "count": int(r["count"]),
        }
        for r in _read_csv(dirs["phase4_balanced"] / "sample" / "evaluation-0100" / "metrics.csv")
        if r["split"] == "test" and r["bank"] != "ALL"
    ]
    p6_dir = dirs["phase6"]
    p6_cmp = _read_csv(p6_dir / "comparison.csv")
    p6_rows = [
        {
            "noisy_banks": int(r["noisy_banks"]),
            "policy": r["policy"],
            "threshold": None if r["threshold"] == "" else float(r["threshold"]),
            "ledger": r["ledger"] == "True",
            "rmse_bp": float(r["rmse_bp"]),
            "mae_bp": float(r["mae_bp"]),
            "mape_pct": float(r["mape_pct"]),
            "clean_rejected": int(r["clean_rejected"]),
            "noisy_rejected": int(r["noisy_rejected"]),
            "skipped": int(r["skipped"]),
            "training_seconds": float(r["training_seconds"]),
            "model_hash": r["model_hash"],
        }
        for r in p6_cmp
    ]

    p2_summaries = {}
    for eff, p2_dir in sorted(dirs["phase2_by_effect"].items()):
        p2_summaries[str(eff)] = _read_json(p2_dir / "summary.json")

    p8_path = PROJECT / "runs" / "phase8" / "paper-size-5seeds" / "summary.json"
    phase8_summary = _read_json(p8_path) if p8_path.exists() else None

    return {
        "phase3_by_effect": effects_data,
        "phase4": p4_rows,
        "phase4_per_bank": p4_bank_metrics,
        "phase6": p6_rows,
        "phase2_oracle": p2_summaries,
        "global_shap": global_shap_summary("fabric_2_fixed", 200),
        "phase8_5seed": phase8_summary,
    }


@lru_cache(maxsize=1)
def screening_payload() -> dict[str, Any]:
    p6_dir = latest_dirs()["phase6"]
    calibration = _read_json(p6_dir / "calibration.json")
    contract_checks = _read_json(p6_dir / "contract-checks.json")
    comparison = _read_csv(p6_dir / "comparison.csv")

    experiments = {}
    for row in comparison:
        key = f"{'fabric-' if row['ledger'] == 'True' else ''}{row['noisy_banks']}-{row['policy']}"
        exp_dir = p6_dir / key
        if not exp_dir.exists():
            continue
        summary = _read_json(exp_dir / "summary.json")
        rounds = _read_csv(exp_dir / "rounds.csv")
        updates = _read_csv(exp_dir / "updates.csv")

        # Aggregate bank-level norm stats
        bank_stats: dict[str, dict[str, Any]] = {}
        for u in updates:
            b = u["bank"]
            entry = bank_stats.setdefault(b, {
                "bank": b,
                "noisy": u["noisy"] == "True",
                "accepted": 0,
                "rejected": 0,
                "norms": [],
            })
            if u["reason"] == "accepted":
                entry["accepted"] += 1
            else:
                entry["rejected"] += 1
            if u["gradient_norm"] != "":
                entry["norms"].append(float(u["gradient_norm"]))

        bank_summary = []
        for b, s in sorted(bank_stats.items()):
            arr = np.array(s["norms"], dtype=np.float64)
            bank_summary.append({
                "bank": b,
                "noisy": s["noisy"],
                "accepted": s["accepted"],
                "rejected": s["rejected"],
                "mean_norm": float(arr.mean()) if len(arr) else 0.0,
                "max_norm": float(arr.max()) if len(arr) else 0.0,
                "min_norm": float(arr.min()) if len(arr) else 0.0,
            })

        # Sample round-level norms for interactive timeline chart (all 100 rounds)
        by_round: dict[int, dict[str, Any]] = {}
        for r in rounds:
            rn = int(r["round"])
            by_round[rn] = {
                "round": rn,
                "submitted": int(r["submitted"]),
                "accepted": int(r["accepted"]),
                "missing": int(r["missing"]),
                "applied": r["applied"] == "True",
                "model_hash": r["model_hash"],
                "banks": {},
            }
        for u in updates:
            rn = int(u["round"])
            if rn in by_round:
                by_round[rn]["banks"][u["bank"]] = {
                    "reason": u["reason"],
                    "norm": None if u["gradient_norm"] == "" else float(u["gradient_norm"]),
                    "noisy": u["noisy"] == "True",
                    "arrival_ms": int(u["arrival_ms"]),
                }

        experiments[key] = {
            "key": key,
            "summary": summary,
            "bank_summary": bank_summary,
            "rounds": [by_round[k] for k in sorted(by_round)],
        }

    # Also build Phase 4 clean vs Phase 6 noisy/screened convergence curve (validation/round MSE if present)
    p4_rounds_path = latest_dirs()["phase4_balanced"] / "sample" / "evaluation-0100" / "rounds.csv"
    p4_rounds = _read_csv(p4_rounds_path) if p4_rounds_path.exists() else []
    return {
        "run_folder": p6_dir.name,
        "calibration": {
            "quantile": calibration["quantile"],
            "threshold": calibration["threshold"],
            "sample_count": len(calibration["validation_norms"]),
            "min_norm": min(calibration["validation_norms"]),
            "max_norm": max(calibration["validation_norms"]),
        },
        "contract_checks": contract_checks,
        "comparison": [
            {
                "key": f"{'fabric-' if r['ledger'] == 'True' else ''}{r['noisy_banks']}-{r['policy']}",
                "noisy_banks": int(r["noisy_banks"]),
                "policy": r["policy"],
                "threshold": None if r["threshold"] == "" else float(r["threshold"]),
                "ledger": r["ledger"] == "True",
                "rmse_bp": float(r["rmse_bp"]),
                "mae_bp": float(r["mae_bp"]),
                "mape_pct": float(r["mape_pct"]),
                "clean_submitted": int(r["clean_submitted"]),
                "noisy_submitted": int(r["noisy_submitted"]),
                "clean_rejected": int(r["clean_rejected"]),
                "noisy_rejected": int(r["noisy_rejected"]),
                "skipped": int(r["skipped"]),
                "training_seconds": float(r["training_seconds"]),
                "model_hash": r["model_hash"],
            }
            for r in comparison
        ],
        "experiments": experiments,
        "phase4_round_count": len(p4_rounds),
    }


@lru_cache(maxsize=1)
def audit_payload() -> dict[str, Any]:
    dirs = latest_dirs()
    p5 = dirs["phase5"]
    p6 = dirs["phase6"]

    registrations = _read_json(p5 / "registrations.json")
    receipts = _read_json(p5 / "receipts.json")
    verification = _read_json(p5 / "verification.json")
    endorsement_checks = _read_json(p5 / "endorsement-checks.json")
    altered_reading = _read_json(p5 / "altered-reading.json")

    evidence_records = []
    for rec in receipts:
        cid = rec["commitment"]
        ev_file = p5 / f"{cid}.json"
        ev = _read_json(ev_file) if ev_file.exists() else None
        recomputed = (
            fabric_commitment(ev["bank"], ev["kind"], ev["record"], ev["salt"])
            if ev else None
        )
        evidence_records.append({
            **rec,
            "salt": ev["salt"] if ev else None,
            "record": ev["record"] if ev else None,
            "recomputed_commitment": recomputed,
            "verified": recomputed == cid,
        })

    # Phase 6 Fabric round verdicts
    p6_verdicts = []
    verdicts_path = p6 / "fabric-2-fixed" / "verdicts.jsonl"
    if verdicts_path.exists():
        with verdicts_path.open(encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                v = item["verdict"]
                rcpt = item.get("receipt") or {}
                p6_verdicts.append({
                    "round": v["round"],
                    "source": v["source"],
                    "next": v["next"],
                    "txid": rcpt.get("txid"),
                    "block": rcpt.get("block"),
                    "accepted": rcpt.get("accepted", []),
                    "applied": rcpt.get("applied"),
                    "submitted": rcpt.get("submitted"),
                    "signature": item.get("signature"),
                })

    return {
        "phase5_run": p5.name,
        "phase6_run": p6.name,
        "verification": verification,
        "endorsement_checks": endorsement_checks,
        "registrations": registrations,
        "evidence_records": evidence_records,
        "altered_reading_example": altered_reading,
        "phase6_contract_checks": _read_json(p6 / "contract-checks.json"),
        "phase6_fabric_rounds": p6_verdicts,
    }


def verify_tamper(commitment_id: str, candidate_record: Any) -> dict[str, Any]:
    p5 = latest_dirs()["phase5"]
    ev_file = p5 / f"{commitment_id}.json"
    if not ev_file.exists():
        raise FileNotFoundError(f"Unknown commitment {commitment_id}")
    ev = _read_json(ev_file)
    recomputed = fabric_commitment(ev["bank"], ev["kind"], candidate_record, ev["salt"])
    original_canon = fabric_canonical(ev["record"])
    candidate_canon = fabric_canonical(candidate_record)
    return {
        "commitment": commitment_id,
        "bank": ev["bank"],
        "kind": ev["kind"],
        "anchored_commitment": commitment_id,
        "recomputed_commitment": recomputed,
        "matches": recomputed == commitment_id,
        "original_bytes": len(original_canon.encode("utf-8")),
        "candidate_bytes": len(candidate_canon.encode("utf-8")),
    }


def save_phase7_evidence(bond_id: str | None = None, model_key: str = "fabric_2_fixed") -> Path:
    """Persist the Phase 7 trace + SHAP explanation + ledger receipt artifact."""
    trace = build_bond_trace(bond_id=bond_id, model_key=model_key)
    out_dir = PROJECT / "runs" / "phase7"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "bond_id": trace["bond"]["bond_id"],
        "project_id": trace["bond"]["project_id"],
        "bank_id": trace["bond"]["bank_id"],
        "inputs": trace["inputs"],
        "model_hash": trace["model"]["model_hash"],
        "model_round": trace["model"]["round"],
        "background_version": trace["explanation"]["background_version"],
        "background_size": trace["explanation"]["background_size"],
        "base_value_bp": trace["explanation"]["base_value_bp"],
        "contributions": trace["explanation"]["contributions"],
        "predicted_bp": trace["explanation"]["predicted_bp"],
        "additivity_error_bp": trace["explanation"]["additivity_error_bp"],
        "within_tolerance": trace["explanation"]["within_tolerance"],
        "reading_sha256": trace["reading"]["crypto_check"].get("computed_sha256"),
        "reading_signature_valid": trace["reading"]["crypto_check"].get("signature_valid"),
        "ledger_receipts": trace["ledger_receipts"],
    }
    digest = hashlib.sha256(fabric_canonical(bundle).encode("utf-8")).hexdigest()[:12]
    out_path = out_dir / f"trace-{trace['bond']['bond_id']}-{digest}.json"
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    saved = save_phase7_evidence()
    print(f"Saved Phase 7 evidence: {saved}")
