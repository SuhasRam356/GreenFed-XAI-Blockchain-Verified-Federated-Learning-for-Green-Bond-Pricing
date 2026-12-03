"""Phase 8: Multi-seed reproducibility, Section 5 experiments, ledger overhead, and archived plots."""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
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
import phase3 as base
import phase4 as fl
import phase6 as screen
import phase7
from phase4 import np, torch

SEEDS_FIVE = (42, 7, 13, 21, 99)
EFFECTS = (0.0, -0.3, -0.8)


def _mean_sd(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "sd": 0.0, "min": 0.0, "max": 0.0, "n": 0}
    return {
        "mean": float(statistics.mean(values)),
        "sd": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": float(min(values)),
        "max": float(max(values)),
        "n": len(values),
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _ensure_phase2(profile: str, seed: int, effect: float) -> tuple[Path, dict[str, Any]]:
    root = PROJECT / "runs" / "phase2"
    for path in sorted(root.glob(f"{profile}-{seed}-*/summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        cfg = s["configuration"]
        if (cfg["profile"], cfg["seed"], float(cfg["carbon_effect_bp_per_point"]), cfg["version"]) == (profile, seed, effect, 1):
            return path.parent, s
    return phase2.run(profile, seed, effect, root)


def _ensure_phase3(profile: str, seed: int, effect: float) -> tuple[Path, dict[str, Any]]:
    root = PROJECT / "runs" / "phase3"
    for path in sorted(root.glob(f"{profile}-{seed}-*/summary.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        cfg = s["config"]
        if (cfg["profile"], cfg["seed"], float(cfg["effect"])) == (profile, seed, effect):
            return path.parent, s
    # Run Phase 3 cleanly without altering existing runs
    source = _ensure_phase2(profile, seed, effect)[0] / "bonds.csv"
    config = dict(
        profile=profile,
        seed=seed,
        effect=effect,
        source_sha256=fl.sha(source.read_bytes()),
        recipe_sha256=fl.sha(Path(base.__file__).read_bytes()),
        torch=torch.__version__,
        numpy=np.__version__,
        xgboost=base.xgb.__version__,
        python=sys.version.split()[0],
    )
    dest = root / f"{profile}-{seed}-{demo.digest(config)[:12]}"
    if not (dest / "summary.json").exists():
        dest.mkdir(parents=True, exist_ok=True)
        base.evaluate(source, dest, seed, config)
    return dest, json.loads((dest / "summary.json").read_text(encoding="utf-8"))


def _ensure_phase4_balanced(profile: str, seed: int, effect: float = -0.8, rounds: int = 100) -> Path:
    root = PROJECT / "runs" / "phase4"
    for path in sorted(root.glob(f"{profile}-{seed}-balanced-*/sample/evaluation-{rounds:04}/summary.json")):
        return path.parents[2]
    fl.run(profile, seed, effect, ("balanced",), ("equal", "sample"), rounds, root)
    matches = sorted(root.glob(f"{profile}-{seed}-balanced-*/sample/evaluation-{rounds:04}/summary.json"))
    return matches[-1].parents[2]


def _calibrate_safe(root: Path, seed: int, rounds: int) -> tuple[float, list[float]]:
    pilots = tuple(n for n in (0, 25, 50, 75, 99) if (root / "sample" / "checkpoints" / f"round-{n:04}.npz").exists())
    if not pilots:
        pilots = (0,)
    values = []
    for n in pilots:
        source, m = fl.restore(root / "sample" / "checkpoints" / f"round-{n:04}.npz")
        for bank in fl.BANKS:
            val_csv = root / "portfolios" / bank / "validation.csv"
            if not val_csv.exists():
                continue
            client = fl.Bank(root / "portfolios" / bank, seed)
            rows = fl.read_rows(val_csv)
            client.x = fl.inputs(rows)
            client.y = fl.base.tensor([(float(r["spread_bp"]) - fl.TARGET_CENTER) / fl.TARGET_SCALE for r in rows])
            a, _, _ = client.fit(source, {"source_hash": m["model_hash"], "round": n + 1})
            values.append(screen.norm(source, a))
    return float(np.quantile(values, 0.99)), values


def _run_seed_screening(p4_root: Path, dest: Path, seed: int, keys: dict, certs: dict, rounds: int) -> dict[str, Any]:
    """Run local screening treatments for one seed, caching under dest."""
    comp_path = dest / "comparison.csv"
    cal_path = dest / "calibration.json"
    if comp_path.exists() and cal_path.exists():
        return {
            "calibration": json.loads(cal_path.read_text(encoding="utf-8")),
            "rows": _read_csv(comp_path),
        }
    dest.mkdir(parents=True, exist_ok=True)
    # Temporarily match Phase 6 round count for smoke vs paper-size
    orig_rounds = screen.ROUNDS
    screen.ROUNDS = rounds
    try:
        if rounds == 100 and all((p4_root / "portfolios" / b / "validation.csv").exists() for b in fl.BANKS):
            calibrated, values = screen.calibrate(p4_root, seed)
        else:
            calibrated, values = _calibrate_safe(p4_root, seed, rounds)
        demo.write_json(cal_path, dict(quantile=0.99, threshold=calibrated, validation_norms=values))
        rows = []
        for noisy in (0, 1, 2):
            for policy, tau in (("plain", None), ("fixed", 2.5), ("calibrated", calibrated)):
                exp_dir = dest / f"{noisy}-{policy}"
                if (exp_dir / "summary.json").exists():
                    s = json.loads((exp_dir / "summary.json").read_text(encoding="utf-8"))
                    s.pop("noisy_bank_ids", None)
                    rows.append(s)
                else:
                    rows.append(screen.experiment(p4_root, exp_dir, seed, noisy, policy, tau, keys, certs))
        demo.write_csv(comp_path, rows)
    finally:
        screen.ROUNDS = orig_rounds
    return {"calibration": json.loads(cal_path.read_text(encoding="utf-8")), "rows": _read_csv(comp_path)}


def _raw_vs_validated_for_seed(profile: str, seed: int, effect: float = -0.8) -> dict[str, Any]:
    raw_bonds, _ = demo.simulate(profile, seed, effect)
    raw_train = [r for r in raw_bonds if r["split"] == "train"]
    raw_test = [r for r in raw_bonds if r["split"] == "test"]
    beta_raw = demo.fit(raw_train)
    pred_raw = np.array([demo.predict(beta_raw, r) for r in raw_test], dtype=np.float64)
    actual_raw = np.array([float(r["spread_bp"]) for r in raw_test], dtype=np.float64)
    raw_m = base.metrics(actual_raw, pred_raw)

    p2_dir, p2_sum = _ensure_phase2(profile, seed, effect)
    p2_rows = _read_csv(p2_dir / "bonds.csv")
    p2_train = [r for r in p2_rows if r["split"] == "train" and r["reading_missing"] == "False"]
    p2_test_all = [r for r in p2_rows if r["split"] == "test"]
    p2_test_matched = [r for r in p2_test_all if r["reading_missing"] == "False"]

    x_train = base.matrix(p2_train, demo.FEATURES, 50.0)
    y_train = np.array([float(r["spread_bp"]) for r in p2_train], dtype=np.float64)
    coef = base.linear(x_train, y_train)
    med = float(np.median([float(r["carbon_score"]) for r in p2_train]))

    x_matched = base.matrix(p2_test_matched, demo.FEATURES, med)
    y_matched = np.array([float(r["spread_bp"]) for r in p2_test_matched], dtype=np.float64)
    val_matched = base.metrics(y_matched, coef[0] + x_matched @ coef[1:])

    x_all = base.matrix(p2_test_all, demo.FEATURES, med)
    y_all = np.array([float(r["spread_bp"]) for r in p2_test_all], dtype=np.float64)
    val_all = base.metrics(y_all, coef[0] + x_all @ coef[1:])

    return {
        "seed": seed,
        "bonds_total": p2_sum["bonds_total"],
        "bonds_missing": p2_sum["bonds_missing"],
        "coverage_pct": 100.0 * (p2_sum["bonds_total"] - p2_sum["bonds_missing"]) / p2_sum["bonds_total"],
        "earlier_reading_fallbacks": p2_sum["bonds_using_earlier_reading"],
        "sudden_jump_rejected": p2_sum["verdicts"].get("sudden_jump", 0),
        "biased_accepted_error_pts": p2_sum["bias_evaluation"]["biased"]["accepted_mean_observed_minus_clean_points"],
        "unbiased_accepted_error_pts": p2_sum["bias_evaluation"]["unbiased"]["accepted_mean_observed_minus_clean_points"],
        "raw_linear_rmse_bp": raw_m["rmse_bp"],
        "validated_matched_linear_rmse_bp": val_matched["rmse_bp"],
        "validated_all_linear_rmse_bp": val_all["rmse_bp"],
    }


def _shap_for_seed(p2_dir: Path, checkpoint_path: Path, seed: int, sample_size: int = 80) -> dict[str, Any]:
    rows = _read_csv(p2_dir / "bonds.csv")
    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]
    rng = np.random.default_rng(seed)
    bg_idx = np.sort(rng.choice(len(train_rows), size=min(80, len(train_rows)), replace=False))
    test_idx = np.sort(rng.choice(len(test_rows), size=min(sample_size, len(test_rows)), replace=False))
    bg = base.matrix([train_rows[i] for i in bg_idx], fl.FEATURES, 50.0)
    sample_x = base.matrix([test_rows[i] for i in test_idx], fl.FEATURES, 50.0)

    arrays, _ = fl.restore(checkpoint_path)
    net = base.network(len(fl.FEATURES))
    fl.load_weights(net, arrays)
    net.eval()

    m = len(fl.FEATURES)
    k = len(bg)
    fact = [math.factorial(i) for i in range(m + 1)]
    denom = fact[m]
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
    carbon_deltas = []
    carbon_idx = fl.FEATURES.index("carbon_score")
    for r_i, x_row in enumerate(sample_x):
        coalitions = []
        for mask in range(1 << m):
            mat = bg.copy()
            for j in range(m):
                if (mask >> j) & 1:
                    mat[:, j] = x_row[j]
            coalitions.append(mat)
        preds = phase7.predict_raw_batch(net, np.vstack(coalitions)).reshape(1 << m, k)
        all_shap[r_i] = weights @ preds.mean(axis=1)

        low = x_row.copy()
        high = x_row.copy()
        low[carbon_idx] = 20.0
        high[carbon_idx] = 80.0
        pair = phase7.predict_raw_batch(net, np.vstack([low, high]))
        carbon_deltas.append(float(pair[1] - pair[0]))

    return {
        "seed": seed,
        "mean_abs": {f: float(np.mean(np.abs(all_shap[:, i]))) for i, f in enumerate(fl.FEATURES)},
        "mean_signed": {f: float(np.mean(all_shap[:, i])) for i, f in enumerate(fl.FEATURES)},
        "carbon_20_to_80_delta_bp": float(np.mean(carbon_deltas)),
    }


def measure_ledger_overhead() -> dict[str, Any]:
    """Measure real byte sizes and latency from Phase 5 and Phase 6 artifacts."""
    dirs = phase7.latest_dirs()
    p5_dir = dirs["phase5"]
    p6_dir = dirs["phase6"]
    net_dir = PROJECT / "fabric" / "network"

    def dir_stats(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {"files": 0, "bytes": 0}
        files = [p for p in path.rglob("*") if p.is_file()]
        return {"files": len(files), "bytes": sum(p.stat().st_size for p in files)}

    p5_receipts = json.loads((p5_dir / "receipts.json").read_text(encoding="utf-8"))
    p5_inputs = json.loads((p5_dir / "inputs.json").read_text(encoding="utf-8"))
    reading_bytes = len(phase7.fabric_canonical(p5_inputs["reference_reading"]).encode("utf-8"))
    expl_bytes = len(phase7.fabric_canonical(p5_inputs["explanation"]).encode("utf-8"))

    p6_cmp = _read_csv(p6_dir / "comparison.csv")
    local_2_fixed = next(r for r in p6_cmp if r["noisy_banks"] == "2" and r["policy"] == "fixed" and r["ledger"] == "False")
    fabric_2_fixed = next(r for r in p6_cmp if r["noisy_banks"] == "2" and r["policy"] == "fixed" and r["ledger"] == "True")
    local_s = float(local_2_fixed["training_seconds"])
    fabric_s = float(fabric_2_fixed["training_seconds"])
    overhead_s = fabric_s - local_s

    verdicts_file = p6_dir / "fabric-2-fixed" / "verdicts.jsonl"
    verdict_sizes = [len(line.encode("utf-8")) for line in verdicts_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    return {
        "phase5_run": p5_dir.name,
        "phase6_run": p6_dir.name,
        "transactions": {
            "phase5_registrations": 8,
            "phase5_evidence_anchors": len(p5_receipts),
            "phase6_screen_start": 1,
            "phase6_screen_rounds": len(verdict_sizes),
        },
        "payload_bytes": {
            "digest_sha256_bytes": 32,
            "canonical_reading_bytes": reading_bytes,
            "canonical_explanation_bytes": expl_bytes,
            "phase6_round_verdict_mean_bytes": float(statistics.mean(verdict_sizes)) if verdict_sizes else 0.0,
            "phase6_round_verdict_p95_bytes": float(np.quantile(verdict_sizes, 0.95)) if verdict_sizes else 0.0,
            "phase6_verdicts_total_bytes": sum(verdict_sizes),
        },
        "latency_and_throughput": {
            "local_100_rounds_seconds": local_s,
            "fabric_100_rounds_seconds": fabric_s,
            "fabric_overhead_seconds": overhead_s,
            "mean_ledger_commit_overhead_ms_per_round": (overhead_s / max(1, len(verdict_sizes))) * 1000.0,
            "round_commit_throughput_tx_per_sec": len(verdict_sizes) / overhead_s if overhead_s > 0 else 0.0,
            "total_end_to_end_tx_per_sec": len(verdict_sizes) / fabric_s if fabric_s > 0 else 0.0,
        },
        "storage": {
            "fabric_network_total": dir_stats(net_dir),
            "peer1_ledger": dir_stats(net_dir / "peer1"),
            "peer2_ledger": dir_stats(net_dir / "peer2"),
            "orderer_raft": dir_stats(net_dir / "orderer"),
            "crypto_msp": dir_stats(net_dir / "crypto"),
            "phase5_private_evidence": dir_stats(p5_dir),
            "phase6_fabric_folder": dir_stats(p6_dir / "fabric-2-fixed"),
        },
    }


def _svg_bar_chart(path: Path, title: str, subtitle: str, items: list[dict[str, Any]], unit: str = "bp") -> None:
    w, h = 860, 420
    pad_l, pad_r, pad_t, pad_b = 220, 48, 70, 48
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_val = max((it["mean"] + it["sd"]) for it in items) * 1.15 or 1.0
    row_h = plot_h / max(1, len(items))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="28" y="34" font-family="Segoe UI, Arial, sans-serif" font-size="18" font-weight="700" fill="#0f172a">{title}</text>',
        f'<text x="28" y="54" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#475569">{subtitle}</text>',
    ]
    for tick in range(5):
        val = max_val * tick / 4
        x = pad_l + (val / max_val) * plot_w
        lines.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{x:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" font-size="11" fill="#64748b">{val:.1f} {unit}</text>')

    for idx, it in enumerate(items):
        cy = pad_t + idx * row_h + row_h * 0.5
        bh = min(26.0, row_h * 0.62)
        bw = (it["mean"] / max_val) * plot_w
        err_lo = max(0.0, it["mean"] - it["sd"]) / max_val * plot_w
        err_hi = (it["mean"] + it["sd"]) / max_val * plot_w
        color = it.get("color", "#10b981")
        lines.append(f'<text x="{pad_l - 12}" y="{cy + 4:.1f}" text-anchor="end" font-family="Segoe UI, Arial, sans-serif" font-size="12" fill="#1e293b">{it["label"]}</text>')
        lines.append(f'<rect x="{pad_l}" y="{cy - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{color}"/>')
        lines.append(f'<line x1="{pad_l + err_lo:.1f}" y1="{cy:.1f}" x2="{pad_l + err_hi:.1f}" y2="{cy:.1f}" stroke="#0f172a" stroke-width="1.6"/>')
        lines.append(f'<text x="{pad_l + err_hi + 8:.1f}" y="{cy + 4:.1f}" font-family="Consolas, monospace" font-size="11" fill="#0f172a">{it["mean"]:.2f} ± {it["sd"]:.2f}</text>')

    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def run_phase8(profile: str = "paper-size", seeds: tuple[int, ...] = SEEDS_FIVE, rounds: int = 100) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    out_dir = PROJECT / "runs" / "phase8" / f"{profile}-{len(seeds)}seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(exist_ok=True)
    keys, certs = screen.identities()

    model_records: list[dict[str, Any]] = []
    carbon_records: list[dict[str, Any]] = []
    raw_val_records: list[dict[str, Any]] = []
    screening_records: list[dict[str, Any]] = []
    shap_records: list[dict[str, Any]] = []

    for seed in seeds:
        # 1. Carbon effects (0.0, -0.3, -0.8) on Phase 3
        for eff in EFFECTS:
            p3_dir, p3_sum = _ensure_phase3(profile, seed, eff)
            for row in p3_sum["test"]:
                if row["features"] in ("none", "financial", "financial_carbon", "all_five"):
                    carbon_records.append({
                        "seed": seed,
                        "effect": eff,
                        "model": row["model"],
                        "features": row["features"],
                        "rmse_bp": float(row["rmse_bp"]),
                        "mae_bp": float(row["mae_bp"]),
                        "mape_pct": float(row["mape_pct"]) if row["mape_pct"] is not None else None,
                    })
                if eff == -0.8 and row["features"] in ("none", "all_five"):
                    model_records.append({
                        "seed": seed,
                        "model": row["model"] if row["model"] != "pytorch" else "centralized_pytorch",
                        "rmse_bp": float(row["rmse_bp"]),
                        "mae_bp": float(row["mae_bp"]),
                        "mape_pct": float(row["mape_pct"]) if row["mape_pct"] is not None else 0.0,
                    })

        # 2. Raw vs Validated
        raw_val_records.append(_raw_vs_validated_for_seed(profile, seed, -0.8))

        # 3. Phase 4 clean FedAvg (balanced equal & sample)
        p4_root = _ensure_phase4_balanced(profile, seed, -0.8, rounds)
        for policy in ("equal", "sample"):
            s4 = json.loads((p4_root / policy / f"evaluation-{rounds:04}" / "summary.json").read_text(encoding="utf-8"))["test"]
            model_records.append({
                "seed": seed,
                "model": f"fedavg_{policy}",
                "rmse_bp": float(s4["rmse_bp"]),
                "mae_bp": float(s4["mae_bp"]),
                "mape_pct": float(s4["mape_pct"]),
            })

        # 4. Phase 6 Screening across seeds
        if seed == 42 and profile == "paper-size" and rounds == 100:
            p6_dir = phase7.latest_dirs()["phase6"]
            s_rows = _read_csv(p6_dir / "comparison.csv")
            s_cal = json.loads((p6_dir / "calibration.json").read_text(encoding="utf-8"))
        else:
            res_s = _run_seed_screening(p4_root, out_dir / "seeds" / f"seed-{seed}" / "screening", seed, keys, certs, rounds)
            s_rows = res_s["rows"]
            s_cal = res_s["calibration"]

        for r in s_rows:
            if r["ledger"] == "True":
                continue
            noisy_n = int(r["noisy_banks"])
            pol = r["policy"]
            ns = int(r["noisy_submitted"])
            nr = int(r["noisy_rejected"])
            cs = int(r["clean_submitted"])
            cr = int(r["clean_rejected"])
            screening_records.append({
                "seed": seed,
                "noisy_banks": noisy_n,
                "policy": pol,
                "threshold": float(r["threshold"]) if r["threshold"] else None,
                "rmse_bp": float(r["rmse_bp"]),
                "mae_bp": float(r["mae_bp"]),
                "mape_pct": float(r["mape_pct"]),
                "noisy_rejected": nr,
                "noisy_submitted": ns,
                "attack_success_rate": (ns - nr) / ns if ns > 0 else 0.0,
                "clean_rejected": cr,
                "clean_submitted": cs,
                "false_reject_rate": cr / cs if cs > 0 else 0.0,
                "skipped": int(r["skipped"]),
                "calibrated_tau": float(s_cal["threshold"]),
            })
            if noisy_n == 2:
                name_map = {
                    "plain": "plain_fedavg_2noisy",
                    "fixed": "greenfed_xai_fixed_2noisy",
                    "calibrated": "greenfed_xai_calibrated_2noisy",
                }
                model_records.append({
                    "seed": seed,
                    "model": name_map[pol],
                    "rmse_bp": float(r["rmse_bp"]),
                    "mae_bp": float(r["mae_bp"]),
                    "mape_pct": float(r["mape_pct"]),
                })

        # 5. SHAP across seeds on final 2-fixed screened federated model
        p2_dir, _ = _ensure_phase2(profile, seed, -0.8)
        ckpt_path = (
            phase7.latest_dirs()["phase6"] / "2-fixed" / "final.npz"
            if (seed == 42 and profile == "paper-size" and rounds == 100)
            else out_dir / "seeds" / f"seed-{seed}" / "screening" / "2-fixed" / "final.npz"
        )
        shap_records.append(_shap_for_seed(p2_dir, ckpt_path, seed, sample_size=60 if profile == "paper-size" else 20))

    # Aggregate statistics across seeds
    model_summary = {}
    by_model = defaultdict(list)
    for r in model_records:
        by_model[r["model"]].append(r)
    for m, lst in by_model.items():
        model_summary[m] = {
            "rmse_bp": _mean_sd([x["rmse_bp"] for x in lst]),
            "mae_bp": _mean_sd([x["mae_bp"] for x in lst]),
            "mape_pct": _mean_sd([x["mape_pct"] for x in lst]),
        }

    screening_summary = {}
    by_scr = defaultdict(list)
    for r in screening_records:
        by_scr[(r["noisy_banks"], r["policy"])].append(r)
    for (n, pol), lst in sorted(by_scr.items()):
        screening_summary[f"{n}-{pol}"] = {
            "noisy_banks": n,
            "policy": pol,
            "rmse_bp": _mean_sd([x["rmse_bp"] for x in lst]),
            "mae_bp": _mean_sd([x["mae_bp"] for x in lst]),
            "attack_success_rate": _mean_sd([x["attack_success_rate"] for x in lst]),
            "false_reject_rate": _mean_sd([x["false_reject_rate"] for x in lst]),
            "skipped": _mean_sd([float(x["skipped"]) for x in lst]),
        }

    carbon_summary = {}
    by_eff = defaultdict(list)
    for r in carbon_records:
        by_eff[(r["effect"], r["model"], r["features"])].append(r["rmse_bp"])
    for (eff, m, fs), vals in sorted(by_eff.items()):
        carbon_summary[f"{eff}|{m}|{fs}"] = _mean_sd(vals)

    shap_summary = {
        "features": {
            f: {
                "mean_abs_shap_bp": _mean_sd([r["mean_abs"][f] for r in shap_records]),
                "mean_signed_shap_bp": _mean_sd([r["mean_signed"][f] for r in shap_records]),
            }
            for f in fl.FEATURES
        },
        "carbon_20_to_80_delta_bp": _mean_sd([r["carbon_20_to_80_delta_bp"] for r in shap_records]),
    }

    raw_val_summary = {
        "coverage_pct": _mean_sd([r["coverage_pct"] for r in raw_val_records]),
        "bonds_missing": _mean_sd([float(r["bonds_missing"]) for r in raw_val_records]),
        "sudden_jump_rejected": _mean_sd([float(r["sudden_jump_rejected"]) for r in raw_val_records]),
        "biased_accepted_error_pts": _mean_sd([r["biased_accepted_error_pts"] for r in raw_val_records]),
        "raw_linear_rmse_bp": _mean_sd([r["raw_linear_rmse_bp"] for r in raw_val_records]),
        "validated_all_linear_rmse_bp": _mean_sd([r["validated_all_linear_rmse_bp"] for r in raw_val_records]),
    }

    overhead = measure_ledger_overhead()

    # Save archived CSVs
    demo.write_csv(out_dir / "multi_seed_models.csv", model_records)
    demo.write_csv(out_dir / "multi_seed_screening.csv", screening_records)
    demo.write_csv(out_dir / "raw_vs_validated.csv", raw_val_records)
    demo.write_csv(out_dir / "carbon_effect_comparison.csv", carbon_records)
    demo.write_json(out_dir / "multi_seed_shap.json", {"per_seed": shap_records, "summary": shap_summary})
    demo.write_json(out_dir / "ledger_overhead.json", overhead)

    # Generate archived SVG plots
    _svg_bar_chart(
        plots_dir / "model_comparison_5seed.svg",
        f"Held-Out RMSE Across {len(seeds)} Seeds ({profile})",
        "Mean ± SD across seeds on identical held-out splits (bp, lower is better)",
        [
            {"label": "Training Mean", **model_summary["training_mean"]["rmse_bp"], "color": "#94a3b8"},
            {"label": "Linear Regression", **model_summary["linear"]["rmse_bp"], "color": "#64748b"},
            {"label": "XGBoost", **model_summary["xgboost"]["rmse_bp"], "color": "#0ea5e9"},
            {"label": "Centralized MLP", **model_summary["centralized_pytorch"]["rmse_bp"], "color": "#3b82f6"},
            {"label": "FedAvg (Sample, Clean)", **model_summary["fedavg_sample"]["rmse_bp"], "color": "#06b6d4"},
            {"label": "Plain FedAvg (2 Noisy)", **model_summary["plain_fedavg_2noisy"]["rmse_bp"], "color": "#f43f5e"},
            {"label": "GreenFed-XAI (Fixed τ=2.5)", **model_summary["greenfed_xai_fixed_2noisy"]["rmse_bp"], "color": "#10b981"},
        ],
        unit="bp",
    )

    _svg_bar_chart(
        plots_dir / "screening_resilience_5seed.svg",
        f"Adversarial Screening RMSE Across {len(seeds)} Seeds",
        "0, 1, and 2 noisy banks (+120 bp label corruption): unscreened vs. fixed vs. calibrated",
        [
            {"label": "0 Noisy · Plain", **screening_summary["0-plain"]["rmse_bp"], "color": "#06b6d4"},
            {"label": "1 Noisy · Plain", **screening_summary["1-plain"]["rmse_bp"], "color": "#fb7185"},
            {"label": "1 Noisy · Fixed τ=2.5", **screening_summary["1-fixed"]["rmse_bp"], "color": "#10b981"},
            {"label": "2 Noisy · Plain", **screening_summary["2-plain"]["rmse_bp"], "color": "#f43f5e"},
            {"label": "2 Noisy · Fixed τ=2.5", **screening_summary["2-fixed"]["rmse_bp"], "color": "#10b981"},
            {"label": "2 Noisy · Calibrated", **screening_summary["2-calibrated"]["rmse_bp"], "color": "#059669"},
        ],
        unit="bp",
    )

    _svg_bar_chart(
        plots_dir / "shap_across_seeds.svg",
        f"Global Mean |SHAP| Importance Across {len(seeds)} Seeds",
        "Exact Shapley feature attributions on final screened federated MLP",
        [
            {"label": phase7.FEATURE_LABELS[f], **shap_summary["features"][f]["mean_abs_shap_bp"], "color": "#10b981"}
            for f in sorted(fl.FEATURES, key=lambda k: shap_summary["features"][k]["mean_abs_shap_bp"]["mean"], reverse=True)
        ],
        unit="bp",
    )

    summary = {
        "profile": profile,
        "seeds": list(seeds),
        "rounds": rounds,
        "model_summary": model_summary,
        "screening_summary": screening_summary,
        "carbon_summary": carbon_summary,
        "raw_vs_validated": raw_val_summary,
        "shap_summary": shap_summary,
        "ledger_overhead": overhead,
        "plots": [str(p.relative_to(PROJECT)) for p in sorted(plots_dir.glob("*.svg"))],
    }
    demo.write_json(out_dir / "summary.json", summary)
    print(f"Phase 8 complete: {out_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=demo.SIZES, default="paper-size")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_FIVE))
    args = parser.parse_args()
    run_phase8(args.profile, tuple(args.seeds), args.rounds)
