"""Build signed environmental evidence and price a held-out bond with eligible readings."""
import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo
from oracle import BASELINE_NANO, MAX_AGE, MAX_JUMP, Oracle, canonical, devices, make_payload, sign, timestamp


def join_bond(row, oracle):
    at = timestamp(row["prediction_utc"])
    reading = oracle.lookup(row["project_id"], at)
    return dict(row, reading_sha256=reading.digest if reading else None,
                carbon_score=reading.score if reading else None,
                reading_age_minutes=(at - reading.observed).total_seconds()/60 if reading else None,
                reading_missing=reading is None)


def run(profile, seed, effect, root):
    config = dict(version=1, profile=profile, seed=seed, carbon_effect_bp_per_point=effect,
                  max_age_minutes=MAX_AGE.total_seconds()/60, max_score_change=MAX_JUMP,
                  baseline_kgco2e_per_kwh=BASELINE_NANO/1e9)
    dest = root / f"{profile}-{seed}-{demo.digest(config)[:10]}"
    dest.mkdir(parents=True, exist_ok=True)
    truth = {}
    rows, events = demo.simulate(profile, seed, effect, ground_truth=truth)
    registry, signers = devices({r["project_id"] for r in rows}, seed, demo.START)
    oracle = Oracle(registry)
    demo.write_json(dest / "registry.json", registry)
    verdicts = Counter()
    evidence = {}
    groups = {k: {"devices": set(), "score_errors": [], "accepted_errors": []}
              for k in ("unbiased", "biased")}
    with (dest / "evidence.jsonl").open("w", encoding="utf-8") as out:
        for event in sorted(events, key=lambda e: (e["time_utc"], e["device_id"])):
            device = event["device_id"]
            payload = make_payload(event, registry[device])
            envelope = sign(payload, signers[device])
            received = timestamp(event["time_utc"])
            verdict = oracle.ingest(envelope, received)
            verdicts[verdict] += 1
            digest = hashlib.sha256(canonical(payload)).hexdigest()
            audit = dict(**envelope, received_utc=received.isoformat(), verdict=verdict, reading_sha256=digest)
            out.write(json.dumps(audit, separators=(",", ":")) + "\n")
            if verdict == "accepted":
                evidence[digest] = audit
            # Ground truth is used only here, after the verdict, for evaluation.
            clean, biased = truth[event["project_id"], event["sequence"]]
            error = 100*(1 - payload["intensity_nano"]/BASELINE_NANO) - clean
            group = groups["biased" if biased else "unbiased"]
            group["devices"].add(device)
            group["score_errors"].append(error)
            if verdict == "accepted":
                group["accepted_errors"].append(error)
    comparisons = {}
    for name, group in groups.items():
        errors, accepted = group["score_errors"], group["accepted_errors"]
        comparisons[name] = dict(devices=len(group["devices"]), submitted=len(errors), accepted=len(accepted),
                                 mean_observed_minus_clean_points=statistics.mean(errors),
                                 accepted_mean_observed_minus_clean_points=statistics.mean(accepted) if accepted else None)
    joined = [join_bond(r, oracle) for r in rows]
    demo.write_csv(dest / "bonds.csv", joined)
    covered = [r for r in joined if not r["reading_missing"]]
    beta = demo.fit([r for r in covered if r["split"] == "train"])
    example = next(r for r in covered if r["split"] == "test")
    audit = evidence[example["reading_sha256"]]
    trace = dict(bond=example, signed_reading=audit, device_registration=registry[audit["payload"]["device_id"]],
                 intercept_bp=beta[0], coefficients=dict(zip(demo.FEATURES, beta[1:])),
                 predicted_bp=demo.predict(beta, example))
    demo.write_json(dest / "trace.json", trace)
    summary = dict(configuration=config, verdicts=verdicts, bias_evaluation=comparisons,
                   bonds_total=len(joined), bonds_missing=len(joined)-len(covered),
                   bonds_using_earlier_reading=sum(r["reading_age_minutes"] > 30 for r in covered))
    demo.write_json(dest / "summary.json", summary)
    return dest, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=demo.SIZES, default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--effect", type=float, choices=(0, -0.3, -0.8), default=-0.8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "runs" / "phase2")
    args = parser.parse_args()
    folder, summary = run(args.profile, args.seed, args.effect, args.out)
    print(folder)
    print(json.dumps(summary, indent=2))
