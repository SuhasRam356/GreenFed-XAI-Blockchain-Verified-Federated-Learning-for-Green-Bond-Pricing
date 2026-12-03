"""Generate synthetic portfolios, fit OLS and trace a held-out prediction."""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

SIZES = {"smoke": (20, 5, 2), "paper-size": (500, 20, 8)}
FEATURES = ("rating_tier", "years_to_maturity", "coupon_pct", "carbon_score", "controversies")
START = datetime(2025, 1, 1, tzinfo=timezone.utc)
BASELINE = 0.5


def spread_bp(yield_pct, benchmark_pct):
    return round(100 * (yield_pct - benchmark_pct), 8)


def digest(record):
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def simulate(profile, seed, carbon_effect, *, ground_truth=None):
    projects, bonds_per_project, banks = SIZES[profile]
    clean, noise, finance, shuffle = (random.Random(seed * 17 + i) for i in range(4))
    order = list(range(projects))
    shuffle.shuffle(order)
    assignments = {p: ("train" if i < projects * 7 // 10 else
                       "validation" if i < projects * 85 // 100 else "test")
                   for i, p in enumerate(order)}
    biased = set(noise.sample(range(projects), projects // 20))
    bonds, readings = [], []
    for p in range(projects):
        base_score = clean.uniform(25, 80)
        project = f"P{p:03}"
        trajectory, hours = [], []
        for hour in range(48):
            score = base_score + 4 * math.sin(hour * math.pi / 12) + clean.uniform(-1, 1)
            trajectory.append(score)
            intensity = BASELINE * (1 - score / 100)
            energy = clean.uniform(30, 90)
            measured = intensity * (1.2 if p in biased else 1) * (1 + noise.gauss(0, 0.05))
            event = dict(project_id=project, device_id=f"D{p:03}", sequence=hour,
                         time_utc=(START + timedelta(hours=hour)).isoformat(),
                         energy_kwh=round(energy, 6), emissions_kgco2e=round(energy * measured, 6))
            event["reading_sha256"] = digest(event)
            if ground_truth is not None:
                ground_truth[(project, hour)] = (score, p in biased)
            readings.append(event)
            hours.append(event)
        for idx in range(bonds_per_project):
            hour = finance.randrange(24, 48)
            at = START + timedelta(hours=hour, minutes=30)
            event = hours[hour]  # Hourly simulated arrivals have zero delivery lag.
            rating, tenor = finance.randrange(5), finance.randint(2, 20)
            coupon = round(3 + 0.35 * rating + finance.uniform(-0.5, 0.5), 4)
            controversy = finance.randrange(4)
            observed_score = 100 * (1 - event["emissions_kgco2e"] / event["energy_kwh"] / BASELINE)
            target = (85 + 16 * rating + 1.4 * tenor + 6 * controversy
                      + carbon_effect * trajectory[hour] + 3 * math.sin(hour * math.pi / 12)
                      + finance.gauss(0, 8))
            benchmark = round(3.6 + tenor * 0.03, 6)
            bond_yield = round(benchmark + target / 100, 8)
            bonds.append(dict(bond_id=f"{project}-B{idx:02}", project_id=project,
                              bank_id=f"Bank{p % banks + 1}", split=assignments[p],
                              prediction_utc=at.isoformat(), rating_tier=rating,
                              years_to_maturity=tenor, coupon_pct=coupon,
                              carbon_score=round(observed_score, 6), controversies=controversy,
                              reading_sha256=event["reading_sha256"], reading_age_minutes=30,
                              benchmark_pct=benchmark, bond_yield_pct=bond_yield,
                              spread_bp=spread_bp(bond_yield, benchmark)))
    return bonds, readings


def vector(row):
    return [1.0] + [row[key] for key in FEATURES]


def fit(train):
    # Modified Gram-Schmidt QR decomposition for this small, full-rank design.
    columns = [list(x) for x in zip(*(vector(row) for row in train))]
    size = len(columns)
    upper = [[0.0] * size for _ in columns]
    target = [row["spread_bp"] for row in train]
    rhs = []
    for j, col in enumerate(columns):
        length = math.sqrt(sum(x*x for x in col))
        if length < 1e-8:
            raise ValueError("Singular training design")
        upper[j][j] = length
        q = [x / length for x in col]
        rhs.append(sum(x*y for x, y in zip(q, target)))
        for k in range(j+1, size):
            proj = sum(x*y for x, y in zip(q, columns[k]))
            upper[j][k] = proj
            columns[k] = [v - proj*x for v, x in zip(columns[k], q)]
    beta = [0.0] * size
    for j in reversed(range(size)):
        beta[j] = (rhs[j] - sum(upper[j][k]*beta[k] for k in range(j+1, size))) / upper[j][j]
    return beta


def predict(beta, row):
    return sum(x*y for x, y in zip(beta, vector(row)))


def run(profile, seed, effect, root):
    config = dict(profile=profile, seed=seed, carbon_effect_bp_per_point=effect, simulator_version=1)
    dest = root / f"{profile}-{seed}-{digest(config)[:10]}"
    dest.mkdir(parents=True, exist_ok=True)
    rows, events = simulate(profile, seed, effect)
    parts = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "test")}
    beta = fit(parts["train"])
    mean = statistics.mean(r["spread_bp"] for r in parts["train"])
    scores = {}
    for s, subset in parts.items():
        errors = [predict(beta, r) - r["spread_bp"] for r in subset]
        scores[s] = dict(count=len(errors), rmse_bp=math.sqrt(statistics.mean(x*x for x in errors)),
                         mae_bp=statistics.mean(map(abs, errors)),
                         mean_baseline_rmse_bp=math.sqrt(statistics.mean((mean-r["spread_bp"])**2 for r in subset)))
    row = parts["test"][0]
    event = next(e for e in events if e["reading_sha256"] == row["reading_sha256"])
    write_csv(dest / "bonds.csv", rows)
    write_csv(dest / "readings.csv", events)
    write_csv(dest / "split_manifest.csv", [{k:r[k] for k in ("bond_id","project_id","bank_id","split")} for r in rows])
    model = dict(intercept_bp=beta[0], coefficients=dict(zip(FEATURES, beta[1:])))
    trace = dict(bond=row, reading=event, model=model, model_sha256=digest(model), predicted_bp=predict(beta,row))
    write_json(dest / "trace.json", trace)
    write_json(dest / "summary.json", dict(config=config, metrics=scores, projects=len(set(r["project_id"] for r in rows)),
               readings=len(events), missing_features=sum(r[k] is None for r in rows for k in FEATURES),
               out_of_range_scores=sum(not 0 <= r["carbon_score"] <= 100 for r in rows)))
    return dest, trace, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=SIZES, default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--effect", type=float, choices=(0.0, -0.3, -0.8), default=-0.8)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "runs")
    args = parser.parse_args()
    directory, trace, metrics = run(args.profile, args.seed, args.effect, args.out)
    print(f"{directory}\n{trace['bond']['bond_id']} predicted {trace['predicted_bp']:.2f} bp, observed {trace['bond']['spread_bp']:.2f} bp")
    print(json.dumps(metrics["test"], indent=2))
