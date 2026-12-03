"""Train and evaluate centralized baselines on the Phase 2 bond table."""
import argparse
import copy
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parent
sys.path[:0] = [str(PROJECT), str(PROJECT / "runtime" / "phase3_lib")]
import numpy as np
import torch
from torch import nn
import xgboost as xgb

import demo
import phase2

FINANCIAL = ("rating_tier", "years_to_maturity", "coupon_pct")
FEATURE_SETS = {"financial": FINANCIAL, "financial_carbon": FINANCIAL + ("carbon_score",),
                "financial_controversies": FINANCIAL + ("controversies",), "all_five": demo.FEATURES}
SPLITS = ("train", "validation", "test")
DEPTHS = (2, 4)
EPOCHS = (10, 25, 50)


def source_table(profile, seed, effect):
    root = PROJECT / "runs" / "phase2"
    for path in sorted(root.glob(f"{profile}-{seed}-*/summary.json")):
        c = json.loads(path.read_text())["configuration"]
        if (c["profile"], c["seed"], c["carbon_effect_bp_per_point"], c["version"]) == (profile, seed, effect, 1):
            return path.parent / "bonds.csv"
    folder, _ = phase2.run(profile, seed, effect, root)
    return folder / "bonds.csv"


def partitions(rows):
    projects = {}
    ids = set()
    parts = {s: [] for s in SPLITS}
    for row in rows:
        split, project, bond = row["split"], row["project_id"], row["bond_id"]
        if bond in ids or projects.setdefault(project, split) != split:
            raise ValueError(f"Repeated bond or project crossing partitions at {bond}")
        ids.add(bond)
        parts[split].append(row)
    if not all(parts.values()):
        raise ValueError("Each partition requires bonds")
    return parts


def matrix(rows, features, median):
    return np.array([[median if k == "carbon_score" and r[k] == "" else float(r[k])
                      for k in features] for r in rows], dtype=np.float64)


def metrics(actual, predicted):
    err = predicted - actual
    eligible = np.abs(actual) >= 1
    return dict(count=len(actual), rmse_bp=float(np.sqrt(np.mean(err**2))),
                mae_bp=float(np.mean(np.abs(err))), mape_count=int(eligible.sum()),
                mape_pct=float(100*np.mean(np.abs(err[eligible]/actual[eligible]))) if eligible.any() else None)


def linear(x, y):
    design = np.column_stack([np.ones(len(x)), x])
    return np.linalg.lstsq(design, y, rcond=None)[0]


def tune_booster(xt, yt, xv, yv, seed, trials):
    training = xgb.DMatrix(xt, label=yt, nthread=1)
    validation = xgb.DMatrix(xv, nthread=1)
    best = None
    for depth in DEPTHS:
        model = xgb.train(dict(objective="reg:squarederror", max_depth=depth, eta=0.08, seed=seed,
                               nthread=1, tree_method="hist"), training, num_boost_round=120)
        rmse = metrics(yv, model.predict(validation))["rmse_bp"]
        trials.append(dict(candidate=f"depth={depth}", validation_rmse_bp=rmse))
        if best is None or rmse < best[0]:
            best = rmse, model, depth
    return best[1:]


def network(width):
    return nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))


def tensor(a):
    return torch.tensor(a, dtype=torch.float32)


def tune_network(xt, yt, xv, yv, seed, trials):
    torch.manual_seed(seed)
    model = network(xt.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    center, scale = xt.mean(0), xt.std(0)
    scale[scale == 0] = 1
    target_center, target_scale = float(yt.mean()), float(yt.std()) or 1.0
    inputs = tensor((xt-center)/scale)
    labels = tensor((yt-target_center)/target_scale)
    valid = tensor((xv-center)/scale)
    shuffle = torch.Generator().manual_seed(seed)
    best = None
    for epoch in range(1, max(EPOCHS)+1):
        model.train()
        for batch in torch.randperm(len(inputs), generator=shuffle).split(128):
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(inputs[batch]).flatten(), labels[batch])
            loss.backward()
            optimizer.step()
        if epoch in EPOCHS:
            model.eval()
            with torch.no_grad():
                pred = model(valid).flatten().numpy()*target_scale+target_center
            rmse = metrics(yv, pred)["rmse_bp"]
            trials.append(dict(candidate=f"epoch={epoch}", validation_rmse_bp=rmse))
            if best is None or rmse < best[0]:
                best = rmse, copy.deepcopy(model.state_dict()), epoch
    model.load_state_dict(best[1])
    settings = dict(input_mean=center.tolist(), input_sd=scale.tolist(),
                    target_mean=target_center, target_sd=target_scale, epoch=best[2])
    return model.eval(), settings


def evaluate(source, dest, seed, config):
    with source.open(newline="", encoding="utf-8-sig") as file:
        parts = partitions(csv.DictReader(file))
    y = {s: np.array([float(r["spread_bp"]) for r in parts[s]]) for s in SPLITS}
    observed = [float(r["carbon_score"]) for r in parts["train"] if r["carbon_score"] != ""]
    if not observed:
        raise ValueError("Training split has no verified carbon readings")
    median = float(np.median(observed))
    reports, predictions, selection = [], [], {}
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def record(name, feature_set, split, pred):
        actual = y[split]
        banks = np.array([r["bank_id"] for r in parts[split]])
        for bank in ["ALL", *sorted(set(banks))]:
            mask = np.ones(len(actual), dtype=bool) if bank == "ALL" else banks == bank
            reports.append(dict(model=name, features=feature_set, split=split, bank=bank,
                                **metrics(actual[mask], pred[mask])))
        for row, value in zip(parts[split], pred):
            predictions.append(dict(bond_id=row["bond_id"], bank=row["bank_id"], split=split,
                                    model=name, features=feature_set, actual_bp=row["spread_bp"],
                                    predicted_bp=float(value)))

    for s in SPLITS[1:]:
        record("training_mean", "none", s, np.full(len(y[s]), y["train"].mean()))
    for feature_set, features in FEATURE_SETS.items():
        x = {s: matrix(parts[s], features, median) for s in SPLITS}
        coef = linear(x["train"], y["train"])
        trials_tree, trials_net = [], []
        tree, depth = tune_booster(x["train"], y["train"], x["validation"], y["validation"], seed, trials_tree)
        net, scaling = tune_network(x["train"], y["train"], x["validation"], y["validation"], seed, trials_net)
        tree.save_model(dest / f"{feature_set}.ubj")
        torch.save(net.state_dict(), dest / f"{feature_set}.pt")
        selection[feature_set] = dict(features=features, linear_coefficients_with_intercept=coef.tolist(),
                                      xgboost_depth=depth, xgboost_trials=trials_tree,
                                      neural_scaling=scaling, neural_trials=trials_net)
        for s in SPLITS[1:]:
            record("linear", feature_set, s, coef[0] + x[s] @ coef[1:])
            record("xgboost", feature_set, s, tree.predict(xgb.DMatrix(x[s], nthread=1)))
            with torch.no_grad():
                scaled = (x[s] - scaling["input_mean"])/scaling["input_sd"]
                pred = net(tensor(scaled)).flatten().numpy()*scaling["target_sd"] + scaling["target_mean"]
            record("pytorch", feature_set, s, pred)
    demo.write_csv(dest / "metrics.csv", reports)
    demo.write_csv(dest / "predictions.csv", predictions)
    demo.write_json(dest / "summary.json", dict(config=config, training_mean_bp=float(y["train"].mean()),
                    train_carbon_median=median, sizes={s:len(parts[s]) for s in SPLITS},
                    imputed_counts={s:sum(r["carbon_score"] == "" for r in parts[s]) for s in SPLITS},
                    selection=selection, test=[r for r in reports if r["split"]=="test" and r["bank"]=="ALL"],
                    platform=platform.platform(), processor=platform.processor(), threads=1))


def run(profile, seed, effect):
    source = source_table(profile, seed, effect)
    config = dict(profile=profile, seed=seed, effect=effect, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  recipe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  torch=torch.__version__, numpy=np.__version__, xgboost=xgb.__version__, python=platform.python_version())
    root = PROJECT / "runs" / "phase3"
    root.mkdir(parents=True, exist_ok=True)
    dest = root / f"{profile}-{seed}-{demo.digest(config)[:12]}"
    if not dest.exists():
        with TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp)/"results"
            staged.mkdir()
            evaluate(source, staged, seed, config)
            try:
                staged.rename(dest)
            except FileExistsError:
                if not (dest / "summary.json").is_file():
                    raise
    print(dest, flush=True)
    for r in json.loads((dest/"summary.json").read_text())["test"]:
        print(f"{r['model']:15} {r['features']:24} RMSE {r['rmse_bp']:.2f} bp", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=demo.SIZES, default="smoke")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--effect", type=float, choices=(0., -0.3, -0.8), default=-0.8)
    parser.add_argument("--all-effects", action="store_true")
    args = parser.parse_args()
    for effect in ((-0.8, -0.3, 0.) if args.all_effects else (args.effect,)):
        run(args.profile, args.seed, effect)
