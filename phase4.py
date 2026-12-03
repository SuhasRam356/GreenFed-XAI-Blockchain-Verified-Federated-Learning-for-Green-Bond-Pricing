"""Local Flower/PyTorch experiment with durable, immutable round checkpoints."""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
import phase3 as base
sys.path.append(str(PROJECT / "runtime" / "phase4_lib"))
import flwr
from flwr.client import NumPyClient
from flwr.common import Code, FitIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.strategy.aggregate import aggregate
from phase3 import np, torch, demo

FEATURES = tuple(demo.FEATURES)
CENTER = [2, 11, 3.7, 50, 1.5]
SCALE = [1.5, 6, 0.8, 20, 1.2]
TARGET_CENTER, TARGET_SCALE = 100., 40.
LR = 0.06
BANKS = tuple(f"Bank{i}" for i in range(1, 9))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def model_hash(arrays):
    h = hashlib.sha256(b"greenfed/model/v1\0")
    for i, a in enumerate(arrays):
        a = np.ascontiguousarray(a, dtype="<f4")
        h.update(json.dumps([i, "<f4", list(a.shape)], separators=(",", ":")).encode()+b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def publish_folder(staged, target):
    try:
        staged.rename(target)
    except FileExistsError:
        if not target.is_dir():
            raise


def prepare(source, dest, layout, seed):
    """Offline simulator provisioning. Keep projects intact within each frozen split."""
    if dest.exists():
        return
    parts = base.partitions(read_rows(source))
    rng = random.Random(seed)
    allocations = [1]*8 if layout == "balanced" else [12,8,5,4,3,2,1,1]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp)/"clients"
        staged.mkdir()
        for bank in BANKS:
            (staged/bank).mkdir()
        for split, rows in parts.items():
            projects = defaultdict(list)
            for r in rows:
                projects[r["project_id"]].append(r)
            ids = sorted(projects)
            rng.shuffle(ids)
            counts = [0]*8
            bank_rows = defaultdict(list)
            for project in ids:
                # Weighted fair allocation; first eight projects reach eight distinct banks.
                i = min(range(8), key=lambda j: (counts[j]/allocations[j], j))
                counts[i] += 1
                for r in projects[project]:
                    bank_rows[BANKS[i]].append(dict(r, bank_id=BANKS[i]))
            for bank, assigned in bank_rows.items():
                demo.write_csv(staged/bank/f"{split}.csv", assigned)
        publish_folder(staged, dest)


def inputs(rows):
    return base.tensor((base.matrix(rows, FEATURES, 50.)-CENTER)/SCALE)


def weights(model):
    return [p.detach().cpu().numpy().copy() for p in model.parameters()]


def load_weights(model, arrays):
    with torch.no_grad():
        for p, a in zip(model.parameters(), arrays, strict=True):
            if tuple(a.shape) != tuple(p.shape):
                raise ValueError("Mismatched tensor shape")
            p.copy_(torch.from_numpy(a))


class Bank(NumPyClient):
    def __init__(self, folder, seed):
        self.name, self.seed = folder.name, seed
        rows = read_rows(folder/"train.csv")
        if any(r["split"] != "train" or r["bank_id"] != self.name for r in rows):
            raise ValueError("Unexpected partition")
        self.x = inputs(rows)
        self.y = base.tensor([(float(r["spread_bp"])-TARGET_CENTER)/TARGET_SCALE for r in rows])
        self.model = base.network(len(FEATURES))

    def fit(self, parameters, config):
        if model_hash(parameters) != config["source_hash"]:
            raise ValueError("Unexpected source model")
        load_weights(self.model, parameters)
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        seed_bytes = f"{self.seed}/{self.name}/{config['round']}".encode()
        torch.manual_seed(int(sha(seed_bytes)[:15], 16))
        pred = self.model(self.x).flatten()
        loss = torch.nn.functional.mse_loss(pred, self.y)
        loss.backward()
        with torch.no_grad():
            for p in self.model.parameters():
                p.add_(p.grad, alpha=-LR)
        return weights(self.model), len(self.y), {"bank": self.name, "round": config["round"],
                "source_hash": config["source_hash"], "mse_scaled": float(loss.detach())}


def average(updates, policy):
    if policy not in ("equal", "sample") or not updates or any(n <= 0 for _, n in updates):
        raise ValueError("Invalid aggregation inputs")
    return aggregate([(arrays, n if policy == "sample" else 1) for arrays, n in updates])


def checkpoint(path, arrays, meta):
    # Publish complete metadata and weights in a single no-overwrite rename on Windows.
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temp = Path(f.name)
        try:
            np.savez(f, metadata=json.dumps(meta), *arrays)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        temp.rename(path)
    except FileExistsError:
        _, other = restore(path)
        if other != meta:
            raise RuntimeError(f"Conflicting checkpoint {path}")
    finally:
        temp.unlink(missing_ok=True)


def restore(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        arrays = [data[f"arr_{i}"] for i in range(len(data.files)-1)]
    if model_hash(arrays) != meta["model_hash"]:
        raise ValueError(f"Invalid checkpoint digest {path}")
    return arrays, meta


def train(clients, dest, seed, policy, rounds, config_digest):
    dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    params = weights(base.network(len(FEATURES)))
    source_hash = model_hash(params)
    history = []
    if not (dest/"round-0000.npz").exists():
        checkpoint(dest/"round-0000.npz", params, dict(round=0, model_hash=source_hash,
                   config_digest=config_digest, source_hash=None, clients=[], sample_count=0))
    for number in range(rounds+1):
        path = dest/f"round-{number:04}.npz"
        if path.exists():
            params, meta = restore(path)
            if (meta["round"] != number or meta["config_digest"] != config_digest or
                    (number and meta["source_hash"] != source_hash) or
                    (number == 0 and meta["model_hash"] != source_hash)):
                raise ValueError(f"Broken round chain at {path}")
        else:
            instructions = FitIns(ndarrays_to_parameters(params), {"round":number, "source_hash":source_hash})
            updates, records = [], []
            for bank, client in clients.items():
                result = client.fit(instructions)
                if (result.status.code != Code.OK or result.metrics["bank"] != bank or
                        result.metrics["round"] != number or result.metrics["source_hash"] != source_hash):
                    raise ValueError(f"Invalid Flower response from {bank}")
                arrays = parameters_to_ndarrays(result.parameters)
                updates.append((arrays, result.num_examples))
                records.append(dict(bank=bank, sample_count=result.num_examples,
                                    client_model_hash=model_hash(arrays), mse_scaled=result.metrics["mse_scaled"]))
            params = average(updates, policy)
            meta = dict(round=number, source_hash=source_hash, model_hash=model_hash(params),
                        config_digest=config_digest, clients=records, sample_count=sum(n for _,n in updates))
            checkpoint(path, params, meta)
        source_hash = meta["model_hash"]
        if number:
            history.append(meta)
    return params, history


def evaluate(params, partitions, dest):
    model = base.network(len(FEATURES))
    load_weights(model, params)
    model.eval()
    reports, predictions = [], []
    for split in ("validation","test"):
        labels, forecasts = [], []
        for bank in BANKS:
            file = partitions/bank/f"{split}.csv"
            if not file.exists():
                continue
            rows = read_rows(file)
            y = np.array([float(r["spread_bp"]) for r in rows])
            with torch.no_grad():
                pred = model(inputs(rows)).flatten().numpy().astype(float)*TARGET_SCALE+TARGET_CENTER
            reports.append(dict(split=split, bank=bank, **base.metrics(y,pred)))
            labels.extend(y)
            forecasts.extend(pred)
            predictions.extend(dict(bond_id=r["bond_id"], bank=bank, split=split, actual_bp=a, predicted_bp=p)
                               for r,a,p in zip(rows,y,pred))
        reports.append(dict(split=split, bank="ALL", **base.metrics(np.array(labels),np.array(forecasts))))
    demo.write_csv(dest/"metrics.csv", reports)
    demo.write_csv(dest/"predictions.csv", predictions)
    return reports[-1]


def run(profile, seed, effect, layouts, policies, rounds, root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    source = base.source_table(profile,seed,effect)
    for layout in layouts:
        config = dict(profile=profile, seed=seed, effect=effect, layout=layout, learning_rate=LR,
                      features=FEATURES, input_center=CENTER, input_scale=SCALE, carbon_fill=50.,
                      target_center=TARGET_CENTER, target_scale=TARGET_SCALE, flower=flwr.__version__,
                      torch=torch.__version__, numpy=np.__version__, source_sha256=sha(source.read_bytes()),
                      recipe_sha256=sha(Path(__file__).read_bytes()), baseline_code_sha256=sha(Path(base.__file__).read_bytes()))
        dest = root/f"{profile}-{seed}-{layout}-{demo.digest(config)[:12]}"
        dest.mkdir(parents=True, exist_ok=True)
        partitions = dest/"portfolios"
        prepare(source, partitions, layout, seed)
        clients = {b:Bank(partitions/b,seed).to_client() for b in BANKS}
        for policy in policies:
            experiment = dest/policy
            key = demo.digest(dict(config, policy=policy))
            params, history = train(clients, experiment/"checkpoints", seed, policy, rounds, key)
            result = experiment/f"evaluation-{rounds:04}"
            if not result.exists():
                with TemporaryDirectory(dir=experiment) as tmp:
                    staged = Path(tmp)/"result"
                    staged.mkdir()
                    metrics = evaluate(params, partitions, staged)
                    demo.write_json(staged/"summary.json",dict(config=config, policy=policy, rounds=rounds,
                                 final_model_hash=model_hash(params), clients=history[-1]["clients"], test=metrics))
                    demo.write_csv(staged/"rounds.csv", [dict(round=m["round"], source_hash=m["source_hash"],
                                   model_hash=m["model_hash"], clients=len(m["clients"]), sample_count=m["sample_count"])
                                   for m in history])
                    publish_folder(staged, result)
            metrics = json.loads((result/"summary.json").read_text())["test"]
            print(f"{result} | {metrics['count']} test bonds | RMSE {metrics['rmse_bp']:.3f} bp",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=demo.SIZES, default="paper-size")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--effect", type=float, choices=(0.,-0.3,-0.8), default=-0.8)
    parser.add_argument("--layout", choices=("balanced","skewed","both"), default="both")
    parser.add_argument("--policy", choices=("equal","sample","both"), default="both")
    parser.add_argument("--rounds",type=int,default=100)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100:
        parser.error("rounds must be between 1 and 100")
    run(args.profile,args.seed,args.effect, ("balanced","skewed") if args.layout=="both" else (args.layout,),
        ("equal","sample") if args.policy=="both" else (args.policy,),args.rounds,PROJECT/"runs"/"phase4")
