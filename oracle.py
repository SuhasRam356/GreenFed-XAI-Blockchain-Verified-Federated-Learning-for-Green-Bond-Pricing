"""Local environmental oracle. The device registry and receipt clock are trusted inputs."""
import hashlib
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction

from Cryptodome.Signature import eddsa

MAX_AGE = timedelta(minutes=90)
MAX_JUMP = 12
BASELINE_NANO = 500_000_000
UNITS = "micro-kWh,micro-kgCO2e,nano-kgCO2e/kWh"
FIELDS = {"schema", "units", "device_id", "project_id", "calibration_id", "time_utc",
          "sequence", "energy_micro_kwh", "emissions_micro_kg", "intensity_nano"}


def canonical(payload):
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("ascii")


def timestamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise ValueError("expected UTC")
    return dt


def intensity(energy, emissions):
    return round(Fraction(emissions * 10**9, energy))


def devices(project_ids, seed, start):
    registry, signers = {}, {}
    for project in sorted(project_ids):
        device = "D" + project[1:]
        # Public reproducible fixture keys, exclusively for this synthetic experiment.
        fixture = hashlib.sha256(f"greenfed/fixture/v1/{seed}/{device}".encode()).digest()
        key = eddsa.import_private_key(fixture)
        signers[device] = eddsa.new(key, "rfc8032")
        registry[device] = dict(project_id=project, public_key=key.public_key().export_key(format="raw").hex(),
                                calibration_id=f"CAL-{device}", valid_from=start.isoformat(),
                                valid_until=(start + timedelta(days=30)).isoformat())
    return registry, signers


def make_payload(event, registration):
    energy = round(event["energy_kwh"] * 10**6)
    emissions = round(event["emissions_kgco2e"] * 10**6)
    return dict(schema="greenfed.reading.v1", units=UNITS, device_id=event["device_id"],
                project_id=event["project_id"], calibration_id=registration["calibration_id"],
                time_utc=event["time_utc"], sequence=event["sequence"], energy_micro_kwh=energy,
                emissions_micro_kg=emissions, intensity_nano=intensity(energy, emissions) if energy else 0)


def sign(payload, signer):
    return dict(payload=payload, signature=signer.sign(canonical(payload)).hex())


@dataclass(frozen=True)
class Accepted:
    device: str
    sequence: int
    observed: datetime
    received: datetime
    expires: datetime
    score: float
    digest: str


class Oracle:
    def __init__(self, registry):
        self.registry = registry
        self.verifiers = {d: eddsa.new(eddsa.import_public_key(bytes.fromhex(r["public_key"])), "rfc8032")
                          for d, r in registry.items()}
        self.last = {}
        self.seen = set()
        self.history = defaultdict(list)
        self.arrivals = defaultdict(list)
        self.clock = None

    def ingest(self, envelope, received):
        if received.tzinfo is None or received.utcoffset() != timedelta(0):
            raise ValueError("oracle clock requires UTC")
        if self.clock is not None and received < self.clock:
            raise ValueError("process in receipt order")
        self.clock = received
        p = envelope.get("payload")
        if not isinstance(p, dict) or set(p) != FIELDS:
            return "invalid_format"
        for name in ("schema", "units", "device_id", "project_id", "calibration_id", "time_utc"):
            if type(p[name]) is not str:
                return "invalid_format"
        if p["schema"] != "greenfed.reading.v1" or p["units"] != UNITS:
            return "invalid_format"
        for name in ("sequence", "energy_micro_kwh", "emissions_micro_kg", "intensity_nano"):
            if type(p[name]) is not int or not -(2**63) <= p[name] < 2**63:
                return "invalid_format"
        if p["sequence"] < 0:
            return "invalid_format"
        device = p["device_id"]
        reg = self.registry.get(device)
        if reg is None or reg["project_id"] != p["project_id"]:
            return "unknown_identity"
        try:
            self.verifiers[device].verify(canonical(p), bytes.fromhex(envelope["signature"]))
        except (ValueError, TypeError, KeyError):
            return "bad_signature"
        try:
            observed = timestamp(p["time_utc"])
        except ValueError:
            return "invalid_time"
        if observed > received:
            return "future"
        if received - observed > MAX_AGE:
            return "stale"
        expires = timestamp(reg["valid_until"])
        if (p["calibration_id"] != reg["calibration_id"] or
                observed < timestamp(reg["valid_from"]) or received >= expires):
            return "invalid_calibration"
        identity = (device, p["sequence"])
        if identity in self.seen:
            return "duplicate"
        last = self.last.get(device)
        if last and (observed <= last.observed or p["sequence"] <= last.sequence):
            return "out_of_order"
        energy, emissions = p["energy_micro_kwh"], p["emissions_micro_kg"]
        if energy <= 0 or emissions < 0:
            return "invalid_measurement"
        value = p["intensity_nano"]
        if value != intensity(energy, emissions):
            return "inconsistent_intensity"
        if not 0 <= value <= BASELINE_NANO:
            return "out_of_range"
        score = 100 * (1 - value / BASELINE_NANO)
        if last and abs(score - last.score) > MAX_JUMP + 1e-10:
            return "sudden_jump"
        record = Accepted(device, p["sequence"], observed, received, expires, score,
                          hashlib.sha256(canonical(p)).hexdigest())
        self.last[device] = record
        self.seen.add(identity)
        self.history[p["project_id"]].append(record)
        self.arrivals[p["project_id"]].append(received)
        return "accepted"

    def lookup(self, project, at):
        # The simulator registers one device per project, so accepted observation
        # times strictly increase within each receipt-ordered project history.
        i = bisect_right(self.arrivals.get(project, ()), at) - 1
        if i >= 0:
            record = self.history[project][i]
            if at - record.observed <= MAX_AGE and at < record.expires:
                return record
        return None
