"""Screen federated updates before aggregation and compare paired experiments."""
import argparse
import base64
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
import phase4 as fl
from phase4 import np, torch
from Cryptodome.Hash import SHA256
from Cryptodome.PublicKey import ECC
from Cryptodome.Signature import DSS, eddsa

ROUNDS = 100
DEADLINE_MS = 60000


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def norm(source, actual):
    if len(actual) != len(source):
        raise ValueError("schema")
    total = 0.
    for a,b in zip(source,actual):
        if a.shape != b.shape or b.dtype != np.float32 or not np.isfinite(b).all():
            raise ValueError("schema")
        delta = b.astype(np.float64)-a
        total += float(np.sum(delta*delta))
    return total**0.5 / fl.LR


def inspect_update(source, arrays, statement, public_key, signature, expected, threshold, seen, arrival_ms):
    if statement["bank"] in seen:
        return "duplicate", None
    if arrival_ms > DEADLINE_MS:
        return "late", None
    if any(statement.get(k) != v for k,v in expected.items()):
        return "stale_or_unbound", None
    try:
        DSS.new(public_key,"fips-186-3").verify(SHA256.new(canonical(statement)),bytes.fromhex(signature))
    except (ValueError,TypeError):
        return "signature", None
    if fl.model_hash(arrays) != statement["digest"]:
        return "digest", None
    try:
        value=norm(source,arrays)
    except ValueError:
        return "schema", None
    return ("norm" if threshold is not None and value>threshold else "accepted"),value


def quorum(submitted, accepted):
    return submitted>=5 and accepted>=5


def identities():
    keys,certs={},{}
    for i,bank in enumerate(fl.BANKS):
        org=i//4+1
        domain=f"org{org}.greenfed"
        folder=PROJECT/"fabric/network/crypto/peerOrganizations"/domain/"users"/f"User{i%4+1}@{domain}"/"msp"
        keys[bank]=ECC.import_key(next((folder/"keystore").iterdir()).read_text())
        certs[bank]=next((folder/"signcerts").iterdir()).read_text()
    return keys,certs


def calibrate(root, seed):
    # Clean validation gradients only, at fixed pilot checkpoints from Phase 4.
    values=[]
    for n in (0,25,50,75,99):
        source,m=fl.restore(root/"sample/checkpoints"/f"round-{n:04}.npz")
        for bank in fl.BANKS:
            client=fl.Bank(root/"portfolios"/bank,seed)
            rows=fl.read_rows(root/"portfolios"/bank/"validation.csv")
            client.x=fl.inputs(rows)
            client.y=fl.base.tensor([(float(r["spread_bp"])-fl.TARGET_CENTER)/fl.TARGET_SCALE for r in rows])
            a,_,_=client.fit(source,{"source_hash":m["model_hash"],"round":n+1})
            values.append(norm(source,a))
    return float(np.quantile(values,.99)),values


class Ledger:
    def __init__(self):
        self.p=subprocess.Popen([shutil.which("node"),str(PROJECT/"fabric/dist/screen-gateway.js")],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf-8")
    def request(self, op, data):
        self.p.stdin.write(json.dumps(dict(op=op,data=data))+"\n")
        self.p.stdin.flush()
        line=self.p.stdout.readline()
        if not line:
            raise RuntimeError("Fabric gateway closed")
        reply=json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply
    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=20)


def experiment(root,dest,seed,noisy,policy,tau,keys,certs,ledger=None):
    dest.mkdir()
    clients={b:fl.Bank(root/"portfolios"/b,seed) for b in fl.BANKS}
    rng=np.random.default_rng(seed)
    noisy_banks=list(rng.permutation(fl.BANKS)[:noisy])
    # Persistent simulated local label measurement error. Clean held-out labels stay fixed.
    for bank in noisy_banks:
        client=clients[bank]
        local=np.random.default_rng(seed+fl.BANKS.index(bank))
        noise=local.normal(120.,20.,size=len(client.y))
        client.y=client.y+fl.base.tensor(noise/fl.TARGET_SCALE)
    params,initial=fl.restore(root/"sample/checkpoints/round-0000.npz")
    verifier=ECC.generate(curve="Ed25519")
    signer=eddsa.new(verifier,"rfc8032")
    public=verifier.public_key().export_key(format="raw").hex()
    run_id=hashlib.sha256(public.encode()).hexdigest()
    start_conf=dict(run=run_id,source=initial["model_hash"],publicKey=public,certs=certs,
                    threshold=None if tau is None else format(tau,".17g"),deadline=DEADLINE_MS)
    fl.demo.write_json(dest/"configuration.json",start_conf)
    if ledger:
        ledger.request("screenStart",start_conf)
    records,history=[],[]
    start=time.perf_counter()
    with (dest/"verdicts.jsonl").open("w") as audit:
        for number in range(1,ROUNDS+1):
            source=fl.model_hash(params)
            votes,eligible,seen=[],{},set()
            for i,(bank,client) in enumerate(clients.items()):
                config={"source_hash":source,"round":number}
                arrays,count,_=client.fit(params,config)
                binding=dict(run=run_id,bank=bank,round=number,source=source,count=count)
                statement=dict(binding,digest=fl.model_hash(arrays))
                signature=DSS.new(keys[bank],"deterministic-rfc6979").sign(SHA256.new(canonical(statement))).hex()
                # Seeded logical arrival schedule shared by all paired treatments.
                arrival=1000*(1+i)
                reason,value=inspect_update(params,arrays,statement,keys[bank].public_key(),signature,
                                           binding,tau,seen,arrival)
                seen.add(bank)
                votes.append(dict(statement=statement,signature=signature,reason=reason,
                                  norm=None if value is None else format(value,".17g"),arrival=arrival))
                if reason=="accepted":
                    eligible[bank]=(arrays,count)
                records.append(dict(round=number,bank=bank,reason=reason,gradient_norm=value,
                                    arrival_ms=arrival,noisy=bank in noisy_banks))
            accepted=list(eligible)
            timely={v["statement"]["bank"] for v in votes if v["arrival"]<=DEADLINE_MS}
            applied=quorum(len(timely),len(accepted))
            candidate=fl.average(list(eligible.values()),"sample") if applied else params
            verdict=dict(run=run_id,round=number,source=source,next=fl.model_hash(candidate),votes=votes)
            signed=dict(verdict=verdict,signature=signer.sign(canonical(verdict)).hex())
            eddsa.new(verifier.public_key(),"rfc8032").verify(canonical(verdict),bytes.fromhex(signed["signature"]))
            receipt=None
            if ledger:
                receipt=ledger.request("screenRound",signed)
                if receipt["accepted"]!=accepted or receipt["applied"]!=applied or receipt["next"]!=verdict["next"]:
                    raise RuntimeError("Local and committed aggregation decisions differ")
            # Publish the new global state only after the required decision has committed.
            params=candidate
            audit.write(json.dumps(dict(**signed,receipt=receipt),separators=(",",":"))+"\n")
            history.append(dict(round=number,submitted=len(timely),accepted=len(accepted),missing=8-len(timely),
                                missing_banks=",".join(sorted(set(fl.BANKS)-timely)),
                                applied=applied,source=source,model_hash=verdict["next"]))
            if ledger and number%25==0:
                print(f"Fabric committed round {number}",flush=True)
    elapsed=time.perf_counter()-start
    final=fl.model_hash(params)
    fl.checkpoint(dest/"final.npz",params,dict(round=ROUNDS,model_hash=final,source_hash=history[-1]["source"]))
    metrics=fl.evaluate(params,root/"portfolios",dest)
    fl.demo.write_csv(dest/"updates.csv",records)
    fl.demo.write_csv(dest/"rounds.csv",history)
    summary=dict(noisy_banks=noisy,policy=policy,threshold=tau,ledger=bool(ledger),rmse_bp=metrics["rmse_bp"],
                 mae_bp=metrics["mae_bp"],mape_pct=metrics["mape_pct"],test_bonds=metrics["count"],
                 clean_submitted=sum(not r["noisy"] for r in records),noisy_submitted=sum(r["noisy"] for r in records),
                 clean_rejected=sum(not r["noisy"] and r["reason"]!="accepted" for r in records),
                 noisy_rejected=sum(r["noisy"] and r["reason"]!="accepted" for r in records),
                 missing=sum(r["missing"] for r in history),skipped=sum(not r["applied"] for r in history),
                 model_hash=final,training_seconds=elapsed)
    fl.demo.write_json(dest/"summary.json",dict(summary,noisy_bank_ids=noisy_banks))
    print(noisy,policy,"Fabric" if ledger else "local",metrics["rmse_bp"],flush=True)
    return summary


def contract_checks(ledger,folder,keys,certs):
    """Use a separate run ID to exercise contract failure paths and quorum."""
    key=ECC.generate(curve="Ed25519")
    signer=eddsa.new(key,"rfc8032")
    public=key.public_key().export_key(format="raw").hex()
    run_id=hashlib.sha256(public.encode()).hexdigest()
    source="11"*32
    config=dict(run=run_id,source=source,publicKey=public,certs=certs,threshold="2.5",deadline=DEADLINE_MS)
    ledger.request("screenStart",config)
    def vote(bank,reason="accepted",source_hash=source):
        statement=dict(run=run_id,bank=bank,round=1,source=source_hash,count=1,digest="22"*32)
        signature=DSS.new(keys[bank],"deterministic-rfc6979").sign(SHA256.new(canonical(statement))).hex()
        return dict(statement=statement,signature=signature,reason=reason,norm="1" if reason=="accepted" else "3",arrival=1000)
    def envelope(votes):
        verdict=dict(run=run_id,round=1,source=source,next=source,votes=votes)
        return dict(verdict=verdict,signature=signer.sign(canonical(verdict)).hex())
    packet=envelope([vote(b,"accepted" if i<4 else "norm") for i,b in enumerate(fl.BANKS[:6])])
    checks=[]
    def reject(label,data,expected):
        try:
            ledger.request("screenRound",data)
        except RuntimeError as e:
            if expected not in str(e):
                raise
            checks.append(label)
            return
        raise RuntimeError("Invalid packet unexpectedly accepted: "+label)
    reject("wrong verifier",dict(packet,signature="00"*64),"Invalid verifier signature")
    reject("duplicate bank",envelope([vote("Bank1"),vote("Bank1")]),"Duplicate or unknown bank")
    reject("stale bank source",envelope([vote("Bank1",source_hash="33"*32)]),"Stale client update")
    reject("wrong bank signer",envelope([dict(vote("Bank1"),signature="00"*64)]),"Invalid bank signature")
    result=ledger.request("screenRound",packet)
    if result["applied"] or result["next"]!=source or result["submitted"]!=6 or len(result["accepted"])!=4:
        raise RuntimeError("Ledger did not preserve checkpoint on quorum failure")
    reject("repeated round",packet,"Stale source or round")
    fl.demo.write_json(folder/"contract-checks.json",dict(rejected=checks,quorum_receipt=result,
                       missing_banks=list(fl.BANKS[6:]),skipped=True))



def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--ledger-run",type=Path)
    parser.add_argument("--local-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed=42
    root,=list((PROJECT/"runs/phase4").glob("paper-size-42-balanced-*"))
    keys,certs=identities()
    if args.ledger_run:
        dest=args.ledger_run
        client=Ledger()
        try:
            contract_checks(client,dest,keys,certs)
            target=dest/"fabric-2-fixed"
            if (target/"summary.json").exists():
                live=json.loads((target/"summary.json").read_text())
                live.pop("noisy_bank_ids")
            else:
                from tempfile import TemporaryDirectory
                with TemporaryDirectory(dir=dest) as tmp:
                    stage=Path(tmp)/"fabric-run"
                    live=experiment(root,stage,seed,2,"fixed",2.5,keys,certs,client)
                    stage.rename(target)
        finally:
            client.close()
        local=json.loads((dest/"2-fixed/summary.json").read_text())
        if live["model_hash"]!=local["model_hash"]:
            raise RuntimeError("Fabric replay changed final weights")
        comparison=[r for r in fl.read_rows(dest/"comparison.csv") if r["ledger"]=="False"]
        fl.demo.write_csv(dest/"comparison.csv",comparison+[live])
        return
    dest=PROJECT/"runs/phase6"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True)
    print(dest,flush=True)
    calibrated,values=calibrate(root,seed)
    fl.demo.write_json(dest/"calibration.json",dict(quantile=.99,threshold=calibrated,validation_norms=values))
    result=[]
    for n in (0,1,2):
        for policy,tau in (("plain",None),("fixed",2.5),("calibrated",calibrated)):
            result.append(experiment(root,dest/f"{n}-{policy}",seed,n,policy,tau,keys,certs))
    fl.demo.write_csv(dest/"comparison.csv",result)
    if not args.local_only:
        subprocess.run([sys.executable,"-B",str(PROJECT/"fabric/network.py"),"--screen",str(dest)],check=True)


if __name__=="__main__":
    main()
