"""Prepare private evidence for the live Fabric demonstration."""
import json
import sys
from pathlib import Path

project=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(project))
import phase4 as fl


def prepare(folder):
    source=fl.base.source_table("paper-size",42,-0.8).parent
    trace=json.loads((source/"trace.json").read_text())
    from oracle import Oracle, timestamp, canonical
    signed=trace["signed_reading"]
    verifier=Oracle({signed["payload"]["device_id"]:trace["device_registration"]})
    if (fl.sha(canonical(signed["payload"]))!=signed["reading_sha256"] or
            verifier.ingest(signed,timestamp(signed["received_utc"]))!="accepted"):
        raise ValueError("Source reading failed Phase 2 verification")
    model={"intercept_bp":trace["intercept_bp"],"coefficients":trace["coefficients"]}
    explanation=dict(method="Phase 2 linear coefficient decomposition",bond_id=trace["bond"]["bond_id"],
                     model_hash=fl.demo.digest(model),model=model,base_bp=model["intercept_bp"],
                     contributions=[dict(feature=k,value=trace["bond"][k],bp=v*trace["bond"][k])
                                    for k,v in model["coefficients"].items()],predicted_bp=trace["predicted_bp"])
    reports=list((project/"runs/phase4").glob("paper-size-42-balanced-*/sample/evaluation-0100/summary.json"))
    if len(reports)!=1:
        raise ValueError("Expected one Phase 4 balanced sample-weighted run at seed 42")
    root=reports[0].parents[1]
    previous, prev_meta=fl.restore(root/"checkpoints/round-0099.npz")
    _,current=fl.restore(root/"checkpoints/round-0100.npz")
    fl.torch.set_num_threads(1)
    fl.torch.use_deterministic_algorithms(True)
    updates=[]
    for entry in current["clients"]:
        bank=entry["bank"]
        client=fl.Bank(root.parent/"portfolios"/bank,42)
        tensors,count,_=client.fit(previous,dict(round=100,source_hash=prev_meta["model_hash"]))
        assert fl.model_hash(tensors)==entry["client_model_hash"] and count==entry["sample_count"]
        path=folder/(bank+".npz")
        fl.np.savez(path,*tensors)
        updates.append(dict(bank=bank,round=100,source_hash=prev_meta["model_hash"],
                            client_model_hash=entry["client_model_hash"],sample_count=count,
                            tensor_file_sha256=fl.sha(path.read_bytes())))
    fl.demo.write_json(folder/"inputs.json",dict(reference_reading=trace["signed_reading"],updates=updates,
                                                  explanation=explanation))


if __name__=="__main__":
    prepare(Path(sys.argv[1]))
