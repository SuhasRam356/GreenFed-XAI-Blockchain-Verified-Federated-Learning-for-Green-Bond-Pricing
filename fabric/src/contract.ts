import {screening} from "./screen";
import * as shim from "fabric-shim";
import {createPublicKey, verify, X509Certificate} from "node:crypto";
import {canonical,commitment,hash,requireThat as check} from "./common";

type Stub = shim.ChaincodeStub;
const json = (bytes:Uint8Array) => JSON.parse(Buffer.from(bytes).toString());
const hex = (s:unknown,n:number) => typeof s==="string" && new RegExp("^[0-9a-f]{"+n+"}$").test(s);
const bytes = (obj:any) => Buffer.from(canonical(obj));
function caller(s:Stub) {
    const id=new shim.ClientIdentity(s);
    const match=/^Org([12])MSP$/.exec(id.getMSPID());
    check(match,"Unknown organization");
    const org=Number(match[1]);
    const cert=new X509Certificate(id.getIDBytes());
    const cn=cert.subject.split("\n").find(x=>x.startsWith("CN="));
    const user=new RegExp("^CN=User([1-4])@org"+org+"\\.greenfed$").exec(cn||"");
    check(user,"Expected an enrolled bank certificate");
    return {bank:"Bank"+((org-1)*4+Number(user[1])),org:id.getMSPID(),fingerprint:cert.fingerprint256};
}
function clock(s:Stub) {
    const ts=s.getTxTimestamp();
    return Number(ts.seconds.toString())*1000 + Math.trunc(ts.nanos/1e6);
}
function time(s:unknown) {
    check(typeof s==="string" && /(?:Z|\+00:00)$/.test(s) && Number.isFinite(Date.parse(s)),"Invalid UTC time");
    return Date.parse(s);
}
async function reading(s:Stub, coll:string, bank:string, r:any, salt:Buffer) {
    const p=r.payload;
    const keys=["schema","units","device_id","project_id","calibration_id","time_utc","sequence",
                "energy_micro_kwh","emissions_micro_kg","intensity_nano"];
    check(p && Object.keys(p).sort().join(",")===keys.sort().join(",") && p.schema==="greenfed.reading.v1" &&
          p.units==="micro-kWh,micro-kgCO2e,nano-kgCO2e/kWh","Invalid reading schema");
    check(/^[A-Za-z0-9_-]{1,80}$/.test(p.device_id),"Invalid device");
    const key=bank+"/"+p.device_id;
    const regBytes=await s.getPrivateData(coll,"device/"+key);
    check(regBytes.length,"Unknown device");
    const reg=json(regBytes);
    check(p.project_id===reg.project_id && p.calibration_id===reg.calibration_id,"Registration mismatch");
    const keyObj=createPublicKey({key:Buffer.concat([Buffer.from("302a300506032b6570032100","hex"),
        Buffer.from(reg.public_key,"hex")]),format:"der",type:"spki"});
    check(hex(r.signature,128) && verify(null,bytes(p),keyObj,Buffer.from(r.signature,"hex")),"Bad sensor signature");
    const at=clock(s), observed=time(p.time_utc);
    check(observed>=time(reg.valid_from) && at<time(reg.valid_until),"Expired or invalid calibration");
    check(observed<=at && at-observed<=90*60000,"Stale or future reading");
    check([p.sequence,p.energy_micro_kwh,p.emissions_micro_kg,p.intensity_nano].every(Number.isSafeInteger) &&
        p.sequence>=0 && p.energy_micro_kwh>0 && p.emissions_micro_kg>=0,"Invalid quantities");
    const num=BigInt(p.emissions_micro_kg)*1000000000n, den=BigInt(p.energy_micro_kwh);
    const q=num/den, twice=(num%den)*2n;
    const intensity=q+((twice>den || (twice===den && q%2n===1n))?1n:0n);
    check(intensity===BigInt(p.intensity_nano) && intensity<=500000000n,"Invalid intensity");
    const score=100*(1-p.intensity_nano/500000000);
    const lastBytes=await s.getPrivateData(coll,"last/"+key);
    if (lastBytes.length) {
        const last=json(lastBytes);
        check(observed>last.observed && p.sequence>last.sequence,"Replay or duplicate");
        check(Math.abs(score-last.score)<=12+1e-10,"Sudden score change");
    }
    await s.putPrivateData(coll,"last/"+key,bytes({score,sequence:p.sequence,observed,nonce:salt.toString("hex")}));
}

class Audit {
    async Init(_:Stub) {return shim.success();}
    async Invoke(s:Stub) {
        try {
            const {fcn,params}=s.getFunctionAndParameters();
            const c=caller(s);
            const memberKey="member/"+c.bank;
            if(fcn==="registerBank") {
                const old=await s.getState(memberKey);
                check(!old.length || json(old).fingerprint===c.fingerprint,"Certificate mismatch");
                if(!old.length) await s.putState(memberKey,bytes(c));
                return shim.success(bytes(c));
            }
            const member=await s.getState(memberKey);
            check(member.length && json(member).fingerprint===c.fingerprint,"Unregistered bank");
            if(fcn==="screenStart" || fcn==="screenRound") return shim.success(bytes(await screening(s,fcn,c.bank,params[0])));
            const id=params[0];
            check(hex(id,64),"Invalid receipt key");
            const key="receipt/"+id;
            const old=await s.getState(key);
            if(fcn==="get") return shim.success(Buffer.from(old));
            check(fcn==="anchor" && params.length===2 && !old.length,"Unknown function or duplicate receipt");
            const kind=params[1], transient=s.getTransient();
            const body=Buffer.from(transient.get("record")||[]), salt=Buffer.from(transient.get("salt")||[]);
            check(salt.length===32 && commitment(c.bank,kind,body,salt)===id,"Commitment mismatch");
            const r=json(body);
            check(body.equals(bytes(r)),"Noncanonical record");
            const coll="_implicit_org_"+c.org;
            if(kind==="device") {
                check(/^[A-Za-z0-9_-]{1,80}$/.test(r.device_id) && hex(r.public_key,64) &&
                    typeof r.project_id==="string" && typeof r.calibration_id==="string" &&
                    time(r.valid_from)<time(r.valid_until),"Invalid device registration");
                const k="device/"+c.bank+"/"+r.device_id;
                check(!(await s.getPrivateData(coll,k)).length,"Device already registered");
                await s.putPrivateData(coll,k,bytes({...r,nonce:salt.toString("hex")}));
            } else if(kind==="reading") await reading(s,coll,c.bank,r,salt);
            else if(kind==="update") {
                check(r.bank===c.bank && Number.isSafeInteger(r.round) && r.round>0 &&
                    Number.isSafeInteger(r.sample_count) && r.sample_count>0 && hex(r.source_hash,64) &&
                    hex(r.client_model_hash,64) && hex(r.tensor_file_sha256,64),"Invalid model update");
            } else if(kind==="explanation") {
                check(hex(r.model_hash,64) && typeof r.method==="string" && Array.isArray(r.contributions) &&
                    r.contributions.length>0 && r.contributions.every((v:any)=>Number.isFinite(v.bp)) &&
                    Number.isFinite(r.base_bp) && Number.isFinite(r.predicted_bp) &&
                    Math.abs(r.base_bp+r.contributions.reduce((a:number,v:any)=>a+v.bp,0)-r.predicted_bp)<=1,
                    "Invalid explanation");
            } else throw new Error("Unknown record type");
            const receipt={commitment:id,kind,bank:c.bank,msp:c.org,txid:s.getTxID(),channel:s.getChannelID()};
            await s.putState(key,bytes(receipt));
            return shim.success(bytes(receipt));
        } catch(e) {return shim.error((e as Error).message);}
    }
}
shim.start(new Audit());
