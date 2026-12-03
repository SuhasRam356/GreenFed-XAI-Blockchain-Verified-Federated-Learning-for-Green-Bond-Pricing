import {ChaincodeStub} from "fabric-shim";
import {createPublicKey,verify,X509Certificate} from "node:crypto";
import {canonical,requireThat as check} from "./common";

const bytes=(obj:unknown)=>Buffer.from(canonical(obj));
const hex=(v:unknown,n:number)=>typeof v==="string" && new RegExp("^[0-9a-f]{"+n+"}$").test(v);
const banks=Array.from({length:8},(_,i)=>"Bank"+(i+1));

export async function screening(s:ChaincodeStub,fn:string,caller:string,input:string) {
    check(caller==="Bank1","Coordinator identity required");
    const d=JSON.parse(input);
    const id=fn==="screenStart"?d.run:d.verdict?.run;
    check(hex(id,64),"Invalid screening run");
    const key="screen/"+id, prior=await s.getState(key);
    if(fn==="screenStart") {
        check(!prior.length && hex(d.source,64) && hex(d.publicKey,64),"Invalid initialization");
        check(Number.isFinite(Number(d.threshold)) && Number(d.threshold)>0 && d.deadline===60000,"Invalid policy");
        for(const bank of banks) {
            const member=await s.getState("member/"+bank);
            check(member.length && new X509Certificate(d.certs[bank]).fingerprint256===
                JSON.parse(Buffer.from(member).toString()).fingerprint,"Unregistered bank key");
        }
        await s.putState(key,bytes({...d,round:0}));
        return {run:id};
    }
    check(fn==="screenRound" && prior.length,"Unknown operation or run");
    const state=JSON.parse(Buffer.from(prior).toString()),v=d.verdict;
    const publicKey=createPublicKey({key:Buffer.concat([Buffer.from("302a300506032b6570032100","hex"),
        Buffer.from(state.publicKey,"hex")]),type:"spki",format:"der"});
    check(hex(d.signature,128) && verify(null,bytes(v),publicKey,Buffer.from(d.signature,"hex")),"Invalid verifier signature");
    check(v.round===state.round+1 && v.source===state.source && hex(v.next,64),"Stale source or round");
    check(Array.isArray(v.votes) && v.votes.length<=8,"Invalid submission count");
    const accepted:string[]=[],seen=new Set<string>();
    let submitted=0;
    for(const vote of v.votes) {
        const a=vote.statement;
        check(banks.includes(a.bank) && !seen.has(a.bank),"Duplicate or unknown bank");
        seen.add(a.bank);
        check(a.run===id && a.round===v.round && a.source===state.source,"Stale client update");
        check(hex(a.digest,64) && Number.isSafeInteger(a.count) && a.count>0,"Invalid client binding");
        const cert=new X509Certificate(state.certs[a.bank]);
        check(hex(vote.signature,128) && verify("sha256",bytes(a),{key:cert.publicKey,dsaEncoding:"ieee-p1363"},
              Buffer.from(vote.signature,"hex")),"Invalid bank signature");
        check(Number.isSafeInteger(vote.arrival) && vote.arrival>=0,"Invalid arrival");
        if(vote.arrival>state.deadline) {check(vote.reason==="late","Late submission"); continue;}
        submitted++;
        check(["accepted","norm","digest","schema"].includes(vote.reason),"Unknown verdict");
        if(vote.reason==="accepted" || vote.reason==="norm") {
            const n=Number(vote.norm);
            check(typeof vote.norm==="string" && Number.isFinite(n) && n>=0 &&
                (n<=Number(state.threshold))===(vote.reason==="accepted"),"Invalid norm verdict");
        }
        if(vote.reason==="accepted") accepted.push(a.bank);
    }
    const applied=submitted>=5 && accepted.length>=5;
    check(applied || v.next===state.source,"Skipped round changed weights");
    const decision={run:id,round:v.round,next:v.next,accepted,submitted,applied};
    await s.putState(key,bytes({...state,round:v.round,source:v.next}));
    await s.putState(key+"/"+v.round,bytes(decision));
    return decision;
}
