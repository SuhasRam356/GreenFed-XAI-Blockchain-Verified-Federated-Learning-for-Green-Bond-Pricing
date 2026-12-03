import * as grpc from "@grpc/grpc-js";
import {common,gateway as messages,orderer,peer} from "@hyperledger/fabric-protos";
import {Gateway,Signer} from "@hyperledger/fabric-gateway";
import {createHash} from "node:crypto";
import {requireThat as check} from "./common";

// In peer dev mode the chaincode is registered directly on each known local peer.
export function localTransport(gw:Gateway,signer:Signer,address:string,chaincode="audit") {
    const creds=grpc.credentials.createInsecure();
    const endorser=new peer.EndorserClient(address,creds);
    const ordering=new orderer.AtomicBroadcastClient("127.0.0.1:17050",creds);
    const audit=gw.getNetwork("greenfed").getContract(chaincode);
    type Options=Parameters<typeof audit.newProposal>[1];
    async function endorse(name:string,options:Options) {
        const proposal=audit.newProposal(name,options);
        const signed=messages.ProposedTransaction.deserializeBinary(proposal.getBytes()).getProposal()!;
        signed.setSignature(await signer(proposal.getDigest()));
        const res=await new Promise<peer.ProposalResponse>((resolve,reject)=>endorser.processProposal(signed,
            new grpc.Metadata(),{deadline:Date.now()+20000},(err,r)=>err || !r ? reject(err ?? new Error("Missing endorsement response")) : resolve(r)));
        const response=res.getResponse();
        check(response?.getStatus()===200,"Endorsement failed: "+response?.getMessage());
        return {res,proposal,wire:peer.Proposal.deserializeBinary(signed.getProposalBytes_asU8())};
    }
    async function submitAsync(name:string,options:Options) {
        const {res,proposal,wire}=await endorse(name,options);
        const hdr=common.Header.deserializeBinary(wire.getHeader_asU8());
        const cpp=peer.ChaincodeProposalPayload.deserializeBinary(wire.getPayload_asU8());
        cpp.clearTransientmapMap();
        const action=new peer.ChaincodeEndorsedAction();
        action.setProposalResponsePayload(res.getPayload_asU8());
        action.setEndorsementsList([res.getEndorsement()!]);
        const cap=new peer.ChaincodeActionPayload();
        cap.setChaincodeProposalPayload(cpp.serializeBinary()); cap.setAction(action);
        const step=new peer.TransactionAction();
        step.setHeader(hdr.getSignatureHeader_asU8()); step.setPayload(cap.serializeBinary());
        const tx=new peer.Transaction(); tx.setActionsList([step]);
        const payload=new common.Payload();payload.setHeader(hdr);payload.setData(tx.serializeBinary());
        const data=payload.serializeBinary(), envelope=new common.Envelope();
        envelope.setPayload(data);envelope.setSignature(await signer(createHash("sha256").update(data).digest()));
        await new Promise<void>((resolve,reject)=>{
            const stream=ordering.broadcast(new grpc.Metadata(),{deadline:Date.now()+20000});
            stream.on("error",reject);
            stream.once("data",(r:orderer.BroadcastResponse)=>{
                if(r.getStatus()!==200) reject(new Error("Orderer: "+r.getInfo())); else resolve();
            });
            stream.end(envelope);
        });
        const request=new messages.CommitStatusRequest();
        request.setTransactionId(proposal.getTransactionId()); request.setChannelId("greenfed");
        request.setIdentity(common.SignatureHeader.deserializeBinary(hdr.getSignatureHeader_asU8()).getCreator_asU8());
        const status=new messages.SignedCommitStatusRequest();status.setRequest(request.serializeBinary());
        return {getStatus:()=>gw.newCommit(status.serializeBinary()).getStatus(),getResult:()=>res.getResponse()!.getPayload_asU8()};
    }
    async function evaluateTransaction(name:string,...args:string[]) {
        const {res}=await endorse(name,{arguments:args}); return res.getResponse()!.getPayload_asU8();
    }
    return {submitAsync,evaluateTransaction,simulate:endorse,close:()=>{ordering.close();endorser.close();}};
}
