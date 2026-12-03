import {localTransport} from "./transport";
import * as grpc from "@grpc/grpc-js";
import {connect, signers} from "@hyperledger/fabric-gateway";
import {createPrivateKey,generateKeyPairSync,randomBytes,sign} from "node:crypto";
import * as fs from "node:fs";
import * as path from "node:path";
import {canonical,commitment,hash,requireThat as check,verifyRecord} from "./common";

const home=path.resolve(__dirname,"../network");
export function client(bank:number,chaincode="audit") {
    const org=bank<=4?1:2, domain="org"+org+".greenfed";
    const msp=path.join(home,"crypto/peerOrganizations",domain,"users","User"+((bank-1)%4+1)+"@"+domain,"msp");
    function first(sub:string) {const dir=path.join(msp,sub);return fs.readFileSync(path.join(dir,fs.readdirSync(dir)[0]));}
    const conn=new grpc.Client("127.0.0.1:"+(org===1?17051:18051),grpc.credentials.createInsecure());
    const signer=signers.newPrivateKeySigner(createPrivateKey(first("keystore")));
    const gateway=connect({client:conn,identity:{mspId:"Org"+org+"MSP",credentials:first("signcerts")},
        signer,
        endorseOptions:()=>({deadline:Date.now()+15000}),commitStatusOptions:()=>({deadline:Date.now()+30000})});
    const contract=localTransport(gateway,signer,"127.0.0.1:"+(org===1?17051:18051),chaincode);
    return {contract, org:"Org"+org+"MSP",
        close:()=>{contract.close();gateway.close();conn.close();}};
}
