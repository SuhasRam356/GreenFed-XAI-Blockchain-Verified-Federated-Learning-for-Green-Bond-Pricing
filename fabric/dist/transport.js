"use strict";
var __createBinding = (this && this.__createBinding) || (Object.create ? (function(o, m, k, k2) {
    if (k2 === undefined) k2 = k;
    var desc = Object.getOwnPropertyDescriptor(m, k);
    if (!desc || ("get" in desc ? !m.__esModule : desc.writable || desc.configurable)) {
      desc = { enumerable: true, get: function() { return m[k]; } };
    }
    Object.defineProperty(o, k2, desc);
}) : (function(o, m, k, k2) {
    if (k2 === undefined) k2 = k;
    o[k2] = m[k];
}));
var __setModuleDefault = (this && this.__setModuleDefault) || (Object.create ? (function(o, v) {
    Object.defineProperty(o, "default", { enumerable: true, value: v });
}) : function(o, v) {
    o["default"] = v;
});
var __importStar = (this && this.__importStar) || (function () {
    var ownKeys = function(o) {
        ownKeys = Object.getOwnPropertyNames || function (o) {
            var ar = [];
            for (var k in o) if (Object.prototype.hasOwnProperty.call(o, k)) ar[ar.length] = k;
            return ar;
        };
        return ownKeys(o);
    };
    return function (mod) {
        if (mod && mod.__esModule) return mod;
        var result = {};
        if (mod != null) for (var k = ownKeys(mod), i = 0; i < k.length; i++) if (k[i] !== "default") __createBinding(result, mod, k[i]);
        __setModuleDefault(result, mod);
        return result;
    };
})();
Object.defineProperty(exports, "__esModule", { value: true });
exports.localTransport = localTransport;
const grpc = __importStar(require("@grpc/grpc-js"));
const fabric_protos_1 = require("@hyperledger/fabric-protos");
const node_crypto_1 = require("node:crypto");
const common_1 = require("./common");
// In peer dev mode the chaincode is registered directly on each known local peer.
function localTransport(gw, signer, address, chaincode = "audit") {
    const creds = grpc.credentials.createInsecure();
    const endorser = new fabric_protos_1.peer.EndorserClient(address, creds);
    const ordering = new fabric_protos_1.orderer.AtomicBroadcastClient("127.0.0.1:17050", creds);
    const audit = gw.getNetwork("greenfed").getContract(chaincode);
    async function endorse(name, options) {
        const proposal = audit.newProposal(name, options);
        const signed = fabric_protos_1.gateway.ProposedTransaction.deserializeBinary(proposal.getBytes()).getProposal();
        signed.setSignature(await signer(proposal.getDigest()));
        const res = await new Promise((resolve, reject) => endorser.processProposal(signed, new grpc.Metadata(), { deadline: Date.now() + 20000 }, (err, r) => err || !r ? reject(err ?? new Error("Missing endorsement response")) : resolve(r)));
        const response = res.getResponse();
        (0, common_1.requireThat)(response?.getStatus() === 200, "Endorsement failed: " + response?.getMessage());
        return { res, proposal, wire: fabric_protos_1.peer.Proposal.deserializeBinary(signed.getProposalBytes_asU8()) };
    }
    async function submitAsync(name, options) {
        const { res, proposal, wire } = await endorse(name, options);
        const hdr = fabric_protos_1.common.Header.deserializeBinary(wire.getHeader_asU8());
        const cpp = fabric_protos_1.peer.ChaincodeProposalPayload.deserializeBinary(wire.getPayload_asU8());
        cpp.clearTransientmapMap();
        const action = new fabric_protos_1.peer.ChaincodeEndorsedAction();
        action.setProposalResponsePayload(res.getPayload_asU8());
        action.setEndorsementsList([res.getEndorsement()]);
        const cap = new fabric_protos_1.peer.ChaincodeActionPayload();
        cap.setChaincodeProposalPayload(cpp.serializeBinary());
        cap.setAction(action);
        const step = new fabric_protos_1.peer.TransactionAction();
        step.setHeader(hdr.getSignatureHeader_asU8());
        step.setPayload(cap.serializeBinary());
        const tx = new fabric_protos_1.peer.Transaction();
        tx.setActionsList([step]);
        const payload = new fabric_protos_1.common.Payload();
        payload.setHeader(hdr);
        payload.setData(tx.serializeBinary());
        const data = payload.serializeBinary(), envelope = new fabric_protos_1.common.Envelope();
        envelope.setPayload(data);
        envelope.setSignature(await signer((0, node_crypto_1.createHash)("sha256").update(data).digest()));
        await new Promise((resolve, reject) => {
            const stream = ordering.broadcast(new grpc.Metadata(), { deadline: Date.now() + 20000 });
            stream.on("error", reject);
            stream.once("data", (r) => {
                if (r.getStatus() !== 200)
                    reject(new Error("Orderer: " + r.getInfo()));
                else
                    resolve();
            });
            stream.end(envelope);
        });
        const request = new fabric_protos_1.gateway.CommitStatusRequest();
        request.setTransactionId(proposal.getTransactionId());
        request.setChannelId("greenfed");
        request.setIdentity(fabric_protos_1.common.SignatureHeader.deserializeBinary(hdr.getSignatureHeader_asU8()).getCreator_asU8());
        const status = new fabric_protos_1.gateway.SignedCommitStatusRequest();
        status.setRequest(request.serializeBinary());
        return { getStatus: () => gw.newCommit(status.serializeBinary()).getStatus(), getResult: () => res.getResponse().getPayload_asU8() };
    }
    async function evaluateTransaction(name, ...args) {
        const { res } = await endorse(name, { arguments: args });
        return res.getResponse().getPayload_asU8();
    }
    return { submitAsync, evaluateTransaction, simulate: endorse, close: () => { ordering.close(); endorser.close(); } };
}
