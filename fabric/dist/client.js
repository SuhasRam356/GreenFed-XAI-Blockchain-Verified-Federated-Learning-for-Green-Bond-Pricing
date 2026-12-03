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
exports.client = client;
const transport_1 = require("./transport");
const grpc = __importStar(require("@grpc/grpc-js"));
const fabric_gateway_1 = require("@hyperledger/fabric-gateway");
const node_crypto_1 = require("node:crypto");
const fs = __importStar(require("node:fs"));
const path = __importStar(require("node:path"));
const home = path.resolve(__dirname, "../network");
function client(bank, chaincode = "audit") {
    const org = bank <= 4 ? 1 : 2, domain = "org" + org + ".greenfed";
    const msp = path.join(home, "crypto/peerOrganizations", domain, "users", "User" + ((bank - 1) % 4 + 1) + "@" + domain, "msp");
    function first(sub) { const dir = path.join(msp, sub); return fs.readFileSync(path.join(dir, fs.readdirSync(dir)[0])); }
    const conn = new grpc.Client("127.0.0.1:" + (org === 1 ? 17051 : 18051), grpc.credentials.createInsecure());
    const signer = fabric_gateway_1.signers.newPrivateKeySigner((0, node_crypto_1.createPrivateKey)(first("keystore")));
    const gateway = (0, fabric_gateway_1.connect)({ client: conn, identity: { mspId: "Org" + org + "MSP", credentials: first("signcerts") },
        signer,
        endorseOptions: () => ({ deadline: Date.now() + 15000 }), commitStatusOptions: () => ({ deadline: Date.now() + 30000 }) });
    const contract = (0, transport_1.localTransport)(gateway, signer, "127.0.0.1:" + (org === 1 ? 17051 : 18051), chaincode);
    return { contract, org: "Org" + org + "MSP",
        close: () => { contract.close(); gateway.close(); conn.close(); } };
}
