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
const client_1 = require("./client");
const node_crypto_1 = require("node:crypto");
const fs = __importStar(require("node:fs"));
const path = __importStar(require("node:path"));
const common_1 = require("./common");
const home = path.resolve(__dirname, "../network");
const folder = path.resolve(process.argv[2]);
const read = (file) => JSON.parse(fs.readFileSync(path.join(folder, file), "utf8"));
const write = (file, obj) => fs.writeFileSync(path.join(folder, file), JSON.stringify(obj, null, 2));
const decode = (b) => Buffer.from(b).toString();
async function main() {
    const clients = Array.from({ length: 8 }, (_, i) => (0, client_1.client)(i + 1));
    const receipts = [];
    async function anchor(bank, kind, record) {
        const c = clients[bank - 1], salt = (0, node_crypto_1.randomBytes)(32), body = Buffer.from((0, common_1.canonical)(record));
        const id = (0, common_1.commitment)("Bank" + bank, kind, body, salt);
        const evidence = { bank: "Bank" + bank, kind, record, salt: salt.toString("hex"), commitment: id };
        write(id + ".json", evidence);
        const tx = await c.contract.submitAsync("anchor", { arguments: [id, kind],
            transientData: { record: body, salt }, endorsingOrganizations: [c.org] });
        const status = await tx.getStatus();
        (0, common_1.requireThat)(status.successful, "Fabric rejected transaction " + status.transactionId);
        const receipt = JSON.parse(decode(tx.getResult()));
        (0, common_1.requireThat)(receipt.txid === status.transactionId && receipt.commitment === id, "Receipt mismatch");
        receipts.push({ ...receipt, block: status.blockNumber.toString(), validationCode: status.code });
        write("receipts.json", receipts);
    }
    async function verifyAll() {
        const list = read("receipts.json");
        (0, common_1.requireThat)(Array.isArray(list) && list.length === 11 &&
            new Set(list.map((r) => r.commitment)).size === 11, "Incomplete or duplicated receipt set");
        const expected = ["device:Bank1", "reading:Bank1", "explanation:Bank1", ...Array.from({ length: 8 }, (_, i) => "update:Bank" + (i + 1))];
        (0, common_1.requireThat)(list.map((r) => r.kind + ":" + r.bank).sort().join(",") === expected.sort().join(","), "Unexpected evidence set");
        for (const receipt of list) {
            (0, common_1.requireThat)(/^[a-f0-9]{64}$/.test(receipt.commitment) && receipt.validationCode === 0, "Invalid receipt");
            const e = read(receipt.commitment + ".json");
            for (const c of [clients[0], clients[4]]) {
                const stored = JSON.parse(decode(await c.contract.evaluateTransaction("get", receipt.commitment)));
                (0, common_1.requireThat)(stored.txid === receipt.txid && stored.commitment === receipt.commitment && stored.bank === e.bank && stored.kind === e.kind &&
                    (0, common_1.verifyRecord)(e.bank, e.kind, e.record, e.salt, stored.commitment), "Evidence verification failed");
            }
            if (e.kind === "update")
                (0, common_1.requireThat)((0, common_1.hash)(fs.readFileSync(path.join(folder, e.bank + ".npz"))) === e.record.tensor_file_sha256, "Saved update tensors changed");
        }
        const reading = list.find((x) => x.kind === "reading"), local = read(reading.commitment + ".json");
        const altered = structuredClone(local.record);
        altered.payload.energy_micro_kwh++;
        const actual = JSON.parse(decode(await clients[4].contract.evaluateTransaction("get", reading.commitment)));
        write("altered-reading.json", altered);
        const matches = (0, common_1.verifyRecord)(local.bank, local.kind, read("altered-reading.json"), local.salt, actual.commitment);
        (0, common_1.requireThat)(!matches, "Altered record unexpectedly matched");
        write("verification.json", { fabric: "2.5.16", channel: "greenfed", commitmentsVerified: list.length,
            peerOrganizations: ["Org1MSP", "Org2MSP"], originalMatches: true, alteredCopyMatches: matches,
            readingTxId: actual.txid, readingBlock: reading.block, banks: 8 });
        console.log(JSON.stringify(read("verification.json")));
    }
    try {
        if (process.argv[3] === "--verify") {
            await verifyAll();
            return;
        }
        const registrations = [];
        for (const [i, c] of clients.entries()) {
            const tx = await c.contract.submitAsync("registerBank", { endorsingOrganizations: [c.org] });
            const status = await tx.getStatus();
            (0, common_1.requireThat)(status.successful, "Bank registration failed");
            registrations.push({ bank: "Bank" + (i + 1), msp: c.org, txid: status.transactionId, block: status.blockNumber.toString() });
            write("registrations.json", registrations);
        }
        const data = read("inputs.json"), ref = data.reference_reading;
        const device = "D-" + (0, node_crypto_1.randomBytes)(8).toString("hex");
        const pair = (0, node_crypto_1.generateKeyPairSync)("ed25519");
        const now = Date.now(), calibration = "CAL-" + device;
        const reg = { device_id: device, project_id: ref.payload.project_id, calibration_id: calibration,
            public_key: pair.publicKey.export({ format: "der", type: "spki" }).subarray(-32).toString("hex"),
            valid_from: new Date(now - 60000).toISOString(), valid_until: new Date(now + 86400000).toISOString() };
        await anchor(1, "device", reg);
        const payload = { ...ref.payload, device_id: device, calibration_id: calibration, sequence: 0, time_utc: new Date().toISOString() };
        const record = { payload, signature: (0, node_crypto_1.sign)(null, Buffer.from((0, common_1.canonical)(payload)), pair.privateKey).toString("hex"),
            source_reading_sha256: ref.reading_sha256 };
        await anchor(1, "reading", record);
        const rejected = [];
        async function expectRejection(label, value, reason) {
            const salt = (0, node_crypto_1.randomBytes)(32), body = Buffer.from((0, common_1.canonical)(value));
            const id = (0, common_1.commitment)("Bank1", "reading", body, salt);
            try {
                await clients[0].contract.simulate("anchor", { arguments: [id, "reading"], transientData: { salt, record: body } });
            }
            catch (e) {
                (0, common_1.requireThat)(e.message.includes(reason), label + " returned " + e.message);
                rejected.push(label);
                return;
            }
            throw new Error(label + " unexpectedly passed");
        }
        await expectRejection("old reading replay", record, "Replay or duplicate");
        await expectRejection("invalid signature", { ...record, signature: "00".repeat(64) }, "Bad sensor signature");
        const future = { ...payload, sequence: 1, time_utc: new Date(Date.now() + 3600000).toISOString() };
        await expectRejection("future observation", { payload: future, signature: (0, node_crypto_1.sign)(null, Buffer.from((0, common_1.canonical)(future)), pair.privateKey).toString("hex") }, "Stale or future reading");
        const jump = { ...payload, sequence: 1, time_utc: new Date().toISOString(),
            emissions_micro_kg: 0, intensity_nano: 0 };
        if (Math.abs(100 - (100 * (1 - payload.intensity_nano / 500000000))) <= 12) {
            jump.energy_micro_kwh = 1000000;
            jump.emissions_micro_kg = 500000;
            jump.intensity_nano = 500000000;
        }
        await expectRejection("signed score jump", { payload: jump, signature: (0, node_crypto_1.sign)(null, Buffer.from((0, common_1.canonical)(jump)), pair.privateKey).toString("hex") }, "Sudden score change");
        write("endorsement-checks.json", { rejected });
        for (const update of data.updates) {
            (0, common_1.requireThat)((0, common_1.hash)(fs.readFileSync(path.join(folder, update.bank + ".npz"))) === update.tensor_file_sha256, "Update mismatch");
            await anchor(Number(update.bank.slice(4)), "update", update);
        }
        await anchor(1, "explanation", data.explanation);
        await verifyAll();
    }
    finally {
        for (const c of clients)
            c.close();
    }
}
main().catch(e => { console.error(e.message, e.details || ""); process.exitCode = 1; });
