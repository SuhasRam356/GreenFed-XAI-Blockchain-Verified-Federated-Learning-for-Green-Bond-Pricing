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
const screen_1 = require("./screen");
const shim = __importStar(require("fabric-shim"));
const node_crypto_1 = require("node:crypto");
const common_1 = require("./common");
const json = (bytes) => JSON.parse(Buffer.from(bytes).toString());
const hex = (s, n) => typeof s === "string" && new RegExp("^[0-9a-f]{" + n + "}$").test(s);
const bytes = (obj) => Buffer.from((0, common_1.canonical)(obj));
function caller(s) {
    const id = new shim.ClientIdentity(s);
    const match = /^Org([12])MSP$/.exec(id.getMSPID());
    (0, common_1.requireThat)(match, "Unknown organization");
    const org = Number(match[1]);
    const cert = new node_crypto_1.X509Certificate(id.getIDBytes());
    const cn = cert.subject.split("\n").find(x => x.startsWith("CN="));
    const user = new RegExp("^CN=User([1-4])@org" + org + "\\.greenfed$").exec(cn || "");
    (0, common_1.requireThat)(user, "Expected an enrolled bank certificate");
    return { bank: "Bank" + ((org - 1) * 4 + Number(user[1])), org: id.getMSPID(), fingerprint: cert.fingerprint256 };
}
function clock(s) {
    const ts = s.getTxTimestamp();
    return Number(ts.seconds.toString()) * 1000 + Math.trunc(ts.nanos / 1e6);
}
function time(s) {
    (0, common_1.requireThat)(typeof s === "string" && /(?:Z|\+00:00)$/.test(s) && Number.isFinite(Date.parse(s)), "Invalid UTC time");
    return Date.parse(s);
}
async function reading(s, coll, bank, r, salt) {
    const p = r.payload;
    const keys = ["schema", "units", "device_id", "project_id", "calibration_id", "time_utc", "sequence",
        "energy_micro_kwh", "emissions_micro_kg", "intensity_nano"];
    (0, common_1.requireThat)(p && Object.keys(p).sort().join(",") === keys.sort().join(",") && p.schema === "greenfed.reading.v1" &&
        p.units === "micro-kWh,micro-kgCO2e,nano-kgCO2e/kWh", "Invalid reading schema");
    (0, common_1.requireThat)(/^[A-Za-z0-9_-]{1,80}$/.test(p.device_id), "Invalid device");
    const key = bank + "/" + p.device_id;
    const regBytes = await s.getPrivateData(coll, "device/" + key);
    (0, common_1.requireThat)(regBytes.length, "Unknown device");
    const reg = json(regBytes);
    (0, common_1.requireThat)(p.project_id === reg.project_id && p.calibration_id === reg.calibration_id, "Registration mismatch");
    const keyObj = (0, node_crypto_1.createPublicKey)({ key: Buffer.concat([Buffer.from("302a300506032b6570032100", "hex"),
            Buffer.from(reg.public_key, "hex")]), format: "der", type: "spki" });
    (0, common_1.requireThat)(hex(r.signature, 128) && (0, node_crypto_1.verify)(null, bytes(p), keyObj, Buffer.from(r.signature, "hex")), "Bad sensor signature");
    const at = clock(s), observed = time(p.time_utc);
    (0, common_1.requireThat)(observed >= time(reg.valid_from) && at < time(reg.valid_until), "Expired or invalid calibration");
    (0, common_1.requireThat)(observed <= at && at - observed <= 90 * 60000, "Stale or future reading");
    (0, common_1.requireThat)([p.sequence, p.energy_micro_kwh, p.emissions_micro_kg, p.intensity_nano].every(Number.isSafeInteger) &&
        p.sequence >= 0 && p.energy_micro_kwh > 0 && p.emissions_micro_kg >= 0, "Invalid quantities");
    const num = BigInt(p.emissions_micro_kg) * 1000000000n, den = BigInt(p.energy_micro_kwh);
    const q = num / den, twice = (num % den) * 2n;
    const intensity = q + ((twice > den || (twice === den && q % 2n === 1n)) ? 1n : 0n);
    (0, common_1.requireThat)(intensity === BigInt(p.intensity_nano) && intensity <= 500000000n, "Invalid intensity");
    const score = 100 * (1 - p.intensity_nano / 500000000);
    const lastBytes = await s.getPrivateData(coll, "last/" + key);
    if (lastBytes.length) {
        const last = json(lastBytes);
        (0, common_1.requireThat)(observed > last.observed && p.sequence > last.sequence, "Replay or duplicate");
        (0, common_1.requireThat)(Math.abs(score - last.score) <= 12 + 1e-10, "Sudden score change");
    }
    await s.putPrivateData(coll, "last/" + key, bytes({ score, sequence: p.sequence, observed, nonce: salt.toString("hex") }));
}
class Audit {
    async Init(_) { return shim.success(); }
    async Invoke(s) {
        try {
            const { fcn, params } = s.getFunctionAndParameters();
            const c = caller(s);
            const memberKey = "member/" + c.bank;
            if (fcn === "registerBank") {
                const old = await s.getState(memberKey);
                (0, common_1.requireThat)(!old.length || json(old).fingerprint === c.fingerprint, "Certificate mismatch");
                if (!old.length)
                    await s.putState(memberKey, bytes(c));
                return shim.success(bytes(c));
            }
            const member = await s.getState(memberKey);
            (0, common_1.requireThat)(member.length && json(member).fingerprint === c.fingerprint, "Unregistered bank");
            if (fcn === "screenStart" || fcn === "screenRound")
                return shim.success(bytes(await (0, screen_1.screening)(s, fcn, c.bank, params[0])));
            const id = params[0];
            (0, common_1.requireThat)(hex(id, 64), "Invalid receipt key");
            const key = "receipt/" + id;
            const old = await s.getState(key);
            if (fcn === "get")
                return shim.success(Buffer.from(old));
            (0, common_1.requireThat)(fcn === "anchor" && params.length === 2 && !old.length, "Unknown function or duplicate receipt");
            const kind = params[1], transient = s.getTransient();
            const body = Buffer.from(transient.get("record") || []), salt = Buffer.from(transient.get("salt") || []);
            (0, common_1.requireThat)(salt.length === 32 && (0, common_1.commitment)(c.bank, kind, body, salt) === id, "Commitment mismatch");
            const r = json(body);
            (0, common_1.requireThat)(body.equals(bytes(r)), "Noncanonical record");
            const coll = "_implicit_org_" + c.org;
            if (kind === "device") {
                (0, common_1.requireThat)(/^[A-Za-z0-9_-]{1,80}$/.test(r.device_id) && hex(r.public_key, 64) &&
                    typeof r.project_id === "string" && typeof r.calibration_id === "string" &&
                    time(r.valid_from) < time(r.valid_until), "Invalid device registration");
                const k = "device/" + c.bank + "/" + r.device_id;
                (0, common_1.requireThat)(!(await s.getPrivateData(coll, k)).length, "Device already registered");
                await s.putPrivateData(coll, k, bytes({ ...r, nonce: salt.toString("hex") }));
            }
            else if (kind === "reading")
                await reading(s, coll, c.bank, r, salt);
            else if (kind === "update") {
                (0, common_1.requireThat)(r.bank === c.bank && Number.isSafeInteger(r.round) && r.round > 0 &&
                    Number.isSafeInteger(r.sample_count) && r.sample_count > 0 && hex(r.source_hash, 64) &&
                    hex(r.client_model_hash, 64) && hex(r.tensor_file_sha256, 64), "Invalid model update");
            }
            else if (kind === "explanation") {
                (0, common_1.requireThat)(hex(r.model_hash, 64) && typeof r.method === "string" && Array.isArray(r.contributions) &&
                    r.contributions.length > 0 && r.contributions.every((v) => Number.isFinite(v.bp)) &&
                    Number.isFinite(r.base_bp) && Number.isFinite(r.predicted_bp) &&
                    Math.abs(r.base_bp + r.contributions.reduce((a, v) => a + v.bp, 0) - r.predicted_bp) <= 1, "Invalid explanation");
            }
            else
                throw new Error("Unknown record type");
            const receipt = { commitment: id, kind, bank: c.bank, msp: c.org, txid: s.getTxID(), channel: s.getChannelID() };
            await s.putState(key, bytes(receipt));
            return shim.success(bytes(receipt));
        }
        catch (e) {
            return shim.error(e.message);
        }
    }
}
shim.start(new Audit());
