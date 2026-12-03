"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.screening = screening;
const node_crypto_1 = require("node:crypto");
const common_1 = require("./common");
const bytes = (obj) => Buffer.from((0, common_1.canonical)(obj));
const hex = (v, n) => typeof v === "string" && new RegExp("^[0-9a-f]{" + n + "}$").test(v);
const banks = Array.from({ length: 8 }, (_, i) => "Bank" + (i + 1));
async function screening(s, fn, caller, input) {
    (0, common_1.requireThat)(caller === "Bank1", "Coordinator identity required");
    const d = JSON.parse(input);
    const id = fn === "screenStart" ? d.run : d.verdict?.run;
    (0, common_1.requireThat)(hex(id, 64), "Invalid screening run");
    const key = "screen/" + id, prior = await s.getState(key);
    if (fn === "screenStart") {
        (0, common_1.requireThat)(!prior.length && hex(d.source, 64) && hex(d.publicKey, 64), "Invalid initialization");
        (0, common_1.requireThat)(Number.isFinite(Number(d.threshold)) && Number(d.threshold) > 0 && d.deadline === 60000, "Invalid policy");
        for (const bank of banks) {
            const member = await s.getState("member/" + bank);
            (0, common_1.requireThat)(member.length && new node_crypto_1.X509Certificate(d.certs[bank]).fingerprint256 ===
                JSON.parse(Buffer.from(member).toString()).fingerprint, "Unregistered bank key");
        }
        await s.putState(key, bytes({ ...d, round: 0 }));
        return { run: id };
    }
    (0, common_1.requireThat)(fn === "screenRound" && prior.length, "Unknown operation or run");
    const state = JSON.parse(Buffer.from(prior).toString()), v = d.verdict;
    const publicKey = (0, node_crypto_1.createPublicKey)({ key: Buffer.concat([Buffer.from("302a300506032b6570032100", "hex"),
            Buffer.from(state.publicKey, "hex")]), type: "spki", format: "der" });
    (0, common_1.requireThat)(hex(d.signature, 128) && (0, node_crypto_1.verify)(null, bytes(v), publicKey, Buffer.from(d.signature, "hex")), "Invalid verifier signature");
    (0, common_1.requireThat)(v.round === state.round + 1 && v.source === state.source && hex(v.next, 64), "Stale source or round");
    (0, common_1.requireThat)(Array.isArray(v.votes) && v.votes.length <= 8, "Invalid submission count");
    const accepted = [], seen = new Set();
    let submitted = 0;
    for (const vote of v.votes) {
        const a = vote.statement;
        (0, common_1.requireThat)(banks.includes(a.bank) && !seen.has(a.bank), "Duplicate or unknown bank");
        seen.add(a.bank);
        (0, common_1.requireThat)(a.run === id && a.round === v.round && a.source === state.source, "Stale client update");
        (0, common_1.requireThat)(hex(a.digest, 64) && Number.isSafeInteger(a.count) && a.count > 0, "Invalid client binding");
        const cert = new node_crypto_1.X509Certificate(state.certs[a.bank]);
        (0, common_1.requireThat)(hex(vote.signature, 128) && (0, node_crypto_1.verify)("sha256", bytes(a), { key: cert.publicKey, dsaEncoding: "ieee-p1363" }, Buffer.from(vote.signature, "hex")), "Invalid bank signature");
        (0, common_1.requireThat)(Number.isSafeInteger(vote.arrival) && vote.arrival >= 0, "Invalid arrival");
        if (vote.arrival > state.deadline) {
            (0, common_1.requireThat)(vote.reason === "late", "Late submission");
            continue;
        }
        submitted++;
        (0, common_1.requireThat)(["accepted", "norm", "digest", "schema"].includes(vote.reason), "Unknown verdict");
        if (vote.reason === "accepted" || vote.reason === "norm") {
            const n = Number(vote.norm);
            (0, common_1.requireThat)(typeof vote.norm === "string" && Number.isFinite(n) && n >= 0 &&
                (n <= Number(state.threshold)) === (vote.reason === "accepted"), "Invalid norm verdict");
        }
        if (vote.reason === "accepted")
            accepted.push(a.bank);
    }
    const applied = submitted >= 5 && accepted.length >= 5;
    (0, common_1.requireThat)(applied || v.next === state.source, "Skipped round changed weights");
    const decision = { run: id, round: v.round, next: v.next, accepted, submitted, applied };
    await s.putState(key, bytes({ ...state, round: v.round, source: v.next }));
    await s.putState(key + "/" + v.round, bytes(decision));
    return decision;
}
