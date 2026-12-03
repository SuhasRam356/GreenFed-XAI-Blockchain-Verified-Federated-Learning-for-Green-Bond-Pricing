"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
exports.hash = void 0;
exports.canonical = canonical;
exports.commitment = commitment;
exports.requireThat = requireThat;
exports.verifyRecord = verifyRecord;
const node_crypto_1 = require("node:crypto");
function canonical(value) {
    if (Array.isArray(value))
        return "[" + value.map(canonical).join(",") + "]";
    if (value !== null && typeof value === "object")
        return "{" + Object.keys(value).sort().map(k => JSON.stringify(k) + ":" + canonical(value[k])).join(",") + "}";
    return JSON.stringify(value);
}
const hash = (bytes) => (0, node_crypto_1.createHash)("sha256").update(bytes).digest("hex");
exports.hash = hash;
function commitment(bank, kind, body, salt) {
    return (0, exports.hash)(Buffer.concat([Buffer.from("greenfed/receipt/v1\0" + bank + "\0" + kind + "\0"), salt, body]));
}
function requireThat(ok, message) {
    if (!ok)
        throw new Error(message);
}
function verifyRecord(bank, kind, record, salt, expected) {
    return commitment(bank, kind, Buffer.from(canonical(record)), Buffer.from(salt, "hex")) === expected;
}
