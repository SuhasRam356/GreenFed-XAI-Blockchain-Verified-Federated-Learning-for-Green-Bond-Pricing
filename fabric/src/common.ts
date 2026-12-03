import {createHash} from "node:crypto";

export function canonical(value: any): string {
    if (Array.isArray(value)) return "[" + value.map(canonical).join(",") + "]";
    if (value !== null && typeof value === "object")
        return "{" + Object.keys(value).sort().map(k => JSON.stringify(k)+":"+canonical(value[k])).join(",") + "}";
    return JSON.stringify(value);
}
export const hash = (bytes: Buffer|string) => createHash("sha256").update(bytes).digest("hex");
export function commitment(bank:string, kind:string, body:Buffer, salt:Buffer) {
    return hash(Buffer.concat([Buffer.from("greenfed/receipt/v1\0"+bank+"\0"+kind+"\0"),salt,body]));
}
export function requireThat(ok: unknown, message: string): asserts ok {
    if (!ok) throw new Error(message);
}
export function verifyRecord(bank:string, kind:string, record:any, salt:string, expected:string) {
    return commitment(bank,kind,Buffer.from(canonical(record)),Buffer.from(salt,"hex"))===expected;
}
