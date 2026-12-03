"use strict";
Object.defineProperty(exports, "__esModule", { value: true });
const node_readline_1 = require("node:readline");
const client_1 = require("./client");
const common_1 = require("./common");
async function main() {
    const clients = Array.from({ length: 8 }, (_, i) => (0, client_1.client)(i + 1, "screen"));
    try {
        const stream = (0, node_readline_1.createInterface)({ input: process.stdin });
        for await (const line of stream) {
            try {
                const { op, data } = JSON.parse(line);
                if (op === "screenStart") {
                    for (const c of clients) {
                        const reg = await c.contract.submitAsync("registerBank", {});
                        (0, common_1.requireThat)((await reg.getStatus()).successful, "Registration failed");
                    }
                }
                const c = clients[0];
                const tx = await c.contract.submitAsync(op, { arguments: [JSON.stringify(data)] });
                const status = await tx.getStatus();
                (0, common_1.requireThat)(status.successful, "Invalid transaction " + status.code);
                const result = JSON.parse(Buffer.from(tx.getResult()).toString());
                console.log(JSON.stringify({ ...result, txid: status.transactionId, block: status.blockNumber.toString() }));
            }
            catch (e) {
                console.log(JSON.stringify({ error: e.message }));
            }
        }
    }
    finally {
        clients.forEach(c => c.close());
    }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
