import {createInterface} from "node:readline";
import {client} from "./client";
import {requireThat as check} from "./common";
async function main() {
    const clients=Array.from({length:8},(_,i)=>client(i+1,"screen"));
    try {
        const stream=createInterface({input:process.stdin});
        for await (const line of stream) {
            try {
                const {op,data}=JSON.parse(line);
                if(op==="screenStart") {
                    for(const c of clients) {
                        const reg=await c.contract.submitAsync("registerBank",{});
                        check((await reg.getStatus()).successful,"Registration failed");
                    }
                }
                const c=clients[0];
                const tx=await c.contract.submitAsync(op,{arguments:[JSON.stringify(data)]});
                const status=await tx.getStatus();
                check(status.successful,"Invalid transaction "+status.code);
                const result=JSON.parse(Buffer.from(tx.getResult()).toString());
                console.log(JSON.stringify({...result,txid:status.transactionId,block:status.blockNumber.toString()}));
            } catch(e) {console.log(JSON.stringify({error:(e as Error).message}));}
        }
    } finally {clients.forEach(c=>c.close());}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
